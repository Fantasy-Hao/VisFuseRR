"""Rank candidate lists and extract evidence with a local vLLM service."""

import json
import re
from contextlib import contextmanager
from functools import partial
from time import perf_counter

from common.files import exclusive_output
from common.pages import is_normalized_box, jpeg_data_url
from common.paths import dataset_root
from common.runtime import loopback_endpoint, positive_int, run_cli

from .checkpoint import Checkpoint
from .pipeline import infer, rerank_parser, validate_evaluation_dataset
from . import prompts


class QwenListwise:
    """Run multimodal listwise reranking against a local Qwen service."""

    DEFAULT_SERVING_NAME = "listwise"
    BASE_URL = "http://127.0.0.1:8000/v1"
    READ_TIMEOUT = 1800
    THINKING_BUDGET = 32768
    MAX_OUTPUT_TOKENS = 16384
    MAX_CANDIDATES = prompts.MAX_CANDIDATES
    CHECKPOINT_VERSION = 6

    EVIDENCE_TYPES = ("table", "chart", "figure", "text", "formula", "other")
    EVIDENCE_TAG = re.compile(r"(?:<evidence>|\\boxed\{\s*(?:evidence|Evidence Localization)\s*\})\s*", re.IGNORECASE)
    RANKING_TAG = re.compile(r"(?:<ranking>|\\boxed\{\s*ranking\s*\})\s*", re.IGNORECASE)

    def __init__(self, client, *, thinking_budget, max_tokens, max_ocr_chars=None, max_image_side=None, model=None):
        self.client = client
        self.model = model or self.DEFAULT_SERVING_NAME
        self.thinking_budget = thinking_budget
        self.completion_budget = thinking_budget + max_tokens
        self.max_ocr_chars = max_ocr_chars
        self.max_image_side = max_image_side

    @classmethod
    @contextmanager
    def connect(cls, base_url, read_timeout, **options):
        import httpx

        timeout = httpx.Timeout(60, connect=10, read=read_timeout)
        with httpx.Client(base_url=loopback_endpoint(base_url), timeout=timeout, trust_env=False) as client:
            yield cls(client, **options)

    def rank_pages(self, query, page_ids, images, texts):
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": prompts.SYSTEM_PROMPT},
                {"role": "user", "content": self.build_content(query, images, texts)},
            ],
            "temperature": 0,
            "max_completion_tokens": self.completion_budget,
            "chat_template_kwargs": {"enable_thinking": True},
            "thinking_token_budget": self.thinking_budget,
            "include_reasoning": True,
        }
        return self.request_ranking(payload, page_ids)

    def request_ranking(self, payload, page_ids):
        import httpx

        started = perf_counter()
        try:
            response = self.client.post("chat/completions", json=payload)
            response.raise_for_status()
            completion = response.json()
            choice = completion["choices"][0]
            finish_reason = choice.get("finish_reason")
            message = choice["message"]
            answer = message.get("content") or ""
            if isinstance(answer, list):
                answer = "".join(
                    part["text"] for part in answer
                    if isinstance(part, dict) and isinstance(part.get("text"), str)
                )
            result = self.parse_output(
                prompts.complete_message(answer, message.get("reasoning") or message.get("reasoning_content"))
                if finish_reason == "stop" else "", page_ids,
            )
            result["finish_reason"] = finish_reason
            result["request_id"] = completion.get("id")
            result["usage"] = completion.get("usage")
            if finish_reason == "length":
                result["api_error"] = "Completion was truncated. Check token budgets and server context length."
                result["api_error_type"] = "completion_truncated"
            elif finish_reason != "stop":
                result["api_error"] = f"Unexpected completion finish reason: {finish_reason}"
                result["api_error_type"] = "unexpected_finish_reason"
            elif result["ranking_source"] == "retrieval":
                result["api_error"] = "Completion has no usable ranking"
                result["api_error_type"] = "missing_ranking"
        except (httpx.HTTPError, ValueError, IndexError, KeyError, TypeError, AttributeError) as error:
            result = self.parse_output("", page_ids)
            result.update(api_error=str(error), api_error_type=type(error).__name__)
            if isinstance(error, httpx.HTTPStatusError):
                body = error.response.text.strip()
                try:
                    detail = error.response.json()
                    if isinstance(detail, dict):
                        detail = detail.get("error", detail)
                        if isinstance(detail, dict):
                            detail = detail.get("message")
                    if isinstance(detail, str) and detail.strip():
                        body = detail.strip()
                except ValueError:
                    pass
                result["http_status"] = error.response.status_code
                if body:
                    result["api_error"] = f"HTTP {error.response.status_code}: {body[:2000]}"
        result["request_seconds"] = round(perf_counter() - started, 3)
        return result

    def build_content(self, query, images, texts):
        question, *pages, instructions = prompts.candidate_parts(query, texts, self.max_ocr_chars)
        content = [{"type": "text", "text": question}]
        for binary, page in zip(images, pages, strict=True):
            content.append({"type": "text", "text": page})
            image_url = jpeg_data_url(binary, quality=90, max_side=self.max_image_side)
            content.append({"type": "image_url", "image_url": {"url": image_url}})
        content.append({"type": "text", "text": instructions})
        return content

    @staticmethod
    def tagged_array(tag, answer, start=0):
        match = tag.search(answer, start)
        if not match:
            return [], start
        try:
            value, end = json.JSONDecoder().raw_decode(answer, match.end())
        except ValueError:
            return [], start
        return (value, end) if isinstance(value, list) else ([], start)

    @staticmethod
    def valid_boxes(boxes):
        if not isinstance(boxes, list):
            return []
        result = []
        for box in boxes:
            if is_normalized_box(box) and box not in result:
                result.append(box)
        return result

    def parse_output(self, answer, page_ids):
        candidate_ids = range(1, len(page_ids) + 1)
        try:
            sections = prompts.parse_sections(answer)
            prompts.validate_student_output(sections, len(page_ids))
            structured_sections = True
        except ValueError:
            sections = {}
            structured_sections = False
        if sections:
            evidence_rows, ranking = sections["evidence"], sections["ranking"]
        else:
            evidence_rows, evidence_end = self.tagged_array(self.EVIDENCE_TAG, answer)
            ranking, _ = self.tagged_array(self.RANKING_TAG, answer, evidence_end)
            final = answer.rsplit("<answer>", 1)[-1].strip()
            try:
                value, _ = json.JSONDecoder().raw_decode(final)
                if isinstance(value, dict) and isinstance(value.get("ranking"), list):
                    ranking = value["ranking"]
            except ValueError:
                pass
        by_id = {}
        for row in evidence_rows if isinstance(evidence_rows, list) else []:
            candidate = row.get("id") if isinstance(row, dict) else None
            if type(candidate) is int and candidate in candidate_ids:
                by_id.setdefault(candidate, row)

        evidence = []
        for candidate, page_uid in enumerate(page_ids, 1):
            row = by_id.get(candidate, {})
            kind, relevance, reason = row.get("evidence_type"), row.get("relevance"), row.get("reason")
            evidence.append({
                "id": candidate,
                "evidence_boxes": self.valid_boxes(row.get("evidence_boxes")),
                "evidence_type": kind if kind in self.EVIDENCE_TYPES else None,
                "relevance": relevance if type(relevance) is int and 0 <= relevance <= 2 else None,
                "reason": reason.strip() if isinstance(reason, str) else "",
                "page_uid": page_uid,
            })

        ranking = ranking if isinstance(ranking, list) else []
        order = dict.fromkeys(item for item in ranking if type(item) is int and item in candidate_ids)
        source = "ranking_tag" if order else "retrieval"
        repaired = bool(order) and (len(order) != len(page_ids) or len(ranking) != len(page_ids))
        order.update(dict.fromkeys(candidate_ids))
        evidence_ids = {row["id"] for row in evidence if row["evidence_boxes"]}
        analysis = sections.get("analysis")
        reasoning = sections.get("reasoning")
        short_answer = sections.get("answer")
        analysis_valid = isinstance(analysis, str) and bool(analysis.strip())
        reasoning_valid = prompts.valid_reasoning(reasoning, "evidence_ids", evidence_ids)
        answer_valid = short_answer is None or (bool(evidence_ids) and prompts.answer_spans(short_answer))
        evidence_valid = (
            isinstance(evidence_rows, list) and len(evidence_rows) == len(evidence_ids)
            and list(by_id) == sorted(evidence_ids)
            and all(
                row["reason"] and row["relevance"] in (1, 2)
                and row["evidence_boxes"] == by_id[row["id"]]["evidence_boxes"]
                for row in evidence if row["id"] in evidence_ids
            )
        )
        return {
            "ranking": [page_ids[candidate - 1] for candidate in order],
            "evidence": evidence,
            "evidence_pages": sections.get("evidence_pages", [row["id"] for row in evidence
                                                                  if row["evidence_boxes"]]),
            "analysis": analysis.strip() if analysis_valid else None,
            "reasoning": reasoning if reasoning_valid else [],
            "answer": short_answer if answer_valid else None,
            "structured_output_valid": structured_sections and evidence_valid and reasoning_valid
            and answer_valid and source == "ranking_tag" and not repaired,
            "ranking_source": source,
            "ranking_repaired": repaired,
        }


@contextmanager
def open_ranker(args, output_dir):
    checkpoint_path = output_dir / "checkpoint.jsonl"
    batch_size = 2 * args.workers
    with (
        exclusive_output(output_dir / ".checkpoint.lock"),
        QwenListwise.connect(
            args.base_url, args.read_timeout, thinking_budget=args.thinking_budget,
            max_tokens=args.max_tokens, max_ocr_chars=args.max_ocr_chars,
            max_image_side=args.max_image_side, model=args.reranker_model_name,
        ) as model,
        checkpoint_path.open("a+b") as stream,
    ):
        settings = {
            "version": model.CHECKPOINT_VERSION,
            "dataset": dataset_root(args).resolve().as_posix(),
            "base_url": str(model.client.base_url),
            "model": model.model,
            "thinking_budget": model.thinking_budget,
            "completion_budget": model.completion_budget,
            "max_ocr_chars": model.max_ocr_chars,
            "max_image_side": model.max_image_side,
        }
        checkpoint = Checkpoint(stream, batch_size, settings)
        print(f"Loaded {len(checkpoint.results)} successful listwise checkpoint records", flush=True)
        print(f"Writing listwise checkpoint to {checkpoint_path} (batch size {batch_size})", flush=True)
        yield model.rank_pages, checkpoint


def run_listwise(args):
    if args.topk > QwenListwise.MAX_CANDIDATES:
        raise ValueError(f"Local listwise accepts at most {QwenListwise.MAX_CANDIDATES} candidates per query")
    validate_evaluation_dataset(args)
    infer(
        args, partial(open_ranker, args), method="listwise",
        model_name=args.reranker_model_name, workers=args.workers,
    )


def build_parser():
    cli = rerank_parser()
    cli.add_argument("--reranker-model-name", default=QwenListwise.DEFAULT_SERVING_NAME)
    cli.add_argument("--base-url", default=QwenListwise.BASE_URL)
    cli.add_values(positive_int, "--workers", default=2)
    cli.add_values(positive_int, "--read-timeout", default=QwenListwise.READ_TIMEOUT)
    cli.add_values(positive_int, "--thinking-budget", default=QwenListwise.THINKING_BUDGET)
    cli.add_values(positive_int, "--max-tokens", default=QwenListwise.MAX_OUTPUT_TOKENS)
    cli.add_values(positive_int, "--max-ocr-chars", "--max-image-side")
    return cli


def main():
    run_cli(build_parser(), run_listwise)


if __name__ == "__main__":
    main()
