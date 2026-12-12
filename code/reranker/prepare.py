"""Build ms-swift SFT and GRPO rows from sampled training pages."""

import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, nullcontext
from copy import copy
from functools import partial
from io import BytesIO
from pathlib import Path
from random import Random
from shutil import copyfileobj

import httpx
from PIL import Image

from common.files import atomic_output, exclusive_output, iter_jsonl, write_json_line
from common.pages import SUMMARY_MODEL, normalize_box, ordered_page_images
from common.paths import ROOT, dataset_folder, results_dir
from common.runtime import load_env_file, positive_int, run_cli
from dataset import dataset_from_args, parser
from retriever.prepare import AUTODL_SUMMARY_URL

from .page_text import combined_text, prepared_text
from .prompts import MAX_CANDIDATES, format_output, parse_think_answer, swift_messages, validate_student_output
from .teacher import verified_reasons

TRAIN_DATASETS = ("docscope", "tat_dqa", "vidore_v3")
MIXED_DATASETS = ("vidore_v3", "docscope", "tat_dqa")
MIXED_TARGET = 5000
TAT_BATCH_SIZE = 128
DEFAULT_WORKERS = 64
TRAINING_OUTPUT = "/root/autodl-fs/VisFuseRR/output"


def flush_jsonl(stream):
    stream.flush()
    os.fsync(stream.fileno())


def recover_jsonl_tail(path):
    if not path.exists():
        return
    with path.open("r+b") as stream:
        while True:
            position = stream.tell()
            line = stream.readline()
            if not line:
                return
            try:
                json.loads(line.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                if line.endswith(b"\n"):
                    raise ValueError(f"Invalid JSON at {path}:{position}") from error
                stream.truncate(position)
                stream.flush()
                os.fsync(stream.fileno())
                return
            if not line.endswith(b"\n"):
                stream.write(b"\n")
                stream.flush()
                os.fsync(stream.fileno())
                return


def jsonl_count(path):
    recover_jsonl_tail(path)
    return sum(1 for _ in iter_jsonl(path)) if path.exists() else 0


def sample_identity(report):
    dataset = report.get("dataset")
    qid = report.get("qid")
    source_qid = report.get("source_qid")
    candidates = report.get("candidate_page_uids")
    if dataset is None or qid is None or source_qid is None or not isinstance(candidates, list):
        return None
    return dataset, qid, source_qid, tuple(candidates)


def load_completed(info_path, mode):
    completed = set()
    lines = set()
    if not info_path.exists():
        return completed, 0
    recover_jsonl_tail(info_path)
    for report in iter_jsonl(info_path):
        if report.get(mode) == "written":
            identity = sample_identity(report)
            line = report.get("output_lines", {}).get(mode)
            if identity is None or type(line) is not int or line < 1 or line in lines:
                raise ValueError(f"Invalid {mode} training row mapping in {info_path}")
            completed.add(identity)
            lines.add(line)
    if len(lines) != max(lines, default=0):
        raise ValueError(f"Missing {mode} training row mapping in {info_path}")
    return completed, len(lines)


def open_outputs(stack, args, directory, modes):
    streams, info_streams, completed, counts = {}, {}, {}, {}
    for mode in modes:
        path = directory / mode / f"{mode}.jsonl"
        info = directory / mode / f"{mode}_info.jsonl"
        legacy_info = results_dir(args, directory) / mode / f"{mode}_info.jsonl"
        if not info.exists() and legacy_info.exists():
            info.parent.mkdir(parents=True, exist_ok=True)
            with legacy_info.open("rb") as source, atomic_output(info, mode="wb") as target:
                copyfileobj(source, target)
            legacy_info.unlink()
        completed[mode], counts[mode] = load_completed(info, mode)
        actual = jsonl_count(path)
        if actual and not info.exists():
            raise ValueError(f"Missing training row index {info} for {path}")
        if actual < counts[mode]:
            raise ValueError(
                f"{path} has {actual} rows and {info} maps {counts[mode]}. "
                "Restore the matching files before appending."
            )
        if actual > counts[mode]:
            with path.open("r+b") as stream:
                for _ in range(counts[mode]):
                    if not stream.readline():
                        raise ValueError(f"Could not reconcile {path}")
                stream.truncate(stream.tell())
                stream.flush()
                os.fsync(stream.fileno())
        path.parent.mkdir(parents=True, exist_ok=True)
        info.parent.mkdir(parents=True, exist_ok=True)
        streams[mode] = stack.enter_context(path.open("a", encoding="utf-8", newline="\n"))
        info_streams[mode] = stack.enter_context(info.open("a", encoding="utf-8", newline="\n"))
    return streams, info_streams, counts, completed


def sample_candidates(dataset_name, query, training_pages, seed):
    """Mix annotated positives and distinct negatives with a per-query seed."""
    positives = set(query["gt_pages"])
    if not positives:
        return {}, "missing_relevance_annotation"
    rng = Random(f"{seed}:{dataset_name}:{query['source_qid']}")
    selected = sorted(positives)
    rng.shuffle(selected)
    selected.sort(key=lambda uid: -relevance(query, uid))
    by_page = dict.fromkeys(selected[:MAX_CANDIDATES - 1], "annotated_positive")
    if dataset_name == "vidore_v3":
        start, end = query["cand_span"]
        pools = [("same_domain_negative", range(start, end + 1))]
    else:
        start, end = query.get("gt_document_span", query["cand_span"])
        pools = [("same_document_negative", range(start, end + 1)),
                 ("other_document_negative", training_pages)]
    for origin, pages in pools:
        remaining = MAX_CANDIDATES - len(by_page)
        if not remaining:
            break
        pool = [uid for uid in pages if uid not in positives
                and (origin != "other_document_negative" or not start <= uid <= end)]
        by_page.update(dict.fromkeys(rng.sample(pool, min(remaining, len(pool))), origin))
    entries = list(by_page.items())
    rng.shuffle(entries)
    return dict(entries), None if len(entries) == MAX_CANDIDATES else "insufficient_candidate_pages"


def normalized_regions(query, candidates, image_sizes):
    if "gt_pixel_boxes" not in query:
        return query.get("gt_boxes", {})
    return {
        uid: sorted({box for raw in query["gt_pixel_boxes"].get(uid, ())
                     if (box := normalize_box(raw, image_sizes[uid])) is not None})
        for uid in candidates if uid in query["gt_relevance"]
    }


def relevance(query, uid):
    if uid not in query["gt_pages"]:
        return 0
    if "gt_relevance" in query:
        return 2 if query["gt_relevance"][uid] == 2 else 1
    facts = query.get("gt_facts", [])
    complete = not query.get("gt_incomplete") and (
        all(any(page == uid for page, _ in alternatives) for alternatives in facts)
        if facts else len(query["gt_pages"]) == 1
    )
    return 2 if complete else 1


def distillation_reason(query, strengths, boxes):
    answer = query.get("gt_answer")
    if answer is None or answer == [] or (isinstance(answer, str) and not answer.strip()):
        return "missing_reference_answer"
    if query.get("gt_incomplete") or not all(boxes.get(uid) for uid, grade in strengths.items() if grade):
        return "missing_or_invalid_evidence_box"
    found = {uid for uid, grade in strengths.items() if grade}
    facts = query.get("gt_facts", [])
    if facts:
        if any(not any(uid in found for uid, _ in alternatives) for alternatives in facts):
            return "required_fact_not_sampled"
    elif 2 not in strengths.values() and not set(query["gt_pages"]).issubset(found):
        return "required_page_not_sampled"
    return None


def cache_images(dataset, rankings, directory, *, write):
    page_ids = sorted({uid for ids in rankings.values() for uid in ids})
    paths, sizes = {}, {}
    with closing(ordered_page_images(dataset, page_ids)) as source:
        for uid, binary in source:
            with Image.open(BytesIO(binary)) as image:
                suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(image.format)
                if suffix is None:
                    raise ValueError(f"Unsupported page image format {image.format} for page {uid}")
                sizes[uid] = image.size
            if write:
                path = directory / "images" / (str(uid) + suffix)
                if not path.is_file():
                    with atomic_output(path, mode="wb") as stream:
                        stream.write(binary)
                paths[uid] = path
    return paths, sizes


def evidence_regions(candidates, boxes):
    return {
        candidate: [{"id": f"{candidate}.{index}", "bbox": box} for index, box in enumerate(boxes[uid], 1)]
        for candidate, uid in enumerate(candidates, 1) if boxes.get(uid)
    }


def covered_facts(query, candidates, regions, draft):
    cited = {
        (candidates[page["id"] - 1], tuple(region["bbox"]))
        for page in draft["pages"] for region in regions[page["id"]]
        if region["id"] in page["region_ids"]
    }
    return all(any(tuple(option) in cited for option in alternatives) for alternatives in query.get("gt_facts", []))


def teacher_draft(client, query, regions, paths, page_texts, args):
    binaries = [path.read_bytes() if index in regions else None for index, path in enumerate(paths, 1)]
    try:
        draft, history = verified_reasons(
            client, query, regions, binaries, page_texts, query["gt_answer"], query.get("gt_scale", ""), args,
        )
    except httpx.HTTPError as error:
        return None, "teacher_request_failed", error
    if draft is not None:
        return draft, None, None
    status = "invalid_teacher_response" if history and "stage" in history[-1] else "teacher_rejected"
    return None, status, None


def build_row(query, *, args, client, selections, paths, texts, image_sizes, export_rl,
              skip_modes=()):
    qid = query["qid"]
    origins, reason = selections[qid]
    ids = list(origins)
    boxes = normalized_regions(query, ids, image_sizes) if reason is None else {}
    strengths = {uid: relevance(query, uid) for uid in ids}
    grades = list(strengths.values())
    ordering = sorted(range(1, len(ids) + 1), key=lambda index: -grades[index - 1])
    regions = evidence_regions(ids, {uid: boxes[uid] for uid in ids if strengths[uid] and boxes.get(uid)})
    report = {"qid": qid, "source_qid": query["source_qid"], "candidate_page_uids": ids,
              "candidate_sources": list(origins.values()),
              "grades": grades, "target_ranking": ordering, "regions": regions,
              "rl": reason or "eligible",
              "sft": reason or distillation_reason(query, strengths, boxes) or "eligible"}
    rows = {}
    if "rl" in skip_modes:
        report["rl"] = "already_written"
        export_rl = False
    if "sft" in skip_modes:
        report["sft"] = "already_written"
    export_sft = client is not None and report["sft"] == "eligible"
    if reason is not None or not (export_rl or export_sft):
        return report, rows

    row_paths = [paths[uid] for uid in ids]
    page_texts = [texts[uid][:args.max_ocr_chars] for uid in ids]
    messages = swift_messages(query["query"], page_texts)
    row = {"messages": messages, "images": [
        f"{TRAINING_OUTPUT}/{path.relative_to(args.output).as_posix()}" for path in row_paths
    ]}
    if export_rl:
        solution = {"grades": grades,
                    "boxes": {index: [r["bbox"] for r in rs] for index, rs in regions.items()}}
        rows["rl"] = {**row, "solution": json.dumps(solution, separators=(",", ":"))}
    if export_sft:
        draft, status, error = teacher_draft(client, query, regions, row_paths, page_texts, args)
        if draft and not covered_facts(query, ids, regions, draft):
            status = "required_fact_not_cited"
        accepted_model = args.teacher_model
        if status and args.fallback_teacher_model:
            fallback_args = copy(args)
            fallback_args.teacher_model = args.fallback_teacher_model
            draft, status, error = teacher_draft(
                client, query, regions, row_paths, page_texts, fallback_args,
            )
            if draft and not covered_facts(query, ids, regions, draft):
                status = "required_fact_not_cited"
            accepted_model = fallback_args.teacher_model
        if status:
            report["sft"] = status
            if error is not None:
                report["error"] = error
            return report, rows
        report["accepted_model"] = accepted_model
        by_id = {item["id"]: item for item in draft["pages"]}
        evidence = [{"id": index, "evidence_boxes": [r["bbox"] for r in rs
                     if r["id"] in by_id[index]["region_ids"]], "relevance": grades[index - 1],
                     "reason": by_id[index]["reason"].strip()} for index, rs in regions.items()]
        candidates_by_region = {r["id"]: index for index, rs in regions.items() for r in rs}
        reasoning = [{
            "evidence_ids": sorted({candidates_by_region[ref] for ref in step["region_ids"]}),
            "explanation": step["explanation"].strip(),
        } for step in draft["steps"]]
        answer = draft["answer"]
        answer = [str(span).strip() for span in answer] if isinstance(answer, list) else str(answer).strip()
        content = format_output(evidence, ordering, analysis=draft["analysis"], reasoning=reasoning, answer=answer)
        validate_student_output(parse_think_answer(content), len(ids))
        rows["sft"] = {**row, "messages": [*messages, {"role": "assistant", "content": content}]}
    return report, rows


def build_rows(args, dataset, client, queries, texts, selections, directory, streams, *,
               info_streams, output_lines, completed, remaining=None,
               total_queries=None):
    total_queries = len(queries) if total_queries is None else total_queries
    quota_status = "eligible" if args.mode == "preview" else "written"
    counts = Counter()
    outputs = tuple(streams)
    pending = []
    rankings = {}
    for query in queries:
        qid = query["qid"]
        origins, reason = selections[qid]
        identity = (args.dataset_name, qid, query["source_qid"], tuple(origins))
        skipped = {mode for mode in outputs if identity in completed[mode]}
        if not outputs or len(skipped) < len(outputs):
            pending.append((query, skipped))
            if reason is None:
                rankings[qid] = list(origins)
    if not pending:
        return counts

    paths, image_sizes = cache_images(dataset, rankings, directory, write=bool(outputs))
    if paths:
        page_ids = set(paths)
        tables = prepared_text(args, dataset, page_ids)
        texts = {uid: combined_text(tables, uid, texts.get(uid, "")) for uid in page_ids}
    build = partial(build_row, args=args, selections=selections, paths=paths,
                    texts=texts, image_sizes=image_sizes, export_rl="rl" in streams)
    executor_context = ThreadPoolExecutor(max_workers=args.workers) if client is not None else nullcontext()
    shuffle = Random(args.seed)

    def commit_batch(batch_rows):
        for mode, entries in batch_rows.items():
            if not entries:
                continue
            shuffle.shuffle(entries)
            for _, row in entries:
                write_json_line(streams[mode], row)
            flush_jsonl(streams[mode])
            # Commit mappings in training-row order so recovery can keep a complete prefix.
            for report, _ in entries:
                output_lines[mode] += 1
                fields = ("qid", "source_qid", "candidate_page_uids", "candidate_sources",
                          "grades", "target_ranking", "regions")
                info_report = {key: report[key] for key in fields}
                info_report.update(dataset=args.dataset_name, seed=args.seed,
                                   output_lines={mode: output_lines[mode]})
                info_report[mode] = "written"
                if mode == "sft":
                    info_report["accepted_model"] = report["accepted_model"]
                write_json_line(info_streams[mode], info_report)
            flush_jsonl(info_streams[mode])

    with executor_context as executor:
        cursor = 0
        while cursor < len(pending):
            slots = args.workers if remaining is None else remaining.get("sft", 0) - counts["sft:written"]
            teacher_used = client is not None and slots > 0
            if teacher_used:
                batch_size = min(args.workers, slots)
            elif remaining is None:
                batch_size = args.workers
            else:
                needed = [budget - counts[f"{mode}:{quota_status}"]
                          for mode, budget in remaining.items()]
                batch_size = min(args.workers, max(needed, default=0))
                if batch_size <= 0:
                    break
            batch = pending[cursor:cursor + batch_size]
            cursor += len(batch)
            if teacher_used:
                futures = [executor.submit(build, query, client=client, skip_modes=skipped)
                           for query, skipped in batch]
                results = (future.result for future in futures)
            else:
                results = (partial(build, query, client=None, skip_modes=skipped)
                           for query, skipped in batch)
            batch_rows = {mode: [] for mode in outputs}
            batch_error = None
            for (query, _), result in zip(batch, results, strict=True):
                try:
                    report, rows = result()
                except Exception as error:
                    if batch_error is None:
                        batch_error = (query["source_qid"], error)
                    continue
                if remaining is not None:
                    for mode, budget in remaining.items():
                        if counts[f"{mode}:{quota_status}"] >= budget and report[mode] != "already_written":
                            report[mode] = "quota_reached"
                for mode, row in rows.items():
                    if report[mode] == "eligible":
                        batch_rows[mode].append((report, row))
                        report[mode] = "written"
                if batch_error is None and "error" in report:
                    batch_error = (report["source_qid"], report["error"])
                counts.update([f"rl:{report['rl']}", f"sft:{report['sft']}"])
                qid = report["qid"]
                if total_queries <= 20 or (qid + 1) % 25 == 0:
                    print(f"{qid + 1}/{total_queries} {report['source_qid']}: "
                          f"RL={report['rl']} SFT={report['sft']}", flush=True)
            commit_batch(batch_rows)
            if batch_error is not None:
                source_qid, error = batch_error
                raise RuntimeError(f"Failed to prepare {args.dataset_name}/{source_qid}: {error}") from error
            if remaining is not None and all(counts[f"{mode}:{quota_status}"] >= budget
                                             for mode, budget in remaining.items()):
                return counts
    return counts


def load_training_data(args):
    if args.dataset_name not in TRAIN_DATASETS or (
        args.dataset_name == "docscope" and args.split not in (None, "dev")
    ):
        raise ValueError("Training uses DocScope dev, TAT-DQA Train or ViDoRe V3")
    if args.dataset_name == "docscope":
        args.split = "dev"
    dataset = dataset_from_args(args)
    # Load every dev PDF so limiting queries cannot shrink the fallback page pool.
    load_limit = None if args.dataset_name == "docscope" else args.limit
    queries, texts = dataset.load(load_limit, include_layouts=True, include_ocr=True)
    queries = queries[:args.limit]
    if not queries:
        raise ValueError("No training queries in this selection")
    training_pages = sorted(texts)
    return dataset, queries, texts, training_pages


def teacher_client(args):
    if args.mode not in ("sft", "both"):
        return nullcontext()
    load_env_file(ROOT / ".env")
    key = os.environ.get("AUTODL_API_KEY", "").strip()
    if not key:
        raise ValueError("Set AUTODL_API_KEY to enable SFT teacher calls")
    return httpx.Client(base_url=AUTODL_SUMMARY_URL + "/", headers={"Authorization": f"Bearer {key}"},
                        timeout=args.timeout, trust_env=False,
                        limits=httpx.Limits(max_connections=args.workers, max_keepalive_connections=args.workers))


def prepare(args):
    dataset, queries, texts, training_pages = load_training_data(args)
    selections = {query["qid"]: sample_candidates(args.dataset_name, query, training_pages, args.seed)
                  for query in queries}
    root = args.output / "reranker" / "prepared"
    selection = dataset_folder(args) if args.subset is not None else Path(args.dataset_name)
    directory = root / selection
    if args.limit is not None:
        directory /= f"first_{args.limit}"
    outputs = ("rl", "sft") if args.mode == "both" else () if args.mode == "preview" else (args.mode,)
    with teacher_client(args) as teacher, exclusive_output(root / ".prepare.lock"), ExitStack() as stack:
        streams, info_streams, output_lines, completed = open_outputs(stack, args, directory, outputs)
        counts = build_rows(
            args, dataset, teacher, queries, texts, selections, directory, streams,
            info_streams=info_streams, output_lines=output_lines, completed=completed,
        )
    print(f"{directory}: {dict(counts)}", flush=True)


def prepare_combined(args):
    if any(value is not None for value in (args.dataset, args.subset, args.split, args.limit)):
        raise ValueError("Use --dataset-name to apply --dataset, --subset, --split or --limit to a single dataset")
    root = args.output / "reranker" / "prepared"
    targets = ("rl", "sft") if args.mode in ("preview", "both") else (args.mode,)
    outputs = () if args.mode == "preview" else targets
    key = "written" if outputs else "eligible"
    with teacher_client(args) as teacher, exclusive_output(root / ".prepare.lock"), ExitStack() as stack:
        by_dataset = {name: open_outputs(stack, args, root / name, outputs) for name in MIXED_DATASETS}
        remaining = {
            mode: max(0, MIXED_TARGET - sum(counts.get(mode, 0) for _, _, counts, _ in by_dataset.values()))
            for mode in targets
        }
        for name, (streams, info_streams, output_lines, completed) in by_dataset.items():
            if not any(remaining.values()):
                break
            source = copy(args)
            source.dataset_name = name
            dataset, queries, texts, training_pages = load_training_data(source)
            batch_size = TAT_BATCH_SIZE if name == "tat_dqa" else len(queries)
            for start in range(0, len(queries), batch_size):
                if not any(remaining.values()):
                    break
                batch = queries[start:start + batch_size]
                selections = {
                    query["qid"]: sample_candidates(name, query, training_pages, args.seed)
                    for query in batch
                }
                batch_counts = build_rows(
                    source, dataset, teacher, batch, texts, selections,
                    root / name, streams, info_streams=info_streams,
                    output_lines=output_lines, completed=completed,
                    remaining=remaining, total_queries=len(queries),
                )
                for mode in targets:
                    remaining[mode] -= batch_counts[f"{mode}:{key}"]
        if outputs and any(remaining.values()):
            raise ValueError(f"Could not reach {MIXED_TARGET} rows. Remaining rows: {remaining}")
    for name, (_, _, counts, _) in by_dataset.items():
        print(f"{root / name}: {counts}", flush=True)


def build_parser():
    cli = parser(custom_output=False)
    cli.set_defaults(dataset_name=None)
    cli.add_argument("--mode", choices=("preview", "sft", "rl", "both"), default="preview")
    cli.add_values(int, "--seed", default=42)
    cli.add_values(positive_int, "--workers", default=DEFAULT_WORKERS)
    cli.add_values(positive_int, "--max-ocr-chars")
    cli.add_values(positive_int, "--teacher-image-side", default=1800)
    cli.add_argument("--teacher-model", default=SUMMARY_MODEL)
    cli.add_argument("--fallback-teacher-model")
    cli.add_values(positive_int, "--teacher-max-tokens", default=4096)
    cli.add_values(positive_int, "--timeout", default=300)
    return cli


def prepare_training(args):
    if args.fallback_teacher_model == args.teacher_model:
        raise ValueError("--fallback-teacher-model must differ from --teacher-model")
    run = prepare_combined if args.dataset_name is None else prepare
    run(args)


def main():
    run_cli(build_parser(), prepare_training)


if __name__ == "__main__":
    main()
