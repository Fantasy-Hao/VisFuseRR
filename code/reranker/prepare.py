"""Build ms-swift SFT and GRPO rows from sampled training pages."""

import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, nullcontext
from copy import copy
from functools import partial
from hashlib import sha256
from io import BytesIO
from itertools import islice
from pathlib import Path
from random import Random

import httpx
from PIL import Image

from common.files import atomic_output, exclusive_output, read_record, write_json, write_json_line
from common.pages import SUMMARY_MODEL, normalize_box, ordered_page_images
from common.paths import ROOT, query_dataset_folder
from common.runtime import load_env_file, positive_int
from dataset import dataset_from_args, parser
from retriever.prepare import AUTODL_SUMMARY_URL

from .page_text import combined_text, prepared_text
from .prompts import FORMAT_VERSION, MAX_CANDIDATES, format_output, swift_messages
from .teacher import GENERATE, VERIFY_ANSWER, VERIFY_EVIDENCE, verified_reasons

TRAIN_DATASETS = ("docscope", "tat_dqa", "vidore_v3")
MIXED_DATASETS = ("vidore_v3", "docscope", "tat_dqa")
MIXED_TARGET = 5000
TAT_BATCH_SIZE = 128
DEFAULT_WORKERS = 64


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
    paths, sizes, digests = {}, {}, {}
    with closing(ordered_page_images(dataset, page_ids)) as source:
        for uid, binary in source:
            with Image.open(BytesIO(binary)) as image:
                suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(image.format)
                if suffix is None:
                    raise ValueError(f"Unsupported page image format {image.format} for page {uid}")
                sizes[uid] = image.size
            if write:
                digests[uid] = sha256(binary).hexdigest()
                path = directory / "images" / (digests[uid] + suffix)
                if not path.is_file():
                    with atomic_output(path, mode="wb") as stream:
                        stream.write(binary)
                paths[uid] = path
    return paths, sizes, digests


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


def teacher_record(client, query, regions, paths, page_texts, args, directory):
    request = [SUMMARY_MODEL, GENERATE, VERIFY_ANSWER, VERIFY_EVIDENCE, args.teacher_max_tokens,
               args.teacher_image_side, query["query"], query["gt_answer"], query.get("gt_scale"),
               regions,
               {index: [paths[index - 1].name, page_texts[index - 1]] for index in regions}]
    digest = sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    path = directory / "teacher" / f"{digest}.json"
    cached = read_record(path)
    if cached:
        return cached, True
    binaries = [path.read_bytes() if index in regions else None for index, path in enumerate(paths, 1)]
    try:
        draft, history = verified_reasons(
            client, query, regions, binaries, page_texts, query["gt_answer"], query.get("gt_scale", ""), args,
        )
    except httpx.HTTPStatusError as error:
        if error.response.status_code not in (400, 413, 422):
            raise
        return {"draft": None, "history": [{"stage": "teacher_request", "http_status": error.response.status_code}]}, False
    result = {"draft": draft, "history": history}
    if draft is not None or not any("stage" in event for event in history):
        write_json(path, result)
    return result, False


def build_row(query, *, args, client, selections, directory, paths, texts, image_sizes, export_rl):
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
              "unsampled_evidence_page_uids": sorted(set(query["gt_pages"]) - set(ids)),
              "grades": grades, "target_ranking": ordering, "regions": regions,
              "rl": reason or "eligible",
              "sft": reason or distillation_reason(query, strengths, boxes) or "eligible"}
    rows = {}
    export_sft = client is not None and report["sft"] == "eligible"
    if reason is not None or not (export_rl or export_sft):
        return report, rows

    row_paths = [paths[uid] for uid in ids]
    page_texts = [texts[uid][:args.max_ocr_chars] for uid in ids]
    messages = swift_messages(query["query"], page_texts)
    row = {"messages": messages, "images": [path.relative_to(args.output).as_posix() for path in row_paths]}
    if export_rl:
        solution = {"format_version": FORMAT_VERSION, "grades": grades,
                    "boxes": {index: [r["bbox"] for r in rs] for index, rs in regions.items()}}
        rows["rl"] = {**row, "solution": json.dumps(solution, separators=(",", ":"))}
    if export_sft:
        try:
            result, reused = teacher_record(client, query, regions, row_paths, page_texts, args, directory)
        except httpx.HTTPError as error:
            raise RuntimeError(f"Teacher request failed for {query['source_qid']}: {error}") from error
        report["teacher"] = {"reused": reused, "history": result["history"]}
        draft = result["draft"]
        if not draft:
            report["sft"] = ("invalid_teacher_response" if any("stage" in event for event in result["history"])
                             else "teacher_rejected")
            return report, rows
        report["teacher"]["verified_draft"] = draft
        if not covered_facts(query, ids, regions, draft):
            report["sft"] = "required_fact_not_cited"
            return report, rows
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
        rows["sft"] = {**row, "messages": [*messages, {"role": "assistant", "content": content}]}
    return report, rows


def build_rows(args, dataset, client, queries, texts, selections, directory, streams, *,
               remaining=None, total_queries=None):
    total_queries = len(queries) if total_queries is None else total_queries
    exporting = client is not None or "rl" in streams
    quota_status = "eligible" if args.mode == "preview" else "written"
    rankings = {qid: list(origins) for qid, (origins, reason) in selections.items() if reason is None}
    paths, image_sizes, digests = cache_images(dataset, rankings, directory, write=exporting)
    if exporting:
        tables = prepared_text(args, set(digests.values()))
        texts = {uid: combined_text(tables, digest, texts.get(uid, "")) for uid, digest in digests.items()}
    build = partial(build_row, args=args, selections=selections, directory=directory, paths=paths,
                    texts=texts, image_sizes=image_sizes, export_rl="rl" in streams)
    counts = Counter()
    pending = iter(queries)
    executor_context = ThreadPoolExecutor(max_workers=args.workers) if client is not None else nullcontext()
    with executor_context as executor:
        while True:
            slots = args.workers if remaining is None else remaining.get("sft", 0) - counts["sft:written"]
            teacher = client if slots > 0 else None
            batch_size = min(args.workers, slots) if teacher is not None else args.workers
            batch = list(islice(pending, batch_size))
            if not batch:
                break
            worker = partial(build, client=teacher)
            results = executor.map(worker, batch) if teacher is not None else map(worker, batch)
            for report, rows in results:
                if remaining is not None:
                    report["dataset"] = args.dataset_name
                    for mode, budget in remaining.items():
                        if counts[f"{mode}:{quota_status}"] >= budget:
                            report[mode] = "quota_reached"
                for mode, row in rows.items():
                    if report[mode] == "eligible":
                        write_json_line(streams[mode], row)
                        report[mode] = "written"
                write_json_line(streams["audit"], report)
                counts.update([f"rl:{report['rl']}", f"sft:{report['sft']}"])
                if remaining is not None and all(counts[f"{mode}:{quota_status}"] >= budget
                                                for mode, budget in remaining.items()):
                    return counts
                qid = report["qid"]
                if total_queries <= 20 or (qid + 1) % 25 == 0:
                    print(f"{qid + 1}/{total_queries} {report['source_qid']}: "
                          f"RL={report['rl']} SFT={report['sft']}", flush=True)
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
    args.output = args.output.resolve()
    selection = query_dataset_folder(args)
    directory = args.output / "reranker" / "prepared" / selection
    if args.limit is not None:
        directory /= f"first_{args.limit}"
    outputs = ("rl", "sft") if args.mode == "both" else () if args.mode == "preview" else (args.mode,)
    audit = "audit" if args.mode == "both" else f"audit_{args.mode}"
    with teacher_client(args) as teacher, exclusive_output(directory / ".prepare.lock"):
        with ExitStack() as stack:
            streams = {mode: stack.enter_context(atomic_output(directory / f"{mode}.jsonl", encoding="utf-8"))
                       for mode in outputs}
            streams["audit"] = stack.enter_context(atomic_output(directory / f"{audit}.jsonl", encoding="utf-8"))
            counts = build_rows(args, dataset, teacher, queries, texts, selections, directory, streams)
        write_json(directory / f"report_{args.mode}.json", {
            "mode": args.mode, "dataset": selection.as_posix(), "teacher_model": SUMMARY_MODEL,
            "candidate_count": MAX_CANDIDATES, "seed": args.seed, "format_version": FORMAT_VERSION,
            "queries": len(queries), "counts": counts,
            "max_ocr_chars": args.max_ocr_chars,
        })
    print(f"{directory}: {dict(counts)}", flush=True)
    if outputs and not any(counts[f"{mode}:written"] for mode in outputs):
        raise ValueError(f"No training rows written. Check report_{args.mode}.json in {directory}")
    if args.mode == "both" and not all(counts[f"{mode}:written"] for mode in outputs):
        raise ValueError(f"Incomplete export. Check report_{args.mode}.json in {directory}")


def prepare_mixed(args):
    if any(value is not None for value in (args.dataset, args.subset, args.split, args.limit)):
        raise ValueError("Use --dataset-name to apply --dataset, --subset, --split or --limit to a single dataset")
    args.output = args.output.resolve()
    directory = args.output / "reranker" / "prepared" / "mixed"
    targets = ("rl", "sft") if args.mode in ("preview", "both") else (args.mode,)
    outputs = () if args.mode == "preview" else targets
    key = "written" if outputs else "eligible"
    remaining = dict.fromkeys(targets, MIXED_TARGET)
    counts_by_dataset = {}
    report_path = directory / f"report_{args.mode}.json"
    audit = "audit" if args.mode == "both" else f"audit_{args.mode}"
    with teacher_client(args) as teacher, exclusive_output(directory / ".prepare.lock"):
        with ExitStack() as stack:
            streams = {mode: stack.enter_context(atomic_output(directory / f"{mode}.jsonl", encoding="utf-8"))
                       for mode in outputs}
            streams["audit"] = stack.enter_context(atomic_output(directory / f"{audit}.jsonl", encoding="utf-8"))
            for name in MIXED_DATASETS:
                if not any(remaining.values()):
                    break
                source = copy(args)
                source.dataset_name = name
                dataset, queries, texts, training_pages = load_training_data(source)
                counts = counts_by_dataset[name] = Counter()
                batch_size = TAT_BATCH_SIZE if name == "tat_dqa" else len(queries)
                for start in range(0, len(queries), batch_size):
                    if not any(remaining.values()):
                        break
                    batch = queries[start:start + batch_size]
                    selections = {}
                    rl_only = "rl" in remaining and remaining.get("sft", 0) == 0
                    eligible_rl = 0
                    for query in batch:
                        selection = sample_candidates(name, query, training_pages, args.seed)
                        selections[query["qid"]] = selection
                        if rl_only and selection[1] is None:
                            eligible_rl += 1
                            if eligible_rl == remaining["rl"]:
                                break
                    batch = batch[:len(selections)]
                    batch_counts = build_rows(
                        source, dataset, teacher, batch, texts, selections,
                        directory / name, streams, remaining=remaining, total_queries=len(queries),
                    )
                    counts.update(batch_counts)
                    for mode in targets:
                        remaining[mode] -= batch_counts[f"{mode}:{key}"]
            write_json(report_path, {
                "mode": args.mode, "target_rows": MIXED_TARGET, "seed": args.seed,
                "format_version": FORMAT_VERSION, "counts_by_dataset": counts_by_dataset,
                "totals": {mode: MIXED_TARGET - remaining[mode] for mode in targets},
                "remaining": remaining,
            })
            if outputs and any(remaining.values()):
                raise ValueError(f"Could not reach {MIXED_TARGET} rows for every requested output. See {report_path}")
    print(f"Mixed preparation report: {report_path}", flush=True)


def main(argv=None):
    cli = parser("Build multimodal ms-swift training rows from sampled document pages")
    cli.set_defaults(dataset_name=None)
    cli.epilog = (
        f"Without --dataset-name, build up to {MIXED_TARGET:,} rows per requested output "
        "from ViDoRe V3 and DocScope dev, then fill the remainder from TAT-DQA train."
    )
    cli.add_argument("--mode", choices=("preview", "sft", "rl", "both"), default="preview")
    cli.add_argument("--seed", type=int, default=42, help="Reproducible candidate sampling seed")
    cli.add_argument("--workers", type=positive_int, default=DEFAULT_WORKERS,
                     help=f"Concurrent SFT teacher queries (default: {DEFAULT_WORKERS})")
    cli.add_argument("--max-ocr-chars", type=positive_int,
                     help="Combined page text characters per page (default: full text)")
    cli.add_argument("--teacher-image-side", type=positive_int, default=1800)
    cli.add_argument("--teacher-max-tokens", type=positive_int, default=4096)
    cli.add_argument("--timeout", type=positive_int, default=300)
    try:
        args = cli.parse_args(argv)
        if args.dataset_name is None:
            prepare_mixed(args)
        else:
            prepare(args)
    except (OSError, ValueError, RuntimeError, httpx.HTTPError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
