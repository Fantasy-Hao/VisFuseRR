"""Shared candidate loading and inference for page reranking."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import islice
from pathlib import Path

from common.files import iter_jsonl, write_jsonl
from common.pages import group_candidates, ordered_page_images, query_key
from common.paths import experiment_folder, model_folder, retrieval_dir
from common.runtime import positive_int, report_progress
from dataset import dataset_from_args, parser
from retriever import CANDIDATES_FILENAME, DENSE_GQR_DIR
from retriever.encode import encoder_options

from .page_text import combined_text, prepared_text


def rerank_parser(*, topk=10):
    cli = parser()
    encoder_options(cli)
    cli.add_values(positive_int, "--topk", default=topk)
    cli.add_values(Path, "--candidates")
    return cli


def validate_evaluation_dataset(args):
    if args.dataset_name == "docscope":
        args.split = args.split or "test-unseen"
        if args.split == "test-unseen":
            return
    elif args.dataset_name in ("mmdocir", "longdocurl"):
        return
    raise ValueError("Reranking evaluation uses DocScope test-unseen, MMDocIR Eval or LongDocURL")


def validate_candidate_ids(dataset, query, ids):
    allowed = dataset.candidate_ids(query)
    if (
        not ids
        or any(type(uid) is not int or uid not in allowed for uid in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError(f"Invalid candidate pages for query {query['qid']}")


def candidate_rankings(dataset, queries, path, topk):
    if not path.is_file():
        raise FileNotFoundError(f"Missing retrieval candidates at {path}. Run bash run.sh retrieve first.")
    candidates = {}
    for position, row in enumerate(iter_jsonl(path), 1):
        if not isinstance(row, dict) or type(row.get("qid")) is not int:
            raise ValueError(f"Expected an integer qid on candidate record {position} in {path}")
        qid = row["qid"]
        if qid in candidates:
            raise ValueError(f"Duplicate query identifier {qid} in {path}")
        candidates[qid] = row
    rankings = {}
    for query in queries:
        qid = query["qid"]
        row = candidates.get(qid)
        if row is None or any(row.get(key) != query[key] for key in ("query", "cand_span")):
            raise ValueError(f"Retrieval candidates do not match query {qid}. Run retrieval first.")
        if any(key in row and row[key] != query.get(key) for key in ("source_qid", "doc_id")):
            raise ValueError(f"Retrieval candidates belong to a different document or query: {qid}")
        entries = row.get("candidates")
        if not isinstance(entries, list):
            raise ValueError(f"Expected a candidates array for query {qid} in {path}")
        ids = [entry.get("page_uid") if isinstance(entry, dict) else None for entry in entries[:topk]]
        validate_candidate_ids(dataset, query, ids)
        rankings[qid] = ids
    return rankings


def rerank_dir(args, method, model_name):
    return args.output / "reranker" / experiment_folder(args) / method / model_folder(model_name)


def retrieval_candidates_path(args):
    if args.candidates is not None:
        return args.candidates
    root = retrieval_dir(args)
    current = root / DENSE_GQR_DIR / CANDIDATES_FILENAME
    legacy = root / "retrieval" / CANDIDATES_FILENAME
    return legacy if not current.is_file() and legacy.is_file() else current


def rerank_document_inputs(dataset, queries, rankings):
    """Read each selected image once and buffer one document or corpus at a time."""
    page_ids = sorted({uid for ids in rankings.values() for uid in ids})
    with closing(ordered_page_images(dataset, page_ids)) as images:
        for group in group_candidates(queries):
            selected = {uid for query in group for uid in rankings[query["qid"]]}
            by_id = dict(islice(images, len(selected)))
            if by_id.keys() != selected:
                raise ValueError(f"Candidate images do not match the pages in span {group[0]['cand_span']}")
            for query in group:
                yield query, [by_id[uid] for uid in rankings[query["qid"]]]
        # Complete the stream so zip also checks for surplus images.
        next(images, None)


def parallel_map(executor, function, items, buffer_size):
    """Preserve input order and limit the number of items retained in memory."""
    items = iter(items)
    pending = deque(executor.submit(function, item) for item in islice(items, buffer_size))
    while pending:
        yield pending.popleft().result()
        pending.extend(executor.submit(function, item) for item in islice(items, 1))


def collect_results(rows, checkpoint, label, count, rankings):
    results = []
    fallbacks = reused = 0
    try:
        for completed, result in enumerate(rows, 1):
            if checkpoint is None:
                report_progress(label, completed, count, every=10)
            else:
                reused += result.pop("checkpoint_reused")
                fallbacks += "api_error" in result
                checkpoint.save(rankings[result["qid"]], result)
                if completed == count:
                    checkpoint.flush()
                if completed in (1, count) or completed % 10 == 0:
                    written = completed - len(checkpoint.pending)
                    print(
                        f"{label}: {completed}/{count} (success {completed - fallbacks}, "
                        f"fallback {fallbacks}, reused {reused}, checkpointed {written})",
                        flush=True,
                    )
            results.append(result)
    finally:
        if checkpoint is not None:
            checkpoint.flush()
    return results


def infer(args, open_ranker, *, method, model_name, workers=1):
    path = retrieval_candidates_path(args)
    is_listwise = method == "listwise"
    output_dir = rerank_dir(args, method, model_name)
    dataset = dataset_from_args(args)
    queries, texts = dataset.load(args.limit, include_ocr=is_listwise)
    if not queries:
        raise ValueError("No queries selected for reranking")
    print(f"Loading retrieval candidates from {path}", flush=True)
    before = candidate_rankings(dataset, queries, path, args.topk)
    text_tables = prepared_text(args, dataset, {uid for ids in before.values() for uid in ids}) if is_listwise else None

    label = f"{method.capitalize()} reranking queries"
    count = len(queries)
    report_progress(label, 0, count, every=10)
    with open_ranker(output_dir) as (rank_pages, checkpoint), closing(
        rerank_document_inputs(dataset, queries, before)
    ) as inputs:
        def rank_query(item):
            query, images = item
            qid = query["qid"]
            ids = before[qid]
            cached = checkpoint.get(qid, ids) if checkpoint is not None else None
            if cached is not None:
                return {"qid": qid, **cached, "checkpoint_reused": True}
            page_texts = [combined_text(text_tables, uid, texts[uid]) for uid in ids] if is_listwise else None
            result = {"qid": qid, **rank_pages(query["query"], ids, images, page_texts)}
            if checkpoint is not None:
                result["checkpoint_reused"] = False
            return result

        if workers == 1:
            results = collect_results(map(rank_query, inputs), checkpoint, label, count, before)
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                rows = parallel_map(executor, rank_query, inputs, workers)
                results = collect_results(rows, checkpoint, label, count, before)

        results.sort(key=lambda row: row["qid"])
        query_keys = {query["qid"]: query_key(query) for query in queries}
        scores_path = output_dir / "rerank_scores.jsonl"
        write_jsonl(scores_path, (
            {**row, "query_key": query_keys[row["qid"]], "retrieval_ranking": before[row["qid"]]}
            for row in results
        ))
    print(f"Saved reranker inference to {scores_path}", flush=True)
    failures = sum("api_error" in row for row in results)
    if failures:
        print(f"API fallback to retrieval order: {failures}/{len(results)} queries", flush=True)
        if failures == len(results):
            raise RuntimeError("All reranking requests failed. See api_error in rerank_scores.jsonl.")
