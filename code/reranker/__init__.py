"""Shared candidate loading and inference for page reranking."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

from utils import (
    experiment_folder, parallel_map, positive_int, query_key, read_jsonl, report_progress,
    rerank_document_inputs, retrieval_dir, write_json,
)


def rerank_parser(description, *, topk=10):
    from dataset import parser
    from retriever.model import DEFAULT_EMBEDDER, EMBEDDERS

    cli = parser(description)
    cli.add_argument("--embedding-model-name", choices=EMBEDDERS, default=DEFAULT_EMBEDDER)
    cli.add_argument("--topk", type=positive_int, default=topk)
    cli.add_argument("--candidates", type=Path, help="Override the retrieval candidate JSONL file")
    return cli


def candidate_rankings(dataset, queries, path, topk):
    if not path.is_file():
        raise FileNotFoundError(f"Missing retrieval candidates at {path}. Run bash run.sh retrieve first.")
    candidates = {}
    for position, row in enumerate(read_jsonl(path), 1):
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
        allowed = dataset.candidate_ids(query)
        if len(ids) != min(topk, len(allowed)):
            raise ValueError("Too few candidates. Increase retrieval --topk or reduce rerank --topk.")
        if any(type(uid) is not int or uid not in allowed for uid in ids) or len(set(ids)) != len(ids):
            raise ValueError(f"Invalid candidate pages for query {qid}")
        rankings[qid] = ids
    return rankings


def rerank_dir(args, method, model_name):
    model_dir = quote(model_name, safe="/" if method == "listwise" else "")
    return args.output / "reranker" / experiment_folder(args) / "rerank" / method / model_dir


def retrieval_candidates_path(args):
    return args.candidates or retrieval_dir(args) / "retrieval" / "topk_candidates.jsonl"


def infer(args, open_ranker, *, method, model_name, workers=1):
    from dataset import dataset_from_args

    path = retrieval_candidates_path(args)
    is_listwise = method == "listwise"
    output_dir = rerank_dir(args, method, model_name)
    dataset = dataset_from_args(args)
    queries, texts = dataset.load(args.limit, include_ocr=is_listwise)
    if not queries:
        raise ValueError("No queries selected for reranking")
    print(f"Loading retrieval candidates from {path}", flush=True)
    before = candidate_rankings(dataset, queries, path, args.topk)

    label = f"{method.capitalize()} reranking queries"
    count = len(queries)
    report_progress(label, 0, count, every=10)
    inputs = rerank_document_inputs(dataset.images, queries, before)
    results = []

    def collect(rows, checkpoint):
        fallbacks = reused = 0
        try:
            for completed, result in enumerate(rows, 1):
                if checkpoint is not None:
                    key = result.pop("request_key")
                    reused += result.pop("checkpoint_reused")
                    fallbacks += "api_error" in result
                    checkpoint.save(key, result)
                    if completed == count:
                        checkpoint.flush()
                    if completed in (1, count) or completed % 10 == 0:
                        written = completed - len(checkpoint.pending)
                        print(
                            f"{label}: {completed}/{count} (success {completed - fallbacks}, "
                            f"fallback {fallbacks}, reused {reused}, checkpointed {written})",
                            flush=True,
                        )
                else:
                    report_progress(label, completed, count, every=10)
                results.append(result)
        finally:
            if checkpoint is not None:
                checkpoint.flush()

    with open_ranker(output_dir) as (rank_pages, checkpoint):
        def rank_query(item):
            query, images = item
            qid = query["qid"]
            ids = before[qid]
            page_texts = [texts[uid] for uid in ids] if is_listwise else None
            return {"qid": qid, **rank_pages(query["query"], ids, images, page_texts)}

        if workers == 1:
            collect(map(rank_query, inputs), checkpoint)
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                collect(parallel_map(executor, rank_query, inputs, workers), checkpoint)

    results.sort(key=lambda row: row["qid"])
    query_keys = {query["qid"]: query_key(query) for query in queries}
    scores_path = output_dir / "rerank_scores.jsonl"
    write_json(scores_path, (
        {**row, "query_key": query_keys[row["qid"]], "retrieval_ranking": before[row["qid"]]}
        for row in results
    ), jsonl=True)
    print(f"Saved reranker inference to {scores_path}", flush=True)
    failures = sum("api_error" in row for row in results)
    if failures:
        print(f"API fallback to retrieval order: {failures}/{len(results)} queries", flush=True)
    if failures == len(results):
        raise RuntimeError("All reranking requests failed. See api_error in rerank_scores.jsonl.")
