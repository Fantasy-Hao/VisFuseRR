"""Build final rankings and metrics from saved reranker inference."""

import math
from pathlib import Path

from common.files import read_jsonl, write_json, write_jsonl
from common.pages import query_key
from common.paths import results_dir
from dataset import dataset_from_args

from .listwise import QwenListwise
from .metrics import evaluate, evaluate_localization
from .pipeline import (
    candidate_rankings, rerank_dir, rerank_parser, retrieval_candidates_path, validate_candidate_ids,
    validate_evaluation_dataset,
)
from .pointwise import DEFAULT_RERANKER


def load_scores(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing reranker inference at {path}. Run pointwise or listwise inference first.")
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"No inference records in {path}")
    for qid, row in enumerate(rows):
        if not isinstance(row, dict) or type(row.get("qid")) is not int or row["qid"] != qid:
            raise ValueError(f"Expected one record per query in qid order, missing or invalid qid {qid} in {path}")
    return rows


def page_order(row, field):
    pages = row.get(field)
    if not isinstance(pages, list) or not pages or any(type(uid) is not int for uid in pages):
        raise ValueError(f"Expected a nonempty {field} list of page IDs for query {row['qid']}")
    return pages


def pointwise_ranking(row, baseline):
    entries = row.get("scores")
    if not isinstance(entries, list):
        raise ValueError(f"Expected pointwise scores for query {row['qid']}")
    scores = {}
    for entry in entries:
        uid = entry.get("page_uid") if isinstance(entry, dict) else None
        score = entry.get("score") if isinstance(entry, dict) else None
        if type(uid) is not int or type(score) not in (int, float) or not math.isfinite(score) or uid in scores:
            raise ValueError(f"Invalid pointwise score for query {row['qid']}")
        scores[uid] = score
    if scores.keys() != set(baseline):
        raise ValueError(f"Pointwise scores do not match the retrieval candidates for query {row['qid']}")
    return sorted(baseline, key=scores.__getitem__, reverse=True)


def baseline_rankings(args, dataset, queries, rows):
    if any("retrieval_ranking" in row or "query_key" in row for row in rows):
        before = {}
        for query, row in zip(queries, rows, strict=True):
            qid = row["qid"]
            if row.get("query_key") != query_key(query):
                raise ValueError(f"Saved inference does not match query {qid} in the selected dataset")
            baseline = page_order(row, "retrieval_ranking")
            if args.topk is not None and len(baseline) > args.topk:
                raise ValueError(f"Saved retrieval ranking exceeds --topk for query {qid}")
            validate_candidate_ids(dataset, query, baseline)
            before[qid] = baseline
        return before

    if args.topk is not None:
        topk = args.topk
    elif args.method == "listwise":
        topk = max(len(page_order(row, "ranking")) for row in rows)
    else:
        # Legacy Pointwise files may only contain scores.
        topk = max(len(row["scores"]) if isinstance(row.get("scores"), list) else 0 for row in rows)
        if topk == 0:
            raise ValueError("No pointwise page scores in the saved inference")
    path = retrieval_candidates_path(args)
    print(f"Loading original retrieval candidates from {path} for legacy inference", flush=True)
    return candidate_rankings(dataset, queries, path, topk)


def evaluate_saved(args):
    is_listwise = args.method == "listwise"
    default_model = QwenListwise.DEFAULT_SERVING_NAME if is_listwise else DEFAULT_RERANKER
    output_dir = rerank_dir(args, args.method, args.reranker_model_name or default_model)
    path = args.scores or output_dir / "rerank_scores.jsonl"
    rows = load_scores(path)
    if args.limit is not None and args.limit > len(rows):
        raise ValueError(f"--limit exceeds the {len(rows)} saved inference records in {path}")

    rows = rows[:args.limit]
    dataset = dataset_from_args(args)
    queries, _ = dataset.load(len(rows), include_layouts=is_listwise)
    if len(queries) != len(rows):
        raise ValueError(f"Saved query count does not match the selected dataset for {path}")
    before = baseline_rankings(args, dataset, queries, rows)
    for row in rows:
        row["ranking"] = page_order(row, "ranking") if is_listwise else pointwise_ranking(row, before[row["qid"]])
    metrics = evaluate(queries, before, rows)
    localization = evaluate_localization(queries, rows) if is_listwise else None

    dest = results_dir(args, output_dir)
    rankings = ({"qid": row["qid"], "ranking": row["ranking"]} for row in rows)
    write_jsonl(dest / "rerank_rankings.jsonl", rankings)
    write_json(dest / "metrics_rerank.json", metrics)
    if localization is not None:
        write_json(dest / "metrics_localization.json", localization)
    print(f"Saved reranking results to {dest}", flush=True)
    print(f"Recall@5: {metrics['before']['micro']['Recall@5']:.4f} -> {metrics['after']['micro']['Recall@5']:.4f}", flush=True)


def main(argv=None):
    cli = rerank_parser("Build rankings and evaluate saved reranker inference", topk=None)
    cli.add_argument("method", nargs="?", choices=("pointwise", "listwise"), default="pointwise")
    cli.add_argument(
        "--reranker-model-name",
        help="Model name used for the inference output path",
    )
    cli.add_argument("--scores", type=Path, help="Override the input rerank_scores.jsonl file")
    args = cli.parse_args(argv)
    try:
        validate_evaluation_dataset(args)
        evaluate_saved(args)
    except (OSError, ValueError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
