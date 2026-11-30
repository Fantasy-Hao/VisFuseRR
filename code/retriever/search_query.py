"""Compare single-modality retrieval, fixed fusion and per-query weight search."""

import numpy as np

from utils import dataset_folder, report_progress, results_dir, retrieval_dir, write_json

from .fusion import IMAGE_WEIGHT, fuse
from .metrics import KS, evaluate
from .search import candidate_record, load_search_inputs, rank, retrieval_parser, run_cli, score_queries


OBJECTIVE_K = 5
ALPHA_STEPS = 100
PREFERRED_STEP = round(IMAGE_WEIGHT * ALPHA_STEPS)
ALPHA_GRID = tuple(sorted(range(ALPHA_STEPS + 1), key=lambda step: (abs(step - PREFERRED_STEP), step)))

EXPERIMENTS = {
    "text_only": ("linear", 0.0),
    "image_only": ("linear", 1.0),
    "raw_fixed": ("linear", IMAGE_WEIGHT),
    "calibrated_fixed": ("sigmoid-zscore", IMAGE_WEIGHT),
    "query_search": ("sigmoid-zscore", None),
}


def best_query_fusion(page_ids, text, image, relevant):
    """Maximize Recall@5 by counting hits for the same query at each weight."""
    max_hits = min(OBJECTIVE_K, np.count_nonzero(relevant))
    best_hits = -1
    for step in ALPHA_GRID:
        alpha = step / ALPHA_STEPS
        scores = fuse(text, image, alpha)
        hits = np.count_nonzero(relevant[rank(scores, page_ids, OBJECTIVE_K)])
        if hits > best_hits:
            best_hits = hits
            best_alpha, best_scores = alpha, scores
            if hits == max_hits:
                break
    return best_alpha, best_scores


def search(args):
    if args.topk < OBJECTIVE_K:
        raise ValueError(f"--topk must be at least {OBJECTIVE_K} for the weight search")
    dataset, queries, embeddings = load_search_inputs(args)
    dataset_name = dataset_folder(args)
    dest = retrieval_dir(args) / "retrieval_query"
    metrics_dest = results_dir(args, dest)

    candidates = {name: {} for name in EXPERIMENTS}
    label = "Evaluating five retrieval configurations"
    report_progress(label, 0, len(queries), every=100)
    scored = score_queries(dataset, queries, embeddings, "sigmoid-zscore")
    for completed, (query, page_ids, text, image, calibrated_text, calibrated_image) in enumerate(scored, 1):
        relevant = np.isin(page_ids, query["gt_pages"])
        inputs = {"sigmoid-zscore": (calibrated_text, calibrated_image), "linear": (text, image)}
        for name, (fusion, fixed_alpha) in EXPERIMENTS.items():
            fusion_text, fusion_image = inputs[fusion]
            if fixed_alpha is None:
                alpha, scores = best_query_fusion(page_ids, fusion_text, fusion_image, relevant)
            else:
                alpha, scores = fixed_alpha, fuse(fusion_text, fusion_image, fixed_alpha)
            order = rank(scores, page_ids, args.topk)
            candidates[name][query["qid"]] = candidate_record(query, page_ids, text, image, scores, order, alpha)
        report_progress(label, completed, len(queries), every=100)

    ks = tuple(k for k in KS if k <= args.topk)
    summary = {
        "dataset": dataset_name.as_posix(),
        "embedding_model": args.embedding_model_name,
        "topk": args.topk,
        "weight_search": {
            "experiment": "query_search",
            "objective": f"Recall@{OBJECTIVE_K}",
            "uses_ground_truth": True,
            "alpha_min": 0.0,
            "alpha_max": 1.0,
            "alpha_step": 1 / ALPHA_STEPS,
            "tie_break": {"closest_to": IMAGE_WEIGHT, "then": "lower_alpha"},
        },
        "experiments": {},
    }
    for name, (fusion, fixed_alpha) in EXPERIMENTS.items():
        rows = candidates[name]
        rankings = {qid: [page["page_uid"] for page in row["candidates"]] for qid, row in rows.items()}
        metrics = evaluate(queries, rankings, ks)
        for row in metrics["per_query"]:
            row["alpha"] = rows[row["qid"]]["alpha"]
        summary["experiments"][name] = {"fusion": fusion, "fixed_alpha": fixed_alpha, **metrics}
        write_json(dest / name / "topk_candidates.jsonl", (rows[q["qid"]] for q in queries), jsonl=True)
        print(f"{name} ({fusion}): Recall@{OBJECTIVE_K}={metrics['micro'][f'Recall@{OBJECTIVE_K}']:.4f}", flush=True)

    metrics_path = metrics_dest / "metrics_ablation.json"
    write_json(metrics_path, summary)
    print(f"Saved ablation metrics to {metrics_path}", flush=True)


def main(argv=None):
    cli = retrieval_parser("Compare text-only, image-only, fixed fusion and oracle per-query fusion")
    run_cli(cli, search, argv)


if __name__ == "__main__":
    main()
