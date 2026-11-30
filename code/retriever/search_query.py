"""Compare six retrieval configurations on the same queries and candidate pages."""

from utils import dataset_folder, report_progress, results_dir, retrieval_dir, write_json

from .fusion import IMAGE_WEIGHT, fuse
from .metrics import KS, evaluate
from .search import candidate_record, load_search_inputs, rank, retrieval_parser, run_cli, score_queries
from .search_category import search_weights


OBJECTIVE_K = 5
ALPHA_STEPS = 100
PREFERRED_STEP = round(IMAGE_WEIGHT * ALPHA_STEPS)
ALPHA_GRID = tuple(
    step / ALPHA_STEPS for step in sorted(range(ALPHA_STEPS + 1), key=lambda step: (abs(step - PREFERRED_STEP), step))
)

EXPERIMENTS = {
    "text_only": ("linear", 0.0),
    "image_only": ("linear", 1.0),
    "raw_fixed": ("linear", IMAGE_WEIGHT),
    "calibrated_fixed": ("sigmoid-zscore", IMAGE_WEIGHT),
    "category_search": ("sigmoid-zscore", None),
    "query_search": ("sigmoid-zscore", None),
}


def search(args):
    if args.topk < OBJECTIVE_K:
        raise ValueError(f"--topk must be at least {OBJECTIVE_K} for the weight search")
    dataset, queries, embeddings = load_search_inputs(args)
    dataset_name = dataset_folder(args)
    dest = retrieval_dir(args) / "retrieval_ablation"
    metrics_dest = results_dir(args, dest)

    print("Searching category and query weights over all selected queries", flush=True)
    scored = list(score_queries(dataset, queries, embeddings, "sigmoid-zscore"))
    selected, search_details = search_weights(scored, args.dataset_name, ALPHA_GRID, OBJECTIVE_K)

    candidates = {name: {} for name in EXPERIMENTS}
    label = "Evaluating six retrieval configurations"
    report_progress(label, 0, len(queries), every=100)
    for completed, (query, page_ids, text, image, calibrated_text, calibrated_image) in enumerate(scored, 1):
        qid = query["qid"]
        inputs = {"sigmoid-zscore": (calibrated_text, calibrated_image), "linear": (text, image)}
        for name, (fusion, fixed_alpha) in EXPERIMENTS.items():
            fusion_text, fusion_image = inputs[fusion]
            weight = selected[name][qid] if name in selected else {}
            alpha = weight.get("alpha", fixed_alpha)
            scores = fuse(fusion_text, fusion_image, alpha)
            order = rank(scores, page_ids, args.topk)
            candidates[name][qid] = {
                **candidate_record(query, page_ids, text, image, scores, order, alpha), **weight,
            }
        report_progress(label, completed, len(queries), every=100)

    ks = tuple(k for k in KS if k <= args.topk)
    summary = {
        "dataset": dataset_name.as_posix(),
        "embedding_model": args.embedding_model_name,
        "topk": args.topk,
        "weight_search": {
            "experiments": list(selected),
            "objective": f"Recall@{OBJECTIVE_K}",
            "uses_ground_truth": True,
            "uses_eval_gt_pages_to_choose_weight": True,
            "alpha_min": 0.0,
            "alpha_max": 1.0,
            "alpha_step": 1 / ALPHA_STEPS,
            "tie_break": {"closest_to": IMAGE_WEIGHT, "then": "lower_alpha"},
            **search_details,
        },
        "experiments": {},
    }
    for name, (fusion, fixed_alpha) in EXPERIMENTS.items():
        rows = candidates[name]
        rankings = {qid: [page["page_uid"] for page in row["candidates"]] for qid, row in rows.items()}
        metrics = evaluate(queries, rankings, ks)
        for row in metrics["per_query"]:
            row["alpha"] = rows[row["qid"]]["alpha"]
            if name == "category_search":
                row.update(selected[name][row["qid"]])
        summary["experiments"][name] = {"fusion": fusion, "fixed_alpha": fixed_alpha, **metrics}
        write_json(dest / name / "topk_candidates.jsonl", (rows[q["qid"]] for q in queries), jsonl=True)
        print(f"{name} ({fusion}): Recall@{OBJECTIVE_K}={metrics['micro'][f'Recall@{OBJECTIVE_K}']:.4f}", flush=True)

    metrics_path = metrics_dest / "metrics_ablation.json"
    write_json(metrics_path, summary)
    print(f"Saved ablation metrics to {metrics_path}", flush=True)


def main(argv=None):
    cli = retrieval_parser("Compare six retrieval configurations, including category and query weight search")
    run_cli(cli, search, argv)


if __name__ == "__main__":
    main()
