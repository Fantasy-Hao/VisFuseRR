"""Find one image weight that maximizes mean Recall@5 across queries."""

import numpy as np

from utils import results_dir, retrieval_dir, write_json

from .fusion import IMAGE_WEIGHT, fuse
from .search import load_search_inputs, rank, retrieval_parser, run_cli, score_queries, write_retrieval


def grid_search(rows):
    """Tune the global image weight by mean per-query Recall@5."""
    recalls = {}

    def best(steps):
        for step in steps:
            if step not in recalls:
                recalls[step] = float(np.mean([
                    relevant[rank(fuse(text, image, step / 100), page_ids, 5)].sum() / count
                    for page_ids, text, image, relevant, count in rows
                ]))
        default_step = round(100 * IMAGE_WEIGHT)
        return max(recalls, key=lambda step: (recalls[step], -abs(step - default_step), -step))

    coarse = best(range(0, 101, 5))
    optimum = best(range(max(0, coarse - 5), min(100, coarse + 5) + 1))
    return optimum / 100, [
        {"alpha": step / 100, "Recall@5": recalls[step]} for step in sorted(recalls)
    ]


def search(args):
    if args.topk < 5:
        raise ValueError("--topk must be at least 5 for the weight search")
    dataset, queries, embeddings = load_search_inputs(args)
    print("Tuning the global image weight by Recall@5", flush=True)
    scored = list(score_queries(dataset, queries, embeddings, args.fusion))
    grid_rows = [
        (page_ids, text, image, np.isin(page_ids, query["gt_pages"]), len(query["gt_pages"]))
        for query, page_ids, _, _, text, image in scored
    ]
    alpha, trials = grid_search(grid_rows)
    dest = retrieval_dir(args) / "retrieval_grid"
    write_json(results_dir(args, dest) / "gridsearch.json", {
        "fusion": args.fusion, "best_alpha": alpha, "trials": trials,
    })
    print(f"Grid search: best image weight={alpha:.2f}", flush=True)
    write_retrieval(args, queries, scored, alpha, dest, grid_search=True)


def main(argv=None):
    cli = retrieval_parser("Grid-search one global image weight by Recall@5", with_fusion=True)
    run_cli(cli, search, argv)


if __name__ == "__main__":
    main()
