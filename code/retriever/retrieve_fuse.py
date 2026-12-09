"""Fusion baselines evaluated on the same two-route candidate union as Dense GQR."""

from functools import partial

import numpy as np

from common.paths import retrieval_dir

from .search import retrieval_parser, run_cli, run_retrieval


IMAGE_WEIGHT = 0.60
RRF_CONSTANT = 60
METHODS = ("average-ranking", "rrf", "min-max", "softmax", "sigmoid-zscore")


def sigmoid_zscore(scores):
    values = 1 / (1 + np.exp(-np.asarray(scores, dtype=np.float64)))
    std = values.std()
    return (values - values.mean()) / std if std >= 1e-12 else np.zeros_like(values)


def min_max(scores):
    shifted = scores - scores.min()
    return shifted / (shifted.max() + 1e-12)


def softmax(scores):
    weights = np.exp(scores - scores.max())
    return weights / weights.sum()


def route_ranks(positions, pool_size):
    depth = len(positions)
    ranks = np.full(pool_size, depth + 1, dtype=np.float64)
    ranks[positions] = np.arange(1, depth + 1)
    return ranks


def aggregate_scores(pool, full_text_scores, full_image_scores, methods=METHODS):
    """Return a higher-is-better score array for each method in pool order."""
    text_positions, image_positions = pool.text_positions, pool.image_positions
    size = len(pool.page_ids)
    scores = {}
    if "average-ranking" in methods or "rrf" in methods:
        text_ranks = route_ranks(text_positions, size)
        image_ranks = route_ranks(image_positions, size)
        if "average-ranking" in methods:
            scores["average-ranking"] = -(text_ranks + image_ranks) / 2
        if "rrf" in methods:
            scores["rrf"] = 1 / (RRF_CONSTANT + text_ranks) + 1 / (RRF_CONSTANT + image_ranks)

    for method, normalize in (("min-max", min_max), ("softmax", softmax)):
        if method in methods:
            values = np.zeros(size, dtype=np.float64)
            values[text_positions] = normalize(pool.text_scores[text_positions].astype(np.float64))
            values[image_positions] += normalize(pool.image_scores[image_positions].astype(np.float64))
            scores[method] = values / 2

    if "sigmoid-zscore" in methods:
        # Preserve the original per-query normalization over the full search scope.
        scores["sigmoid-zscore"] = (
            (1 - IMAGE_WEIGHT) * sigmoid_zscore(full_text_scores)[pool.indices]
            + IMAGE_WEIGHT * sigmoid_zscore(full_image_scores)[pool.indices]
        )
    return scores


def score_pools(pools, _queries, _embeddings, *, methods):
    for pool, text, image in pools:
        yield pool, aggregate_scores(pool, text, image, methods)


def search(args):
    methods = tuple(dict.fromkeys(args.methods))
    dest = retrieval_dir(args) / "retrieval_fusion"
    outputs = {}
    for method in methods:
        settings = {"image_weight": IMAGE_WEIGHT if method == "sigmoid-zscore" else 0.5}
        if method == "rrf":
            settings["rank_constant"] = RRF_CONSTANT
        outputs[method] = (dest / method, {"method": method, "settings": settings})
    run_retrieval(args, partial(score_pools, methods=methods), outputs, "metrics_fusion.json")


def main(argv=None):
    cli = retrieval_parser("Evaluate fusion baselines on the Dense GQR candidate union")
    cli.add_argument("--methods", "--method", choices=METHODS, nargs="+", default=METHODS,
                     help="Fusion baselines to run (default: all five)")
    run_cli(cli, search, argv)


if __name__ == "__main__":
    main()
