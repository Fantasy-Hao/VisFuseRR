"""Baseline retrieval methods for document-local page search."""

from functools import partial

import numpy as np

from common.paths import retrieval_dir
from common.runtime import run_cli
from dataset import validate_inference_dataset

from . import FUSION_DIR
from .retrieve import candidate_pool, retrieval_parser, run_retrieval

MODALITY_WEIGHT = 0.5
RRF_CONSTANT = 60
FUSION_METHODS = ("average-ranking", "rrf", "min-max", "softmax", "sigmoid-zscore")
SINGLE_METHODS = {"visual-only": "image", "text-only": "text"}
GQR_BASELINE = "gqr"
METHODS = (*FUSION_METHODS, *SINGLE_METHODS, GQR_BASELINE)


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


def aggregate_scores(pool, full_text_scores, full_image_scores, methods=FUSION_METHODS):
    """Return a higher-is-better score array for each method in pool order."""
    text_positions, image_positions = pool.text_positions, pool.image_positions
    size = len(pool.page_ids)
    scores = {}
    if "average-ranking" in methods or "rrf" in methods:
        text_ranks = route_ranks(text_positions, size)
        image_ranks = route_ranks(image_positions, size)
        if "average-ranking" in methods:
            scores["average-ranking"] = -MODALITY_WEIGHT * (text_ranks + image_ranks)
        if "rrf" in methods:
            scores["rrf"] = MODALITY_WEIGHT * (
                1 / (RRF_CONSTANT + text_ranks) + 1 / (RRF_CONSTANT + image_ranks)
            )

    for method, normalize in (("min-max", min_max), ("softmax", softmax)):
        if method in methods:
            values = np.zeros(size, dtype=np.float64)
            values[text_positions] = normalize(pool.text_scores[text_positions].astype(np.float64))
            values[image_positions] += normalize(pool.image_scores[image_positions].astype(np.float64))
            scores[method] = MODALITY_WEIGHT * values

    if "sigmoid-zscore" in methods:
        # Preserve the original per-query normalization over the full search scope.
        scores["sigmoid-zscore"] = MODALITY_WEIGHT * (
            sigmoid_zscore(full_text_scores)[pool.indices] + sigmoid_zscore(full_image_scores)[pool.indices]
        )
    return scores


def fusion_scores(pool, full, methods):
    scores = {
        method: (pool, values)
        for method, values in aggregate_scores(pool, full.text_scores, full.image_scores, methods).items()
    }
    for method, modality in SINGLE_METHODS.items():
        if method in methods:
            scores[method] = (full, full.image_scores if modality == "image" else full.text_scores)
    return scores


def score_pools(pools, queries, embeddings, *, methods):
    if GQR_BASELINE not in methods:
        for pool, full in pools:
            yield fusion_scores(pool, full, methods)
        return

    from .retrieve_gqr import TOPK, score_candidates

    by_qid = {pool.query["qid"]: (pool, full) for pool, full in pools}
    full_scores = (by_qid[query["qid"]][1] for query in queries)
    gqr_pools = (
        candidate_pool(full, text_topk=TOPK, image_topk=TOPK)
        for full in full_scores
    )
    for gqr_pool, scores in score_candidates(gqr_pools, embeddings):
        pool, full = by_qid[gqr_pool.query["qid"]]
        yield {**fusion_scores(pool, full, methods), GQR_BASELINE: (gqr_pool, scores)}


def search(args):
    validate_inference_dataset(args)
    methods = tuple(dict.fromkeys(args.methods))
    if GQR_BASELINE in methods:
        import torch

        from .retrieve_gqr import metadata as gqr_metadata

        torch.set_num_threads(args.threads)
    dest = retrieval_dir(args) / FUSION_DIR
    outputs = {}
    for method in methods:
        if method in SINGLE_METHODS:
            metadata = {
                "method": method,
                "settings": {"modality": SINGLE_METHODS[method]},
                "candidate_pool": {"method": "full-document"},
            }
        elif method == GQR_BASELINE:
            metadata = gqr_metadata()
        else:
            settings = {"image_weight": MODALITY_WEIGHT, "text_weight": MODALITY_WEIGHT}
            if method == "rrf":
                settings["rank_constant"] = RRF_CONSTANT
            metadata = {"method": method, "settings": settings}
        outputs[method] = dest / method, metadata
    scorer = partial(score_pools, methods=methods)
    run_retrieval(args, scorer, outputs, "metrics_fusion.json")


def build_parser():
    cli = retrieval_parser()
    cli.add_argument("--methods", "--method", choices=METHODS, nargs="+", default=METHODS)
    return cli


def main():
    run_cli(build_parser(), search)


if __name__ == "__main__":
    main()
