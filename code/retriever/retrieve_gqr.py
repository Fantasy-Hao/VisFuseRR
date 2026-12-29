"""Guided Query Refinement for the project's single-vector embeddings."""

from itertools import islice
from math import log

import numpy as np
import torch
from torch.nn import functional as F

from common.paths import retrieval_dir
from common.runtime import run_cli
from dataset import validate_inference_dataset

from . import DENSE_GQR_DIR
from .retrieve import retrieval_parser, run_retrieval

METHOD = "Guided Query Refinement"
BATCH_SIZE = 32
TOPK = 10
LEARNING_RATE = 1e-4
STEPS = 50


def metadata():
    return {
        "method": METHOD,
        "protocol": "paper-zero-shot",
        "settings": {
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "steps": STEPS,
            "temperature": 1.0,
            "text_weight": 0.5,
            "similarity": "cosine",
            "objective": "consensus-kl",
        },
        "candidate_pool": {"method": "union", "image_topk": TOPK, "text_topk": TOPK},
    }


def masked_log_probs(scores, mask):
    return scores.masked_fill(~mask, torch.finfo(scores.dtype).min).log_softmax(dim=-1)


def visual_scores(query, pages):
    # Cosine similarity from Appendix A. Keep the Adam parameter in embedding space.
    directions = F.normalize(query, dim=-1)
    return torch.bmm(pages, directions.unsqueeze(-1)).squeeze(-1)


@torch.enable_grad()
def refine(query, pages, text_scores, mask):
    """Apply Algorithm 1 with the paper's ViDoRe 3 zero-shot settings."""
    query = query.detach().clone().requires_grad_()
    pages = F.normalize(pages.detach(), dim=-1)
    guidance = masked_log_probs(text_scores.detach(), mask)
    optimizer = torch.optim.Adam((query,), lr=LEARNING_RATE)
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        primary = masked_log_probs(visual_scores(query, pages), mask)
        # Recompute the consensus from the current visual distribution at every step.
        consensus = torch.logaddexp(primary, guidance) - log(2.0)
        loss = (consensus.exp() * (consensus - primary)).sum()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return visual_scores(query, pages)


def make_batch(candidates, embeddings):
    width = max(len(pool.page_ids) for pool in candidates)
    queries = np.stack([embeddings.visual_queries[pool.query["qid"]] for pool in candidates]).astype(np.float32)
    images = np.zeros((len(candidates), width, queries.shape[1]), dtype=np.float32)
    text = np.zeros((len(candidates), width), dtype=np.float32)
    mask = np.zeros(text.shape, dtype=bool)
    for index, pool in enumerate(candidates):
        depth = len(pool.page_ids)
        rows = [embeddings.page_index[uid] for uid in pool.page_ids]
        images[index, :depth] = embeddings.images[rows]
        text[index, :depth] = pool.text_scores
        mask[index, :depth] = True
    return tuple(torch.from_numpy(array) for array in (queries, images, text, mask))


def score_candidates(candidates, embeddings):
    candidates = iter(candidates)
    while batch := list(islice(candidates, BATCH_SIZE)):
        scores = refine(*make_batch(batch, embeddings)).numpy()
        for pool, values in zip(batch, scores, strict=True):
            yield pool, values[:len(pool.page_ids)]


def score_pools(pools, queries, embeddings):
    by_qid = {pool.query["qid"]: pool for pool, _ in pools}
    ordered = (by_qid[query["qid"]] for query in queries)
    for pool, scores in score_candidates(ordered, embeddings):
        yield {METHOD: (pool, scores)}


def search(args):
    validate_inference_dataset(args)
    torch.set_num_threads(args.threads)
    dest = retrieval_dir(args) / DENSE_GQR_DIR
    run_retrieval(args, score_pools, {METHOD: (dest, metadata())}, "metrics_dense_gqr.json")


def build_parser():
    cli = retrieval_parser(route_depth=TOPK)
    cli.description = "Run Guided Query Refinement with the paper's zero-shot defaults."
    return cli


def main():
    run_cli(build_parser(), search)


if __name__ == "__main__":
    main()
