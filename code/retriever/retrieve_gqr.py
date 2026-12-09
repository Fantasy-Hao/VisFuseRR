"""Dense GQR for document-local and ViDoRe corpus-wide page retrieval."""

from dataclasses import asdict, dataclass
from functools import partial

import numpy as np
import torch
from torch.nn import functional as F

from common.paths import retrieval_dir
from common.runtime import positive_int

from . import DENSE_GQR_DIR
from .search import retrieval_parser, run_cli, run_retrieval

METHOD = "Dense GQR"
BATCH_SIZE = 32


@dataclass(frozen=True)
class Settings:
    visual_temperature: float = 0.06
    text_temperature: float = 0.06
    step_size: float = 0.004
    steps: int = 10
    anchor: float = 1.0


def log_probs(scores, temperature, mask):
    return F.log_softmax((scores / temperature).masked_fill(~mask, torch.finfo(scores.dtype).min), dim=-1)


def refine(query, pages, text_scores, mask, settings):
    """Fixed-consensus GQR with projected gradients on the unit sphere."""
    original = F.normalize(query, dim=-1)
    z = original
    visual = log_probs((pages @ z.unsqueeze(-1)).squeeze(-1), settings.visual_temperature, mask)
    text = log_probs(text_scores, settings.text_temperature, mask)
    target = (visual.exp() + text.exp()) * 0.5
    for step in range(settings.steps):
        if step:
            visual = log_probs((pages @ z.unsqueeze(-1)).squeeze(-1), settings.visual_temperature, mask)
        residual = (visual.exp() - target).unsqueeze(1)
        gradient = (residual @ pages).squeeze(1) / settings.visual_temperature + settings.anchor * (z - original)
        tangent = gradient - (gradient * z).sum(-1, keepdim=True) * z
        z = F.normalize(z - settings.step_size * tangent, dim=-1)
    return (pages @ z.unsqueeze(-1)).squeeze(-1).masked_fill(~mask, -torch.inf)


def make_batch(candidates, embeddings):
    pool_size = max(len(row.page_ids) for row in candidates)
    queries = np.stack([embeddings.visual_queries[row.query["qid"]] for row in candidates]).astype(np.float32)
    images = np.zeros((len(candidates), pool_size, queries.shape[1]), dtype=np.float32)
    text = np.zeros((len(candidates), pool_size), dtype=np.float32)
    mask = np.zeros(text.shape, dtype=bool)
    for index, pool in enumerate(candidates):
        depth = len(pool.page_ids)
        page_rows = [embeddings.page_index[uid] for uid in pool.page_ids]
        images[index, :depth] = embeddings.images[page_rows]
        text[index, :depth] = pool.text_scores
        mask[index, :depth] = True
    return tuple(torch.from_numpy(x) for x in (queries, images, text, mask))


def score_pools(pools, queries, embeddings, *, settings):
    # Keep GQR batches and JSONL rows in dataset query order.
    candidates = {pool.query["qid"]: pool for pool, _, _ in pools}
    candidates = [candidates[q["qid"]] for q in queries]
    for start in range(0, len(candidates), BATCH_SIZE):
        rows = candidates[start:start + BATCH_SIZE]
        batch = make_batch(rows, embeddings)
        scores = refine(*batch, settings).numpy()
        for row, values in zip(rows, scores, strict=True):
            yield row, {METHOD: values[:len(row.page_ids)]}


@torch.inference_mode()
def search(args):
    torch.set_num_threads(args.threads)
    settings = Settings()
    dest = retrieval_dir(args) / DENSE_GQR_DIR
    outputs = {METHOD: (dest, {"protocol": "fixed", "settings": asdict(settings)})}
    run_retrieval(args, partial(score_pools, settings=settings), outputs, "metrics_dense_gqr.json")


def main(argv=None):
    cli = retrieval_parser("Evaluate Dense GQR for page retrieval")
    cli.add_argument("--threads", type=positive_int, default=1)
    cli.add_argument("--protocol", choices=("fixed",), help="Compatibility option. GQR always uses fixed settings.")
    run_cli(cli, search, argv)


if __name__ == "__main__":
    main()
