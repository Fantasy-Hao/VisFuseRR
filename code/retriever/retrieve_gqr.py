"""Dense GQR for document-local page retrieval."""

from dataclasses import asdict, dataclass
from functools import partial
from math import isfinite

import numpy as np
import torch
from torch.nn import functional as F

from common.paths import retrieval_dir
from common.runtime import positive_int
from dataset import validate_inference_dataset

from . import DENSE_GQR_DIR
from .retrieve import retrieval_parser, run_cli, run_retrieval

METHOD = "Dense GQR"
BATCH_SIZE = 32
CONFIDENCE_MODES = ("none", "text-margin")


@dataclass(frozen=True)
class Settings:
    visual_temperature: float = 0.06
    text_temperature: float = 0.06
    step_size: float = 0.004
    steps: int = 10
    anchor: float = 1.0
    max_drift: float | None = None
    confidence: str = "none"
    text_weight: float = 0.5


def log_probs(scores, temperature, mask):
    return F.log_softmax((scores / temperature).masked_fill(~mask, torch.finfo(scores.dtype).min), dim=-1)


def prepare_refinement(query, pages, text_scores, mask):
    # Accumulate in double precision to keep near-tied rankings consistent
    # when the grid and the final ranking use different batch shapes.
    query, pages, text_scores = (tensor.double() for tensor in (query, pages, text_scores))
    original = F.normalize(query, dim=-1)
    gram = pages @ pages.transpose(-1, -2)
    original_scores = (pages @ original.unsqueeze(-1)).transpose(-1, -2)
    return gram, original_scores, text_scores.unsqueeze(1), mask.unsqueeze(1)


def refine_steps(prepared, configurations, checkpoints):
    """Batch projected GQR in the Gram matrix of the candidate page vectors."""
    gram, original_scores, text_scores, mask = prepared

    def pack(values):
        return gram.new_tensor(list(values)).view(1, -1, 1)

    visual_temp = pack(s.visual_temperature for s in configurations)
    text_temp = pack(s.text_temperature for s in configurations)
    weight = pack(s.text_weight for s in configurations)
    anchor = pack(s.anchor for s in configurations)
    step_size = pack(s.step_size for s in configurations)
    limit = pack(1 - (s.max_drift or 2) ** 2 / 2 for s in configurations)
    use_cap = any(s.max_drift is not None for s in configurations)
    use_margin = pack(s.confidence == "text-margin" for s in configurations).bool()
    initial = log_probs(original_scores, visual_temp, mask).exp()
    text = log_probs(text_scores, text_temp, mask).exp()
    target = initial + weight * (text - initial)
    if text.shape[-1] > 1 and any(s.confidence == "text-margin" for s in configurations):
        top = torch.topk(text, 2, dim=-1).values
        margin = top[..., :1] - top[..., 1:]
        step_size = step_size * torch.where(use_margin, margin, 1.0)
    scores, cosine = original_scores, torch.ones_like(original_scores[..., :1])
    visual = initial
    last_step = max(checkpoints)
    for step in range(1, last_step + 1):
        residual = (visual - target) / visual_temp
        # The anchor's component along z vanishes in the tangent projection.
        increments = residual @ gram - anchor * original_scores
        origin_increment = (residual * original_scores).sum(dim=-1, keepdim=True) - anchor
        radial = (residual * scores).sum(dim=-1, keepdim=True) - anchor * cosine
        squared_norm = (residual * increments).sum(dim=-1, keepdim=True) - anchor * origin_increment
        tangent_norm = (squared_norm - radial.square()).clamp_min(0)
        retraction = (1 + step_size.square() * tangent_norm).rsqrt()
        scale = 1 + step_size * radial
        scores = (scale * scores - step_size * increments) * retraction
        cosine = ((scale * cosine - step_size * origin_increment) * retraction).clamp(-1, 1)
        if use_cap:
            outside = cosine < limit
            lateral = ((1 - limit.square()) / (1 - cosine.square()).clamp_min(1e-12)).sqrt()
            scores = torch.where(outside, limit * original_scores + lateral * (scores - cosine * original_scores), scores)
            cosine = torch.maximum(cosine, limit)
        if step in checkpoints:
            yield step, scores.masked_fill(~mask, -torch.inf), cosine
        if step < last_step:
            visual = log_probs(scores, visual_temp, mask).exp()


def refine(query, pages, text_scores, mask, settings):
    prepared = prepare_refinement(query, pages, text_scores, mask)
    _, scores, _ = next(refine_steps(prepared, (settings,), (settings.steps,)))
    return scores.squeeze(1)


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


def score_pools(pools, queries, embeddings, *, configurations):
    candidates = {pool.query["qid"]: pool for pool, _ in pools}
    candidates = [candidates[q["qid"]] for q in queries]
    for start in range(0, len(candidates), BATCH_SIZE):
        rows = candidates[start:start + BATCH_SIZE]
        prepared = prepare_refinement(*make_batch(rows, embeddings))
        scores = {}
        for name, settings in configurations.items():
            _, values, _ = next(refine_steps(prepared, (settings,), (settings.steps,)))
            scores[name] = values.squeeze(1).numpy()
        for index, row in enumerate(rows):
            yield {name: (row, values[index, :len(row.page_ids)]) for name, values in scores.items()}


def validate_settings(settings):
    values = (settings.visual_temperature, settings.text_temperature, settings.step_size)
    if any(not isfinite(value) or value <= 0 for value in values):
        raise ValueError("GQR temperatures and step size must be finite and positive")
    if settings.steps <= 0 or not isfinite(settings.anchor) or settings.anchor < 0:
        raise ValueError("GQR steps must be positive and anchor must be finite and nonnegative")
    if settings.max_drift is not None and not 0 < settings.max_drift < 2:
        raise ValueError("Maximum query drift must be between 0 and 2")
    if settings.confidence not in CONFIDENCE_MODES:
        raise ValueError("Unsupported GQR confidence mode")
    if not 0 <= settings.text_weight <= 1:
        raise ValueError("GQR text weight must be between 0 and 1")


@torch.inference_mode()
def search(args):
    validate_inference_dataset(args)
    torch.set_num_threads(args.threads)
    settings = Settings(
        visual_temperature=args.visual_temperature, text_temperature=args.text_temperature,
        step_size=args.step_size, steps=args.steps, anchor=args.anchor,
        max_drift=args.max_drift, confidence=args.confidence, text_weight=args.text_weight,
    )
    validate_settings(settings)
    dest = retrieval_dir(args) / DENSE_GQR_DIR
    outputs = {METHOD: (dest, {"protocol": "fixed", "settings": asdict(settings)})}
    run_retrieval(args, partial(score_pools, configurations={METHOD: settings}), outputs, "metrics_dense_gqr.json")


def build_parser():
    cli = retrieval_parser()
    cli.add_values(positive_int, "--threads", default=1)
    cli.add_argument("--protocol", choices=("fixed",))
    defaults = Settings()
    cli.add_values(float, "--visual-temperature", default=defaults.visual_temperature)
    cli.add_values(float, "--text-temperature", default=defaults.text_temperature)
    cli.add_values(float, "--step-size", default=defaults.step_size)
    cli.add_values(positive_int, "--steps", default=defaults.steps)
    cli.add_values(float, "--anchor", default=defaults.anchor)
    cli.add_values(float, "--max-drift")
    cli.add_argument("--confidence", choices=CONFIDENCE_MODES, default=defaults.confidence)
    cli.add_values(float, "--text-weight", default=defaults.text_weight)
    return cli


def main():
    run_cli(build_parser(), search)


if __name__ == "__main__":
    main()
