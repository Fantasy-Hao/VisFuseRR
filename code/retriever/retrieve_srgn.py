"""SRGN-TopoGQR: Subspace Riemannian Gauss-Newton & Topological GQR."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import partial
from math import cos, inf, pi

import numpy as np
import torch
from torch.nn import functional as F

from common.paths import retrieval_dir
from common.runtime import positive_int, run_cli
from dataset import validate_inference_dataset

from . import SRGN_GQR_DIR
from .retrieve import retrieval_parser, run_retrieval

METHOD = "SRGN-TopoGQR"
BATCH_SIZE = 32


@dataclass(frozen=True)
class Settings:
    temperature: float = 0.06
    steps: int = 6
    anchor_scale: float = 5.0
    damping: float = 2.5
    step_scale: float = 0.5
    max_angle: float | None = 0.12
    aux_weight_base: float = 0.6
    diffusion_alpha: float = 0.12
    dominant_modality: str = "auto"


@dataclass(frozen=True)
class ModalityCalibration:
    dominant: str
    visual_cleanliness: float
    text_cleanliness: float
    visual_hub_corr: float
    text_hub_corr: float
    visual_anisotropy: float
    text_anisotropy: float
    cone_variance: float
    aux_weight: float


def validate_settings(settings: Settings) -> None:
    positive = (settings.temperature, settings.damping, settings.step_scale)
    if (
        any(not 0 < value < inf for value in positive)
        or settings.steps <= 0
        or not 0 <= settings.anchor_scale < inf
        or (settings.max_angle is not None and not 0 < settings.max_angle < pi)
        or not 0 <= settings.aux_weight_base <= 1
        or not 0 <= settings.diffusion_alpha < 1
        or settings.dominant_modality not in ("auto", "visual", "text")
    ):
        raise ValueError


def zscore(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    std = arr.std()
    if std < 1e-12:
        return np.zeros_like(arr)
    return (arr - arr.mean()) / std


def modality_cleanliness(full_scores: np.ndarray, pool_scores: np.ndarray, gram: np.ndarray) -> tuple[float, float]:
    """Compute unsupervised modality cleanliness C = Skew(s) - 2 * rho_hub."""
    gram = gram.copy()
    np.fill_diagonal(gram, 0.0)
    hubs = gram.sum(axis=1) / max(1, len(gram) - 1)
    rho_hub = float(np.mean(zscore(pool_scores) * zscore(hubs)))
    z_full = zscore(full_scores)
    skew = float(np.mean(z_full ** 3))
    return skew - 2.0 * rho_hub, rho_hub


def calibrate_modalities(entries, embeddings, settings: Settings):
    """Unsupervised corpus-level modality routing and geometry calibration (zero labels)."""
    doc_cache: dict[tuple[int, int], tuple[float, float, np.ndarray, np.ndarray]] = {}
    cv_sum = ct_sum = hv_sum = ht_sum = av_sum = at_sum = 0.0

    for pool, full in entries:
        span = tuple(pool.query["cand_span"])
        if span not in doc_cache:
            doc_rows = [embeddings.page_index[int(uid)] for uid in full.page_ids]
            v_doc = embeddings.images[doc_rows].astype(np.float64, copy=False)
            t_doc = embeddings.texts[doc_rows].astype(np.float64, copy=False)
            v_mean = v_doc.mean(axis=0)
            t_mean = t_doc.mean(axis=0)
            v_aniso = float(v_mean @ v_mean)
            t_aniso = float(t_mean @ t_mean)
            v_adj = np.sum(v_doc[:-1] * v_doc[1:], axis=1)
            t_adj = np.sum(t_doc[:-1] * t_doc[1:], axis=1)
            doc_cache[span] = (v_aniso, t_aniso, v_adj, t_adj)
        v_aniso, t_aniso, _, _ = doc_cache[span]

        pool_rows = [embeddings.page_index[int(uid)] for uid in pool.page_ids]
        v_pool = embeddings.images[pool_rows].astype(np.float64, copy=False)
        t_pool = embeddings.texts[pool_rows].astype(np.float64, copy=False)
        gv = v_pool @ v_pool.T
        gt = t_pool @ t_pool.T

        cv, rhv = modality_cleanliness(full.image_scores, pool.image_scores, gv)
        ct, rht = modality_cleanliness(full.text_scores, pool.text_scores, gt)
        cv_sum += cv
        ct_sum += ct
        hv_sum += rhv
        ht_sum += rht
        av_sum += v_aniso
        at_sum += t_aniso

    count = max(1, len(entries))
    cv_mean, ct_mean = cv_sum / count, ct_sum / count
    hv_mean, ht_mean = hv_sum / count, ht_sum / count
    av_mean, at_mean = av_sum / count, at_sum / count

    if settings.dominant_modality == "auto":
        dominant = "visual" if cv_mean >= ct_mean else "text"
    else:
        dominant = settings.dominant_modality

    rho_aux = ht_mean if dominant == "visual" else hv_mean
    aniso_dom = av_mean if dominant == "visual" else at_mean
    cone_var = max(0.15, 1.0 - aniso_dom)
    # Parameter-free R^2 hubness gate: non-hub variance fraction (1 - rho_hub^2)
    aux_weight = settings.aux_weight_base * max(0.0, 1.0 - rho_aux * rho_aux)

    return ModalityCalibration(
        dominant=dominant,
        visual_cleanliness=cv_mean,
        text_cleanliness=ct_mean,
        visual_hub_corr=hv_mean,
        text_hub_corr=ht_mean,
        visual_anisotropy=av_mean,
        text_anisotropy=at_mean,
        cone_variance=cone_var,
        aux_weight=aux_weight,
    ), doc_cache


def masked_softmax(scores: torch.Tensor, temperature: float, mask: torch.Tensor) -> torch.Tensor:
    logits = (scores / temperature).masked_fill(~mask, torch.finfo(scores.dtype).min)
    return F.softmax(logits, dim=-1)


def normalized_certainty(probs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Scale-free normalized neg-entropy c = 1 - H(p) / log(P) in [0, 1]."""
    lengths = mask.sum(dim=-1, keepdim=True).to(probs.dtype).clamp_min(2.0)
    entropy = -(probs * probs.clamp_min(1e-12).log()).masked_fill(~mask, 0.0).sum(dim=-1, keepdim=True)
    return 1.0 - entropy / lengths.log()


def refine_srgn_batch(
    dom_query: torch.Tensor,
    dom_pages: torch.Tensor,
    aux_scores: torch.Tensor,
    mask: torch.Tensor,
    *,
    settings: Settings,
    calibration: ModalityCalibration,
) -> torch.Tensor:
    """Batched Full-Matrix Subspace Riemannian Gauss-Newton Geodesic GQR (double precision)."""
    dom_query, dom_pages, aux_scores = (t.double() for t in (dom_query, dom_pages, aux_scores))
    original = F.normalize(dom_query, dim=-1)
    gram = dom_pages @ dom_pages.transpose(-1, -2)  # [B, P, P]
    orig_scores = (dom_pages @ original.unsqueeze(-1)).squeeze(-1)  # [B, P]

    T = settings.temperature
    inv_t = 1.0 / T
    inv_t2 = inv_t * inv_t
    anchor = settings.anchor_scale * calibration.cone_variance
    lam = anchor + settings.damping
    a_coef = anchor / lam
    limit = cos(settings.max_angle) if settings.max_angle is not None else -2.0

    p_dom = masked_softmax(orig_scores, T, mask)
    p_aux = masked_softmax(aux_scores, T, mask)
    # Parameter-free Bayesian certainty posterior:
    #   w_q = w_0 * exp(c_aux) / ((1 - w_0) * exp(c_dom) + w_0 * exp(c_aux))
    w0 = calibration.aux_weight
    c_dom = normalized_certainty(p_dom, mask)
    c_aux = normalized_certainty(p_aux, mask)
    e_dom = (1.0 - w0) * torch.exp(c_dom)
    e_aux = w0 * torch.exp(c_aux)
    w_query = e_aux / (e_dom + e_aux).clamp_min(1e-12)
    target = p_dom + w_query * (p_aux - p_dom)

    scores = orig_scores
    cosine = torch.ones_like(scores[..., :1])
    probs = p_dom

    eye = torch.eye(scores.shape[-1], dtype=scores.dtype, device=scores.device).unsqueeze(0)
    mask_f = mask.to(scores.dtype)
    mask_pair = mask_f.unsqueeze(-1) * mask_f.unsqueeze(-2)
    gram_masked = gram * mask_pair

    for step in range(1, settings.steps + 1):
        res = ((probs - target) * inv_t).masked_fill(~mask, 0.0)  # [B, P]
        # Fisher-Gram subspace system: A = (1/T^2)(diag(p) - p p^T) G + lam * I
        pG = torch.bmm(probs.unsqueeze(1), gram_masked).squeeze(1)  # [B, P]
        A = inv_t2 * probs.unsqueeze(-1) * (gram_masked - pG.unsqueeze(1)) + lam * eye
        u = torch.linalg.solve(A, res.unsqueeze(-1)).squeeze(-1).masked_fill(~mask, 0.0)

        # Dual-space inner products: d_vec = V^T u - a_coef * q_0
        inc = torch.bmm(u.unsqueeze(1), gram_masked).squeeze(1) - a_coef * orig_scores
        orig_inc = (u * orig_scores).sum(dim=-1, keepdim=True) - a_coef
        radial = (u * scores).sum(dim=-1, keepdim=True) - a_coef * cosine
        sq_norm = (u * inc).sum(dim=-1, keepdim=True) - a_coef * orig_inc
        tnorm = (sq_norm - radial.square()).clamp_min(0.0).sqrt()

        safe_norm = tnorm.clamp_min(1e-12)
        active = tnorm >= 1e-12
        theta = (settings.step_scale * tnorm).clamp_max(settings.max_angle if settings.max_angle is not None else 0.12)
        ct = torch.cos(theta)
        st = torch.where(active, torch.sin(theta) / safe_norm, torch.zeros_like(tnorm))
        c_sc = ct + st * radial

        scores = torch.where(active, c_sc * scores - st * inc, scores)
        cosine = torch.where(active, (c_sc * cosine - st * orig_inc).clamp(-1.0, 1.0), cosine)

        if settings.max_angle is not None:
            outside = cosine < limit
            lateral = ((1.0 - limit * limit) / (1.0 - cosine.square()).clamp_min(1e-12)).sqrt()
            scores = torch.where(outside, limit * orig_scores + lateral * (scores - cosine * orig_scores), scores)
            cosine = cosine.clamp_min(limit)

        if step < settings.steps:
            probs = masked_softmax(scores, T, mask)

    return scores.masked_fill(~mask, -torch.inf)


def diffuse_document_chain(
    pool_scores: np.ndarray,
    pool_indices: np.ndarray,
    full_dom_scores: np.ndarray,
    adj_cosine: np.ndarray,
    *,
    alpha: float,
) -> np.ndarray:
    """Exact steady-state Personalized PageRank on the document page chain.

    Solves the strictly diagonally dominant tridiagonal system in O(M) time
    via the Thomas algorithm (no iteration-count hyperparameter):
        (I - alpha * D^{-1} W) s* = (1 - alpha) s^{(0)}
    with cosine-to-probability edge continuity w(i, i+1) = 0.5 * (1 + cos(p_i, p_{i+1})).
    """
    n_pages = len(full_dom_scores)
    if n_pages <= 1 or alpha <= 0.0:
        return pool_scores.copy()

    s0 = np.asarray(full_dom_scores, dtype=np.float64).copy()
    s0[pool_indices] = pool_scores
    weights = 0.5 * (1.0 + np.clip(adj_cosine, -1.0, 1.0))

    wl = np.zeros(n_pages, dtype=np.float64)
    wr = np.zeros(n_pages, dtype=np.float64)
    wl[1:] = weights
    wr[:-1] = weights
    deg = wl + wr
    valid = deg > 1e-12
    safe_deg = np.where(valid, deg, 1.0)
    a = np.where(valid, -alpha * wl / safe_deg, 0.0)
    b = np.ones(n_pages, dtype=np.float64)
    c = np.where(valid, -alpha * wr / safe_deg, 0.0)
    d = np.where(valid, (1.0 - alpha) * s0, s0)

    # Thomas algorithm: forward elimination + back substitution
    for i in range(1, n_pages):
        factor = a[i] / b[i - 1]
        b[i] -= factor * c[i - 1]
        d[i] -= factor * d[i - 1]

    sol = np.empty(n_pages, dtype=np.float64)
    sol[-1] = d[-1] / b[-1]
    for i in range(n_pages - 2, -1, -1):
        sol[i] = (d[i] - c[i] * sol[i + 1]) / b[i]

    return sol[pool_indices]


def make_srgn_batch(rows, embeddings, dominant: str):
    pool_size = max(len(pool.page_ids) for pool, _ in rows)
    q_table = embeddings.visual_queries if dominant == "visual" else embeddings.text_queries
    p_table = embeddings.images if dominant == "visual" else embeddings.texts

    queries = np.stack([q_table[pool.query["qid"]] for pool, _ in rows]).astype(np.float32)
    pages = np.zeros((len(rows), pool_size, queries.shape[1]), dtype=np.float32)
    aux = np.zeros((len(rows), pool_size), dtype=np.float32)
    mask = np.zeros(aux.shape, dtype=bool)

    for index, (pool, _) in enumerate(rows):
        depth = len(pool.page_ids)
        page_rows = [embeddings.page_index[int(uid)] for uid in pool.page_ids]
        pages[index, :depth] = p_table[page_rows]
        aux[index, :depth] = pool.text_scores if dominant == "visual" else pool.image_scores
        mask[index, :depth] = True

    return tuple(torch.from_numpy(x) for x in (queries, pages, aux, mask))


def score_pools(pools, queries, embeddings, *, settings: Settings, calibration_sink: dict | None = None):
    """Score all candidate pools with SRGN-TopoGQR (auto-calibrated across queries)."""
    by_qid = {pool.query["qid"]: (pool, full) for pool, full in pools}
    ordered = [by_qid[q["qid"]] for q in queries]
    calibration, doc_cache = calibrate_modalities(ordered, embeddings, settings)
    if calibration_sink is not None:
        calibration_sink.update(asdict(calibration))

    dominant = calibration.dominant
    for start in range(0, len(ordered), BATCH_SIZE):
        rows = ordered[start : start + BATCH_SIZE]
        batch = make_srgn_batch(rows, embeddings, dominant)
        refined = refine_srgn_batch(*batch, settings=settings, calibration=calibration).numpy()
        for (pool, full), scores in zip(rows, refined, strict=True):
            _, _, v_adj, t_adj = doc_cache[tuple(pool.query["cand_span"])]
            full_dom = full.image_scores if dominant == "visual" else full.text_scores
            adj_sim = v_adj if dominant == "visual" else t_adj
            final_scores = diffuse_document_chain(
                scores[:len(pool.page_ids)],
                pool.indices,
                full_dom,
                adj_sim,
                alpha=settings.diffusion_alpha,
            )
            yield {METHOD: (pool, final_scores)}


@torch.inference_mode()
def search(args):
    validate_inference_dataset(args)
    torch.set_num_threads(args.threads)
    settings = Settings(
        temperature=args.temperature,
        steps=args.steps,
        anchor_scale=args.anchor_scale,
        damping=args.damping,
        step_scale=args.step_scale,
        max_angle=args.max_angle,
        aux_weight_base=args.aux_weight_base,
        diffusion_alpha=args.diffusion_alpha,
        dominant_modality=args.dominant_modality,
    )
    validate_settings(settings)
    dest = retrieval_dir(args) / SRGN_GQR_DIR
    calibration_info: dict = {}
    extra = {
        "method": METHOD,
        "protocol": "unsupervised-zero-tuning",
        "settings": asdict(settings),
        "calibration": calibration_info,
    }
    outputs = {METHOD: (dest, extra)}
    run_retrieval(
        args,
        partial(score_pools, settings=settings, calibration_sink=calibration_info),
        outputs,
        "metrics_srgn_gqr.json",
    )


def build_parser():
    cli = retrieval_parser()
    cli.description = "Run SRGN-TopoGQR (Subspace Riemannian Gauss-Newton & Topological GQR) retrieval."
    defaults = Settings()
    cli.add_values(float, "--temperature", default=defaults.temperature)
    cli.add_values(positive_int, "--steps", default=defaults.steps)
    cli.add_values(float, "--anchor-scale", default=defaults.anchor_scale)
    cli.add_values(float, "--damping", default=defaults.damping)
    cli.add_values(float, "--step-scale", default=defaults.step_scale)
    cli.add_values(float, "--max-angle", default=defaults.max_angle)
    cli.add_values(float, "--aux-weight-base", default=defaults.aux_weight_base)
    cli.add_values(float, "--diffusion-alpha", default=defaults.diffusion_alpha)
    cli.add_argument("--dominant-modality", choices=("auto", "visual", "text"), default=defaults.dominant_modality)
    return cli


def main():
    run_cli(build_parser(), search)


if __name__ == "__main__":
    main()
