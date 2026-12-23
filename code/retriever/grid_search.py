"""Search the Cartesian Dense GQR grid using test-set page rankings."""

from dataclasses import asdict, replace
from functools import partial
from itertools import product

import numpy as np
import torch

from common.files import write_json, write_jsonl
from common.paths import results_dir, retrieval_dir
from common.runtime import positive_int, report_progress
from dataset import validate_inference_dataset

from . import DENSE_GQR_DIR
from .retrieve import (
    candidate_pools, load_search_inputs, retrieval_metadata, retrieval_parser,
    run_cli, run_retrieval, validate_depths,
)
from .retrieve_gqr import (
    CONFIDENCE_MODES, Settings, make_batch, prepare_refinement, refine_steps,
    score_pools, validate_settings,
)

GRID = {
    "visual_temperature": (0.02, 0.06, 0.15),
    "text_temperature": (0.02, 0.06, 0.15),
    "step_size": (0.004, 0.02, 0.08),
    "steps": (1, 5, 10, 25, 50),
    "anchor": (0.0, 1.0, 5.0, 20.0),
    "max_drift": (None, 0.02, 0.10, 0.25),
    "confidence": CONFIDENCE_MODES,
    "text_weight": (0.25, 0.5, 0.75, 0.90),
}
METRICS = {"recall5": "Recall@5", "recall10": "Recall@10", "ndcg5": "NDCG@5", "ndcg10": "NDCG@10"}


def drift_value(value):
    return None if value.lower() == "none" else float(value)


def build_parser():
    cli = retrieval_parser()
    cli.add_argument("--metric", choices=METRICS, default="recall10")
    cli.add_values(positive_int, "--threads", default=1)
    cli.add_values(positive_int, "--query-batch-size", default=64)
    cli.add_values(positive_int, "--grid-batch-size", default=128)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for key, values in GRID.items():
        options = {"choices": CONFIDENCE_MODES} if key == "confidence" else {
            "type": {"steps": positive_int, "max_drift": drift_value}.get(key, float),
        }
        cli.add_argument("--" + key.replace("_", "-"), nargs="+", default=values, **options)
    return cli


def configurations(args):
    axes = {key: tuple(dict.fromkeys(getattr(args, key))) for key in GRID}
    trajectory_axes = {key: values for key, values in axes.items() if key != "steps"}
    runs = [Settings(**dict(zip(trajectory_axes, values, strict=True)))
            for values in product(*trajectory_axes.values())]
    for settings in runs:
        validate_settings(settings)
    return axes, runs, tuple(sorted(axes["steps"]))


def family(settings):
    variants = []
    if settings["anchor"] > 0:
        variants.append("anchor")
    if settings["max_drift"] is not None:
        variants.append("drift-cap")
    if settings["confidence"] != "none":
        variants.append(settings["confidence"])
    return "+".join(variants) or "kl-only"


def relevance_labels(pools, width, device):
    relevance = np.zeros((len(pools), width), dtype=bool)
    counts = []
    for index, pool in enumerate(pools):
        gold = pool.query["gt_pages"]
        relevance[index, :len(pool.page_ids)] = np.isin(pool.page_ids, gold)
        counts.append(len(gold))
    return torch.as_tensor(relevance, device=device), torch.as_tensor(counts, device=device)


def sweep(args, pools, embeddings, runs, steps):
    device = torch.device(args.device)
    discounts = (torch.arange(2, 12, device=device, dtype=torch.float64).log2().reciprocal())
    ideal_dcg = discounts.cumsum(0)
    totals = torch.zeros((len(steps), len(runs), 5), device=device, dtype=torch.float64)
    for start in range(0, len(pools), args.query_batch_size):
        selected = pools[start:start + args.query_batch_size]
        batch = tuple(tensor.to(device) for tensor in make_batch(selected, embeddings))
        prepared = prepare_refinement(*batch)
        width = batch[-1].shape[-1]
        relevance, counts = relevance_labels(selected, width, device)
        ideal5 = ideal_dcg[counts.clamp(max=5) - 1, None]
        ideal10 = ideal_dcg[counts.clamp(max=10) - 1, None]
        recall_divisor = counts.to(torch.float64).unsqueeze(-1)
        depth = min(width, 10)
        for index in range(0, len(runs), args.grid_batch_size):
            block = runs[index:index + args.grid_batch_size]
            for row, (_, scores, cosine) in enumerate(refine_steps(prepared, block, steps)):
                # Candidate pools are in ascending page UID order. Stable sorting uses
                # the same secondary key as the saved rankings.
                order = scores.argsort(dim=-1, descending=True, stable=True)[..., :depth]
                hits = relevance.unsqueeze(1).expand_as(scores).gather(-1, order)
                dcg = hits * discounts[:depth]
                totals[row, index:index + len(block), 0] += (dcg[..., :5].sum(-1) / ideal5).sum(0)
                totals[row, index:index + len(block), 1] += (dcg.sum(-1) / ideal10).sum(0)
                totals[row, index:index + len(block), 2] += (
                    hits[..., :5].sum(-1) / recall_divisor
                ).sum(0)
                totals[row, index:index + len(block), 3] += (
                    hits.sum(-1) / recall_divisor
                ).sum(0)
                totals[row, index:index + len(block), 4] += (2 - 2 * cosine).clamp_min(0).sqrt().sum(0).squeeze(-1)
        report_progress("Grid search queries", min(start + len(selected), len(pools)), len(pools), every=1)
    return (totals / len(pools)).cpu().tolist()


def trial_records(runs, steps, scores):
    for step, block in zip(steps, scores, strict=True):
        for settings, (ndcg5, ndcg10, recall5, recall10, drift) in zip(runs, block, strict=True):
            values = asdict(replace(settings, steps=step))
            yield {
                "family": family(values),
                "settings": values,
                "micro": {
                    "NDCG@5": ndcg5,
                    "NDCG@10": ndcg10,
                    "Recall@5": recall5,
                    "Recall@10": recall10,
                },
                "mean_query_drift": drift,
            }


def matched_ablations(best, trials):
    old = best["settings"]
    index = {Settings(**trial["settings"]): trial for trial in trials}
    switches = {
        "no-anchor": {"anchor": 0.0},
        "no-drift-cap": {"max_drift": None},
        "no-confidence": {"confidence": "none"},
        "no-constraints": {"anchor": 0.0, "max_drift": None, "confidence": "none"},
    }
    ablations = {}
    for name, changes in switches.items():
        settings = {**old, **changes}
        if settings != old and (trial := index.get(Settings(**settings))) is not None:
            ablations[name] = trial
    return ablations


@torch.inference_mode()
def search(args):
    validate_inference_dataset(args)
    validate_depths(args)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu.")
    torch.set_num_threads(args.threads)
    axes, runs, steps = configurations(args)
    inputs = load_search_inputs(args)
    _, queries, embeddings = inputs
    by_query = {pool.query["qid"]: pool for pool, _ in candidate_pools(args, *inputs)}
    pools = [by_query[query["qid"]] for query in queries if query["gt_pages"]]
    if not pools:
        raise ValueError("Grid search needs queries with annotated relevant pages")
    print(f"Testing {len(runs) * len(steps)} configurations on {len(pools)} queries", flush=True)
    metric = METRICS[args.metric]
    scores = sweep(args, pools, embeddings, runs, steps)
    records = list(trial_records(runs, steps, scores))
    trials = sorted(records, key=lambda trial: -round(trial["micro"][metric], 12))
    families = {}
    for trial in trials:
        families.setdefault(trial["family"], trial)
    best_by_metric = {
        key: max(records, key=lambda trial: round(trial["micro"][key], 12))
        for key in METRICS.values()
    }
    ablations = matched_ablations(trials[0], trials)
    dest = retrieval_dir(args) / (DENSE_GQR_DIR + "_grid")
    dest /= args.metric
    out = results_dir(args, dest)
    metadata = retrieval_metadata(args)
    metadata["candidate_pool"]["mean_size"] = sum(len(pool.page_ids) for pool in by_query.values()) / len(by_query)
    selection = {
        "protocol": "test-set-grid-search", "metric": metric, "average": "micro",
        "tie_break": "first grid entry in ascending step-count order, then input axis order",
    }
    write_jsonl(out / "trials.jsonl", trials)
    summary = {
        **metadata, "selection": selection, "n": len(pools), "trial_count": len(trials),
        "grid": axes, "best": trials[0], "best_by_metric": best_by_metric,
        "best_by_family": families, "matched_ablations": ablations,
    }
    alternate_metrics = {f"best-{name}": key for name, key in METRICS.items() if name != args.metric}
    for key in (metric, *alternate_metrics.values()):
        trial = best_by_metric[key]
        print(f"Best {key}: {trial['micro'][key]:.6f} {trial['settings']}", flush=True)
    winners = {
        **families, **ablations, "best": trials[0],
        **{name: best_by_metric[key] for name, key in alternate_metrics.items()},
    }
    defaults = asdict(Settings())
    if all(defaults[key] in axes[key] for key in axes):
        winners["default"] = next(trial for trial in trials if trial["settings"] == defaults)
    outputs = {
        name: (dest / name, {
            "protocol": "fixed",
            "settings": trial["settings"],
            "selection": {**selection, "metric": alternate_metrics.get(name, metric)},
        })
        for name, trial in winners.items()
    }
    settings = {name: Settings(**trial["settings"]) for name, trial in winners.items()}
    scorer = partial(score_pools, configurations=settings)
    run_retrieval(
        args, scorer, outputs, "metrics_dense_gqr.json",
        inputs=inputs, pools=((pool, None) for pool in by_query.values()),
    )
    write_json(out / "metrics_grid_search.json", summary)


def main():
    run_cli(build_parser(), search)


if __name__ == "__main__":
    main()
