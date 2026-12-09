"""Pointwise inference entry point."""

import math
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

from utils import ROOT, local_options, open_rgb

from .model import DEFAULT_RERANKER, RERANKERS
from .pipeline import infer, rerank_parser


def score_pages(model, batch_size, query, page_ids, images, _texts):
    scores = []
    for start in range(0, len(images), batch_size):
        with ExitStack() as stack:
            batch = [stack.enter_context(open_rgb(image)) for image in images[start:start + batch_size]]
            batch_scores = model.score_batch(query, batch)
        if len(batch_scores) != len(batch) or not all(map(math.isfinite, batch_scores)):
            raise ValueError("Pointwise model returned invalid batch scores")
        scores.extend(batch_scores)
    return {
        "scores": [{"page_uid": uid, "score": score} for uid, score in zip(page_ids, scores, strict=True)],
    }


@contextmanager
def open_ranker(args, _output_dir):
    name = args.reranker_model_name
    path = args.reranker_model or ROOT / "model" / name
    print(f"Loading pointwise model {name}", flush=True)
    model = RERANKERS[name](path, args.device)
    yield partial(score_pages, model, args.batch_size), None


def main(argv=None):
    cli = rerank_parser("Save candidate scores from a local pointwise model")
    cli.add_argument("--reranker-model-name", choices=RERANKERS, default=DEFAULT_RERANKER)
    cli.add_argument("--reranker-model", type=Path, help="Override the local reranker directory")
    local_options(cli)
    args = cli.parse_args(argv)

    try:
        infer(args, partial(open_ranker, args), method="pointwise", model_name=args.reranker_model_name)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
