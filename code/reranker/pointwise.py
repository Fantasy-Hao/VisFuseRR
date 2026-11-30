import math
from contextlib import contextmanager
from pathlib import Path

from utils import ROOT, local_options, open_rgb

from . import infer, rerank_parser
from .model import DEFAULT_RERANKER, RERANKERS


def main(argv=None):
    cli = rerank_parser("Save candidate scores from a local pointwise model")
    cli.add_argument("--reranker-model-name", choices=RERANKERS, default=DEFAULT_RERANKER)
    cli.add_argument("--reranker-model", type=Path, help="Override the local reranker directory")
    local_options(cli)
    args = cli.parse_args(argv)
    path = args.reranker_model or ROOT / "model" / args.reranker_model_name

    @contextmanager
    def open_ranker(_output_dir):
        print(f"Loading pointwise model {args.reranker_model_name}", flush=True)
        model = RERANKERS[args.reranker_model_name](path, args.device)

        def score_pages(query, page_ids, images, _texts):
            scores = []
            for start in range(0, len(images), args.batch_size):
                batch = [open_rgb(image) for image in images[start:start + args.batch_size]]
                batch_scores = model.score_batch(query, batch)
                if len(batch_scores) != len(batch) or not all(map(math.isfinite, batch_scores)):
                    raise ValueError("Pointwise model returned invalid batch scores")
                scores.extend(batch_scores)
            return {
                "scores": [{"page_uid": uid, "score": score} for uid, score in zip(page_ids, scores, strict=True)],
            }

        yield score_pages, None

    try:
        infer(args, open_ranker, method="pointwise", model_name=args.reranker_model_name)
    except (FileNotFoundError, ValueError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
