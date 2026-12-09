"""Listwise inference entry point."""

from contextlib import contextmanager
from functools import partial

from utils import exclusive_output, positive_int

from .checkpoint import Checkpoint
from .listwise_model import Qwen38Listwise
from .pipeline import infer, rerank_parser


@contextmanager
def open_ranker(args, output_dir):
    checkpoint_path = output_dir / "checkpoint.jsonl"
    batch_size = 2 * args.workers
    with (
        exclusive_output(output_dir / ".checkpoint.lock"),
        Qwen38Listwise.connect(
            args.base_url, args.read_timeout, thinking_budget=args.thinking_budget,
            max_tokens=args.max_tokens, max_ocr_chars=args.max_ocr_chars,
            max_image_side=args.max_image_side,
        ) as model,
        checkpoint_path.open("a+b") as stream,
    ):
        checkpoint = Checkpoint(stream, batch_size)
        print(f"Loaded {len(checkpoint.saved)} successful listwise checkpoint records", flush=True)
        print(f"Writing listwise checkpoint to {checkpoint_path} (batch size {batch_size})", flush=True)
        yield partial(model.rank_pages, checkpoint=checkpoint), checkpoint


def main(argv=None):
    cli = rerank_parser("Save candidate rankings and evidence from locally served Qwen3.8-27B-FP8")
    cli.add_argument("--base-url", default=Qwen38Listwise.BASE_URL, help="Loopback vLLM endpoint ending in /v1")
    cli.add_argument(
        "--workers", type=positive_int, default=2,
        help="Concurrent local requests (default: 2). The JSONL write batch is twice this size.",
    )
    cli.add_argument(
        "--read-timeout", type=positive_int, default=Qwen38Listwise.READ_TIMEOUT,
        help=f"Seconds to wait for response data (default: {Qwen38Listwise.READ_TIMEOUT})",
    )
    cli.add_argument(
        "--thinking-budget", type=positive_int, default=Qwen38Listwise.THINKING_BUDGET,
        help=f"Reasoning token budget (default: {Qwen38Listwise.THINKING_BUDGET})",
    )
    cli.add_argument(
        "--max-tokens", type=positive_int, default=Qwen38Listwise.MAX_OUTPUT_TOKENS,
        help=f"Final answer token budget (default: {Qwen38Listwise.MAX_OUTPUT_TOKENS})",
    )
    cli.add_argument(
        "--max-ocr-chars", type=positive_int, help="OCR characters per page (default: full text)",
    )
    cli.add_argument(
        "--max-image-side", type=positive_int, help="Longest page image side in pixels (default: original size)",
    )
    args = cli.parse_args(argv)
    if args.topk > Qwen38Listwise.MAX_CANDIDATES:
        cli.error(f"Local Listwise accepts at most {Qwen38Listwise.MAX_CANDIDATES} candidates per query")
    if args.dataset_name == "vidore_v3":
        cli.error("Listwise requires page OCR from MMDocIR, DocScope or LongDocURL")

    try:
        infer(
            args, partial(open_ranker, args), method="listwise",
            model_name=Qwen38Listwise.NAME, workers=args.workers,
        )
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
