import json
import os
from contextlib import contextmanager
from functools import partial

from utils import positive_int

from . import infer, rerank_parser
from .model import Qwen38Listwise


class Checkpoint:
    def __init__(self, stream, batch_size):
        self.stream = stream
        self.batch_size = batch_size
        self.pending = []
        self.results = {}
        self.saved = set()

        stream.seek(0)
        for number, line in enumerate(iter(stream.readline, b""), 1):
            if not line.endswith(b"\n"):
                stream.truncate(stream.tell() - len(line))
                print(f"Discarded an incomplete final record in {stream.name}", flush=True)
                break
            try:
                row = json.loads(line)
                key, qid = row["request_key"], row["qid"]
                if not isinstance(key, str) or type(qid) is not int or not isinstance(row.get("ranking"), list):
                    raise ValueError("Expected a request key, query ID and ranking")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid checkpoint record {number} in {stream.name}") from error
            if "api_error" not in row:
                del row["request_key"], row["qid"]
                self.results[key] = row
                self.saved.add((key, qid))
        stream.seek(0, os.SEEK_END)

    def get(self, key):
        return self.results.get(key)

    def save(self, key, result):
        qid = result["qid"]
        if "api_error" not in result and (key, qid) in self.saved:
            return
        row = {**result, "request_key": key}
        self.pending.append((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
        if "api_error" not in result:
            self.results[key] = {field: value for field, value in result.items() if field != "qid"}
            self.saved.add((key, qid))
        if len(self.pending) == self.batch_size:
            self.flush()

    def flush(self):
        if self.pending:
            rows, self.pending = self.pending, []
            self.stream.write(b"".join(rows))
            self.stream.flush()
            os.fsync(self.stream.fileno())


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

    @contextmanager
    def open_ranker(output_dir):
        with Qwen38Listwise.connect(
            args.base_url, args.read_timeout, thinking_budget=args.thinking_budget,
            max_tokens=args.max_tokens, max_ocr_chars=args.max_ocr_chars,
            max_image_side=args.max_image_side,
        ) as model:
            output_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = output_dir / "checkpoint.jsonl"
            batch_size = 2 * args.workers
            with checkpoint_path.open("a+b") as stream:
                checkpoint = Checkpoint(stream, batch_size)
                print(f"Loaded {len(checkpoint.saved)} successful listwise checkpoint records", flush=True)
                print(f"Writing listwise checkpoint to {checkpoint_path} (batch size {batch_size})", flush=True)
                yield partial(model.rank_pages, checkpoint=checkpoint), checkpoint

    try:
        infer(args, open_ranker, method="listwise", model_name=Qwen38Listwise.NAME, workers=args.workers)
    except (FileNotFoundError, ValueError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
