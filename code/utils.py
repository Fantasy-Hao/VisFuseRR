"""Shared helpers for dataset adapters, retrieval and reranking."""

import argparse
import base64
import errno
import json
import os
from collections import deque
from contextlib import closing, contextmanager
from io import BytesIO
from itertools import groupby, islice
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
IMAGE_SIZE = {"shortest_edge": 4 * 32 * 32, "longest_edge": 1800 * 32 * 32}
RENDER_DPI = 144


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def local_options(cli):
    cli.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    cli.add_argument("--batch-size", type=positive_int, default=2)


def local_device(device):
    import torch

    cuda_available = torch.cuda.is_available()
    if device == "auto":
        device = "cuda" if cuda_available else "cpu"
    if device == "cuda" and not cuda_available:
        raise RuntimeError("CUDA is unavailable. Install a CUDA PyTorch build or use --device cpu.")
    dtype = torch.float16 if device == "cuda" and not torch.cuda.is_bf16_supported() else torch.bfloat16
    return torch.device(device), dtype


def open_rgb(binary):
    with Image.open(BytesIO(binary)) as image:
        return image.convert("RGB")


def jpeg_data_url(binary, *, quality, max_side=None):
    with open_rgb(binary) as image, BytesIO() as stream:
        if max_side is not None:
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        image.save(stream, format="JPEG", quality=quality)
        return "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def loopback_endpoint(value, *, allow_localhost=False, require_port=True):
    url = urlsplit(value)
    hosts = {"127.0.0.1", "::1", "localhost"} if allow_localhost else {"127.0.0.1", "::1"}
    port = url.port
    if (
        url.scheme != "http" or url.hostname not in hosts
        or url.username is not None or url.query or url.fragment
        or url.path.rstrip("/") != "/v1" or port == 0 or (require_port and port is None)
    ):
        raise ValueError("Expected a loopback OpenAI endpoint such as http://127.0.0.1:8000/v1")
    return value.rstrip("/")


def normalize_box(box, page_size):
    if (
        not isinstance(box, (list, tuple)) or len(box) != 4
        or not isinstance(page_size, (list, tuple)) or len(page_size) != 2
        or not all(type(value) in (int, float) and isfinite(value) for value in (*box, *page_size))
    ):
        return None
    x1, y1, x2, y2 = box
    width, height = page_size
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        return None
    normalized = tuple(round(value / side * 1000) for value, side in zip(box, (width, height, width, height)))
    if normalized[0] < normalized[2] and normalized[1] < normalized[3]:
        return normalized
    return None


def is_normalized_box(box):
    return (
        isinstance(box, list) and len(box) == 4
        and all(type(value) is int and 0 <= value <= 1000 for value in box)
        and box[0] < box[2] and box[1] < box[3]
    )


def candidate_span(query):
    start, end = query["cand_span"]
    return range(start, end + 1)


def group_candidates(queries):
    def span(query):
        return query["cand_span"]

    for _, group in groupby(sorted(queries, key=span), key=span):
        yield list(group)


def selected_pdf_pages(documents, ids):
    """Yield the selected IDs grouped by document in global page order."""
    pending = set(ids)
    for doc_id, (start, end) in documents.items():
        if not pending:
            break
        selected = pending.intersection(range(start, end))
        if selected:
            pending.difference_update(selected)
            yield doc_id, start, end, sorted(selected)
    if pending:
        raise IndexError(f"Image page {min(pending)} is outside the loaded PDF documents")


def render_pages(document, start, ids):
    for uid in ids:
        image = document[uid - start].get_pixmap(dpi=RENDER_DPI, alpha=False, annots=False)
        yield uid, image.tobytes("jpeg", jpg_quality=90)


def ordered_page_images(dataset, page_ids):
    """Pair the exact requested IDs with their images in the adapter's page order."""
    page_ids = tuple(page_ids)
    with closing(dataset.images(page_ids)) as source:
        for expected, (actual, binary) in zip(page_ids, source, strict=True):
            if actual != expected:
                raise ValueError(f"Expected image for page {expected}, received page {actual}")
            yield expected, binary


def iter_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON at {path}:{number}: {error.msg}") from error


def read_jsonl(path):
    return list(iter_jsonl(path))


@contextmanager
def atomic_output(path, mode="w", **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode=mode, dir=path.parent, delete=False, **kwargs)
    pending = Path(stream.name)
    try:
        with stream:
            yield stream
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


@contextmanager
def exclusive_output(path):
    """Keep the same lock file across runs so waiting processes share one inode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt

                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise RuntimeError(f"Another process is already writing to {path.parent}") from error
            raise
        yield


def write_json_line(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_json(path, value, *, jsonl=False):
    with atomic_output(path, encoding="utf-8") as stream:
        if jsonl:
            for row in value:
                write_json_line(stream, row)
        else:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")


def report_progress(label, completed, total, *, every):
    if completed in (0, 1, total) or completed % every == 0:
        print(f"{label}: {completed}/{total}", flush=True)


def parallel_map(executor, function, items, buffer_size):
    """Preserve input order and limit the number of items retained in memory."""
    items = iter(items)
    pending = deque(executor.submit(function, item) for item in islice(items, buffer_size))
    while pending:
        yield pending.popleft().result()
        pending.extend(executor.submit(function, item) for item in islice(items, 1))


def embeddings_path(args):
    return args.embeddings or retrieval_dir(args) / "encode" / "embeddings.npz"


def archive_selection(args):
    directory = dataset_root(args)
    return [dataset_folder(args).as_posix(), str(directory.resolve()), args.embedding_model_name]


def dataset_root(args):
    name = "vidore" if args.dataset_name == "vidore_v3" else args.dataset_name
    return args.dataset or ROOT / "data" / name


def query_key(query):
    fields = ("query", "cand_span", "source_qid", "doc_id")
    return json.dumps([query.get(field) for field in fields], ensure_ascii=False)


def embedding_folder(model_name):
    return "Qwen3VLEmb8B" if model_name == "Qwen3-VL-Embedding-8B" else model_name


def retrieval_dir(args):
    return args.output / "retriever" / experiment_folder(args)


def experiment_folder(args):
    visual = args.embedding_model_name
    text = getattr(args, "text_embedding_model_name", None) or visual
    name = embedding_folder(visual)
    if text != visual:
        name += f"__text-{embedding_folder(text)}"
    return dataset_folder(args) / name


def results_dir(args, artifact_dir):
    output = args.output.resolve()
    default_output = ROOT / "output"
    experiment = output.relative_to(default_output) if output.is_relative_to(default_output) else Path(output.name)
    return ROOT / "results" / experiment / artifact_dir.relative_to(args.output)


def dataset_folder(args):
    folder = Path(args.dataset_name)
    if args.dataset_name == "docscope":
        return folder / (args.split or "test")
    if args.dataset_name == "vidore_v3":
        subset = getattr(args, "subset", None)
        language = getattr(args, "language", None)
        for selector in (subset, language):
            if selector and (not selector.isascii() or not selector.replace("_", "").isalnum()):
                raise ValueError("ViDoRe subset and language must use letters, digits or underscores")
        return folder / (subset.removeprefix("vidore_v3_") if subset else "all") / (language or "all")
    return folder
