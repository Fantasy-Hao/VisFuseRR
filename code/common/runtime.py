"""Command-line options, model runtime settings and progress reporting."""

import argparse
import os
from pathlib import Path
from urllib.parse import urlsplit

IMAGE_SIZE = {"shortest_edge": 4 * 32 * 32, "longest_edge": 1800 * 32 * 32}


def load_env_file(path):
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        name, separator, value = line.strip().partition("=")
        if separator and name and not name.startswith("#"):
            os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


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


def report_progress(label, completed, total, *, every):
    if completed in (0, 1, total) or completed % every == 0:
        print(f"{label}: {completed}/{total}", flush=True)
