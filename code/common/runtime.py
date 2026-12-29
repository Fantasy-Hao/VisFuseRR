"""Command-line options, model runtime settings and progress reporting."""

import argparse
import os
from pathlib import Path
from urllib.parse import urlsplit

import httpx

IMAGE_SIZE = {"shortest_edge": 4 * 32 * 32, "longest_edge": 1800 * 32 * 32}


def load_env_file(path):
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        name, separator, value = line.strip().partition("=")
        if separator and name and not name.startswith("#"):
            os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


class ConvertedValue(argparse.Action):
    def __init__(self, option_strings, dest, convert, default=None):
        super().__init__(option_strings, dest, default=default)
        self.convert = convert

    def __call__(self, parser, namespace, value, option_string=None):
        try:
            value = self.convert(value)
        except argparse.ArgumentTypeError as error:
            raise argparse.ArgumentError(self, str(error)) from error
        except ValueError as error:
            message = f"invalid {self.convert.__name__} value: {value!r}"
            raise argparse.ArgumentError(self, message) from error
        setattr(namespace, self.dest, value)


class ArgumentParser(argparse.ArgumentParser):
    def add_values(self, convert, *options, default=None):
        for option in options:
            self.add_argument(option, action=ConvertedValue, convert=convert, default=default)


def run_cli(cli, run):
    args = cli.parse_args()
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, ImportError, httpx.HTTPError) as error:
        message = str(error)
        if not message:
            cli.exit(2)
        cli.error(message)


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def local_options(cli):
    cli.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    cli.add_values(positive_int, "--batch-size", default=2)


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
        raise ValueError
    return value.rstrip("/")


def report_progress(label, completed, total, *, every):
    if completed in (0, 1, total) or completed % every == 0:
        print(f"{label}: {completed}/{total}", flush=True)
