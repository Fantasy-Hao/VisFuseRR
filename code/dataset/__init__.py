"""Dataset adapters."""

import argparse
from pathlib import Path

from utils import ROOT, dataset_root, positive_int

from .docscope import DocScope, SPLITS
from .longdocurl import LongDocURL
from .mmdocir import MMDocIR
from .vidore_v3 import ViDoReV3


DATASETS = {"mmdocir": MMDocIR, "docscope": DocScope, "longdocurl": LongDocURL, "vidore_v3": ViDoReV3}


def parser(description, *, page_retrieval=False):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--dataset-name", choices=DATASETS, default="mmdocir")
    cli.add_argument("--dataset", type=Path, help="Override the local dataset directory")
    cli.add_argument("--split", choices=SPLITS, help="DocScope split (default: test)")
    if page_retrieval:
        cli.add_argument("--subset", help="ViDoRe V3 corpus suffix, e.g. finance_en (default: all local corpora)")
        cli.add_argument("--language", help="ViDoRe V3 query language, e.g. english (default: all)")
    cli.add_argument("--limit", type=positive_int, help="Use the first N queries")
    cli.add_argument("--output", type=Path, default=ROOT / "output", help="Inference output directory")
    return cli


def dataset_from_args(args):
    root = dataset_root(args)
    subset, language = getattr(args, "subset", None), getattr(args, "language", None)
    if args.dataset_name != "docscope" and args.split is not None:
        raise ValueError("--split applies to DocScope")
    if args.dataset_name == "vidore_v3":
        return ViDoReV3(root, subset=subset, language=language)
    if subset or language:
        raise ValueError("--subset and --language apply to ViDoRe V3")
    if args.split is not None:
        return DocScope(root, split=args.split)
    return DATASETS[args.dataset_name](root)
