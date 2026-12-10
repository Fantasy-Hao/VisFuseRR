"""Dataset adapters."""

import argparse
from pathlib import Path

from common.paths import DEFAULT_DOCSCOPE_SPLIT, ROOT, dataset_root, docscope_split
from common.runtime import positive_int

from .docscope import DocScope, SPLITS
from .longdocurl import LongDocURL
from .mmdocir import MMDocIR
from .tat_dqa import TATDQA
from .vidore_v3 import ViDoReV3

DATASETS = {
    "mmdocir": MMDocIR,
    "docscope": DocScope,
    "longdocurl": LongDocURL,
    "vidore_v3": ViDoReV3,
    "tat_dqa": TATDQA,
}


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--dataset-name", choices=DATASETS, default="mmdocir")
    cli.add_argument("--dataset", type=Path, help="Override the local dataset directory")
    cli.add_argument("--split", choices=SPLITS, help=f"DocScope split (default: {DEFAULT_DOCSCOPE_SPLIT})")
    cli.add_argument("--subset", help="ViDoRe V3 corpus suffix, e.g. finance_en (default: all local corpora, original-language queries)")
    cli.add_argument("--limit", type=positive_int, help="Use the first N queries")
    cli.add_argument("--output", type=Path, default=ROOT / "output", help="Root for pipeline artifacts (default: output)")
    return cli


def dataset_from_args(args):
    root = dataset_root(args)
    subset = getattr(args, "subset", None)
    name = args.dataset_name
    if name != "docscope" and args.split is not None:
        raise ValueError("--split applies to DocScope")
    if name != "vidore_v3" and subset is not None:
        raise ValueError("--subset applies to ViDoRe V3")
    adapter = DATASETS[name]
    if name == "vidore_v3":
        return adapter(root, subset=subset)
    if name == "docscope":
        return adapter(root, split=docscope_split(args))
    return adapter(root)
