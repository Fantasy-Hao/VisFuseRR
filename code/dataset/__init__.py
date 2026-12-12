"""Dataset adapters."""

from pathlib import Path

from common.paths import ROOT, dataset_root, docscope_split
from common.runtime import ArgumentParser, positive_int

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


def parser(*, custom_output=True):
    cli = ArgumentParser()
    cli.add_argument("--dataset-name", choices=DATASETS, default="mmdocir")
    cli.add_values(Path, "--dataset")
    cli.add_argument("--split", choices=SPLITS)
    cli.add_argument("--subset")
    cli.add_values(positive_int, "--limit")
    if custom_output:
        cli.add_values(Path, "--output", default=ROOT / "output")
    else:
        cli.set_defaults(output=ROOT / "output")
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
