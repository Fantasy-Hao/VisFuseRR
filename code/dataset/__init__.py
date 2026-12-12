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
INFERENCE_DATASETS = ("mmdocir", "docscope", "longdocurl")
GROUP_FIELDS = {"mmdocir": "domain", "docscope": "extract_class", "longdocurl": "task_tag"}


def parser(*, custom_output=True, dataset_names=None, include_limit=True):
    cli = ArgumentParser()
    cli.add_argument("--dataset-name", choices=dataset_names or DATASETS, default="mmdocir")
    cli.add_values(Path, "--dataset")
    cli.add_argument("--split", choices=SPLITS)
    cli.add_argument("--subset")
    if include_limit:
        cli.add_values(positive_int, "--limit")
    else:
        cli.set_defaults(limit=None)
    if custom_output:
        cli.add_values(Path, "--output", default=ROOT / "output")
    else:
        cli.set_defaults(output=ROOT / "output")
    return cli


def validate_inference_dataset(args):
    if args.dataset_name not in INFERENCE_DATASETS:
        raise ValueError("Retrieval and reranking inference support only MMDocIR, DocScope and LongDocURL")
    if getattr(args, "limit", None) is not None:
        raise ValueError("Retrieval and reranking inference require the full selected evaluation dataset")
    if args.dataset_name == "docscope":
        args.split = args.split or "test-unseen"
        if args.split != "test-unseen":
            raise ValueError("Retrieval and reranking inference use only the full DocScope test-unseen split")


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
