"""Project and experiment paths shared by the command-line stages."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEXT_MODE = "vlm+ocr"
DEFAULT_DOCSCOPE_SPLIT = "all"


def docscope_split(args):
    return args.split or DEFAULT_DOCSCOPE_SPLIT


def prepared_dir(args, *, selection=None):
    selection = dataset_folder(args) if selection is None else selection
    return getattr(args, "prepared", None) or args.output / "retriever" / "prepared" / selection


def prepared_stage_dir(args, stage, *, selection=None):
    """Find a page-text stage, including caches made before the directory move."""
    selection = dataset_folder(args) if selection is None else selection
    current = prepared_dir(args, selection=selection) / stage
    if getattr(args, "prepared", None) is not None or current.exists():
        return current
    for root in (args.output / "retriever" / "prepared", args.output / "prepared"):
        for folder in prepared_selections(selection):
            legacy = root / folder / stage
            if legacy.is_dir():
                return legacy
    return current


def prepared_selections(selection):
    if selection.parts[0] == "vidore_v3":
        return selection, selection / "all"
    return (selection,)


def matches_prepared_selection(value, selection):
    return any(value == folder.as_posix() for folder in prepared_selections(selection))


def dataset_root(args):
    if args.dataset is not None:
        return args.dataset
    name = {"vidore_v3": "vidore", "tat_dqa": "tat-dqa"}.get(args.dataset_name, args.dataset_name)
    root = ROOT / "data" / name
    if args.dataset_name == "vidore_v3" and not root.is_dir():
        alternate = root.with_name("vidore_v3")
        if alternate.is_dir():
            return alternate
    return root


def model_folder(model_name):
    return model_name.replace("/", "_").lower()


def retrieval_dir(args):
    return args.output / "retriever" / experiment_folder(args)


def text_mode(args):
    return getattr(args, "text_mode", DEFAULT_TEXT_MODE)


def experiment_folder(args):
    visual = args.embedding_model_name
    text = getattr(args, "text_embedding_model_name", None) or visual
    name = model_folder(visual)
    if text != visual:
        name += f"_{model_folder(text)}"
    mode = text_mode(args)
    if mode != DEFAULT_TEXT_MODE:
        name += f"_{mode}"
    return query_dataset_folder(args) / name


def query_dataset_folder(args):
    folder = dataset_folder(args)
    if args.dataset_name == "vidore_v3":
        return folder / "original_language"
    return folder


def results_dir(args, artifact_dir):
    """Mirror an experiment's artifact directory under the results root."""
    output = args.output.resolve()
    default_output = ROOT / "output"
    experiment = output.relative_to(default_output) if output.is_relative_to(default_output) else Path(output.name)
    return ROOT / "results" / experiment / artifact_dir.relative_to(args.output)


def dataset_folder(args):
    folder = Path(args.dataset_name)
    if args.dataset_name == "docscope":
        return folder / docscope_split(args)
    if args.dataset_name == "vidore_v3":
        subset = getattr(args, "subset", None)
        if subset and (not subset.isascii() or not subset.replace("_", "").isalnum()):
            raise ValueError("ViDoRe subset must use letters, digits or underscores")
        return folder / (subset.removeprefix("vidore_v3_") if subset else "all")
    return folder
