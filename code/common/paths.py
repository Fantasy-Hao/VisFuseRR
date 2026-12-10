"""Project and experiment paths shared by the command-line stages."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEXT_MODE = "vlm+ocr"
DEFAULT_DOCSCOPE_SPLIT = "all"


def docscope_split(args):
    return args.split or DEFAULT_DOCSCOPE_SPLIT


def prepared_dir(args):
    return getattr(args, "prepared", None) or args.output / "prepared" / dataset_folder(args)


def dataset_root(args):
    name = {"vidore_v3": "vidore", "tat_dqa": "tat-dqa"}.get(args.dataset_name, args.dataset_name)
    return args.dataset or ROOT / "data" / name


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
