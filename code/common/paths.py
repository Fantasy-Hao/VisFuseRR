"""Project and experiment paths shared by the command-line stages."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEXT_MODE = "vlm+ocr"


def prepared_dir(args):
    return getattr(args, "prepared", None) or args.output / "prepared" / dataset_folder(args)


def dataset_root(args):
    name = "vidore" if args.dataset_name == "vidore_v3" else args.dataset_name
    return args.dataset or ROOT / "data" / name


def embedding_folder(model_name):
    return "Qwen3VLEmb8B" if model_name == "Qwen3-VL-Embedding-8B" else model_name


def retrieval_dir(args):
    return args.output / "retriever" / experiment_folder(args)


def text_mode(args):
    return getattr(args, "text_mode", DEFAULT_TEXT_MODE)


def experiment_folder(args):
    visual = args.embedding_model_name
    text = getattr(args, "text_embedding_model_name", None) or visual
    name = embedding_folder(visual)
    if text != visual:
        name += f"__text-{embedding_folder(text)}"
    mode = text_mode(args)
    if mode != DEFAULT_TEXT_MODE:
        name += f"__{mode}"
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
