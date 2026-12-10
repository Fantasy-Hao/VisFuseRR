"""Resolve optional page text by the rendered image's identity."""

from hashlib import sha256

from common.files import iter_jsonl, read_record
from common.pages import STAGE_MODELS
from common.paths import dataset_folder, matches_prepared_selection, prepared_stage_dir


def prepared_text(args, wanted=None):
    selection = dataset_folder(args)
    selections = [selection]
    if args.dataset_name in ("docscope", "vidore_v3"):
        all_pages = selection.parent / "all"
        if all_pages != selection:
            selections.append(all_pages)
    tables = {}
    for stage, model in STAGE_MODELS.items():
        texts = {}
        for folder in selections:
            if wanted is not None and wanted <= texts.keys():
                break
            directory = prepared_stage_dir(args, stage, selection=folder)
            path = directory / "records.jsonl"
            settings = read_record(directory / "settings.json")
            if (
                not matches_prepared_selection(settings.get("dataset"), folder)
                or settings.get("model") != model
                or not path.is_file()
            ):
                continue
            for row in iter_jsonl(path):
                digest = row["image_sha256"]
                if (wanted is None or digest in wanted) and row["text"].strip():
                    texts.setdefault(digest, row["text"])
        tables[stage] = texts
    return tables


def combined_text(tables, digest, native_text):
    fields = (
        ("VLM summary", tables["summary"].get(digest)),
        ("OCR", tables["ocr"].get(digest)),
        ("Source page text", native_text if not tables["ocr"].get(digest) else None),
    )
    return "\n\n".join(f"{heading}:\n{text}" for heading, text in fields if text and text.strip())


def with_image_text(tables, binary, native_text):
    return combined_text(tables, sha256(binary).hexdigest(), native_text)
