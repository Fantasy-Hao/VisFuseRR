"""Resolve optional page text using indexes from the source dataset."""

from copy import copy

from common.files import read_page_records, read_record
from common.pages import STAGE_MODELS
from common.paths import dataset_folder, matches_prepared_selection, prepared_stage_dir
from dataset import dataset_from_args


def full_page_ids(args, dataset, wanted):
    """Map split-local IDs to the IDs used in the full prepared corpus."""
    full_args = copy(args)
    full_args.split = "all" if args.dataset_name == "docscope" else None
    full_args.subset = None
    full = dataset_from_args(full_args)
    full.load()
    if args.dataset_name == "docscope":
        return {
            uid: full.documents[doc_id][0] + uid - start
            for doc_id, (start, end) in dataset.documents.items()
            if doc_id in full.documents
            for uid in wanted.intersection(range(start, end))
        }
    by_source = {(page["corpus"], page["corpus_id"]): uid for uid, page in full.pages.items()}
    mapped = {}
    for uid in wanted:
        page = dataset.page_metadata(uid)
        mapped[uid] = by_source[page["corpus"], page["corpus_id"]]
    return mapped


def prepared_text(args, dataset, wanted):
    selection = dataset_folder(args)
    all_pages = selection.parent / "all" if args.dataset_name in ("docscope", "vidore_v3") else selection
    tables = {}
    full_ids = None
    for stage, model in STAGE_MODELS.items():
        texts = {}
        for folder in dict.fromkeys((selection, all_pages)):
            missing = wanted - texts.keys()
            if not missing:
                break
            directory = prepared_stage_dir(args, stage, selection=folder)
            if not (directory / "records.jsonl").is_file():
                continue
            settings = read_record(directory / "settings.json")
            if (
                not matches_prepared_selection(settings.get("dataset"), folder)
                or settings.get("model") != model
            ):
                continue
            if folder == selection:
                by_uid = {uid: uid for uid in missing}
            else:
                if full_ids is None:
                    full_ids = full_page_ids(args, dataset, wanted)
                by_uid = {full_ids[uid]: uid for uid in missing if uid in full_ids}
            records = read_page_records(directory, wanted=by_uid.keys())
            texts.update((by_uid[uid], row["text"]) for uid, row in records.items() if row["text"].strip())
        tables[stage] = texts
    return tables


def combined_text(tables, page_uid, native_text):
    ocr = tables["ocr"].get(page_uid)
    fields = (
        ("VLM summary", tables["summary"].get(page_uid)),
        ("OCR", ocr),
        ("Source page text", native_text if not ocr else None),
    )
    return "\n\n".join(f"{heading}:\n{text}" for heading, text in fields if text and text.strip())
