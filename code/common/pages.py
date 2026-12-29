"""Page IDs, images, evidence boxes and prepared text shared by the pipeline."""

import base64
import json
from contextlib import closing
from dataclasses import dataclass
from io import BytesIO
from itertools import groupby
from math import isfinite
from operator import itemgetter

from PIL import Image

from .files import read_page_records, read_record
from .paths import DEFAULT_TEXT_MODE, dataset_folder, docscope_split, matches_prepared_selection, prepared_stage_dir

RENDER_DPI = 144
SUMMARY_MODEL = "DeepSeek-V4.1-Flash-1017"
OCR_MODEL = "PaddleOCR-VL-1.8-0.9B"
TEXT_STAGES = {"vlm": ("summary",), "ocr": ("ocr",), DEFAULT_TEXT_MODE: ("summary", "ocr")}
STAGE_MODELS = {"summary": SUMMARY_MODEL, "ocr": OCR_MODEL}


def open_rgb(binary):
    with Image.open(BytesIO(binary)) as image:
        return image.convert("RGB")


def jpeg_data_url(binary, *, quality, max_side=None):
    with open_rgb(binary) as image, BytesIO() as stream:
        if max_side is not None:
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        image.save(stream, format="JPEG", quality=quality)
        return "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def normalize_box(box, page_size):
    if (
        not isinstance(box, (list, tuple)) or len(box) != 4
        or not isinstance(page_size, (list, tuple)) or len(page_size) != 2
        or not all(type(value) in (int, float) and isfinite(value) for value in (*box, *page_size))
    ):
        return None
    x1, y1, x2, y2 = box
    width, height = page_size
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        return None
    normalized = tuple(round(value / side * 1000) for value, side in zip(box, (width, height, width, height)))
    if normalized[0] < normalized[2] and normalized[1] < normalized[3]:
        return normalized
    return None


def is_normalized_box(box):
    return (
        isinstance(box, list) and len(box) == 4
        and all(type(value) is int and 0 <= value <= 1000 for value in box)
        and box[0] < box[2] and box[1] < box[3]
    )


def candidate_span(query):
    start, end = query["cand_span"]
    return range(start, end + 1)


def group_candidates(queries):
    span = itemgetter("cand_span")
    for _, group in groupby(sorted(queries, key=span), key=span):
        yield list(group)


def selected_pages(dataset, queries):
    return sorted({uid for group in group_candidates(queries) for uid in dataset.candidate_ids(group[0])})


def corpus_pages(args, dataset, queries):
    ids = selected_pages(dataset, queries)
    remaining = getattr(dataset, "include_remaining_documents", None)
    if remaining is not None and args.dataset_name == "docscope" and docscope_split(args) == "all" and args.limit is None:
        ids = sorted([*ids, *remaining()])
    return ids


def selected_pdf_pages(documents, ids):
    """Yield the selected IDs grouped by document in global page order."""
    pending = set(ids)
    for doc_id, (start, end) in documents.items():
        if not pending:
            break
        selected = pending.intersection(range(start, end))
        if selected:
            pending.difference_update(selected)
            yield doc_id, start, end, sorted(selected)
    if pending:
        raise IndexError(f"Image page {min(pending)} is outside the loaded PDF documents")


def pdf_text(document, start):
    for uid, page in enumerate(document, start):
        yield uid, page.get_text("text", sort=True)


def render_pages(document, start, ids):
    for uid in ids:
        image = document[uid - start].get_pixmap(dpi=RENDER_DPI, alpha=False, annots=False)
        yield uid, image.tobytes("jpeg", jpg_quality=90)


def ordered_page_images(dataset, page_ids):
    """Pair the exact requested IDs with their images in the adapter's page order."""
    page_ids = tuple(page_ids)
    with closing(dataset.images(page_ids)) as source:
        for expected, (actual, binary) in zip(page_ids, source, strict=True):
            if actual != expected:
                raise ValueError
            yield expected, binary


def query_key(query):
    fields = ("query", "cand_span", "source_qid", "doc_id")
    return json.dumps([query.get(field) for field in fields], ensure_ascii=False)


@dataclass(frozen=True, slots=True)
class PageText:
    summary: str | None
    ocr: str | None


def text_sources(mode):
    return [STAGE_MODELS[stage] for stage in TEXT_STAGES[mode]]


def load_page_text(args, page_ids, *, mode=DEFAULT_TEXT_MODE, full_page_ids=None):
    """Load the requested text sources by page ID. Unselected sources are None."""
    selection = dataset_folder(args)
    page_ids = tuple(page_ids)
    wanted = set(page_ids)
    stages = {}
    all_ids = None
    for stage in TEXT_STAGES[mode]:
        target = getattr(args, "ocr_dir", None) if stage == "ocr" else None
        custom = target is not None or getattr(args, "prepared", None) is not None
        target = target or prepared_stage_dir(args, stage, selection=selection)
        cache_selection = selection
        ids = None
        if full_page_ids is not None and not custom and not (target / "records.jsonl").is_file():
            full_selection = selection.with_name("all")
            full_target = prepared_stage_dir(args, stage, selection=full_selection)
            if (full_target / "records.jsonl").is_file():
                if all_ids is None:
                    all_ids = full_page_ids(page_ids)
                target, cache_selection, ids = full_target, full_selection, all_ids
        settings = read_record(target / "settings.json")
        if settings.get("model") != STAGE_MODELS[stage]:
            raise ValueError
        if not matches_prepared_selection(settings.get("dataset"), cache_selection):
            raise ValueError
        records = read_page_records(target, wanted=wanted if ids is None else set(ids.values()))
        if ids is not None:
            records = {uid: records[full_uid] for uid, full_uid in ids.items() if full_uid in records}
        stages[stage] = target, records
    pages = {}
    for uid in page_ids:
        texts = {}
        for stage, (target, records) in stages.items():
            record = records.get(uid)
            if record is None or (stage == "summary" and not record["text"].strip()):
                raise ValueError
            texts[stage] = record["text"]
        pages[uid] = PageText(texts.get("summary"), texts.get("ocr"))
    return pages
