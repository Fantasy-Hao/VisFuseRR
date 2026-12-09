"""Page IDs, images, evidence boxes and prepared text shared by the pipeline."""

import base64
import json
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from itertools import groupby
from math import isfinite
from operator import itemgetter

from PIL import Image

from .paths import dataset_folder

RENDER_DPI = 144
SUMMARY_MODEL = "DeepSeek-V4.1-Flash-1017"
OCR_MODEL = "PaddleOCR-VL-1.8-0.9B"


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
                raise ValueError(f"Expected image for page {expected}, received page {actual}")
            yield expected, binary


def query_key(query):
    fields = ("query", "cand_span", "source_qid", "doc_id")
    return json.dumps([query.get(field) for field in fields], ensure_ascii=False)


@dataclass(frozen=True, slots=True)
class PageText:
    summary: str
    ocr: str
    image_sha256: str

    def verify_image(self, uid, binary):
        if sha256(binary).hexdigest() != self.image_sha256:
            raise ValueError(f"Prepared text for page {uid} belongs to a different image. Rebuild the page cache.")


def prepared_dir(args):
    return getattr(args, "prepared", None) or args.output / "prepared" / dataset_folder(args)


def read_record(path):
    if not path.is_file():
        return {}
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return record


def cached_text(record, uid, settings):
    text = record.get("text")
    if (
        record.get("page_uid") != uid or record.get("settings") != settings
        or not isinstance(text, str) or not record.get("image_sha256")
        or (settings["model"] == SUMMARY_MODEL and not text.strip())
    ):
        return None
    return text


def load_page_text(args, page_ids):
    """Load both cached text sources for the requested page IDs."""
    directory = prepared_dir(args)
    summary_dir, ocr_dir = directory / "summary", directory / "ocr"
    summary_settings = read_record(summary_dir / "settings.json")
    ocr_settings = read_record(ocr_dir / "settings.json")
    if (summary_settings.get("model"), ocr_settings.get("model")) != (SUMMARY_MODEL, OCR_MODEL):
        raise ValueError(
            f"Missing AutoDL summary or PaddleOCR preparation in {directory}. Run bash run.sh prepare first."
        )
    dataset = dataset_folder(args).as_posix()
    if summary_settings.get("dataset") != dataset or ocr_settings.get("dataset") != dataset:
        raise ValueError(f"Prepared text in {directory} belongs to a different dataset selection")

    pages = {}
    for uid in page_ids:
        filename = f"{uid}.json"
        summary = read_record(summary_dir / filename)
        ocr = read_record(ocr_dir / filename)
        summary_text = cached_text(summary, uid, summary_settings)
        ocr_text = cached_text(ocr, uid, ocr_settings)
        if summary_text is None or ocr_text is None:
            raise ValueError(f"Page {uid} has incomplete preparation in {directory}")
        digest = summary["image_sha256"]
        if digest != ocr["image_sha256"]:
            raise ValueError(f"Page {uid} has mismatched source images in {directory}")
        pages[uid] = PageText(summary_text, ocr_text, digest)
    return pages
