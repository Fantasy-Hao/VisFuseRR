"""DocScope dataset adapter."""

import json
from collections import defaultdict
from contextlib import contextmanager

import pymupdf

from common.pages import RENDER_DPI, candidate_span, normalize_box, pdf_text, render_pages, selected_pdf_pages
from common.paths import DEFAULT_DOCSCOPE_SPLIT

SPLITS = ("dev", "test", "test-unseen", "all")


class DocScope:
    candidate_ids = staticmethod(candidate_span)

    def __init__(self, root, *, split=DEFAULT_DOCSCOPE_SPLIT):
        self.root = root
        self.pdf_dir = root / "pdfs"
        with (root / "benchmark.json").open(encoding="utf-8-sig") as stream:
            entries = json.load(stream)
        self.annotated_documents = tuple(dict.fromkeys(item["pdf"]["doc_id_str"] for item in entries))
        source_split = "test" if split == "test-unseen" else split
        excluded_docs = (
            {item["pdf"]["doc_id_str"] for item in entries if item["split"] == "dev"}
            if split == "test-unseen" else set()
        )
        self.entries = [
            item for item in entries
            if (source_split == "all" or item["split"] == source_split)
            and item["answer"]["is_answerable"] and item["pdf"]["doc_id_str"] not in excluded_docs
        ]
        if not self.entries:
            raise ValueError
        self.documents = {}

    @contextmanager
    def open_pdf(self, doc_id):
        with pymupdf.open(self.pdf_dir / f"{doc_id.removesuffix('.pdf')}.pdf") as document:
            catalog = document.pdf_catalog()
            if (
                document.xref_get_key(catalog, "OCProperties/OCGs")[0] == "array"
                and document.xref_get_key(catalog, "OCProperties/D")[0] == "null"
            ):
                # Match MuPDF's fallback for missing layer configuration.
                document.xref_set_key(catalog, "OCProperties/D", "<< /BaseState /ON >>")
            yield document

    def load(self, limit=None, *, include_ocr=False, include_layouts=False):
        docs = defaultdict(list)
        entries = self.entries[:limit]
        for qid, item in enumerate(entries):
            docs[item["pdf"]["doc_id_str"]].append((qid, item))

        queries = [None] * len(entries)
        texts = {} if include_ocr else None
        documents = {}
        start = 0
        for doc_id, items in docs.items():
            with self.open_pdf(doc_id) as document:
                end = start + len(document)
                dimensions = {}
                for qid, item in items:
                    evidence = item["evidences"]
                    pages = {region["page"] for region in evidence}
                    if not pages or any(type(page) is not int or not 1 <= page <= len(document) for page in pages):
                        raise ValueError
                    query = {
                        "qid": qid, "source_qid": item["id"], "query": item["question"],
                        "doc_id": doc_id, "split": item["split"], "group": item["extract_class"],
                        "gt_pages": sorted(start + page - 1 for page in pages),
                        "cand_span": [start, end - 1],
                    }
                    if include_layouts:
                        query["gt_boxes"], query["gt_facts"] = self.evidence_boxes(
                            item, document, start, dimensions,
                        )
                        query["gt_answer"] = item["answer"]["answer_text"]
                        query["gt_incomplete"] = len(query["gt_facts"]) != len(item["facts"])
                    queries[qid] = query
                if include_ocr:
                    texts.update(pdf_text(document, start))
                documents[doc_id] = (start, end)
                start = end
        self.documents = documents
        return queries, texts

    def full_page_ids(self, ids):
        """Translate split-local page IDs to the page IDs used by the all split."""
        full = DocScope(self.root)
        full.load()
        wanted = set(ids)
        return {
            uid: full.documents[doc_id][0] + uid - start
            for doc_id, (start, end) in self.documents.items()
            for uid in wanted.intersection(range(start, end))
        }

    def include_remaining_documents(self):
        """Append PDFs without selected queries while preserving existing page IDs."""
        start = next(reversed(self.documents.values()))[1]
        first = start
        for doc_id in self.annotated_documents:
            if doc_id in self.documents:
                continue
            with self.open_pdf(doc_id) as document:
                end = start + len(document)
            self.documents[doc_id] = (start, end)
            start = end
        return range(first, start)

    @staticmethod
    def evidence_boxes(item, document, start, dimensions):
        page_boxes = defaultdict(set)
        by_id = {}
        scale = RENDER_DPI / 72
        for label in item["evidences"]:
            page_no = label["page"]
            if page_no not in dimensions:
                bounds = (document[page_no - 1].rect * pymupdf.Matrix(scale, scale)).irect
                dimensions[page_no] = (bounds.width, bounds.height)
            box = normalize_box(label["bbox"], dimensions[page_no])
            if box is not None:
                uid = start + page_no - 1
                page_boxes[uid].add(box)
                by_id[label["local_id"]] = (uid, box)

        facts = []
        for fact in item["facts"]:
            evidence_ids = fact.get("evidence_local_ids") or (
                [fact["evidence_local_id"]] if "evidence_local_id" in fact else []
            )
            alternatives = {by_id[label] for label in evidence_ids if label in by_id}
            if alternatives:
                facts.append(sorted(alternatives))
        return {uid: sorted(boxes) for uid, boxes in page_boxes.items()}, facts

    def images(self, ids):
        for doc_id, start, _, pages in selected_pdf_pages(self.documents, ids):
            with self.open_pdf(doc_id) as document:
                yield from render_pages(document, start, pages)
