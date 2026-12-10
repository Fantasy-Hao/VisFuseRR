"""TAT-DQA Train with a train-wide retrieval corpus."""

import json
from collections import defaultdict

from common.pages import candidate_span, normalize_box


class TATDQA:
    candidate_ids = staticmethod(candidate_span)

    def __init__(self, root):
        self.directory = root / "train"
        with (root / "tatdqa_dataset_train.json").open(encoding="utf-8-sig") as stream:
            self.entries = json.load(stream)

    def load(self, limit=None, *, include_ocr=False, include_layouts=False):
        by_document = defaultdict(dict)
        for path in self.directory.glob("*.png"):
            doc_id, _, suffix = path.stem.rpartition("_")
            if suffix.isdecimal():
                by_document[doc_id][int(suffix)] = path
        self.pages = []
        document_counts = {}
        for item in self.entries:
            uid = item["doc"]["uid"]
            files = by_document[uid]
            pages = sorted(files)
            if not pages or pages != list(range(1, len(pages) + 1)):
                raise ValueError(f"Missing or nonconsecutive TAT-DQA page images for {uid}")
            self.pages.extend(files[page] for page in pages)
            document_counts[uid] = len(pages)
        span = [0, len(self.pages) - 1]
        queries, texts = [], {} if include_ocr else None
        start = 0
        for item in self.entries:
            if len(queries) == limit and not include_ocr:
                break
            doc = item["doc"]
            with (self.directory / f"{doc['uid']}.json").open(encoding="utf-8-sig") as stream:
                layouts = json.load(stream)["pages"]
            if len(layouts) != document_counts[doc["uid"]]:
                raise ValueError(f"Unexpected TAT-DQA page count for {doc['uid']}")
            blocks = {}
            for uid, page in enumerate(layouts, start):
                x1, y1, x2, y2 = page["bbox"]
                for block in page["blocks"]:
                    left, top, right, bottom = block["bbox"]
                    box = normalize_box(
                        [left - x1, top - y1, right - x1, bottom - y1], [x2 - x1, y2 - y1],
                    )
                    blocks[block["uuid"]] = uid, box
                if include_ocr:
                    texts[uid] = "\n".join(block["text"] for block in page["blocks"])
            for source in item["questions"]:
                if len(queries) == limit:
                    break
                keys = {key for mapping in source["block_mapping"] for key in mapping}
                locations = [blocks[key] for key in keys if key in blocks]
                truth = sorted({uid for uid, _ in locations})
                query = {
                    "qid": len(queries), "source_qid": source["uid"], "doc_id": doc["uid"],
                    "query": source["question"], "split": "train", "group": source["answer_type"],
                    "gt_pages": truth, "cand_span": span,
                }
                if include_layouts:
                    valid = sorted({(uid, box) for uid, box in locations if box is not None})
                    query.update(
                        gt_document_span=[start, start + len(layouts) - 1],
                        gt_boxes={uid: [box for page, box in valid if page == uid] for uid in truth},
                        gt_facts=[[location] for location in valid],
                        gt_incomplete=not keys or len(locations) != len(keys) or any(box is None for _, box in locations),
                        gt_answer=source["answer"], gt_scale=source["scale"],
                    )
                queries.append(query)
            start += len(layouts)
        return queries, texts

    def images(self, ids):
        for uid in ids:
            yield uid, self.pages[uid].read_bytes()
