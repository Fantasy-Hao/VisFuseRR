"""ViDoRe V3 page retrieval using each corpus's original query language."""

from collections import defaultdict

import pyarrow.parquet as pq

from common.pages import candidate_span

PREFIX = "vidore_v3_"


def shards(corpus, part):
    paths = sorted((corpus / part).glob("test-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"Missing ViDoRe V3 {part} parquet shards in {corpus}")
    return paths


def rows(paths, columns):
    for path in paths:
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(batch_size=32, columns=columns):
                yield from batch.to_pylist()


def corpus_language(corpus, doc_ids):
    metadata = rows(shards(corpus, "documents_metadata"), ["doc_id", "doc_language"])
    languages = defaultdict(set)
    for row in metadata:
        if row["doc_id"] in doc_ids:
            languages[row["doc_id"]].add((row["doc_language"] or "").strip().casefold())
    original_languages = set().union(*languages.values())
    if languages.keys() != doc_ids or len(original_languages) != 1 or "" in original_languages:
        raise ValueError(f"Expected one original document language for all pages in {corpus}")
    return original_languages.pop()


def load_qrels(corpus, page_index, boxes=None):
    qrels = defaultdict(dict)
    columns = ["query_id", "corpus_id", "score"] + (["bounding_boxes"] if boxes is not None else [])
    for row in rows(shards(corpus, "qrels"), columns):
        grade, corpus_id = row["score"], row["corpus_id"]
        if grade not in (0, 1, 2) or corpus_id not in page_index:
            raise ValueError(f"Invalid page qrel in {corpus}: {row}")
        if grade:
            uid = page_index[corpus_id]
            relevant = qrels[row["query_id"]]
            relevant[uid] = max(relevant.get(uid, 0), grade)
            if boxes is not None:
                boxes[row["query_id"]][uid].update(
                    tuple(box[key] for key in ("x1", "y1", "x2", "y2"))
                    for box in row["bounding_boxes"] or []
                )
    return qrels


class ViDoReV3:
    candidate_ids = staticmethod(candidate_span)

    def __init__(self, root, *, subset=None):
        subset_name = subset.removeprefix(PREFIX) if subset is not None else None
        corpora = [root] if (root / "corpus").is_dir() else sorted(root.glob(f"{PREFIX}*"))
        self.corpora = [
            path for path in corpora
            if path.is_dir() and (subset_name is None or path.name.removeprefix(PREFIX) == subset_name)
        ]
        if not self.corpora:
            raise FileNotFoundError(f"No ViDoRe V3 corpus matches {subset or 'all'} in {root}")
        self.page_sources = []
        self.pages = {}

    def load(self, limit=None, *, include_ocr=False, include_layouts=False):
        queries = []
        texts = {} if include_ocr else None
        self.page_sources = []
        self.pages = {}
        offset = 0
        for corpus in self.corpora:
            name = corpus.name.removeprefix(PREFIX)
            paths = shards(corpus, "corpus")
            page_rows = list(rows(paths, ["corpus_id", "doc_id", "page_number_in_doc"]))
            page_ids = [row["corpus_id"] for row in page_rows]
            if not page_ids or len(set(page_ids)) != len(page_ids):
                raise ValueError(f"Empty corpus or duplicate page IDs in {corpus}")
            language = corpus_language(corpus, {row["doc_id"] for row in page_rows})
            index = {uid: offset + i for i, uid in enumerate(page_ids)}
            end = offset + len(page_ids)
            span = range(offset, end)
            self.page_sources.append((span, paths, page_ids))
            self.pages.update(
                (uid, {"corpus": name, **page}) for uid, page in zip(span, page_rows, strict=True)
            )
            boxes = defaultdict(lambda: defaultdict(set)) if include_layouts else None
            qrels = load_qrels(corpus, index, boxes)
            if include_ocr:
                texts.update(
                    (index[page["corpus_id"]], page["markdown"] or "")
                    for page in rows(paths, ["corpus_id", "markdown"])
                )
            seen = set()
            first_query = len(queries)
            columns = ["query_id", "query", "language"] + (["answer"] if include_layouts else [])
            for row in rows(shards(corpus, "queries"), columns):
                source_id = row["query_id"]
                if source_id in seen:
                    raise ValueError(f"Duplicate query ID {source_id} in {corpus}")
                seen.add(source_id)
                rel = qrels.get(source_id)
                if not rel:
                    raise ValueError(f"No positive page judgments for query {source_id} in {corpus}")
                if (row["language"] or "").strip().casefold() != language:
                    continue
                queries.append({
                    "qid": len(queries),
                    "source_qid": f"{name}:{source_id}",
                    "query": row["query"],
                    "language": row["language"],
                    "group": name,
                    "cand_span": [offset, end - 1],
                    "gt_pages": sorted(rel),
                    "gt_relevance": rel,
                })
                if include_layouts:
                    queries[-1].update(
                        gt_pixel_boxes={uid: sorted(regions) for uid, regions in boxes[source_id].items()},
                        gt_answer=row["answer"],
                    )
                if len(queries) == limit:
                    return queries, texts
            if set(qrels) - seen:
                raise ValueError(f"Unexpected query IDs in qrels for {corpus}")
            if len(queries) == first_query:
                raise ValueError(f"No {language} queries in {corpus}")
            offset = end
        return queries, texts

    def page_metadata(self, uid):
        return self.pages[uid]

    def images(self, ids):
        pending = set(ids)
        for span, paths, source_ids in self.page_sources:
            selected = pending.intersection(span)
            if not selected:
                continue
            for uid, row in zip(span, rows(paths, ["corpus_id", "image"]), strict=True):
                if uid not in selected:
                    continue
                image = row["image"]
                if row["corpus_id"] != source_ids[uid - span.start] or not image or not image.get("bytes"):
                    raise ValueError(f"Missing or misaligned ViDoRe V3 page image {uid}")
                yield uid, image["bytes"]
                pending.remove(uid)
                selected.remove(uid)
                if not selected:
                    break
        if pending:
            raise ValueError(f"Unknown ViDoRe V3 page ID {min(pending)}")
