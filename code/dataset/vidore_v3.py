"""ViDoRe V3 page retrieval within each benchmark corpus."""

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


def load_qrels(corpus, page_index):
    qrels = defaultdict(dict)
    for row in rows(shards(corpus, "qrels"), ["query_id", "corpus_id", "score"]):
        grade, corpus_id = row["score"], row["corpus_id"]
        if grade not in (0, 1, 2) or corpus_id not in page_index:
            raise ValueError(f"Invalid page qrel in {corpus}: {row}")
        if grade:
            uid = page_index[corpus_id]
            relevant = qrels[row["query_id"]]
            relevant[uid] = max(relevant.get(uid, 0), grade)
    return qrels


class ViDoReV3:
    candidate_ids = staticmethod(candidate_span)

    def __init__(self, root, *, subset=None, language=None):
        self.language = language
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
        if include_ocr or include_layouts:
            raise ValueError("ViDoRe V3 retrieval uses graded page qrels and separately prepared page text")
        queries = []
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
            index = {uid: offset + i for i, uid in enumerate(page_ids)}
            end = offset + len(page_ids)
            span = range(offset, end)
            self.page_sources.append((span, paths, page_ids))
            self.pages.update(
                (uid, {"corpus": name, **page}) for uid, page in zip(span, page_rows, strict=True)
            )
            qrels = load_qrels(corpus, index)
            seen = set()
            for row in rows(shards(corpus, "queries"), ["query_id", "query", "language"]):
                source_id = row["query_id"]
                if source_id in seen:
                    raise ValueError(f"Duplicate query ID {source_id} in {corpus}")
                seen.add(source_id)
                if self.language and self.language != row["language"]:
                    continue
                rel = qrels.get(source_id)
                if not rel:
                    raise ValueError(f"No positive page judgments for query {source_id} in {corpus}")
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
                if len(queries) == limit:
                    return queries, None
            if set(qrels) - seen:
                raise ValueError(f"Unexpected query IDs in qrels for {corpus}")
            offset = end
        return queries, None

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
