"""Read and write the shared dual-route embedding archive."""

from dataclasses import dataclass

import numpy as np

from utils import archive_selection, atomic_output, embeddings_path, query_key

from .prepare import OCR_MODEL, SUMMARY_MODEL


@dataclass
class Embeddings:
    visual_queries: dict
    text_queries: dict
    page_index: dict
    texts: np.ndarray
    images: np.ndarray


def save_embeddings(args, queries, page_ids, *, visual_queries, text_queries, texts, images):
    path = embeddings_path(args)
    with atomic_output(path, "wb") as stream:
        np.savez(
            stream,
            selection=archive_selection(args),
            text_model=args.text_embedding_model_name or args.embedding_model_name,
            text_sources=[SUMMARY_MODEL, OCR_MODEL],
            query_ids=[query["qid"] for query in queries],
            query_keys=[query_key(query) for query in queries],
            page_ids=page_ids,
            queries=visual_queries,
            text_queries=text_queries,
            texts=texts,
            images=images,
        )


def load_embeddings(args, queries, *, allow_moved_archive=False):
    path = embeddings_path(args)
    if path.is_dir() or path.suffix.lower() != ".npz":
        raise ValueError("Pass an embedding .npz file to --embeddings.")
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run bash run.sh encode to build the archive.")
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError(f"Expected an NPZ archive at {path}")
    with archive as saved:
        required = {"selection", "text_model", "text_sources", "query_ids", "query_keys", "page_ids",
                    "queries", "text_queries", "texts", "images"}
        if missing := required.difference(saved.files):
            raise ValueError(f"Missing fields in {path}: {', '.join(sorted(missing))}. Re-run encode.")
        selection = saved["selection"].tolist()
        if saved["text_sources"].tolist() != [SUMMARY_MODEL, OCR_MODEL]:
            raise ValueError(f"Text preparation sources do not match at {path}")
        text_model = args.text_embedding_model_name or args.embedding_model_name
        if saved["text_model"].tolist() != text_model:
            raise ValueError(f"Text encoder does not match at {path}")
        expected = archive_selection(args)
        if selection != expected:
            same_dataset_and_model = (
                isinstance(selection, list) and len(selection) == 3
                and selection[0] == expected[0] and selection[2] == expected[2]
            )
            if not (allow_moved_archive and same_dataset_and_model):
                raise ValueError(f"Run bash run.sh encode for the selected dataset and model to rebuild {path}")
            print(f"Using embedding archive from a different dataset path: {selection[1]}", flush=True)
        query_ids, page_ids = saved["query_ids"], saved["page_ids"]
        visual_queries, text_queries = saved["queries"], saved["text_queries"]
        texts, images = saved["texts"], saved["images"]
        if (
            any(ids.ndim != 1 or ids.dtype.kind not in "iu" for ids in (query_ids, page_ids))
            or any(matrix.ndim != 2 or matrix.dtype.kind != "f" or matrix.shape[1] == 0
                   for matrix in (visual_queries, text_queries, texts, images))
            or visual_queries.shape[1] != images.shape[1] or text_queries.shape[1] != texts.shape[1]
            or len(query_ids) != len(visual_queries) or len(query_ids) != len(text_queries)
            or len(page_ids) != len(texts) or len(page_ids) != len(images)
        ):
            raise ValueError(f"Invalid embedding archive dimensions or page/query IDs: {path}")
        query_vectors = dict(zip(query_ids.tolist(), visual_queries))
        page_index = {uid: index for index, uid in enumerate(page_ids.tolist())}
        if len(query_vectors) != len(query_ids) or len(page_index) != len(page_ids):
            raise ValueError(f"Duplicate IDs in embedding archive: {path}")
        query_keys = saved["query_keys"]
        if query_keys.shape != query_ids.shape:
            raise ValueError(f"Invalid query metadata in embedding archive: {path}")
        keys = dict(zip(query_ids.tolist(), query_keys.tolist()))
        for query in queries:
            if keys.get(query["qid"]) != query_key(query):
                raise ValueError(f"Query {query['qid']} is missing or changed. Rebuild {path} with encode.")
    return Embeddings(query_vectors, dict(zip(query_ids.tolist(), text_queries)), page_index, texts, images)
