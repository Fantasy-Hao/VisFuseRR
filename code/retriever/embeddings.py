"""Read and write the dual-route embedding archive."""

from dataclasses import dataclass

import numpy as np

from common.files import atomic_output
from common.pages import query_key, text_sources
from common.paths import dataset_root, query_dataset_folder, retrieval_dir, text_mode

REQUIRED_FIELDS = {
    "selection", "text_model", "text_sources", "query_ids", "query_keys", "page_ids",
    "queries", "text_queries", "texts", "images",
}


@dataclass(frozen=True)
class Embeddings:
    visual_queries: dict[int, np.ndarray]
    text_queries: dict[int, np.ndarray]
    page_index: dict[int, int]
    texts: np.ndarray
    images: np.ndarray


def archive_selection(args):
    directory = dataset_root(args)
    return [query_dataset_folder(args).as_posix(), str(directory.resolve()), args.embedding_model_name]


def archive_path(args, *, for_read=False):
    path = args.embeddings
    if path is None:
        directory = retrieval_dir(args)
        path = directory / "embeddings.npz"
        if for_read and not path.exists():
            legacy = directory / "encode" / path.name
            if legacy.is_file():
                path = legacy
    if path.is_dir() or path.suffix.lower() != ".npz":
        raise ValueError
    return path


def save_embeddings(args, queries, page_ids, *, visual_queries, text_queries, texts, images):
    path = archive_path(args)
    with atomic_output(path, "wb") as stream:
        np.savez(
            stream,
            selection=archive_selection(args),
            text_model=args.text_embedding_model_name or args.embedding_model_name,
            text_sources=text_sources(text_mode(args)),
            query_ids=[query["qid"] for query in queries],
            query_keys=[query_key(query) for query in queries],
            page_ids=page_ids,
            queries=visual_queries,
            text_queries=text_queries,
            texts=texts,
            images=images,
        )


def load_embeddings(args, queries, *, allow_moved_archive=False):
    path = archive_path(args, for_read=True)
    if not path.is_file():
        raise FileNotFoundError(path)
    archive = np.load(path, allow_pickle=False)
    if isinstance(archive, np.ndarray):
        raise ValueError
    with archive as saved:
        if not REQUIRED_FIELDS.issubset(saved.files):
            raise ValueError
        selection = saved["selection"].tolist()
        text_model = args.text_embedding_model_name or args.embedding_model_name
        if (
            saved["text_sources"].tolist() != text_sources(text_mode(args))
            or saved["text_model"].tolist() != text_model
        ):
            raise ValueError
        expected = archive_selection(args)
        if selection != expected:
            same_dataset_and_model = (
                isinstance(selection, list) and len(selection) == 3
                and selection[0] == expected[0] and selection[2] == expected[2]
            )
            if not (allow_moved_archive and same_dataset_and_model):
                raise ValueError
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
            raise ValueError
        qids = query_ids.tolist()
        page_index = {uid: index for index, uid in enumerate(page_ids.tolist())}
        if len(set(qids)) != len(qids) or len(page_index) != len(page_ids):
            raise ValueError
        query_keys = saved["query_keys"]
        if query_keys.shape != query_ids.shape:
            raise ValueError
        keys = dict(zip(qids, query_keys.tolist(), strict=True))
        for query in queries:
            if keys.get(query["qid"]) != query_key(query):
                raise ValueError
    return Embeddings(
        visual_queries=dict(zip(qids, visual_queries, strict=True)),
        text_queries=dict(zip(qids, text_queries, strict=True)),
        page_index=page_index,
        texts=texts,
        images=images,
    )
