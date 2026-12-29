"""Shared candidate selection, scoring and output utilities for page retrieval."""

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from common.files import atomic_output, write_json, write_json_line
from common.pages import group_candidates, text_sources
from common.paths import query_dataset_folder, results_dir, text_mode
from common.runtime import positive_int
from dataset import GROUP_FIELDS, INFERENCE_DATASETS, dataset_from_args, parser

from . import CANDIDATES_FILENAME
from .embeddings import load_embeddings
from .encode import encoder_options
from .metrics import KS, evaluate

QUERY_BATCH_SIZE = 64


@dataclass(frozen=True)
class PageScores:
    query: dict
    page_ids: np.ndarray
    text_scores: np.ndarray
    image_scores: np.ndarray


@dataclass(frozen=True)
class CandidatePool(PageScores):
    indices: np.ndarray  # Positions in the full search scope.
    text_positions: np.ndarray
    image_positions: np.ndarray


def rank(scores, page_ids, topk):
    return np.lexsort((page_ids, -scores))[:topk]


def candidate_pool(full: PageScores, *, text_topk, image_topk):
    text_order = rank(full.text_scores, full.page_ids, text_topk)
    image_order = rank(full.image_scores, full.page_ids, image_topk)
    union = np.union1d(text_order, image_order)
    return CandidatePool(
        query=full.query,
        page_ids=full.page_ids[union],
        text_scores=full.text_scores[union],
        image_scores=full.image_scores[union],
        indices=union,
        text_positions=np.searchsorted(union, text_order),
        image_positions=np.searchsorted(union, image_order),
    )


def score_queries(dataset, queries, embeddings):
    for group in group_candidates(queries):
        page_ids = np.asarray(dataset.candidate_ids(group[0]))
        if not page_ids.size:
            raise ValueError
        try:
            indices = [embeddings.page_index[uid] for uid in page_ids]
        except KeyError as error:
            raise ValueError from error
        first = indices[0]
        if all(index == first + offset for offset, index in enumerate(indices)):
            # Sorted archives normally hold each search scope in one contiguous block.
            indices = slice(first, first + len(indices))
        page_texts = embeddings.texts[indices]
        page_images = embeddings.images[indices]

        for start in range(0, len(group), QUERY_BATCH_SIZE):
            batch = group[start:start + QUERY_BATCH_SIZE]
            visual = np.stack([embeddings.visual_queries[query["qid"]] for query in batch])
            text = np.stack([embeddings.text_queries[query["qid"]] for query in batch])
            text_scores = text @ page_texts.T
            image_scores = visual @ page_images.T
            for query, raw_text, raw_image in zip(batch, text_scores, image_scores, strict=True):
                if not (np.isfinite(raw_text).all() and np.isfinite(raw_image).all()):
                    raise ValueError
                yield PageScores(query, page_ids, raw_text, raw_image)


def candidate_record(pool, scores, order):
    candidates = [
        {
            "page_uid": int(pool.page_ids[index]),
            "rank": position,
            "score": float(scores[index]),
            "text_score": float(pool.text_scores[index]),
            "image_score": float(pool.image_scores[index]),
        }
        for position, index in enumerate(order, 1)
    ]
    return {
        **{key: value for key, value in pool.query.items() if not key.startswith("gt_")},
        "candidates": candidates,
    }


def candidate_pools(args, dataset, queries, embeddings):
    for full in score_queries(dataset, queries, embeddings):
        yield candidate_pool(full, text_topk=args.text_topk, image_topk=args.image_topk), full


def retrieval_metadata(args):
    mode = text_mode(args)
    return {
        "dataset": query_dataset_folder(args).as_posix(),
        "search_scope": "document",
        "group_by": GROUP_FIELDS[args.dataset_name],
        "candidate_pool": {
            "method": "union",
            "image_topk": args.image_topk,
            "text_topk": args.text_topk,
        },
        "topk": args.topk,
        "embedding_model": args.embedding_model_name,
        "text_embedding_model": args.text_embedding_model_name or args.embedding_model_name,
        "text_mode": mode,
        "text_sources": text_sources(mode),
    }


def run_retrieval(args, score_pools, outputs, metrics_filename):
    """Share candidate generation and output across scoring methods."""
    dataset = dataset_from_args(args)
    queries, _ = dataset.load(args.limit)
    if not queries:
        raise ValueError
    try:
        embeddings = load_embeddings(args, queries, allow_moved_archive=args.allow_moved_archive)
    except (BadZipFile, EOFError) as error:
        raise ValueError from error
    pools = candidate_pools(args, dataset, queries, embeddings)
    rankings = {method: {} for method in outputs}
    expected_qids = {query["qid"] for query in queries}
    pool_sizes = dict.fromkeys(outputs, 0)
    metadata = retrieval_metadata(args)
    judged = [query for query in queries if query["gt_pages"]]
    with ExitStack() as stack:
        streams = {
            method: stack.enter_context(atomic_output(dest / CANDIDATES_FILENAME, encoding="utf-8"))
            for method, (dest, _) in outputs.items()
        }
        for scores_by_method in score_pools(pools, queries, embeddings):
            if scores_by_method.keys() != streams.keys():
                raise ValueError
            qid = next(iter(scores_by_method.values()))[0].query["qid"]
            for method, (pages, scores) in scores_by_method.items():
                if (
                    pages.query["qid"] != qid or qid in rankings[method]
                    or scores.shape != pages.page_ids.shape or not np.isfinite(scores).all()
                ):
                    raise ValueError
                pool_sizes[method] += len(pages.page_ids)
                order = rank(scores, pages.page_ids, args.topk)
                rankings[method][qid] = pages.page_ids[order].tolist()
                write_json_line(streams[method], candidate_record(pages, scores, order))

        reports = []
        for method, (dest, extra) in outputs.items():
            if rankings[method].keys() != expected_qids:
                raise ValueError
            path = results_dir(args, dest) / metrics_filename
            scores = evaluate(
                judged, rankings[method], group_name=metadata["group_by"],
            ) if judged else {"n": 0}
            if len(judged) != len(queries):
                scores["unjudged_queries"] = len(queries) - len(judged)
            pool = extra.get("candidate_pool", metadata["candidate_pool"])
            reports.append((path, {
                **metadata, **extra, **scores,
                "candidate_pool": {**pool, "mean_size": pool_sizes[method] / len(queries)},
            }))

    for path, report in reports:
        write_json(path, report)


def retrieval_parser(*, route_depth=20):
    cli = parser(dataset_names=INFERENCE_DATASETS, include_limit=False)
    encoder_options(cli)
    cli.add_values(Path, "--embeddings")
    cli.add_values(positive_int, "--threads", default=1)
    cli.add_argument("--allow-moved-archive", action="store_true")
    cli.set_defaults(topk=max(KS), image_topk=route_depth, text_topk=route_depth)
    return cli
