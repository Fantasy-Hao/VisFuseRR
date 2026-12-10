"""Shared candidate selection, scoring and output utilities for page retrieval."""

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from common.files import atomic_output, write_json, write_json_line
from common.pages import group_candidates, text_sources
from common.paths import query_dataset_folder, results_dir, text_mode
from common.runtime import positive_int, report_progress
from dataset import dataset_from_args, parser

from . import CANDIDATES_FILENAME
from .embeddings import archive_path, load_embeddings
from .encode import encoder_options
from .metrics import KS, evaluate

QUERY_BATCH_SIZE = 64


@dataclass(frozen=True)
class CandidatePool:
    query: dict
    page_ids: np.ndarray
    text_scores: np.ndarray
    image_scores: np.ndarray
    indices: np.ndarray  # Positions in the full search scope.
    text_positions: np.ndarray
    image_positions: np.ndarray


def rank(scores, page_ids, topk):
    return np.lexsort((page_ids, -scores))[:topk]


def candidate_pool(query, page_ids, text_scores, image_scores, text_topk, image_topk):
    text_order = rank(text_scores, page_ids, text_topk)
    image_order = rank(image_scores, page_ids, image_topk)
    union = np.union1d(text_order, image_order)
    return CandidatePool(
        query=query,
        page_ids=page_ids[union],
        text_scores=text_scores[union],
        image_scores=image_scores[union],
        indices=union,
        text_positions=np.searchsorted(union, text_order),
        image_positions=np.searchsorted(union, image_order),
    )


def validate_depths(args):
    if args.topk < max(KS):
        raise ValueError(f"--topk must be at least {max(KS)} to report all retrieval metrics")
    if args.image_topk + args.text_topk < args.topk:
        raise ValueError("The sum of --image-topk and --text-topk must be at least --topk")


def score_queries(dataset, queries, embeddings):
    for group in group_candidates(queries):
        page_ids = np.asarray(dataset.candidate_ids(group[0]))
        if not page_ids.size:
            raise ValueError(f"Empty search scope for query {group[0]['qid']}")
        try:
            indices = [embeddings.page_index[uid] for uid in page_ids]
        except KeyError as error:
            raise ValueError("The archive does not cover this selection. Re-run encode for these queries.") from error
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
                    raise ValueError(f"Non-finite retrieval scores for query {query['qid']}. Check the embeddings.")
                yield query, page_ids, raw_text, raw_image


def candidate_record(pool, scores, order, *, page_metadata=None):
    candidates = []
    for position, index in enumerate(order, 1):
        uid = int(pool.page_ids[index])
        item = {
            "page_uid": uid,
            "rank": position,
            "score": float(scores[index]),
            "text_score": float(pool.text_scores[index]),
            "image_score": float(pool.image_scores[index]),
        }
        if page_metadata is not None:
            item.update(page_metadata(uid))
        candidates.append(item)
    return {
        **{key: value for key, value in pool.query.items() if not key.startswith("gt_")},
        "candidates": candidates,
    }


def load_search_inputs(args):
    print(f"Loading {query_dataset_folder(args)} queries", flush=True)
    dataset = dataset_from_args(args)
    queries, _ = dataset.load(args.limit)
    if not queries:
        raise ValueError("No queries selected for retrieval")
    print(f"Loading embeddings for {len(queries)} queries from {archive_path(args, for_read=True)}", flush=True)
    embeddings = load_embeddings(args, queries, allow_moved_archive=args.allow_moved_archive)
    return dataset, queries, embeddings


def run_retrieval(args, score_pools, outputs, metrics_filename):
    """Share candidate generation and output across scoring methods."""
    validate_depths(args)
    dataset, queries, embeddings = load_search_inputs(args)
    vidore = args.dataset_name == "vidore_v3"
    page_metadata = dataset.page_metadata if vidore else None
    pools = (
        (candidate_pool(query, ids, text, image, args.text_topk, args.image_topk), text, image)
        for query, ids, text, image in score_queries(dataset, queries, embeddings)
    )
    rankings = {method: {} for method in outputs}
    expected_qids = {query["qid"] for query in queries}
    total_pool_size = 0
    label = "Retrieving queries"
    mode = text_mode(args)
    report_progress(label, 0, len(queries), every=100)
    metadata = {
        "dataset": query_dataset_folder(args).as_posix(),
        "search_scope": "benchmark_corpus" if vidore or args.dataset_name == "tat_dqa" else "document",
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
    with ExitStack() as stack:
        streams = {
            method: stack.enter_context(atomic_output(dest / CANDIDATES_FILENAME, encoding="utf-8"))
            for method, (dest, _) in outputs.items()
        }
        for completed, (pool, scores_by_method) in enumerate(score_pools(pools, queries, embeddings), 1):
            qid = pool.query["qid"]
            if qid not in expected_qids:
                raise ValueError(f"Unexpected ranking for query {qid}")
            if scores_by_method.keys() != streams.keys():
                raise ValueError(f"Missing or unexpected scoring methods for query {qid}")
            total_pool_size += len(pool.page_ids)
            for method, scores in scores_by_method.items():
                if scores.shape != pool.page_ids.shape or not np.isfinite(scores).all():
                    raise ValueError(f"{method} returned invalid candidate scores for query {qid}")
                if qid in rankings[method]:
                    raise ValueError(f"Duplicate ranking for query {qid}")
                order = rank(scores, pool.page_ids, args.topk)
                rankings[method][qid] = pool.page_ids[order].tolist()
                record = candidate_record(pool, scores, order, page_metadata=page_metadata)
                write_json_line(streams[method], record)
            report_progress(label, completed, len(queries), every=100)

        metadata["candidate_pool"]["mean_size"] = total_pool_size / len(queries)
        metrics = {}
        for method, (dest, extra) in outputs.items():
            path = results_dir(args, dest) / metrics_filename
            judged = [query for query in queries if query["gt_pages"]]
            scores = evaluate(judged, rankings[method]) if judged else {"n": 0}
            if len(judged) != len(queries):
                scores["unjudged_queries"] = len(queries) - len(judged)
            metrics[method] = path, {**metadata, **extra, **scores}

    for method, (path, report) in metrics.items():
        write_json(path, report)
        print(f"Saved {method} metrics to {path}", flush=True)


def retrieval_parser(description):
    cli = parser(description)
    encoder_options(cli)
    cli.add_argument("--embeddings", type=Path, help="Embedding .npz file for both retrieval modalities")
    cli.add_argument("--allow-moved-archive", action="store_true", help="Allow the saved dataset path to differ")
    cli.add_argument("--topk", type=positive_int, default=10, help="Number of final pages to return (default: 10)")
    cli.add_argument("--image-topk", type=positive_int, default=20, help="Image candidates before union (default: 20)")
    cli.add_argument("--text-topk", type=positive_int, default=20, help="Text candidates before union (default: 20)")
    return cli


def run_cli(cli, run, argv):
    args = cli.parse_args(argv)
    try:
        run(args)
    except (BadZipFile, EOFError) as error:
        cli.error(f"Cannot read embeddings from {archive_path(args, for_read=True)}: {error}")
    except (OSError, ValueError) as error:
        cli.error(str(error))
