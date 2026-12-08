from hashlib import sha256
from itertools import islice
from pathlib import Path

import numpy as np

from dataset import dataset_from_args, parser
from utils import (
    ROOT, dataset_folder, embeddings_path, local_options, open_rgb, report_progress,
)

from .embeddings import save_embeddings
from .model import EMBEDDERS, encoder_options
from .prepare import page_text, prepared_dir, selected_pages


def encode_items(model, items, batch_size, role, label, count):
    items = iter(items)
    encoded = None
    processed = 0
    report_progress(label, 0, count, every=batch_size * 10)
    while batch := list(islice(items, batch_size)):
        vectors = np.asarray(model.encode_batch(batch, role), dtype=np.float32)
        if (
            vectors.ndim != 2 or vectors.shape[0] != len(batch)
            or not np.isfinite(vectors).all() or not vectors.any(axis=1).all()
        ):
            raise ValueError(f"{label}: model returned invalid embeddings")
        if encoded is None:
            encoded = np.empty((count, vectors.shape[1]), dtype=np.float32)
        end = processed + len(batch)
        if end > count or vectors.shape[1] != encoded.shape[1]:
            raise ValueError(f"{label}: unexpected embedding count or dimension")
        encoded[processed:end] = vectors
        processed = end
        report_progress(label, processed, count, every=batch_size * 10)
    if encoded is None or processed != count:
        raise ValueError(f"{label}: expected {count} embeddings, got {processed}")
    return encoded


def image_inputs(dataset, page_ids, hashes):
    for expected, (uid, binary) in zip(page_ids, dataset.images(page_ids), strict=True):
        if expected != uid:
            raise ValueError(f"Expected image for page {expected}, received page {uid}")
        if sha256(binary).hexdigest() != hashes[uid]:
            raise ValueError(f"Prepared text for page {uid} belongs to a different image. Rebuild the page cache.")
        yield {"type": "image", "image": open_rgb(binary)}


def encode(args):
    path = embeddings_path(args)
    if path.is_dir() or path.suffix.lower() != ".npz":
        raise ValueError("Pass an output .npz file to --embeddings.")
    print(f"Loading {dataset_folder(args)} queries and page text", flush=True)
    dataset = dataset_from_args(args)
    queries, _ = dataset.load(args.limit)
    if not queries:
        raise ValueError("No queries selected for encoding")
    page_ids = selected_pages(dataset, queries)
    texts, hashes = page_text(prepared_dir(args), page_ids, dataset_folder(args).as_posix())
    visual_name = args.embedding_model_name
    text_name = args.text_embedding_model_name or visual_name
    visual_path = args.embedding_model or ROOT / "model" / visual_name
    text_path = args.text_embedding_model or (visual_path if text_name == visual_name else ROOT / "model" / text_name)

    def encode_queries(model, label):
        inputs = ({"type": "text", "text": query["query"] or "NULL"} for query in queries)
        return encode_items(model, inputs, args.batch_size, "query", label, len(queries))

    print(f"Loading visual encoder {visual_name}", flush=True)
    embedder = EMBEDDERS[visual_name](visual_path, args.device)
    visual_queries = encode_queries(embedder, "Visual queries")
    image_vectors = encode_items(
        embedder, image_inputs(dataset, page_ids, hashes), args.batch_size, "image", "Page images", len(page_ids),
    )
    if text_name != visual_name or text_path.resolve() != visual_path.resolve():
        del embedder
        print(f"Loading text encoder {text_name}", flush=True)
        embedder = EMBEDDERS[text_name](text_path, args.device)
    text_queries = encode_queries(embedder, "Text queries")
    text_inputs = ({"type": "text", "text": texts[uid]} for uid in page_ids)
    text_vectors = encode_items(embedder, text_inputs, args.batch_size, "passage", "Page text", len(page_ids))
    if visual_queries.shape[1] != image_vectors.shape[1] or text_queries.shape[1] != text_vectors.shape[1]:
        raise ValueError("Query and page dimensions disagree within a retrieval modality")

    save_embeddings(args, queries, page_ids, visual_queries=visual_queries, text_queries=text_queries,
                    texts=text_vectors, images=image_vectors)
    print(f"Saved embeddings to {path}", flush=True)


def main(argv=None):
    cli = parser("Encode queries, prepared page text and page images in dense mode", page_retrieval=True)
    encoder_options(cli)
    cli.add_argument("--embedding-model", type=Path, help="Override the local model directory")
    cli.add_argument("--text-embedding-model", type=Path, help="Override the local text encoder directory")
    cli.add_argument("--prepared", type=Path, help="Override the prepared page cache")
    cli.add_argument("--embeddings", type=Path, help="Output .npz file for both query and page modalities")
    local_options(cli)
    try:
        encode(cli.parse_args(argv))
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
