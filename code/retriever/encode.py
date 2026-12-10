"""Encode queries and pages in batches with local embedding models."""

from contextlib import closing
from itertools import islice
from pathlib import Path

import numpy as np

from common.pages import TEXT_STAGES, corpus_pages, load_page_text, open_rgb, ordered_page_images
from common.paths import DEFAULT_TEXT_MODE, ROOT, query_dataset_folder, text_mode
from common.runtime import IMAGE_SIZE, local_device, local_options, positive_int, report_progress
from dataset import dataset_from_args, parser

from .embeddings import archive_path, save_embeddings


MAX_LENGTH = 8192
INSTRUCTION = "Represent the user's input."


class Qwen3VLEmbedding:
    def __init__(self, model_path, device):
        import torch
        from transformers import Qwen3VLModel, Qwen3VLProcessor

        self.torch = torch
        self.device, dtype = local_device(device)
        self.processor = Qwen3VLProcessor.from_pretrained(
            model_path, local_files_only=True, padding_side="right",
        )
        model, info = Qwen3VLModel.from_pretrained(
            model_path, local_files_only=True, use_safetensors=True,
            # Qwen saves the backbone under "model." in its embedding checkpoints.
            key_mapping={r"^model\.": ""},
            dtype=dtype, attn_implementation="sdpa", output_loading_info=True,
        )
        if info["missing_keys"]:
            raise ValueError(f"Incomplete embedding checkpoint: {info['missing_keys'][:5]}")
        self.model = model.to(self.device).eval()

    def conversations(self, items):
        return [
            [
                {"role": "system", "content": [{"type": "text", "text": INSTRUCTION}]},
                {"role": "user", "content": [
                    {**item, "min_pixels": IMAGE_SIZE["shortest_edge"], "max_pixels": IMAGE_SIZE["longest_edge"]}
                    if item["type"] == "image" else item
                ]},
            ]
            for item in items
        ]

    def encode_batch(self, items, role):
        from qwen_vl_utils import process_vision_info

        conversations = self.conversations(items)
        text = self.processor.apply_chat_template(
            conversations, add_generation_prompt=True, tokenize=False,
        )
        images, _, vision_options = process_vision_info(
            conversations, image_patch_size=16, return_video_metadata=True, return_video_kwargs=True,
        )
        inputs = self.processor(
            text=text, images=images, do_resize=False,
            padding=True, padding_side="right", truncation=True, max_length=MAX_LENGTH,
            return_tensors="pt", **vision_options,
        ).to(self.device)

        torch = self.torch
        with torch.inference_mode():
            hidden = self.model(**inputs, use_cache=False).last_hidden_state
            mask = inputs.attention_mask
            last = mask.shape[1] - mask.flip(dims=(1,)).long().argmax(dim=1) - 1
            pooled = hidden[torch.arange(len(items), device=self.device), last].float()
            vectors = torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy()
        return vectors


class JinaEmbeddingsV4:
    def __init__(self, model_path, device):
        import torch
        from transformers import AutoModel

        self.torch = torch
        device, dtype = local_device(device)
        self.model = AutoModel.from_pretrained(
            str(model_path.resolve()), local_files_only=True, trust_remote_code=True,
            dtype=dtype, attn_implementation="sdpa", use_safetensors=True,
        ).to(device).eval()

    def encode_batch(self, items, role):
        options = {"task": "retrieval", "batch_size": len(items), "return_multivector": False}
        if role == "image":
            vectors = self.model.encode_image([item["image"] for item in items], **options)
        else:
            vectors = self.model.encode_text(
                [item["text"] for item in items], prompt_name=role, max_length=MAX_LENGTH, **options,
            )
        if not isinstance(vectors, self.torch.Tensor):
            vectors = self.torch.stack(vectors)
        return self.torch.nn.functional.normalize(vectors.detach().float(), dim=-1).cpu().numpy()


DEFAULT_EMBEDDER = "Qwen3-VL-Embedding-8B"
EMBEDDERS = {
    DEFAULT_EMBEDDER: Qwen3VLEmbedding,
    "jina-embeddings-v4": JinaEmbeddingsV4,
}


def encoder_options(cli):
    cli.add_argument(
        "--embedding-model-name", "--visual-embedding-model-name", choices=EMBEDDERS,
        default=DEFAULT_EMBEDDER, help=f"Visual retrieval encoder (default: {DEFAULT_EMBEDDER})",
    )
    cli.add_argument(
        "--text-embedding-model-name", choices=EMBEDDERS,
        help="Text retrieval encoder (defaults to the visual encoder)",
    )
    cli.add_argument(
        "--text-mode", choices=TEXT_STAGES, default=DEFAULT_TEXT_MODE,
        help="Page text for embedding (default: vlm+ocr)",
    )


def encode_items(model, items, batch_size, role, label, count, *, reduce_on_oom=False):
    from torch.cuda import OutOfMemoryError, empty_cache

    items = iter(items)
    encoded = None
    processed = 0
    progress_interval = batch_size * 10
    pending = []
    report_progress(label, 0, count, every=progress_interval)
    while pending or (pending := list(islice(items, batch_size))):
        batch = pending[:batch_size]
        try:
            vectors = np.asarray(model.encode_batch(batch, role), dtype=np.float32)
        except OutOfMemoryError:
            if not reduce_on_oom or len(batch) == 1:
                raise
        else:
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
            del pending[:len(batch)]
            del batch
            report_progress(label, processed, count, every=progress_interval)
            continue
        batch_size = max(1, len(batch) // 2)
        empty_cache()
        print(f"{label}: CUDA OOM, retrying with batch size {batch_size}", flush=True)
    if encoded is None or processed != count:
        raise ValueError(f"{label}: expected {count} embeddings, got {processed}")
    return encoded


def image_inputs(dataset, pages):
    with closing(ordered_page_images(dataset, pages)) as images:
        for uid, binary in images:
            pages[uid].verify_image(uid, binary)
            yield {"type": "image", "image": open_rgb(binary)}


def embedding_text(page):
    if page.summary is None:
        return page.ocr or "NULL"
    if page.ocr is None:
        return page.summary
    return f"# Page summary\n{page.summary}\n\n# Page OCR\n{page.ocr}"


def encode(args):
    path = archive_path(args)
    mode = text_mode(args)
    print(f"Loading {query_dataset_folder(args)} queries and page text ({mode})", flush=True)
    dataset = dataset_from_args(args)
    queries, _ = dataset.load(args.limit)
    if not queries:
        raise ValueError("No queries selected for encoding")
    pages = load_page_text(args, corpus_pages(args, dataset, queries), mode=mode)
    visual_name = args.embedding_model_name
    text_name = args.text_embedding_model_name or visual_name
    visual_path = args.embedding_model or ROOT / "model" / visual_name
    text_path = args.text_embedding_model or (visual_path if text_name == visual_name else ROOT / "model" / text_name)
    text_batch_size = args.text_batch_size or args.batch_size
    image_batch_size = args.image_batch_size or args.batch_size

    def encode_queries(model, label):
        inputs = ({"type": "text", "text": query["query"] or "NULL"} for query in queries)
        return encode_items(model, inputs, text_batch_size, "query", label, len(queries),
                            reduce_on_oom=args.reduce_batch_on_oom)

    print(f"Loading visual encoder {visual_name}", flush=True)
    embedder = EMBEDDERS[visual_name](visual_path, args.device)
    visual_queries = encode_queries(embedder, "Visual queries")
    with closing(image_inputs(dataset, pages)) as images:
        image_vectors = encode_items(embedder, images, image_batch_size, "image", "Page images", len(pages),
                                     reduce_on_oom=args.reduce_batch_on_oom)
    if text_name != visual_name or text_path.resolve() != visual_path.resolve():
        del embedder
        print(f"Loading text encoder {text_name}", flush=True)
        embedder = EMBEDDERS[text_name](text_path, args.device)
    text_queries = encode_queries(embedder, "Text queries")
    text_inputs = ({"type": "text", "text": embedding_text(page)} for page in pages.values())
    text_vectors = encode_items(embedder, text_inputs, text_batch_size, "passage", "Page text", len(pages),
                                reduce_on_oom=args.reduce_batch_on_oom)
    if visual_queries.shape[1] != image_vectors.shape[1] or text_queries.shape[1] != text_vectors.shape[1]:
        raise ValueError("Query and page dimensions disagree within a retrieval modality")

    save_embeddings(
        args, queries, list(pages), visual_queries=visual_queries, text_queries=text_queries,
        texts=text_vectors, images=image_vectors,
    )
    print(f"Saved embeddings to {path}", flush=True)


def main(argv=None):
    cli = parser("Encode queries, prepared page text and page images in dense mode")
    encoder_options(cli)
    cli.add_argument("--embedding-model", type=Path, help="Override the local model directory")
    cli.add_argument("--text-embedding-model", type=Path, help="Override the local text encoder directory")
    cli.add_argument("--prepared", type=Path, help="Override the prepared page cache")
    cli.add_argument("--ocr-dir", type=Path, help="Read OCR from an existing directory containing records.jsonl and settings.json")
    cli.add_argument("--embeddings", type=Path, help="Output .npz file for both query and page modalities")
    local_options(cli)
    cli.add_argument("--text-batch-size", type=positive_int, help="Override batch size for page text and queries")
    cli.add_argument("--image-batch-size", type=positive_int, help="Override batch size for page images")
    cli.add_argument("--reduce-batch-on-oom", action="store_true", help="Retry the current batch at a smaller size on CUDA OOM")
    try:
        encode(cli.parse_args(argv))
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
