"""Local embedding model wrappers."""

from utils import IMAGE_SIZE, local_device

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

    def encode_batch(self, items, role):
        from qwen_vl_utils import process_vision_info

        conversations = [
            [
                {"role": "system", "content": [{"type": "text", "text": INSTRUCTION}]},
                {"role": "user", "content": [
                    {**item, "min_pixels": IMAGE_SIZE["shortest_edge"], "max_pixels": IMAGE_SIZE["longest_edge"]}
                    if item["type"] == "image" else item
                ]},
            ]
            for item in items
        ]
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
    cli.add_argument("--embedding-model-name", "--visual-embedding-model-name", choices=EMBEDDERS,
                     default=DEFAULT_EMBEDDER,
                     help="Visual retrieval encoder (default: Qwen3-VL-Embedding-8B)")
    cli.add_argument("--text-embedding-model-name", choices=EMBEDDERS,
                     help="Text retrieval encoder (defaults to the visual encoder)")
