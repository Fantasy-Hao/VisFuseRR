"""Score each candidate page with a local pointwise reranker."""

import math
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

from common.pages import open_rgb
from common.paths import ROOT
from common.runtime import IMAGE_SIZE, local_device, local_options

from .pipeline import infer, rerank_parser, validate_evaluation_dataset


# https://github.com/QwenLM/Qwen3-VL-Embedding/blob/main/src/models/qwen3_vl_reranker.py
SYSTEM_PROMPT = (
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".'
)
INSTRUCTION = "Given a search query, retrieve relevant candidates that answer the query."
MAX_LENGTH = 10240


class Qwen3VLReranker:
    def __init__(self, model_path, device):
        import torch
        from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

        self.torch = torch
        self.device, dtype = local_device(device)
        self.processor = Qwen3VLProcessor.from_pretrained(
            model_path, local_files_only=True, padding_side="left",
        )
        model, info = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, local_files_only=True, use_safetensors=True,
            dtype=dtype, attn_implementation="sdpa", output_loading_info=True,
        )
        if info["missing_keys"]:
            raise ValueError(f"Incomplete reranker checkpoint: {info['missing_keys'][:5]}")

        vocab = self.processor.tokenizer.get_vocab()
        weights = model.lm_head.weight.detach()
        # The difference of these rows gives logit(yes) - logit(no).
        self.score_weight = (weights[vocab["yes"]].float() - weights[vocab["no"]].float()).to(self.device)
        self.model = model.model.to(self.device).eval()

    def score_batch(self, query, images):
        conversations = [
            [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                {"role": "user", "content": [
                    {"type": "text", "text": f"<Instruct>: {INSTRUCTION}<Query>:{query or 'NULL'}\n<Document>:"},
                    {"type": "image", "image": image},
                ]},
            ]
            for image in images
        ]
        text = self.processor.apply_chat_template(
            conversations, add_generation_prompt=True, tokenize=False,
        )
        inputs = self.processor(
            text=text, images=images, images_kwargs={"size": IMAGE_SIZE},
            padding=True, padding_side="left", return_tensors="pt",
        )
        if inputs.input_ids.shape[1] > MAX_LENGTH:
            raise ValueError(f"Reranker input exceeds {MAX_LENGTH} tokens")
        inputs = inputs.to(self.device)
        with self.torch.inference_mode():
            hidden = self.model(**inputs, use_cache=False).last_hidden_state[:, -1]
            return (hidden.float() @ self.score_weight).sigmoid().tolist()


class JinaRerankerM0:
    def __init__(self, model_path, device):
        from transformers import AutoModel, AutoProcessor

        device, dtype = local_device(device)
        options = {"local_files_only": True, "trust_remote_code": True}
        self.model = AutoModel.from_pretrained(
            str(model_path.resolve()), dtype=dtype, attn_implementation="sdpa",
            use_safetensors=True, **options,
        ).to(device).eval()
        # Initialize the processor explicitly so the official scorer uses local files.
        self.model._processor = AutoProcessor.from_pretrained(
            model_path, max_pixels=602112, min_pixels=3136, **options,
        )
        self.model._processor.tokenizer.padding_side = "left"

    def score_batch(self, query, images):
        scores = self.model.compute_score(
            [[query or "NULL", image] for image in images],
            batch_size=len(images), max_length=2048, doc_type="image",
        )
        return [scores] if isinstance(scores, (float, int)) else scores


DEFAULT_RERANKER = "Qwen3-VL-Reranker-8B"
RERANKERS = {
    DEFAULT_RERANKER: Qwen3VLReranker,
    "jina-reranker-m0": JinaRerankerM0,
}


def score_pages(model, batch_size, query, page_ids, images, texts):
    scores = []
    for start in range(0, len(images), batch_size):
        with ExitStack() as stack:
            batch = [stack.enter_context(open_rgb(image)) for image in images[start:start + batch_size]]
            batch_scores = model.score_batch(query, batch)
        if len(batch_scores) != len(batch) or not all(map(math.isfinite, batch_scores)):
            raise ValueError("Pointwise model returned invalid batch scores")
        scores.extend(batch_scores)
    return {
        "scores": [{"page_uid": uid, "score": score} for uid, score in zip(page_ids, scores, strict=True)],
    }


@contextmanager
def open_ranker(args, output_dir):
    name = args.reranker_model_name
    path = args.reranker_model or ROOT / "model" / name
    print(f"Loading pointwise model {name}", flush=True)
    model = RERANKERS[name](path, args.device)
    yield partial(score_pages, model, args.batch_size), None


def main(argv=None):
    cli = rerank_parser("Save candidate scores from a local pointwise model")
    cli.add_argument("--reranker-model-name", choices=RERANKERS, default=DEFAULT_RERANKER)
    cli.add_argument("--reranker-model", type=Path, help="Override the local reranker directory")
    local_options(cli)
    args = cli.parse_args(argv)

    try:
        validate_evaluation_dataset(args)
        infer(args, partial(open_ranker, args), method="pointwise", model_name=args.reranker_model_name)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
