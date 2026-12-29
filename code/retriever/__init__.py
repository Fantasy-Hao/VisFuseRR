"""Page retrieval."""

from common.pages import OCR_MODEL, SUMMARY_MODEL

__all__ = [
    "CANDIDATES_FILENAME",
    "DENSE_GQR_DIR",
    "FUSION_DIR",
    "SRGN_GQR_DIR",
    "OCR_MODEL",
    "SUMMARY_MODEL",
]

CANDIDATES_FILENAME = "topk_candidates.jsonl"
DENSE_GQR_DIR = "retrieval_dense_gqr"
FUSION_DIR = "retrieval_fusion"
SRGN_GQR_DIR = "retrieval_srgn_gqr"
