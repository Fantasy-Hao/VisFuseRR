import math
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from common.files import write_json
from common.pages import OCR_MODEL, SUMMARY_MODEL, candidate_span, corpus_pages, load_page_text
from dataset import parser
from retriever.embeddings import archive_path, load_embeddings, save_embeddings
from retriever.encode import embedding_text, encoder_options
from retriever.metrics import query_metrics
from retriever.search import candidate_pool, score_queries


class RetrievalTests(unittest.TestCase):
    def test_corpus_pages_include_documents_without_answerable_queries(self):
        remaining = Mock(return_value=range(9, 12))
        dataset = SimpleNamespace(candidate_ids=candidate_span, include_remaining_documents=remaining)
        queries = [{"qid": 0, "cand_span": [7, 8]}]

        args = parser("test").parse_args(["--dataset-name", "docscope", "--split", "all"])
        self.assertEqual(corpus_pages(args, dataset, queries), [7, 8, 9, 10, 11])
        remaining.assert_called_once()

        args.limit = 3
        args.split = "test"
        self.assertEqual(corpus_pages(args, dataset, queries), [7, 8])
        self.assertEqual(
            corpus_pages(parser("test").parse_args([]), SimpleNamespace(candidate_ids=candidate_span), queries),
            [7, 8],
        )

    def test_single_source_loads_without_the_other_cache(self):
        cases = (
            ("vlm", "summary", SUMMARY_MODEL, "Summary", "Summary", None, "Summary"),
            ("ocr", "ocr", OCR_MODEL, "OCR", None, "OCR", "OCR"),
            ("ocr", "ocr", OCR_MODEL, "", None, "", "NULL"),
        )
        for mode, stage, model, text, summary, ocr, expected in cases:
            with self.subTest(mode=mode, text=text), TemporaryDirectory() as directory:
                args = parser("test").parse_args(["--output", directory])
                cache = args.output / "prepared" / "mmdocir" / stage
                settings = {"dataset": "mmdocir", "model": model}
                digest = sha256(b"page image").hexdigest()
                write_json(cache / "settings.json", settings)
                write_json(cache / "7.json", {
                    "page_uid": 7, "image_sha256": digest, "settings": settings, "text": text,
                })

                page = load_page_text(args, [7], mode=mode)[7]
                self.assertEqual((page.summary, page.ocr), (summary, ocr))
                self.assertEqual(embedding_text(page), expected)

    def test_prepared_page_keeps_summary_and_ocr_separate(self):
        with TemporaryDirectory() as directory:
            args = parser("test").parse_args(["--output", directory])
            root = args.output / "prepared" / "mmdocir"
            binary = b"page image"
            digest = sha256(binary).hexdigest()
            for stage, model, text in (("summary", SUMMARY_MODEL, "Summary"), ("ocr", OCR_MODEL, "")):
                settings = {"dataset": "mmdocir", "model": model}
                write_json(root / stage / "settings.json", settings)
                record = {"page_uid": 7, "image_sha256": digest, "settings": settings, "text": text}
                write_json(root / stage / "7.json", record)

            page = load_page_text(args, [7])[7]
            self.assertEqual((page.summary, page.ocr), ("Summary", ""))
            self.assertEqual(embedding_text(page), "# Page summary\nSummary\n\n# Page OCR\n")
            page.verify_image(7, binary)
            with self.assertRaisesRegex(ValueError, "different image"):
                page.verify_image(7, b"changed image")
            write_json(root / "ocr" / "7.json", {**record, "image_sha256": "different"})
            with self.assertRaisesRegex(ValueError, "mismatched source images"):
                load_page_text(args, [7])

    def test_reuses_ocr_from_another_cache_for_new_summary(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = parser("test").parse_args(["--output", str(root / "summary-v2")])
            args.ocr_dir = root / "prepared" / "mmdocir" / "ocr"
            summary_dir = args.output / "prepared" / "mmdocir" / "summary"
            digest = sha256(b"page image").hexdigest()

            for cache, model, text in (
                (summary_dir, SUMMARY_MODEL, "Map legend and units"),
                (args.ocr_dir, OCR_MODEL, "Table row with exact value"),
            ):
                settings = {"dataset": "mmdocir", "model": model}
                write_json(cache / "settings.json", settings)
                write_json(cache / "7.json", {
                    "page_uid": 7, "image_sha256": digest, "settings": settings, "text": text,
                })

            page = load_page_text(args, [7])[7]
            self.assertEqual(
                embedding_text(page), "# Page summary\nMap legend and units\n\n# Page OCR\nTable row with exact value",
            )
            record = {"page_uid": 7, "image_sha256": "different", "settings": settings, "text": "OCR"}
            write_json(args.ocr_dir / "7.json", record)
            with self.assertRaisesRegex(ValueError, "mismatched source images"):
                load_page_text(args, [7])

    def test_text_modes_use_distinct_archives_and_validate_sources(self):
        cli = parser("test")
        encoder_options(cli)
        query = {"qid": 0, "query": "total revenue", "cand_span": [7, 7]}
        vectors = np.array([[1, 0]], dtype=np.float32)
        with TemporaryDirectory() as directory:
            args = cli.parse_args(["--output", directory])
            args.embeddings = None
            self.assertEqual(args.text_mode, "vlm+ocr")
            paths = {}
            for mode, sources in (
                ("vlm", [SUMMARY_MODEL]), ("ocr", [OCR_MODEL]), ("vlm+ocr", [SUMMARY_MODEL, OCR_MODEL]),
            ):
                args.text_mode = mode
                paths[mode] = archive_path(args)
                save_embeddings(
                    args, [query], [7], visual_queries=vectors, text_queries=vectors,
                    texts=vectors, images=vectors,
                )
                with np.load(paths[mode], allow_pickle=False) as saved:
                    self.assertEqual(saved["text_sources"].tolist(), sources)
                load_embeddings(args, [query])

            self.assertEqual(len(set(paths.values())), 3)
            self.assertEqual(paths["vlm+ocr"].parent.parent.name, "Qwen3VLEmb8B")
            args.embeddings = paths["ocr"]
            with self.assertRaisesRegex(ValueError, r"--text-mode vlm\+ocr"):
                load_embeddings(args, [query])

    def test_mixed_dimensions_and_shuffled_page_rows(self):
        dataset = SimpleNamespace(candidate_ids=candidate_span)
        query = {"qid": 0, "query": "total revenue", "cand_span": [5, 6]}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = parser("test").parse_args(["--dataset", str(root / "data")])
            args.embeddings = root / "embeddings.npz"
            args.embedding_model_name = "Qwen3-VL-Embedding-8B"
            args.text_embedding_model_name = "jina-embeddings-v4"

            for page_ids in ([5, 6], [6, 5]):
                with self.subTest(page_ids=page_ids):
                    visual_pages = {5: [1, 0, 0], 6: [0, 1, 0]}
                    text_pages = {5: [0, 1], 6: [1, 0]}
                    save_embeddings(
                        args, [query], page_ids,
                        visual_queries=np.array([[1, 0, 0]], dtype=np.float32),
                        text_queries=np.array([[1, 0]], dtype=np.float32),
                        images=np.array([visual_pages[uid] for uid in page_ids], dtype=np.float32),
                        texts=np.array([text_pages[uid] for uid in page_ids], dtype=np.float32),
                    )
                    archive = load_embeddings(args, [query])
                    row, ids, text, image = next(score_queries(dataset, [query], archive))
                    pool = candidate_pool(row, ids, text, image, text_topk=1, image_topk=1)
                    self.assertEqual(pool.page_ids.tolist(), [5, 6])
                    self.assertEqual(pool.text_positions.tolist(), [1])
                    self.assertEqual(pool.image_positions.tolist(), [0])

            with self.assertRaisesRegex(ValueError, "missing or changed"):
                load_embeddings(args, [{**query, "query": "different query"}])
            args.dataset = root / "copied-data"
            with self.assertRaisesRegex(ValueError, "selected dataset"):
                load_embeddings(args, [query])
            load_embeddings(args, [query], allow_moved_archive=True)

    def test_graded_ndcg_and_trec_cutoffs(self):
        ranking = [99, 5]
        relevant = [5, 6]
        legacy = query_metrics(ranking, relevant, ks=(3,))
        graded = query_metrics(ranking, relevant, ks=(3,), grades={5: 1, 6: 2})

        self.assertEqual(legacy["Precision@3"], 1 / 2)
        self.assertEqual(graded["Precision@3"], 1 / 3)
        self.assertEqual(graded["MAP@3"], 1 / 4)
        self.assertAlmostEqual(graded["NDCG@3"], 1 / math.log2(3) / (2 + 1 / math.log2(3)))
        with self.assertRaisesRegex(ValueError, "Relevance gains"):
            query_metrics(ranking, relevant, grades={5: 1})
