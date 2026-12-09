import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from common.files import exclusive_output, read_jsonl, write_jsonl
from common.pages import candidate_span, query_key
from reranker.checkpoint import Checkpoint
from reranker.evaluate import baseline_rankings, pointwise_ranking
from reranker.listwise import Qwen38Listwise
from reranker.pipeline import rerank_document_inputs


class RerankingTests(unittest.TestCase):
    def test_page_images_follow_retrieval_order(self):
        queries = [
            {"qid": 0, "cand_span": [4, 6]},
            {"qid": 1, "cand_span": [0, 3]},
            {"qid": 2, "cand_span": [4, 6]},
        ]
        rankings = {0: [6, 4], 1: [2, 0], 2: [5, 6]}
        requested = []

        def images(ids):
            requested.extend(ids)
            yield from ((uid, bytes([uid])) for uid in ids)

        dataset = SimpleNamespace(images=images)
        rows = list(rerank_document_inputs(dataset, queries, rankings))
        self.assertEqual(requested, [0, 2, 4, 5, 6])
        self.assertEqual(
            {query["qid"]: images for query, images in rows},
            {qid: [bytes([uid]) for uid in ids] for qid, ids in rankings.items()},
        )

    def test_saved_and_legacy_baseline_preserve_pointwise_ties(self):
        query = {"qid": 0, "query": "total revenue", "cand_span": [0, 2]}
        baseline = [2, 0]
        row = {"qid": 0, "scores": [{"page_uid": uid, "score": 0.5} for uid in reversed(baseline)]}
        dataset = SimpleNamespace(candidate_ids=candidate_span)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "candidates.jsonl"
            write_jsonl(path, [{**query, "candidates": [{"page_uid": uid} for uid in baseline]}])
            args = SimpleNamespace(method="pointwise", topk=None, candidates=path)
            current = {**row, "retrieval_ranking": baseline, "query_key": query_key(query)}
            for saved in (row, current):
                before = baseline_rankings(args, dataset, [query], [saved])
                self.assertEqual(pointwise_ranking(saved, before[0]), baseline)
            with self.assertRaisesRegex(ValueError, "Invalid candidate pages"):
                baseline_rankings(args, dataset, [query], [{**current, "retrieval_ranking": [2, 2]}])

    def test_partial_listwise_order_and_invalid_boxes(self):
        model = Qwen38Listwise(None, thinking_budget=1, max_tokens=1)
        answer = (
            '<evidence>[{"id":2,"evidence_boxes":[[0,0,50,50],[50,0,20,50],'
            '[0,0,50,50],[false,0,50,50]]}]</evidence><ranking>[2,2,99]</ranking>'
        )
        result = model._parse_output(answer, [8, 5, 3])
        self.assertEqual(result["ranking"], [5, 8, 3])
        self.assertTrue(result["ranking_repaired"])
        self.assertEqual(result["evidence"][1]["evidence_boxes"], [[0, 0, 50, 50]])


class CheckpointTests(unittest.TestCase):
    def test_recovery_retries_failures_and_deduplicates_successes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.jsonl"
            success = {"qid": 0, "ranking": [9, 2]}
            failure = {"qid": 1, "ranking": [2, 9], "api_error": "timeout"}
            with path.open("a+b") as stream:
                checkpoint = Checkpoint(stream, batch_size=2)
                checkpoint.save("success", success)
                checkpoint.save("failed", failure)
                stream.write(b'{"request_key":"partial')

            with path.open("a+b") as stream:
                checkpoint = Checkpoint(stream, batch_size=2)
                self.assertEqual(checkpoint.get("success"), {"ranking": [9, 2]})
                self.assertIsNone(checkpoint.get("failed"))
                checkpoint.save("success", success)
                checkpoint.save("failed", {"qid": 1, "ranking": [9, 2]})
                checkpoint.flush()

            rows = read_jsonl(path)
            self.assertEqual([row["request_key"] for row in rows], ["success", "failed", "failed"])
            self.assertNotIn("api_error", rows[-1])

    def test_output_lock_rejects_other_writers_and_can_be_reopened(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / ".checkpoint.lock"
            with exclusive_output(path):
                with self.assertRaisesRegex(RuntimeError, "already writing"):
                    with exclusive_output(path):
                        self.fail("Another writer acquired the checkpoint lock")
            with exclusive_output(path):
                self.assertTrue(path.exists())
