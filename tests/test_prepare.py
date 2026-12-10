import io
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from PIL import Image

from common.files import exclusive_output, read_page_records, write_jsonl
from common.pages import SUMMARY_MODEL
from common.runtime import load_env_file
from dataset import parser
from retriever.prepare import (
    AUTODL_SUMMARY_URL, SUMMARY_PROMPT, IncompleteSummaryError,
    ocr_endpoint, prepare_stage, recognize, stage_settings, summarize,
)


def page_image():
    with Image.new("RGB", (16, 16)) as image, io.BytesIO() as buffer:
        image.save(buffer, "PNG")
        return buffer.getvalue()


class SummaryTests(unittest.TestCase):
    def test_retries_rate_limit_and_increases_budget_for_truncated_summary(self):
        binary = page_image()
        budgets = []

        def respond(request):
            budgets.append(json.loads(request.content)["max_tokens"])
            if len(budgets) == 1:
                return httpx.Response(429)
            choice = {"finish_reason": "length", "message": {"content": ""}}
            if len(budgets) == 3:
                choice = {"finish_reason": "stop", "message": {"content": "Page summary"}}
            return httpx.Response(200, json={"choices": [choice]})

        with (
            httpx.Client(base_url=AUTODL_SUMMARY_URL, transport=httpx.MockTransport(respond)) as client,
            patch("retriever.prepare.sleep") as wait,
        ):
            self.assertEqual(summarize(client, binary, max_tokens=768), "Page summary")
        self.assertEqual(budgets, [768, 768, 1536])
        wait.assert_called_once_with(5)

    def test_env_file_fills_only_missing_variables(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("# comment\r\nTEST_ENV_A=1\r\nTEST_ENV_B=\"two words\"\r\n", encoding="utf-8")
            with patch.dict("os.environ", {"TEST_ENV_A": "kept"}):
                load_env_file(path)
                self.assertEqual((os.environ["TEST_ENV_A"], os.environ["TEST_ENV_B"]), ("kept", "two words"))

    def test_rejects_truncated_content_after_last_budget(self):
        binary = page_image()
        truncated = {"finish_reason": "length", "message": {"content": "Partial summary"}}
        with patch("retriever.prepare.post_json", return_value={"choices": [truncated]}) as request:
            with self.assertRaisesRegex(IncompleteSummaryError, "12288"):
                summarize(None, binary, max_tokens=768)
        self.assertEqual(request.call_count, 5)

    def test_autodl_summary_request(self):
        binary = page_image()
        args = parser("test").parse_args([])
        args.summary_max_tokens = 768
        settings = stage_settings(args, "summary")
        self.assertEqual(settings, {"dataset": "mmdocir", "model": SUMMARY_MODEL})
        self.assertEqual(set(settings), {"dataset", "model"})
        self.assertNotIn("test-key", json.dumps(settings))

        def respond(request):
            self.assertEqual(str(request.url), f"{AUTODL_SUMMARY_URL}/chat/completions")
            self.assertEqual(request.headers.get("Authorization"), "Bearer test-key")
            data = json.loads(request.content)
            self.assertEqual(data["model"], SUMMARY_MODEL)
            self.assertEqual(data["thinking"], {"type": "disabled"})
            image, prompt = data["messages"][0]["content"]
            self.assertTrue(image["image_url"]["url"].startswith("data:image/jpeg;base64,"))
            self.assertEqual(prompt, {"type": "text", "text": SUMMARY_PROMPT})
            return httpx.Response(200, json={
                "choices": [{"finish_reason": "stop", "message": {"content": "Page summary"}}],
            })

        headers = {"Authorization": "Bearer test-key"}
        with httpx.Client(
            base_url=AUTODL_SUMMARY_URL + "/", headers=headers, transport=httpx.MockTransport(respond),
        ) as client:
            self.assertEqual(summarize(client, binary, max_tokens=args.summary_max_tokens), "Page summary")


class PreparationTests(unittest.TestCase):
    def test_full_page_ocr_protocol(self):
        def respond(request):
            self.assertEqual(str(request.url), "https://ocr.example/layout-parsing")
            payload = json.loads(request.content)
            self.assertEqual(payload["fileType"], 1)
            self.assertTrue(payload["useChartRecognition"])
            return httpx.Response(200, json={"result": {"layoutParsingResults": [
                {"markdown": {"text": "  # Table\ncontent  "}},
            ]}})
        with httpx.Client(base_url="https://ocr.example/", transport=httpx.MockTransport(respond)) as client:
            self.assertEqual(recognize(client, page_image()), "# Table\ncontent")
        self.assertEqual(ocr_endpoint("https://ocr.example"), "https://ocr.example/")
        for value in (None, "file:///image", "https://ocr.example/layout-parsing"):
            with self.assertRaises(ValueError):
                ocr_endpoint(value)

    def test_empty_ocr_is_valid_and_missing_markdown_is_rejected(self):
        with httpx.Client(base_url="http://ocr/", transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json={"result": {"layoutParsingResults": [{"markdown": {"text": ""}}]}})
        )) as client:
            self.assertEqual(recognize(client, b"image"), "")
        with httpx.Client(base_url="http://ocr/", transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json={"result": {"layoutParsingResults": []}})
        )) as client:
            with self.assertRaises(ValueError):
                recognize(client, b"image")

    def test_jsonl_resume_repairs_tail_and_flushes_each_completion(self):
        args = SimpleNamespace(dataset_name="mmdocir", summary_workers=2, ocr_workers=2)
        binary = page_image()
        dataset = SimpleNamespace(images=lambda ids: iter((uid, binary) for uid in ids))
        client = SimpleNamespace(close=lambda: None)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "ocr"
            with patch("retriever.prepare.make_client", return_value=(client, lambda _: "OCR")) as factory:
                prepare_stage(args, dataset, [0, 1], root, "ocr")
                self.assertEqual(len(read_page_records(target)), 2)
                path = target / "records.jsonl"
                with path.open("ab") as stream:
                    stream.write(b'{"page_uid":')
                prepare_stage(args, dataset, [0, 1, 2], root, "ocr")
                self.assertEqual(len(read_page_records(target)), 3)
                self.assertEqual(factory.call_count, 2)
            with patch("retriever.prepare.make_client") as factory:
                prepare_stage(args, dataset, [0, 1, 2], root, "ocr")
                factory.assert_not_called()
            with exclusive_output(target / ".prepare.lock"):
                with self.assertRaises(RuntimeError):
                    prepare_stage(args, dataset, [0], root, "ocr")

    def test_successful_inflight_pages_survive_a_failure_and_retry(self):
        args = SimpleNamespace(dataset_name="mmdocir", summary_workers=2, ocr_workers=2)
        binary = page_image()
        dataset = SimpleNamespace(images=lambda ids: iter((uid, binary) for uid in ids))
        client = SimpleNamespace(close=lambda: None)
        outcomes = iter([RuntimeError("page failed"), "OCR", "OCR"])
        def generate(_):
            value = next(outcomes)
            if isinstance(value, Exception):
                raise value
            return value
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("retriever.prepare.make_client", return_value=(client, generate)):
                with self.assertRaisesRegex(RuntimeError, "failed pages"):
                    prepare_stage(args, dataset, [0, 1, 2], root, "ocr")
            self.assertEqual(set(read_page_records(root / "ocr")), {1, 2})
            with patch("retriever.prepare.make_client", return_value=(client, lambda _: "retried")):
                prepare_stage(args, dataset, [0, 1, 2], root, "ocr")
            records = read_page_records(root / "ocr")
            self.assertEqual(set(records), {0, 1, 2})
            self.assertEqual(records[0]["text"], "retried")

    def test_duplicate_and_malformed_records_fail(self):
        row = {"page_uid": 0, "image_sha256": "a" * 64, "text": "text"}
        with TemporaryDirectory() as directory:
            target = Path(directory)
            path = target / "records.jsonl"
            write_jsonl(path, [row, row])
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_page_records(target)
            path.write_bytes(b"not-json\n")
            with self.assertRaisesRegex(ValueError, "Invalid"):
                read_page_records(target)

    def test_disk_write_failure_preserves_the_successful_prefix(self):
        args = SimpleNamespace(dataset_name="mmdocir", summary_workers=1, ocr_workers=1)
        binary = page_image()
        dataset = SimpleNamespace(images=lambda ids: iter((uid, binary) for uid in ids))
        client = SimpleNamespace(close=lambda: None)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("retriever.prepare.make_client", return_value=(client, lambda _: "OCR")):
                prepare_stage(args, dataset, [0], root, "ocr")
                with patch("retriever.prepare.append_jsonl", side_effect=OSError("disk full")):
                    with self.assertRaisesRegex(OSError, "disk full"):
                        prepare_stage(args, dataset, [0, 1, 2], root, "ocr")
            self.assertEqual(set(read_page_records(root / "ocr")), {0})

    def test_reading_incomplete_tail_requires_resume_recovery(self):
        with TemporaryDirectory() as directory:
            target = Path(directory)
            (target / "records.jsonl").write_bytes(b'{"page_uid":')
            with self.assertRaisesRegex(ValueError, "Incomplete final record"):
                read_page_records(target)
            self.assertEqual(read_page_records(target, recover=True), {})
            self.assertEqual((target / "records.jsonl").read_bytes(), b"")

    def test_resume_preserves_complete_record_without_final_newline(self):
        row = {"page_uid": 0, "image_sha256": "a" * 64, "text": "text"}
        with TemporaryDirectory() as directory:
            target = Path(directory)
            path = target / "records.jsonl"
            path.write_bytes(json.dumps(row).encode("utf-8"))
            self.assertEqual(read_page_records(target), {0: row})
            self.assertEqual(read_page_records(target, recover=True), {0: row})
            self.assertTrue(path.read_bytes().endswith(b"\n"))

