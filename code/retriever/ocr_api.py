"""PaddleOCR-VL-1.8 document jobs on Baidu AI Studio."""

import json
from io import BytesIO
from time import monotonic, sleep
from urllib.parse import quote, urlsplit

import httpx
from PIL import Image

from common.files import read_record, write_json

JOBS_URL = "https://paddleocr.aistudio-app.com/api/v2/ocr/jobs"
API_MODEL = "PaddleOCR-VL-1.8"
OPTIONS = {
    "useDocOrientationClassify": False,
    "useDocUnwarping": False,
    "useChartRecognition": True,
}
RETRYABLE_POLL_STATUS = {408, 429, 500, 502, 503, 504}


def page_upload(uid, binary):
    with Image.open(BytesIO(binary)) as image:
        if image.format == "JPEG":
            return f"{uid}.jpg", binary, "image/jpeg"
        if image.format != "PNG":
            with BytesIO() as output:
                image.convert("RGB").save(output, format="PNG")
                binary = output.getvalue()
    return f"{uid}.png", binary, "image/png"


def job_data(response):
    response.raise_for_status()
    payload = response.json()
    if payload.get("code") != 0 or not isinstance(payload.get("data"), dict):
        raise ValueError(f"AI Studio job API returned error code {payload.get('code')}")
    return payload["data"]


def remote_markdown(client, page, job_path, *, timeout):
    uid, binary, digest = page
    metadata = {"image_sha256": digest, "model": API_MODEL, "options": OPTIONS}
    saved = read_record(job_path)
    job_id = saved.get("job_id") if all(saved.get(key) == value for key, value in metadata.items()) else None
    if not job_id:
        data = {"model": API_MODEL, "optionalPayload": json.dumps(OPTIONS)}
        files = {"file": page_upload(uid, binary)}
        for delay in (4, 12, 30, None):
            response = client.post(JOBS_URL, data=data, files=files)
            if response.status_code != 429 or delay is None:
                break
            sleep(delay)
        job_id = str(job_data(response)["jobId"])
        write_json(job_path, {**metadata, "job_id": job_id})

    job_url = f"{JOBS_URL}/{quote(job_id, safe='')}"
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        try:
            response = client.get(job_url)
        except httpx.TransportError:
            sleep(4)
            continue
        if response.status_code in RETRYABLE_POLL_STATUS:
            sleep(4)
            continue
        data = job_data(response)
        state = data["state"]
        if state == "done":
            return result_markdown(data["resultUrl"]["jsonUrl"])
        if state == "failed":
            job_path.unlink(missing_ok=True)
            raise RuntimeError(f"AI Studio OCR job {job_id} failed")
        if state not in {"pending", "running"}:
            raise ValueError("Unexpected AI Studio OCR job state")
        sleep(4)
    raise TimeoutError(f"AI Studio OCR job {job_id} exceeded {timeout} seconds")


def result_markdown(url):
    target = urlsplit(url)
    if target.scheme != "https" or not target.hostname or target.username or target.password:
        raise ValueError("AI Studio OCR returned an invalid HTTPS download URL")
    # Signed download requests use a separate client and no API authorization.
    try:
        with httpx.stream("GET", url, timeout=45) as response:
            response.raise_for_status()
            pages = [
                page["markdown"]["text"]
                for line in response.iter_lines() if line.strip()
                for page in json.loads(line)["result"]["layoutParsingResults"]
            ]
    except httpx.HTTPError:
        raise RuntimeError("Could not download the AI Studio OCR result") from None
    if len(pages) != 1 or not isinstance(pages[0], str):
        raise ValueError("AI Studio OCR did not return Markdown for exactly one page")
    return pages[0].strip()
