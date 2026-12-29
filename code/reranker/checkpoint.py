"""Append-only Listwise checkpoint with batched writes and recovery."""

import json
import os


class Checkpoint:
    def __init__(self, stream, batch_size, settings):
        self.stream = stream
        self.batch_size = batch_size
        self.pending = []
        self.needs_sync = False
        self.results = {}
        self.settings = settings

        self.load()

    def load(self):
        stream = self.stream
        stream.seek(0)
        for line in stream:
            if not line.endswith(b"\n"):
                stream.truncate(stream.tell() - len(line))
                self.needs_sync = True
                self.flush()
                break
            try:
                row = json.loads(line)
            except ValueError as error:
                raise ValueError from error
            if not isinstance(row, dict):
                raise ValueError
            if row.get("settings") != self.settings:
                continue
            qid, pages = row.get("qid"), row.get("candidate_page_uids")
            if (
                type(qid) is not int or qid < 0
                or not isinstance(pages, list) or not pages
                or any(type(uid) is not int or uid < 0 for uid in pages)
                or not isinstance(row.get("ranking"), list)
            ):
                raise ValueError
            if "api_error" not in row:
                del row["qid"], row["candidate_page_uids"], row["settings"]
                self.results[qid, tuple(pages)] = row
        stream.seek(0, os.SEEK_END)

    def get(self, qid, pages):
        return self.results.get((qid, tuple(pages)))

    def save(self, pages, result):
        key = result["qid"], tuple(pages)
        success = "api_error" not in result
        if success and key in self.results:
            return
        row = {**result, "candidate_page_uids": pages, "settings": self.settings}
        self.pending.append((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
        if success:
            self.results[key] = {field: value for field, value in result.items() if field != "qid"}
        if len(self.pending) == self.batch_size:
            self.flush()

    def flush(self):
        if self.pending:
            self.stream.write(b"".join(self.pending))
            self.pending.clear()
            self.needs_sync = True
        if self.needs_sync:
            self.stream.flush()
            os.fsync(self.stream.fileno())
            self.needs_sync = False
