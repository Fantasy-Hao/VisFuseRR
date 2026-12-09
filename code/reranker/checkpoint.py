"""Append-only Listwise checkpoint with batched writes and recovery."""

import json
import os


class Checkpoint:
    def __init__(self, stream, batch_size):
        self.stream = stream
        self.batch_size = batch_size
        self.pending = []
        self.needs_sync = False
        self.results = {}
        self.saved = set()

        self.load()

    def load(self):
        stream = self.stream
        stream.seek(0)
        for number, line in enumerate(stream, 1):
            if not line.endswith(b"\n"):
                stream.truncate(stream.tell() - len(line))
                self.needs_sync = True
                self.flush()
                print(f"Discarded an incomplete final record in {stream.name}", flush=True)
                break
            try:
                row = json.loads(line)
                key, qid = row["request_key"], row["qid"]
                if not isinstance(key, str) or type(qid) is not int or not isinstance(row.get("ranking"), list):
                    raise ValueError("Expected a request key, query ID and ranking")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid checkpoint record {number} in {stream.name}") from error
            if "api_error" not in row:
                del row["request_key"], row["qid"]
                self.results[key] = row
                self.saved.add((key, qid))
        stream.seek(0, os.SEEK_END)

    def get(self, key):
        return self.results.get(key)

    def save(self, key, result):
        qid = result["qid"]
        success = "api_error" not in result
        if success and (key, qid) in self.saved:
            return
        row = {**result, "request_key": key}
        self.pending.append((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
        if success:
            self.results[key] = {field: value for field, value in result.items() if field != "qid"}
            self.saved.add((key, qid))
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
