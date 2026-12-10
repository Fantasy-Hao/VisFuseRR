"""JSON files, atomic writes and interprocess output locks."""

import errno
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


def read_record(path):
    try:
        with path.open(encoding="utf-8") as stream:
            record = json.load(stream)
    except FileNotFoundError:
        return {}
    if not isinstance(record, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return record


def iter_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON at {path}:{number}: {error.msg}") from error


def read_jsonl(path):
    return list(iter_jsonl(path))


def read_page_records(directory, *, recover=False):
    """Read page JSONL. The caller holds the output lock when recovering a torn tail."""
    path = directory / "records.jsonl"
    if not path.exists():
        return {}
    records = {}
    mode = "r+b" if recover else "rb"
    with path.open(mode) as stream:
        number = 0
        while True:
            position = stream.tell()
            line = stream.readline()
            if not line:
                break
            number += 1
            try:
                record = json.loads(line.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                if not line.endswith(b"\n"):
                    if not recover:
                        raise ValueError(f"Incomplete final record in {path}:{number}") from error
                    stream.truncate(position)
                    stream.flush()
                    os.fsync(stream.fileno())
                    print(f"Discarded incomplete final record in {path}", flush=True)
                    break
                raise ValueError(f"Invalid page record at {path}:{number}: {error}") from error
            try:
                if not isinstance(record, dict):
                    raise ValueError("Expected a JSON object")
                uid = record["page_uid"]
                digest = record["image_sha256"]
                if (
                    set(record) != {"page_uid", "image_sha256", "text"}
                    or type(uid) is not int or uid < 0
                    or not isinstance(digest, str) or len(digest) != 64
                    or any(character not in "0123456789abcdef" for character in digest)
                    or not isinstance(record["text"], str)
                ):
                    raise ValueError("Expected page_uid, SHA-256 and text")
                if uid in records:
                    raise ValueError(f"Duplicate page_uid {uid}")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid page record at {path}:{number}: {error}") from error
            records[uid] = record
            if recover and not line.endswith(b"\n"):
                stream.write(b"\n")
                stream.flush()
                os.fsync(stream.fileno())
    return records


def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        write_json_line(stream, record)
        stream.flush()
        os.fsync(stream.fileno())


@contextmanager
def atomic_output(path, mode="w", **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode=mode, dir=path.parent, delete=False, **kwargs)
    pending = Path(stream.name)
    try:
        with stream:
            yield stream
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


@contextmanager
def exclusive_output(path):
    """Keep the same lock file across runs so waiting processes share one inode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt

                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise RuntimeError(f"Another process is already writing to {path.parent}") from error
            raise
        yield


def write_json_line(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_json(path, value):
    with atomic_output(path, encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_jsonl(path, rows):
    with atomic_output(path, encoding="utf-8") as stream:
        for row in rows:
            write_json_line(stream, row)
