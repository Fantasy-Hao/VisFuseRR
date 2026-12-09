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
