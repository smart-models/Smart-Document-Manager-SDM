"""Content-free CPU qualification records. Disabled in normal service."""

from contextlib import contextmanager
from contextvars import ContextVar
import json
import logging
import os
import re
import time
from pathlib import Path

_current: ContextVar[dict | None] = ContextVar("cpu_trial", default=None)


@contextmanager
def capture(directory: Path | None, key: str, route: str):
    """Use a fresh file for every verifier request, including failed attempts."""
    if directory is None or not re.fullmatch("[0-9a-f]{32}", key):
        yield
        return
    row = dict(
        id=key,
        route=route,
        pages=[],
        batches=[],
        build=os.environ.get("SDM_TEST_CPU_BUILD"),
        grid_log=directory / "grids.log",
    )
    with (directory / (key + ".jsonl")).open("x", encoding="utf-8") as file:
        token = _current.set(row)
        try:
            yield
        finally:
            _current.reset(token)
            snapshot = {k: v for k, v in row.items() if k != "grid_log"}
            file.write(json.dumps(snapshot, allow_nan=False) + "\n")


def native_log():
    """Keep only an immutable destination across the worker and SDK threads."""
    row = _current.get()
    if row is not None:
        return row["grid_log"].with_name(row["id"] + ".native")


def native_event(path, state, **fields):
    """Append private lifecycle evidence independently of the delivered page."""
    if path is None:
        return
    event = dict(
        request_id=path.stem, state=state, time_ns=time.monotonic_ns(), **fields
    )
    try:
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(event, allow_nan=False) + "\n")
    except OSError:
        logging.getLogger(__name__).warning("Could not write native CPU evidence")


def batch_context():
    """Pass only immutable trial data across the native worker boundary."""
    row = _current.get()
    if row is None:
        return 0, None
    return len(row["pages"]), row["grid_log"]


def grid_start(path):
    """Return the next byte offset in the dedicated processor log, if active."""
    if path is not None:
        try:
            return path.stat().st_size
        except OSError:
            return None


@contextmanager
def element_grid(task):
    """Sample a single element while the caller owns the shared slot."""
    row = _current.get()
    if row is None:
        yield
        return
    log = row["grid_log"]
    offset = grid_start(log)
    yield
    row["task"] = task
    row["element_offset"] = offset
    row["element_tokens"] = observed_tokens(log, offset) if offset is not None else None


def observed_tokens(path, offset):
    """Accept exactly one processor grid during a single in-flight request."""
    try:
        with path.open("rb") as stream:
            stream.seek(offset)
            pair = stream.read(256).replace(b"\r\n", b"\n")
    except OSError:
        return None
    return grid_tokens(pair)


def grid_tokens(pair):
    """Decode one complete pair of processor axes, rejecting extra output."""
    match = re.fullmatch(
        rb"image_tokens->nx = ([1-9]\d*)\nimage_tokens->ny = ([1-9]\d*)\n", pair
    )
    if match:
        return int(match[1]) * int(match[2])
    return None


def batch(stage: str, indices) -> None:
    """Track zero-based document indices, including pages never submitted."""
    row = _current.get()
    if row is not None:
        row["batches"].append(dict(stage=stage, indices=list(indices)))


def record_page(
    events, expected, checks, grids=None, blocks=None, offsets=None
) -> None:
    """Record a page after collecting the recognition futures."""
    row = _current.get()
    if row is None:
        return
    if row["route"] == "/ocr":
        grids = {"element": row.pop("element_tokens", None)}
        offsets = {"element": row.pop("element_offset", None)}
    allowed = {
        "event",
        "source",
        "kind",
        "decision",
        "original_tokens",
        "sent_tokens",
        "isolated",
        "planned_tokens",
    }
    row["pages"].append(
        dict(
            index=len(row["pages"]),
            verified_empty=not expected and not events,
            events={
                key: reason
                if reason in ("length", "stop", "skipped", "error")
                else "unknown"
                for key, reason in events.items()
            },
            expected=sorted(expected),
            grids=grids or {},
            offsets=offsets or {},
            blocks=blocks or {},
            checks=[
                {k: v for k, v in check.items() if k in allowed} for check in checks
            ],
        )
    )
