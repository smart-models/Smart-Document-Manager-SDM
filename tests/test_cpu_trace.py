"""CPU qualification tests for trace."""

from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from benchmarks.cpu.protocol import complete_parse
from ocrserver.cpu_trace import GenerationTrace, generations_ok, native_reason


def test_truncated_table_is_structurally_complete_only():
    page = {"page": 1, "markdown": "| A |", "blocks": [{"type": "table"}]}
    assert complete_parse(200, {"pages": [page], "warnings": []}, 1)
    expected = {"first", "reread"}
    assert generations_ok(expected, [("reread", "stop"), ("first", "stop")])
    for reason in ("length", None, "unknown", "skipped", "error"):
        assert not generations_ok(expected, [("first", "stop"), ("reread", reason)])
    assert not generations_ok(expected, [("first", "stop")])
    assert not generations_ok(expected, [("first", "stop"), ("first", "stop")])


@pytest.mark.parametrize(
    "ids,expected",
    [
        ([1, 2, 9, 0], "stop"),
        ([1, 2, 3, 4], "length"),
        ([1], "unknown"),
        ([1, 9, 3], "unknown"),
    ],
)
def test_native_completion(ids, expected):
    assert native_reason(ids, 9, 0, 4) == expected


def test_reversed_futures_keep_original_ids():
    trace = GenerationTrace()
    f, g = Future(), Future()
    trace.expect("a")
    trace.expect("b")
    trace.observe("a", f)
    trace.observe("b", g)
    for future, reason in [(g, "stop"), (f, "length")]:
        future.set_result(
            SimpleNamespace(choices=[SimpleNamespace(finish_reason=reason)])
        )
    assert trace.finish() == {"a": "length", "b": "stop"}
    assert not trace.complete()
    assert not GenerationTrace().complete()


@pytest.mark.parametrize("outcome", ["cancel", "exception", "missing"])
def test_failed_future_never_qualifies(outcome):
    f = Future()
    trace = GenerationTrace()
    trace.expect("a")
    trace.observe("a", f)
    if outcome == "cancel":
        f.cancel()
    elif outcome == "exception":
        f.set_exception(ValueError("private content"))
    else:
        f.set_result(SimpleNamespace(choices=[]))
    assert trace.finish() == {"a": "error"}
    assert not trace.complete()


def test_duplicate_ids_rejected():
    trace = GenerationTrace()
    trace.expect("a")
    with pytest.raises(ValueError):
        trace.expect("a")
    trace.record("a", "stop")
    with pytest.raises(ValueError):
        trace.record("a", "stop")
    assert trace.complete()


def test_no_generation_is_success_only_on_verified_empty_page():
    assert not generations_ok(set(), [])
    assert generations_ok(set(), [], empty_page=True)
    assert not generations_ok({"missing"}, [], empty_page=True)


@pytest.mark.parametrize("finish_first", [False, True])
def test_one_future_cannot_cover_two_blocks(finish_first):
    trace = GenerationTrace()
    trace.expect("first")
    trace.expect("second")
    future = Future()
    future.set_result(SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop")]))
    trace.observe("first", future)
    if finish_first:
        trace.finish()
    with pytest.raises(ValueError, match="future"):
        trace.observe("second", future)
    assert not trace.complete()
