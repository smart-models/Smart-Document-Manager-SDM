"""Per-call generation evidence without model text."""

from concurrent.futures import Future
from weakref import WeakValueDictionary


def generations_ok(
    expected: set[str],
    events: list[tuple[str, str | None]],
    *,
    empty_page: bool = False,
) -> bool:
    """Match all expected IDs once and require a normal end for each."""
    return (
        (bool(expected) or empty_page)
        and len(events) == len(expected)
        and {key for key, _ in events} == expected
        and all(reason == "stop" for _, reason in events)
    )


def native_reason(ids: list[int], eos: int, pad: int | None, limit: int) -> str:
    """Paddle generate returns continuation ids only. Require a real EOS."""
    if eos in ids:
        end = ids.index(eos)
        if all(token == pad for token in ids[end + 1 :]):
            return "stop"
        return "unknown"
    if len(ids) >= limit:
        return "length"
    return "unknown"


class GenerationTrace:
    """Bind futures by source ID and collect after Paddle finishes the batch."""

    def __init__(self):
        """Start an empty trace for one request."""
        self.expected: set[str] = set()
        self.pending: dict[str, Future] = {}
        self._seen: WeakValueDictionary[int, Future] = WeakValueDictionary()
        self.events: dict[str, str] = {}

    def expect(self, key: str) -> None:
        """Declare a unique generation before dispatch."""
        if key in self.expected:
            raise ValueError("Duplicate generation ID")
        self.expected.add(key)

    def _check(self, key: str) -> None:
        if key not in self.expected or key in self.pending or key in self.events:
            raise ValueError("Unexpected or duplicate generation")

    def observe(self, key: str, future: Future) -> None:
        """Bind an upstream future to its source block."""
        self._check(key)
        # A collected result must not cover a later block. Keep only a weak
        # reference so a completed trace does not retain the response body.
        if self._seen.get(id(future)) is future:
            raise ValueError("Duplicate generation future")
        self._seen[id(future)] = future
        self.pending[key] = future

    def record(self, key: str, reason: str) -> None:
        """Record the terminal status of a synchronous generation."""
        self._check(key)
        self.events[key] = reason

    def finish(self) -> dict[str, str]:
        """Collect completed results without logging content or retrying calls."""
        for key, future in self.pending.items():
            try:
                reason = future.result(timeout=0).choices[0].finish_reason
            except Exception:
                reason = "error"
            self.events[key] = (
                reason if reason in ("stop", "length", "error") else "unknown"
            )
        self.pending.clear()
        return dict(self.events)

    def complete(self) -> bool:
        """Require positive evidence of successful recognition."""
        return generations_ok(self.expected, list(self.finish().items()))
