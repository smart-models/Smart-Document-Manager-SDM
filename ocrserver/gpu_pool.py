"""Scheduling primitives for independent GPU workers in a single event loop."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, replace
from itertools import count
import math
import time


@dataclass(frozen=True)
class Report:
    """Worker status and per-engine limits from a single readiness probe."""

    ready: bool
    idle: bool
    element_slots: int = 1
    shared_slots: int = 1
    vl_lanes: int = 1


@dataclass(frozen=True)
class Worker:
    """One scheduling snapshot, indexed by the host device."""

    gpu: int
    ready: bool
    occupied: bool
    pages_per_second: float
    idle_since: float


def pick_document(nodes: list[Worker]) -> int | None:
    """Select an idle healthy worker, preferring higher measured throughput."""
    available = [w for w in nodes if w.ready and not w.occupied]
    if not available:
        return None
    return min(
        available,
        key=lambda w: (
            w.pages_per_second > 0,
            -w.pages_per_second,
            w.idle_since,
            w.gpu,
        ),
    ).gpu


def pool_health(ready: int, total: int, started: bool) -> tuple[bool, dict]:
    """Require full initial readiness, then serve at reduced capacity."""
    if total < 2 or not 0 <= ready <= total:
        raise ValueError("Invalid pool counters")
    started = started or ready == total
    return started, {
        "mode": "ocr",
        "ocr_enabled": True,
        "status": "healthy" if started and ready else "degraded",
        "vllm": "reachable" if ready else "unreachable",
    }


class DocumentPool:
    """Assign one whole document at a time per predictor in FIFO arrival order."""

    def __init__(self, devices: tuple[int, ...]):
        """Start all devices unavailable until their initial readiness reports."""
        if (
            len(set(devices)) != len(devices)
            or len(devices) < 2
            or any(type(i) is not int or i < 0 for i in devices)
        ):
            raise ValueError("Invalid GPU group")
        self._nodes = {i: Worker(i, False, False, 0, 0) for i in devices}
        self._waiters = deque()
        self._draining = set()
        # A poll and a later release can share one monotonic clock tick.
        self._events = count(1)
        self._released_at = dict.fromkeys(devices, 0)
        self._blocked_since = {}
        self._limits = dict.fromkeys(devices, Report(False, False))
        self._elements = dict.fromkeys(devices, 0)
        self._cost = dict.fromkeys(devices, 1.0)
        self._condition = asyncio.Condition()
        self._started = False

    @property
    def stats(self):
        """Report counts without exposing host identifiers."""
        return {
            "gpu_workers_total": len(self._nodes),
            "gpu_workers_ready": sum(w.ready for w in self._nodes.values()),
            "gpu_workers_busy": sum(
                w.occupied or self._elements[w.gpu] > 0 or w.gpu in self._blocked_since
                for w in self._nodes.values()
            ),
        }

    @property
    def available(self):
        """Keep busy workers healthy while admitting bounded waiters."""
        return self._started and any(w.ready for w in self._nodes.values())

    @property
    def health(self):
        """Expose the existing public health vocabulary."""
        return pool_health(
            self.stats["gpu_workers_ready"], len(self._nodes), self._started
        )[1]

    def begin_probe(self) -> int:
        """Order a probe against releases before awaiting the worker responses."""
        return next(self._events)

    async def report(self, gpu: int, ready: bool, *, idle: bool = True):
        """Apply one observation for an individual device."""
        await self.update({gpu: Report(ready, idle)}, probe_id=self.begin_probe())

    async def update(self, snapshot: dict[int, Report], *, probe_id: int):
        """Publish a complete poll atomically and ignore pre-cancellation probes."""
        async with self._condition:
            for gpu, report in snapshot.items():
                ready, idle = report.ready, report.idle
                node = self._nodes[gpu]
                if (
                    ready
                    and not idle
                    and not node.occupied
                    and not self._elements[gpu]
                    and probe_id > self._released_at[gpu]
                ):
                    # The coordinator may have restarted while this worker was
                    # still serving a previous generation. Wait for a fresh idle.
                    self._blocked_since.setdefault(gpu, probe_id)
                    self._nodes[gpu] = replace(node, ready=False)
                if gpu in self._blocked_since:
                    if not (idle and ready and probe_id > self._blocked_since[gpu]):
                        continue
                    del self._blocked_since[gpu]
                    if gpu in self._draining:
                        self._draining.remove(gpu)
                        node = replace(
                            node, occupied=False, idle_since=time.monotonic()
                        )
                self._nodes[gpu] = replace(node, ready=ready)
                self._limits[gpu] = report
            self._started = self._started or all(w.ready for w in self._nodes.values())
            self._condition.notify_all()

    async def acquire_element(self) -> int:
        """Reserve a healthy engine with space and the least estimated waiting."""
        async with self._condition:
            while self.available:
                eligible = [
                    i
                    for i, w in self._nodes.items()
                    if w.ready and self._elements[i] < self._limits[i].element_slots
                ]
                if eligible:

                    def wait_cost(i):
                        cap = self._limits[i]
                        load = self._elements[i]
                        if self._nodes[i].occupied:
                            load += cap.vl_lanes
                        cost = (load + 1) * self._cost[i] / cap.element_slots
                        return (load >= cap.shared_slots, cost, load, i)

                    gpu = min(eligible, key=wait_cost)
                    self._elements[gpu] += 1
                    return gpu
                await self._condition.wait()
            raise RuntimeError("No GPU workers ready")

    async def release_element(self, gpu: int, seconds: float, *, uncertain: bool):
        """Quarantine an uncertain POST without losing an active document lease."""
        async with self._condition:
            self._elements[gpu] -= 1
            self._released_at[gpu] = next(self._events)
            if uncertain:
                self._blocked_since[gpu] = self._released_at[gpu]
                self._nodes[gpu] = replace(self._nodes[gpu], ready=False)
            else:
                self._cost[gpu] = 0.75 * self._cost[gpu] + 0.25 * seconds
            self._condition.notify_all()

    async def acquire(self) -> int:
        """Reserve atomically. The caller supplies its remaining deadline."""
        ticket = object()
        async with self._condition:
            self._waiters.append(ticket)
            try:
                while self.available:
                    # Prefer an engine where layout can immediately feed VL.
                    # If all are full the worker can still overlap layout.
                    candidates = [
                        w for w in self._nodes.values() if w.ready and not w.occupied
                    ]
                    spare = [
                        w
                        for w in candidates
                        if self._elements[w.gpu] < self._limits[w.gpu].shared_slots
                    ]
                    gpu = pick_document(spare or candidates)
                    if self._waiters[0] is ticket and gpu is not None:
                        self._nodes[gpu] = replace(self._nodes[gpu], occupied=True)
                        return gpu
                    await self._condition.wait()
                raise RuntimeError("No GPU workers ready")
            finally:
                self._waiters.remove(ticket)
                self._condition.notify_all()

    async def release(
        self, gpu: int, *, draining: bool = False, pages: int = 0, seconds: float = 0
    ):
        """Update measured rate on success or quarantine uncertain completion."""
        async with self._condition:
            node = self._nodes[gpu]
            if not node.occupied or gpu in self._draining:
                raise RuntimeError("GPU was not reserved")
            self._released_at[gpu] = next(self._events)
            rate = node.pages_per_second
            if draining:
                self._draining.add(gpu)
                self._blocked_since[gpu] = self._released_at[gpu]
            elif pages > 0 and seconds > 0 and math.isfinite(seconds):
                observed = pages / seconds
                rate = 0.75 * rate + 0.25 * observed if rate else observed
            self._nodes[gpu] = replace(
                node,
                occupied=draining,
                ready=node.ready and not draining,
                idle_since=time.monotonic(),
                pages_per_second=rate,
            )
            self._condition.notify_all()
