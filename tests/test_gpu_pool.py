"""Scheduling and readiness without native inference."""

import asyncio
import time

import pytest

from ocrserver.gpu_pool import Report


def test_dispatch_distinct_devices():
    from dataclasses import replace
    from ocrserver.gpu_pool import Worker, pick_document

    a = Worker(0, True, False, 0.4, 1)
    b = Worker(2, True, False, 1.1, 2)
    assert pick_document([a, b]) == 2
    assert pick_document([a, replace(b, occupied=True)]) == 0
    assert pick_document([a, replace(b, ready=False)]) == 0
    assert pick_document([replace(a, occupied=True), replace(b, ready=False)]) is None


def test_pool_start_loss_and_recovery():
    from ocrserver.gpu_pool import pool_health

    started, statuses = False, []
    for ready in (1, 2, 1, 0, 1):
        started, health = pool_health(ready, 2, started)
        statuses.append(health["status"])
    assert statuses == ["degraded", "healthy", "healthy", "degraded", "healthy"]


async def test_fifo_and_drain():
    from ocrserver.gpu_pool import DocumentPool

    pool = DocumentPool((0, 2))
    await pool.report(0, True)
    assert not pool.available
    await pool.report(2, True)
    first, second = await asyncio.gather(pool.acquire(), pool.acquire())
    assert {first, second} == {0, 2}
    assert pool.stats["gpu_workers_busy"] == 2
    waits = [asyncio.create_task(pool.acquire()) for _ in range(3)]
    await asyncio.sleep(0)
    waits[0].cancel()
    with pytest.raises(asyncio.CancelledError):
        await waits[0]
    await pool.release(first, draining=True)
    assert pool.stats["gpu_workers_ready"] == 1
    assert not any(t.done() for t in waits[1:])
    await pool.release(second)
    assert await asyncio.wait_for(waits[1], 1) == second
    await pool.report(first, True, idle=True)
    assert await asyncio.wait_for(waits[2], 1) == first
    await pool.report(first, False)
    await pool.report(second, False)
    assert not pool.available
    with pytest.raises(RuntimeError):
        await pool.acquire()


async def test_boot_with_foreign_attempt_and_uncertain_element(monkeypatch):
    from ocrserver.gpu_pool import DocumentPool

    monkeypatch.setattr(time, "monotonic", lambda: 10.0)
    pool = DocumentPool((0, 2))
    await pool.update(
        {0: Report(True, False), 2: Report(True, True)}, probe_id=pool.begin_probe()
    )
    assert pool.stats["gpu_workers_busy"] == 1
    assert not pool.available
    await pool.report(0, True, idle=True)
    assert pool.available
    gpu = await pool.acquire_element()
    before = pool.begin_probe()
    await pool.release_element(gpu, 0.2, uncertain=True)
    await pool.update({gpu: Report(True, True)}, probe_id=before)
    assert pool.stats["gpu_workers_busy"] == 1
    await pool.report(gpu, True, idle=True)
    assert pool.stats["gpu_workers_busy"] == 0


async def test_busy_probe_from_before_release_cannot_quarantine_idle_worker(
    monkeypatch,
):
    from ocrserver.gpu_pool import DocumentPool

    monkeypatch.setattr(time, "monotonic", lambda: 10.0)
    pool = DocumentPool((0, 2))
    await pool.update(
        {0: Report(True, True), 2: Report(True, True)}, probe_id=pool.begin_probe()
    )
    d = await pool.acquire()
    e = await pool.acquire_element()
    assert d != e
    observed = pool.begin_probe()
    await pool.release(d)
    await pool.release_element(e, 0.1, uncertain=False)
    await pool.update(
        {0: Report(True, False), 2: Report(True, False)}, probe_id=observed
    )
    assert pool.available and pool.stats["gpu_workers_busy"] == 0
    await pool.report(d, True, idle=False)
    assert pool.stats["gpu_workers_busy"] == 1


async def test_only_a_new_idle_poll_can_end_document_drain_on_same_tick(monkeypatch):
    from ocrserver.gpu_pool import DocumentPool

    monkeypatch.setattr(time, "monotonic", lambda: 10.0)
    pool = DocumentPool((0, 2))
    for gpu in (0, 2):
        await pool.report(gpu, True)
    gpu = await pool.acquire()
    before = pool.begin_probe()
    await pool.release(gpu, draining=True)
    await pool.update({gpu: Report(True, True)}, probe_id=before)
    assert pool.stats["gpu_workers_ready"] == 1
    await pool.update({gpu: Report(True, True)}, probe_id=pool.begin_probe())
    assert pool.stats["gpu_workers_ready"] == 2


@pytest.mark.parametrize("first", ["element", "document"])
async def test_free_engine_beats_one_with_its_only_shared_slot_taken(first):
    from ocrserver.gpu_pool import DocumentPool

    pool = DocumentPool((0, 2))
    for gpu in (0, 2):
        await pool.report(gpu, True)
    for _ in range(5):
        fast = await pool.acquire_element()
        await pool.release_element(fast, 0.001, uncertain=False)
    if first == "element":
        element = await pool.acquire_element()
        document = await pool.acquire()
    else:
        document = await pool.acquire()
        element = await pool.acquire_element()
    assert document != element
    assert pool.stats["gpu_workers_busy"] == 2
