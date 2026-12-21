"""Content-free generation timing and CPU thread profile comparison."""

import re
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from math import fsum, isfinite
from statistics import median
from threading import Lock
from time import perf_counter


@contextmanager
def observe_generation(model, *, clock=perf_counter):
    """Expose a live snapshot, including unfinished work if a deadline expires.

    One model, one crop, one generation. The first step ends at the first
    output projection, before token selection. The counters for attention,
    feed-forward layers and output projection cover only subsequent steps.
    """
    lock = Lock()
    active = {}
    totals = dict(vision=0.0, attention=0.0, mlp=0.0, head=0.0)
    vision_start = first = None
    steps = 0

    def snapshot():
        with lock:
            now = clock()
            elapsed = totals.copy()
            for key, since in active.items():
                elapsed[key] += now - since
            if first is not None:
                stage = "decode"
            elif "vision" in active:
                stage = "vision"
            elif vision_start is not None:
                stage = "prefill"
            else:
                stage = "preparation"
            return dict(
                stage=stage,
                elapsed_seconds=now - start,
                preparation_seconds=(now if vision_start is None else vision_start)
                - start,
                first_step_seconds=None if first is None else first - start,
                decode_seconds=None if first is None else now - first,
                decode_steps=steps,
                **{f"{key}_seconds": value for key, value in elapsed.items()},
            )

    with ExitStack() as stack:

        def watch(layer, key):
            def before(*args):
                nonlocal vision_start
                with lock:
                    if key == "vision":
                        if vision_start is not None:
                            raise RuntimeError("Expected a single visual input")
                        vision_start = clock()
                        active[key] = vision_start
                    elif first is not None:
                        active[key] = clock()

            def after(*args):
                nonlocal first, steps
                with lock:
                    now = clock()
                    if key in active:
                        totals[key] += now - active.pop(key)
                    if key == "head":
                        if first is None:
                            first = now
                        else:
                            steps += 1

            stack.callback(layer.register_forward_pre_hook(before).remove)
            stack.callback(layer.register_forward_post_hook(after).remove)

        watch(model.visual, "vision")
        watch(model.lm_head, "head")
        for layer in model.model.layers:
            watch(layer.self_attn, "attention")
            watch(layer.mlp, "mlp")
        start = clock()
        yield snapshot


def select_profile(runs: list[dict], cases: list[str], replicas: int) -> dict:
    """Rank layout/VL profiles on one matrix with replicas numbered from one.

    The control must establish coverage even if its own OCR fails. Scores
    are sums of per-case median wall times in seconds. Lower is better.
    """
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("Expected a nonempty list of distinct cases")
    if type(replicas) is not int or replicas < 1:
        raise ValueError("Expected a positive integer replica count")

    groups = defaultdict(list)
    for row in runs:
        groups[row["profile"]].append(row)
    expected = {(case, i) for case in cases for i in range(1, replicas + 1)}
    controls = {r["profile"] for r in runs if r["profile"] == r.get("control")}
    control = controls.pop() if len(controls) == 1 else None
    matrix = groups[control][0].get("matrix") if control else None

    def mismatch(profile, rows):
        if not re.fullmatch(r"[1-9][0-9]*/[1-9][0-9]*", profile):
            return "profile"
        if any(r.get("control") != control for r in rows):
            return "control"
        if any(r.get("matrix") != matrix for r in rows):
            return "matrix"
        if len(rows) != len(expected) or any(
            type(r.get("replica")) is not int for r in rows
        ):
            return "coverage"
        if {(r.get("case"), r["replica"]) for r in rows} != expected:
            return "coverage"
        return None

    if (
        not isinstance(matrix, str)
        or not matrix.strip()
        or mismatch(control, groups[control])
    ):
        return dict(selected=None, excluded=dict.fromkeys(groups, "control"), scores={})

    def measured(row):
        for key in ("seconds", "cpu_seconds"):
            value = row.get(key)
            if type(value) not in (float, int) or not isfinite(value) or value < 0:
                return False
        peak = row.get("peak_bytes")
        return row["seconds"] > 0 and type(peak) is int and peak > 0

    excluded = {}
    scores = {}
    for profile, rows in groups.items():
        if reason := mismatch(profile, rows):
            excluded[profile] = reason
        elif any(r.get("complete") is not True for r in rows):
            excluded[profile] = "incomplete"
        elif any(r.get("quality") is not True for r in rows):
            excluded[profile] = "quality"
        elif not all(map(measured, rows)):
            excluded[profile] = "measurement"
        else:
            scores[profile] = fsum(
                median(r["seconds"] for r in rows if r["case"] == case)
                for case in cases
            )

    def rank(profile):
        return scores[profile], sum(map(int, profile.split("/"))), profile

    return dict(
        selected=min(scores, key=rank, default=None), excluded=excluded, scores=scores
    )
