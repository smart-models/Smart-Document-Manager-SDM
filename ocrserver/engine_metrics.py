"""Allowlisted vLLM counters shared by the host benchmark and GPU workers."""

import hashlib
import math

VLLM_METRICS = {
    "vllm:num_preemptions_total",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:request_success_total",
    "vllm:time_to_first_token_seconds_count",
    "vllm:time_to_first_token_seconds_sum",
    "vllm:e2e_request_latency_seconds_count",
    "vllm:e2e_request_latency_seconds_sum",
    "vllm:request_queue_time_seconds_sum",
    "vllm:request_inference_time_seconds_sum",
}


def parse_vllm_metrics(text: str) -> dict[str, float]:
    """Aggregate selected Prometheus samples across labels."""
    values: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#") or " " not in line:
            continue
        sample, raw_value = line.rsplit(None, 1)
        name = sample.split("{", 1)[0]
        if name not in VLLM_METRICS:
            continue
        try:
            values[name] = values.get(name, 0.0) + float(raw_value)
        except ValueError:
            continue
    return valid_counters(values)


def valid_counters(value: object) -> dict[str, float]:
    """Accept only named, finite model counters without labels or metadata."""
    if not isinstance(value, dict):
        return {}
    return {
        key: number
        for key, number in value.items()
        if key in VLLM_METRICS
        and type(number) in (float, int)
        and 0 <= number < math.inf
    }


def selection_digest(uuids) -> str:
    """Match ordered devices without sending hardware IDs to API callers."""
    return hashlib.sha256(",".join(uuids).encode("ascii")).hexdigest()
