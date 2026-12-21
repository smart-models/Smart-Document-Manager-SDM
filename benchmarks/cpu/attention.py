"""Experimental grouped-query attention for the pinned native CPU trial."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch


def _split(paddle, q, k, v, mask):
    size = k.shape[1]
    if (
        tuple(q.shape) != (1, 1, 16, 128)
        or tuple(k.shape) != (1, size, 2, 128)
        or tuple(v.shape) != tuple(k.shape)
        or any(x.dtype != paddle.float32 for x in (q, k, v))
    ):
        raise ValueError("Unexpected CPU attention tensors")
    if (
        mask is None
        or tuple(mask.shape) != (1, 1, 1, size)
        or mask.dtype != paddle.float32
    ):
        raise ValueError("Expected additive FP32 decode mask")
    queries = paddle.unstack(q.reshape([2, 8, 128]).scale(1.0 / (128**0.5)), axis=0)
    keys = paddle.unstack(k.reshape([size, 2, 128]), axis=1)
    values = paddle.unstack(v.reshape([size, 2, 128]), axis=1)
    scores = paddle.stack(
        [
            paddle.matmul(a, b, transpose_y=True)
            for a, b in zip(queries, keys, strict=True)
        ]
    )
    weights = paddle.nn.functional.softmax(scores.reshape([1, 16, 1, size]) + mask)
    grouped = paddle.unstack(weights.reshape([2, 8, size]), axis=0)
    result = paddle.stack(
        [paddle.matmul(a, b) for a, b in zip(grouped, values, strict=True)]
    )
    return result.reshape([1, 1, 2048]), weights


def _wrap(paddle, layer, record):
    config = layer.config
    original = layer.attn_func
    if (
        original != layer.core_attn
        or (config.num_attention_heads, config.num_key_value_heads, layer.head_dim)
        != (16, 2, 128)
        or config.scale_qk_coeff != 1
        or config.attention_probs_dropout_prob
        or config.fuse_softmax_mask
    ):
        raise ValueError("Incompatible attention configuration")
    verified = False

    def apply(
        q, k, v, attention_mask=None, attn_mask_start_row_indices=None, seq_length=None
    ):
        nonlocal verified

        def stock():
            return original(
                q, k, v, attention_mask, attn_mask_start_row_indices, seq_length
            )

        if q.shape[1] != 1:
            return stock()
        if attn_mask_start_row_indices is not None or seq_length not in (None, 1):
            raise ValueError("Unsupported decode mask or sequence length")
        actual = _split(paddle, q, k, v, attention_mask)
        if not verified:
            for a, b in zip(actual, stock(), strict=True):
                if (
                    a.shape != b.shape
                    or not paddle.allclose(a, b, rtol=1e-4, atol=1e-5).item()
                ):
                    raise RuntimeError(
                        "CPU attention divergence on the first decode step"
                    )
            record["verified_layers"] += 1
            verified = True
        record["calls"] += 1
        return actual

    return apply


@contextmanager
def split_attention(model):
    """Replace only this model's decoder kernels and verify each on first use."""
    import paddle

    if paddle.device.get_device() != "cpu":
        raise ValueError("Expected CPU for split attention")
    record = dict(calls=0, verified_layers=0)
    with ExitStack() as stack:
        for block in model.model.layers:
            layer = block.self_attn
            stack.enter_context(
                patch.object(layer, "attn_func", _wrap(paddle, layer, record))
            )
        yield record
