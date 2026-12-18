"""Exercise the opt-in single-query path without loading Paddle or a model."""

from types import SimpleNamespace
import sys

import numpy as np
import pytest

from benchmarks.cpu.attention import split_attention


class Tensor(np.ndarray):
    """Subset of Paddle tensors used by the CPU experiment."""

    def scale(self, factor):
        return self * factor


def _matmul(x, y, transpose_y=False):
    return (x @ (y.T if transpose_y else y)).view(Tensor)


def _softmax(x):
    y = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return (y / y.sum(axis=-1, keepdims=True)).view(Tensor)


@pytest.fixture
def model(monkeypatch):
    paddle = SimpleNamespace(
        matmul=_matmul,
        stack=lambda xs: np.stack(xs).view(Tensor),
        unstack=lambda x, axis: list(np.moveaxis(x, axis, 0)),
        nn=SimpleNamespace(functional=SimpleNamespace(softmax=_softmax)),
        float32=np.float32,
        allclose=lambda x, y, **kw: np.array(np.allclose(x, y, **kw)),
        device=SimpleNamespace(get_device=lambda: "cpu"),
    )
    monkeypatch.setitem(sys.modules, "paddle", paddle)

    def stock(q, k, v, mask, *args):
        if q.shape[1] > 1:
            return "original"
        key, value = (np.repeat(x, 8, axis=2).transpose(0, 2, 1, 3) for x in (k, v))
        w = _softmax(
            q.transpose(0, 2, 1, 3) @ key.swapaxes(2, 3) / np.sqrt(128.0) + mask
        )
        return (w @ value).reshape(1, 1, -1), w

    config = SimpleNamespace(
        num_attention_heads=16,
        num_key_value_heads=2,
        scale_qk_coeff=1.0,
        attention_probs_dropout_prob=0,
        fuse_softmax_mask=False,
    )
    layer = SimpleNamespace(
        config=config, head_dim=128, attn_func=stock, core_attn=stock
    )
    return SimpleNamespace(
        model=SimpleNamespace(layers=[SimpleNamespace(self_attn=layer)])
    )


def _args():
    rng = np.random.default_rng(42)
    q, k, v = [
        rng.normal(size=s).astype("float32").view(Tensor)
        for s in ((1, 1, 16, 128), (1, 7, 2, 128), (1, 7, 2, 128))
    ]
    mask = np.zeros((1, 1, 1, 7), dtype="float32").view(Tensor)
    mask[..., 1] = -1e4
    return q, k, v, mask


def test_split_matches_stock_and_ignores_prefill(model):
    layer = model.model.layers[0].self_attn
    q, k, v, mask = _args()
    expected = layer.core_attn(q, k, v, mask)
    with split_attention(model) as record:
        assert layer.attn_func(np.repeat(q, 2, axis=1), k, v, mask) == "original"
        for _ in range(2):
            out, weights = layer.attn_func(q, k, v, mask, None, 1)
            assert np.all(weights[..., 1] == 0)
            for x, y in zip((out, weights), expected, strict=True):
                np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-5)
        assert record == {"calls": 2, "verified_layers": 1}
    assert layer.attn_func is layer.core_attn


def test_split_rejects_bad_mask_and_restores(model):
    layer = model.model.layers[0].self_attn
    with pytest.raises(ValueError, match="mask"), split_attention(model):
        layer.attn_func(*_args()[:3], None)
    assert layer.attn_func is layer.core_attn


def test_split_rolls_back_on_invalid_layer(model):
    layer = model.model.layers[0].self_attn
    other = SimpleNamespace(**vars(layer))
    other.head_dim = 64
    model.model.layers.append(SimpleNamespace(self_attn=other))
    with pytest.raises(ValueError, match="attention"), split_attention(model):
        pytest.fail("Unsupported config")
    assert layer.attn_func is layer.core_attn


def test_split_rejects_divergent_output(model):
    layer = model.model.layers[0].self_attn
    stock = layer.attn_func

    def changed(*args):
        out, w = stock(*args)
        return out + 1, w

    layer.attn_func = layer.core_attn = changed
    with pytest.raises(RuntimeError, match="divergence"), split_attention(model):
        layer.attn_func(*_args())
    assert layer.attn_func is changed


def test_prefill_only_does_not_claim_decode_coverage(model):
    q, k, v, mask = _args()
    with split_attention(model) as record:
        layer = model.model.layers[0].self_attn
        layer.attn_func(np.repeat(q, 3, axis=1), k, v, mask)
    assert record == {"calls": 0, "verified_layers": 0}


def test_reject_remote_flag_before_network_access(monkeypatch, capsys):
    from benchmarks.cpu.trial import SERVER, main

    monkeypatch.setattr(
        sys,
        "argv",
        ["trial", "--engine", "llama", "--url", SERVER, "--split-attention"],
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "--split-attention requires native" in capsys.readouterr().err
