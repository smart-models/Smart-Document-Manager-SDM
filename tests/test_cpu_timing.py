"""Native timeout diagnostics must remain available inside generate()."""

from types import SimpleNamespace

import pytest

from benchmarks.cpu import timing
from benchmarks.cpu.timing import observe_generation


class Layer:
    """Run registered callbacks around simulated layer work."""

    def __init__(self):
        self.pre = []
        self.post = []

    def register_forward_pre_hook(self, callback):
        self.pre.append(callback)
        return SimpleNamespace(remove=lambda: self.pre.remove(callback))

    def register_forward_post_hook(self, callback):
        self.post.append(callback)
        return SimpleNamespace(remove=lambda: self.post.remove(callback))

    def __call__(self, work):
        for callback in self.pre:
            callback(self, ("private",))
        work()
        for callback in self.post:
            callback(self, (), "private")


def test_timeout_separates_vision_first_projection_and_later_steps():
    now = [0]

    def advance(n):
        now[0] += n

    layer = SimpleNamespace(self_attn=Layer(), mlp=Layer())
    model = SimpleNamespace(visual=Layer(), model=Layer(), lm_head=Layer())
    model.model.layers = [layer]
    with (
        pytest.raises(TimeoutError),
        observe_generation(model, clock=lambda: now[0]) as snapshot,
    ):
        advance(2)
        assert snapshot()["stage"] == "preparation"
        model.visual(lambda: advance(10))
        model.model(lambda: advance(3))
        model.lm_head(lambda: advance(1))
        assert snapshot()["decode_steps"] == 0
        model.model(lambda: layer.self_attn(lambda: advance(4)))
        model.lm_head(lambda: advance(1))

        def stall():
            advance(2)
            result = snapshot()
            assert result["stage"] == "decode"
            assert result["first_step_seconds"] == 16
            assert result["vision_seconds"] == 10
            assert result["preparation_seconds"] == 2
            assert result["decode_seconds"] == 7
            assert result["decode_steps"] == 1
            assert result["attention_seconds"] == 4
            assert result["mlp_seconds"] == 2
            assert result["head_seconds"] == 1
            assert "private" not in repr(result)
            raise TimeoutError

        layer.mlp(stall)
    for item in (model.model, model.lm_head, model.visual, layer.self_attn, layer.mlp):
        assert not item.pre and not item.post


def test_timeout_during_vision_does_not_invent_first_step():
    now = [0]
    model = SimpleNamespace(
        visual=Layer(), model=SimpleNamespace(layers=[]), lm_head=Layer()
    )
    with observe_generation(model, clock=lambda: now[0]) as snapshot:

        def running():
            now[0] = 10
            row = snapshot()
            assert row["stage"] == "vision" and row["vision_seconds"] == 10
            assert row["first_step_seconds"] is None
            assert row["decode_seconds"] is None

        model.visual(running)
        assert snapshot()["stage"] == "prefill"


def test_second_image_rejected_and_hooks_can_be_reused():
    model = SimpleNamespace(
        visual=Layer(), model=SimpleNamespace(layers=[]), lm_head=Layer()
    )
    with (
        pytest.raises(RuntimeError, match="single visual input"),
        observe_generation(model),
    ):
        model.visual(lambda: None)
        model.visual(lambda: None)
    with observe_generation(model) as snapshot:
        model.visual(lambda: None)
        assert snapshot()["stage"] == "prefill"
    assert not model.visual.pre and not model.visual.post


def test_partial_hook_registration_is_rolled_back():
    model = SimpleNamespace(
        visual=Layer(), model=SimpleNamespace(layers=[object()]), lm_head=Layer()
    )
    with pytest.raises(AttributeError, match="self_attn"), observe_generation(model):
        pytest.fail("The incompatible layer was ignored")
    for item in (model.visual, model.lm_head):
        assert not item.pre and not item.post


def _runs(profile, times=(1, 1, 1), control="2/8"):
    return [
        dict(
            profile=profile,
            control=control,
            matrix="digest",
            case=case,
            replica=i,
            seconds=seconds * scale,
            complete=True,
            quality=True,
            cpu_seconds=1.2,
            peak_bytes=135,
        )
        for case, scale in (("page00", 1), ("page02", 2))
        for i, seconds in enumerate(times, 1)
    ]


def test_select_profile_requires_homogeneous_complete_runs():
    timeout = _runs("4/8")
    timeout[0]["complete"] = False
    duplicate = _runs("8/8")
    duplicate[-1] = duplicate[-2]
    runs = _runs("2/8", (2, 2, 2)) + _runs("1/8", (2, 100, 2)) + timeout + duplicate
    result = timing.select_profile(runs, ["page00", "page02"], 3)
    assert result["selected"] == "1/8"
    assert result["scores"] == {"2/8": 6, "1/8": 6}
    assert result["excluded"] == {"4/8": "incomplete", "8/8": "coverage"}


@pytest.mark.parametrize(
    "change",
    [
        {"matrix": "other"},
        {"control": "1/8"},
        {"case": "page09"},
        {"replica": True},
        {"quality": "false"},
        {"seconds": 0},
        {"seconds": float("nan")},
        {"cpu_seconds": float("inf")},
        {"peak_bytes": None},
    ],
)
def test_bad_row_excludes_entire_profile(change):
    runs = _runs("4/8") + _runs("2/8", (2, 2, 2))
    runs[0].update(change)
    result = timing.select_profile(runs, ["page00", "page02"], 3)
    assert result["selected"] == "2/8"
    assert "4/8" in result["excluded"]
    assert "4/8" not in result["scores"]


def test_vl_stage_requires_unambiguous_control_coverage():
    cases = ["page00", "page02"]
    candidate = _runs("4/6", (3, 3, 3), "4/8")
    control = _runs("4/8", control="4/8")
    mixed = [dict(control[0], matrix="other"), *control[1:]]
    for bad_control in ([], control[:-1], mixed, control + _runs("2/8")):
        result = timing.select_profile(candidate + bad_control, cases, 3)
        assert result["selected"] is None
        assert "4/6" in result["excluded"]
    control[0]["quality"] = False
    assert timing.select_profile(candidate + control, cases, 3)["selected"] == "4/6"
    candidate[-1]["complete"] = False
    assert timing.select_profile(candidate + control, cases, 3)["selected"] is None


def test_invalid_profile_cannot_beat_faster_valid_profile():
    runs = _runs("2/8", (4, 4, 4)) + _runs("4/8", (2, 2, 2)) + _runs("0/8")
    result = timing.select_profile(runs, ["page00", "page02"], 3)
    assert result["selected"] == "4/8"
    assert "0/8" in result["excluded"]


@pytest.mark.parametrize("matrix", [None, " ", True])
def test_missing_matrix_identity_blocks_selection(matrix):
    runs = [dict(row, matrix=matrix) for row in _runs("2/8")]
    assert timing.select_profile(runs, ["page00", "page02"], 3)["selected"] is None


@pytest.mark.parametrize("cases, replicas", [([], 3), (["a", "a"], 3), (["a"], True)])
def test_invalid_experimental_design_is_rejected(cases, replicas):
    with pytest.raises(ValueError):
        timing.select_profile([], cases, replicas)
