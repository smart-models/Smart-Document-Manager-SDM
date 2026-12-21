"""Check source association before PaddleX discards the finish reason."""

from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.cpu.probe import Probe
from benchmarks.cpu.trial import run_case


@pytest.mark.parametrize(
    "engine,initial,decode",
    [("llama", 8, 2), ("native", None, 2), ("native", 8, 0), ("native", 4, 5)],
)
def test_invalid_decode_budget(engine, initial, decode):
    with pytest.raises(ValueError, match="Decode threads"):
        Probe(engine, native_threads=initial, decode_threads=decode)


def test_element_evaluation_receives_clean_text_without_storing_it():
    from pathlib import Path

    client = SimpleNamespace(create_chat_completion=None)

    def predict(*args, **kwargs):
        return [{"result": "<|TEXT_START|>sample-value<|TEXT_END|>"}]

    core = SimpleNamespace(
        vl_rec_model=SimpleNamespace(genai_client=client, predict=predict),
        _paddleocr_vl_run_vl_recognition_batches=None,
    )
    pipeline = SimpleNamespace(paddlex_pipeline=SimpleNamespace(_pipeline=core))
    data = Path("calibration/plain_text.png").read_bytes()
    observed = []
    result = run_case(
        pipeline,
        data,
        "ocr",
        "llama",
        4096,
        250,
        "off",
        evaluate_element=observed.append,
    )
    assert observed == ["sample-value"]
    assert "sample-value" not in str(result)
    assert not result["generation_complete"]


@pytest.mark.parametrize("fail", [False, True])
def test_decode_threads_apply_only_after_first_step_and_restore(fail):
    from benchmarks.cpu.probe import decode_scope

    callbacks = []

    def install(fn):
        callbacks.append(fn)
        return SimpleNamespace(remove=lambda: callbacks.remove(fn))

    class Pools:
        mkl = omp = 8

        def MKL_Set_Num_Threads_Local(self, count):
            old, self.mkl = self.mkl, count
            return old

        def MKL_Get_Max_Threads(self):
            return self.mkl

        def omp_set_num_threads(self, count):
            self.omp = count

        def omp_get_max_threads(self):
            return self.omp

    pools = Pools()
    model = SimpleNamespace(lm_head=SimpleNamespace(register_forward_post_hook=install))
    observation = {}

    def generate():
        with decode_scope(model, pools, pools, 2, observation):
            assert (pools.mkl, pools.omp) == (8, 8)
            for _ in range(3):
                callbacks[0](None, (), None)
                assert (pools.mkl, pools.omp) == (2, 2)
            if fail:
                raise ValueError("cancelled")

    if fail:
        with pytest.raises(ValueError, match="cancelled"):
            generate()
    else:
        generate()
    assert (pools.mkl, pools.omp) == (8, 8)
    assert callbacks == []
    assert observation["decode_threads"] == 2
    assert observation["decode_steps"] == 2
    assert observation["decode_seconds"] >= 0


def test_decode_scope_requires_a_real_first_step():
    from benchmarks.cpu.probe import decode_scope

    head = SimpleNamespace(
        register_forward_post_hook=lambda fn: SimpleNamespace(remove=lambda: None)
    )
    with pytest.raises(RuntimeError, match="first step"):
        with decode_scope(SimpleNamespace(lm_head=head), None, None, 2, {}):
            pass


@pytest.mark.parametrize("requested", [None, 8])
def test_native_threads_scope_is_restored_on_generation_failure(monkeypatch, requested):
    from benchmarks.cpu import probe as module

    calls = []

    class MKL:
        local = 0

        def MKL_Get_Max_Threads(self):
            return self.local or 1

        def MKL_Set_Num_Threads_Local(self, count):
            calls.append(count)
            old, self.local = self.local, count
            return old

    mkl = MKL()

    def load():
        assert requested is not None
        return mkl

    def generate(inputs):
        assert mkl.MKL_Get_Max_Threads() == (requested or 1)
        raise RuntimeError("decoder failed")

    monkeypatch.setattr(module, "_paddle_mkl", load)
    model = SimpleNamespace(generate=generate)
    core = SimpleNamespace(
        vl_rec_model=SimpleNamespace(
            infer=model, processor=SimpleNamespace(tokenizer=None)
        ),
        _paddleocr_vl_run_vl_recognition_batches=None,
    )
    probe = Probe("native", native_threads=requested)
    with probe.attach(core), pytest.raises(RuntimeError, match="decoder failed"):
        model.generate({})
    assert model.generate is generate
    assert mkl.local == 0
    assert calls == ([8, 0] if requested else [])


def test_ignored_native_thread_request_is_rejected_and_restored():
    from benchmarks.cpu.probe import native_thread_scope

    calls = []
    mkl = SimpleNamespace(
        MKL_Get_Max_Threads=lambda: 1,
        MKL_Set_Num_Threads_Local=lambda n: calls.append(n) or 0,
    )
    with pytest.raises(RuntimeError, match="MKL"):
        with native_thread_scope(mkl, 8):
            pytest.fail("unexpected native execution")
    assert calls == [8, 0]


def test_separate_groups_preserve_source_ids_and_restore_client():
    def create(*a, **kw):
        future = Future()
        future.set_result(
            SimpleNamespace(choices=[SimpleNamespace(finish_reason="length")])
        )
        return future

    client = SimpleNamespace(create_chat_completion=create)

    def run(groups, spotting, kwargs):
        assert len(groups) == 1
        for group in groups.values():
            for _ in group["images"]:
                client.create_chat_completion([], return_future=True, max_tokens=20)

    core = SimpleNamespace(
        vl_rec_model=SimpleNamespace(genai_client=client),
        _paddleocr_vl_run_vl_recognition_batches=run,
    )

    def batch(index):
        return dict(
            images=[np.zeros((4, 3, 3), dtype=np.uint8)],
            queries=["Table Recognition:"],
            vlm_block_ids=[(0, index)],
        )

    probe = Probe("llama")
    seen = []
    with probe.attach(core, on_group=seen.append):
        core._paddleocr_vl_run_vl_recognition_batches(
            {(1, 2): batch(5), (2, 3): batch(1)}, False, {}
        )
    assert seen == [probe.crops[:1], probe.crops[1:]]
    assert client.create_chat_completion is create
    assert core._paddleocr_vl_run_vl_recognition_batches is run
    assert [row["block"] for row in probe.crops] == [5, 1]
    assert list(probe.trace.finish().values()) == ["length", "length"]
    assert not probe.trace.complete()


def test_no_recognition_on_missing_hook():
    with pytest.raises(AttributeError):
        with Probe("llama").attach(SimpleNamespace()):
            pytest.fail("unobserved recognition")


def test_unknown_task_is_rejected():
    with pytest.raises(ValueError):
        run_case(None, b"not an image", "invalid", "native", 4096, 250, "off")


def test_skipped_reread_blocks_acceptance_even_with_normal_first_pass():
    probe = Probe("native")
    probe.trace.expect("first")
    probe.trace.record("first", "stop")
    with probe.recovery("reread", 3):
        pass
    assert "skipped" in probe.trace.finish().values()
    assert not probe.trace.complete()


def test_form_check_has_own_identity_and_limit():
    probe = Probe("native", limit=3)
    calls = []

    def run(groups, spotting, kwargs):
        calls.append(kwargs["max_new_tokens"])
        raise ValueError("simulated failure")

    core = SimpleNamespace(
        vl_rec_model=SimpleNamespace(
            infer=SimpleNamespace(generate=None),
            processor=SimpleNamespace(tokenizer=None),
        ),
        _paddleocr_vl_run_vl_recognition_batches=run,
    )
    batch = dict(
        images=[np.zeros((4, 3, 3), dtype=np.uint8)],
        queries=["Table Recognition:"],
        vlm_block_ids=[(0, 0)],
    )
    with probe.attach(core), probe.recovery("form_check", 5):
        with pytest.raises(ValueError, match="simulated failure"):
            core._paddleocr_vl_run_vl_recognition_batches({(1, 2): batch}, False, {})
    assert calls == [3]
    assert probe.crops[0]["id"].startswith("form_check:")
    assert probe.crops[0]["block"] == 5
    assert not probe.trace.complete()
