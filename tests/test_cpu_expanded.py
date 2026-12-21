"""An explicitly selected CPU trial must not alter the original projector."""

import hashlib
import struct
import sys
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.cpu import expanded


def test_comparison_recipe_builds_the_original_projector():
    guide = (Path(__file__).parents[1] / "benchmarks/README.md").read_text(
        encoding="utf-8"
    )
    builds = [line for line in guide.splitlines() if "-t sdm-cpu-server " in line]
    assert builds and all("--target cpu-control " in line for line in builds)


def _digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("stage", ["first", "reread", "form_check", "element"])
def test_small_landscape_table_context(monkeypatch, stage):
    from ocrserver.cpu_backend import first_table
    from ocrserver.element_ocr import TASK_PROMPTS

    image = np.zeros((368, 631, 3), dtype=np.uint8)
    spec = dict(
        id=f"{stage}:0:2:7",
        shape=list(image.shape),
        requested_pixels=(112896, 1003520),
        prompt_sha256=_digest(TASK_PROMPTS["table"].encode()),
    )
    predictor = SimpleNamespace(
        _doc_vlm_genai_build_request_specs=lambda client, batch, fmt: batch[0]["image"],
        _doc_vlm_genai_collect_responses=None,
    )
    seen = []

    def resize(a, t, interpolation):
        seen.append(a)
        return a

    monkeypatch.setitem(
        sys.modules, "cv2", SimpleNamespace(INTER_CUBIC=2, resize=resize)
    )
    with expanded.adapt(
        predictor, [spec], compact_first_pass=True, pad_text_strips=True
    ) as sent:
        predictor._doc_vlm_genai_build_request_specs(None, [dict(image=image)], "PNG")
    if stage == "first":
        padded, cap = first_table(image)
        assert cap == 640 * 784
        assert sent[0]["target"] == [728, 420]
        assert np.array_equal(padded, seen[0])
        assert np.all(padded[:29] == 255) and not padded[29:-29, 50:-50].any()
    else:
        assert seen[0] is image
        assert sent[0]["target"] == [644, 364]


def test_profile_limits_output_to_grid_and_stage_metadata(capsys):
    from benchmarks.cpu.projector import observed_grids

    script = """
import sys, os
assert os.environ["LLAMA_ARG_LOG_VERBOSITY"] == "5"
print("image_tokens->nx = 118", flush=True)
print("image_tokens->ny = 21", flush=True)
print("hidden content", file=sys.stderr)
print("slot: encoding mtmd batch from idx = 7, n_chunks = 1", file=sys.stderr)
print("vision_us wall=50 attention=23 matmul=17 other=9 "
      "attn_ops=2 matmul_ops=8 private", file=sys.stderr)
print("vision_us wall=50 attention=23 matmul=secret", file=sys.stderr)
print("vision72 checked", file=sys.stderr)
print("image slice encoded in 81234 ms", file=sys.stderr)
print("image decoded (batch 1/2) in 4512 ms", file=sys.stderr)
print("prompt eval time =  87345.20 ms / 2481 tokens", file=sys.stderr)
print("eval time = 800.15 ms trailing data", file=sys.stderr)
sys.exit(17)
"""
    assert expanded.profile_server([sys.executable, "-u", "-c", script]) == 17
    out, err = capsys.readouterr()
    assert not err
    lines = out.splitlines()
    assert observed_grids(lines) == [(3304, 588)]
    stamps = [float(line.split()[0]) for line in lines]
    assert stamps == sorted(stamps)
    assert [line.split(" ", 1)[1] for line in lines] == [
        "image_tokens->nx = 118",
        "image_tokens->ny = 21",
        "encoding mtmd batch",
        "vision_us wall=50 attention=23 matmul=17 other=9 attn_ops=2 matmul_ops=8",
        "vision72 checked",
        "image slice encoded in 81234 ms",
        "image decoded (batch 1/2) in 4512 ms",
        "prompt eval time =  87345.20 ms",
        "eval time = 800.15 ms",
    ]


def test_derivative_changes_only_the_verified_field(tmp_path, monkeypatch):
    header = (b"GGUF" + struct.pack("<I", 3)).ljust(1506, b"\0")
    original = (
        header
        + struct.pack("<Q", 28)
        + b"clip.vision.image_max_pixels"
        + struct.pack("<II", 4, 1003520)
        + b"weights"
    )
    derived = original[:1546] + struct.pack("<I", 2007040) + original[1550:]
    src = tmp_path / expanded.SOURCE
    src.parent.mkdir()
    dest = tmp_path / "derived"
    manifest = {expanded.SOURCE: dict(sha256=_digest(original), size=len(original))}
    monkeypatch.setattr(expanded, "assets", lambda target: manifest)
    src.write_bytes(original)
    with pytest.raises(ValueError, match="derivative"):
        expanded.prepare(tmp_path, dest)
    assert not dest.exists()
    monkeypatch.setattr(expanded, "DERIVED_SHA256", _digest(derived))
    expanded.prepare(tmp_path, dest)
    assert dest.read_bytes() == derived and src.read_bytes() == original
    with pytest.raises(FileExistsError):
        expanded.prepare(tmp_path, src)
    assert src.read_bytes() == original
    src.write_bytes(derived)
    with pytest.raises(ValueError, match="original"):
        expanded.prepare(tmp_path, tmp_path / "bad")
    manifest[expanded.SOURCE]["sha256"] = _digest(derived)
    with pytest.raises(ValueError, match="metadata"):
        expanded.prepare(tmp_path, tmp_path / "bad")


@pytest.mark.parametrize(
    "size", [(500, 300), (2000, 1500), (1500, 1000), (1600, 1000), (1000, 1600)]
)
def test_aligned_rereads_increase_the_grid_without_overshooting(size):
    w, h = expanded.aligned(*size, 112896, 1003520)
    x, y = expanded.aligned(*size, 2007040, 2007040)
    assert 112896 <= w * h <= 1003520 and w * h < x * y <= 2007040
    assert all(v % 28 == 0 for v in (w, h, x, y))
    if size == (2000, 1500):
        assert (w, h, x, y) == (1148, 840, 1624, 1204)
        assert expanded.aligned(*size, 112896, 1605632) == (1456, 1092)


def test_scoped_adapter_keeps_source_crop_and_unconfirmed_suffixes(monkeypatch):
    cv2 = SimpleNamespace(
        INTER_CUBIC=2, resize=lambda a, t, interpolation: np.zeros((t[1], t[0], 3))
    )
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    image = np.zeros((300, 500, 3), dtype=np.uint8)

    def encode(client, batch, fmt, *args, **kwargs):
        return batch[0]["image"].shape

    def collect(futures):
        return [f.result().choices[0].message.content for f in futures]

    predictor = SimpleNamespace(
        _doc_vlm_genai_build_request_specs=encode,
        _doc_vlm_genai_collect_responses=collect,
    )
    rows = [
        dict(
            id="reread:0:1:0",
            shape=list(image.shape),
            requested_pixels=[2007040, 2007040],
        )
    ]
    with expanded.adapt(predictor, rows) as sent:
        shape = predictor._doc_vlm_genai_build_request_specs(
            None, [dict(image=image, query="Table Recognition:")], "PNG"
        )
        assert image.shape == (300, 500, 3)
        assert shape[0] * shape[1] > 1003520
        assert sent[0]["target"] == [shape[1], shape[0]]
        futures = []
        for reason in ("stop", "length", None):
            future = Future()
            message = SimpleNamespace(content="<|LOC_10|></s></s>")
            future.set_result(
                SimpleNamespace(
                    choices=[SimpleNamespace(finish_reason=reason, message=message)]
                )
            )
            futures.append(future)
        assert predictor._doc_vlm_genai_collect_responses(futures) == [
            "<|LOC_10|></s>",
            "<|LOC_10|></s></s>",
            "<|LOC_10|></s></s>",
        ]
    assert predictor._doc_vlm_genai_build_request_specs is encode
    assert predictor._doc_vlm_genai_collect_responses is collect


def test_unmatched_crop_raises_and_restores():
    predictor = SimpleNamespace(
        _doc_vlm_genai_build_request_specs=None, _doc_vlm_genai_collect_responses=None
    )
    with pytest.raises(ValueError, match="crop"), expanded.adapt(predictor, []):
        predictor._doc_vlm_genai_build_request_specs(None, [{}], "PNG")
    assert predictor._doc_vlm_genai_build_request_specs is None

    with (
        pytest.raises(ValueError, match="Not every CPU crop"),
        expanded.adapt(predictor, [{}]),
    ):
        pass
    assert predictor._doc_vlm_genai_collect_responses is None


def test_native_rejects_expanded_projector(monkeypatch, capsys):
    from benchmarks.cpu.trial import main

    monkeypatch.setattr(
        sys, "argv", ["trial", "--engine", "native", "--expanded-projector"]
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "--expanded-projector requires llama.cpp" in capsys.readouterr().err


@pytest.mark.parametrize(
    "stage,limits,compact,expected",
    [
        ("first", (112896, 1003520), False, (1148, 840)),
        ("first", (112896, 1003520), True, (812, 588)),
        ("first", (112896, 250880), True, (560, 420)),
        ("reread", (2007040, 2007040), True, (1624, 1204)),
        ("reread", (112896, 1003520), True, (1148, 840)),
        ("form_check", (112896, 1003520), True, (1148, 840)),
        ("element", (112896, 1605632), True, (1456, 1092)),
    ],
)
def test_compact_first_pass_only_caps_initial_document_crops(
    monkeypatch, stage, limits, compact, expected
):
    image = np.zeros((1500, 2000, 3), dtype=np.uint8)
    key = f"{stage}:0:1:0"
    crops = [dict(id=key, shape=list(image.shape), requested_pixels=limits)]
    cv2 = SimpleNamespace(
        INTER_CUBIC=2,
        resize=lambda a, t, interpolation: np.zeros((t[1], t[0], 3), dtype=a.dtype),
    )
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    predictor = SimpleNamespace(
        _doc_vlm_genai_build_request_specs=lambda client, batch, fmt: batch[0]["image"],
        _doc_vlm_genai_collect_responses=None,
    )
    with expanded.adapt(predictor, crops, compact_first_pass=compact) as sent:
        encoded = predictor._doc_vlm_genai_build_request_specs(
            None, [dict(image=image)], "PNG"
        )
    assert encoded.shape[:2] == expected[::-1]
    assert sent == [dict(id=key, target=list(expected))]
    assert crops[0]["requested_pixels"] == limits


@pytest.mark.parametrize(
    "flags",
    [
        ["--engine", "native"],
        ["--engine", "llama", "--url", "http://ocr-cpu-vl:8080/v1"],
        [
            "--engine",
            "llama",
            "--url",
            "http://ocr-cpu-vl:8080/v1",
            "--expanded-projector",
            "--task",
            "ocr",
        ],
    ],
)
@pytest.mark.parametrize("option", ["--compact-first-pass", "--pad-text-strips"])
def test_first_pass_flags_require_expanded_document_trial(
    monkeypatch, capsys, flags, option
):
    from benchmarks.cpu.trial import main

    monkeypatch.setattr(sys, "argv", ["trial", *flags, option])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert f"{option} requires" in capsys.readouterr().err


@pytest.mark.parametrize(
    "task,expanded_projector", [("document", False), ("spotting", True)]
)
@pytest.mark.parametrize("option", ["compact_first_pass", "pad_text_strips"])
def test_run_case_refuses_inapplicable_first_pass_options(
    task, expanded_projector, option
):
    from benchmarks.cpu.trial import run_case

    with pytest.raises(ValueError, match="First-pass options"):
        run_case(
            None,
            b"",
            task,
            "llama",
            4096,
            250,
            "off",
            expanded_projector=expanded_projector,
            **{option: True},
        )


@pytest.mark.parametrize(
    "stage,query,height,width,enabled,padded",
    [
        ("first", "OCR:", 40, 670, True, True),
        ("first", "OCR:", 41, 670, True, True),
        ("first", "OCR:", 40, 670, False, False),
        ("first", "OCR:", 60, 670, True, False),
        ("first", "OCR:", 40, 1500, True, False),
        ("first", "Table Recognition:", 40, 670, True, False),
        ("reread", "OCR:", 40, 670, True, False),
        ("form_check", "OCR:", 40, 670, True, False),
        ("element", "OCR:", 40, 670, True, False),
    ],
)
def test_text_strip_margins_are_scoped_bounded_and_keep_original_pixels(
    monkeypatch, stage, query, height, width, enabled, padded
):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    key = f"{stage}:0:1:0"
    crops = [
        dict(
            id=key,
            shape=list(image.shape),
            requested_pixels=(112896, 1003520),
            prompt_sha256=_digest(query.encode()),
        )
    ]
    seen = []

    def resize(img, target, interpolation):
        seen.append(img)
        return np.zeros((target[1], target[0], 3), dtype=img.dtype)

    monkeypatch.setitem(
        sys.modules, "cv2", SimpleNamespace(INTER_CUBIC=2, resize=resize)
    )
    predictor = SimpleNamespace(
        _doc_vlm_genai_build_request_specs=lambda client, batch, fmt: batch[0]["image"],
        _doc_vlm_genai_collect_responses=None,
    )
    with expanded.adapt(predictor, crops, pad_text_strips=enabled) as sent:
        encoded = predictor._doc_vlm_genai_build_request_specs(
            None, [dict(image=image)], "PNG"
        )
    assert not image.any()
    if padded:
        top = (112 - height) // 2
        assert sent[0]["padded_shape"] == [112, 670, 3]
        assert encoded.shape == (140, 840, 3)
        assert np.all(seen[0][:top] == 255) and np.all(seen[0][top + height :] == 255)
        assert np.array_equal(seen[0][top : top + height], image)
    else:
        assert "padded_shape" not in sent[0]
        assert seen[0] is image


@pytest.mark.parametrize(
    "w,h,padded",
    [
        (479, 40, False),
        (480, 40, True),
        (1188, 52, True),
        (1500, 41, True),
        (1734, 40, True),
        (1735, 40, False),
        (1740, 40, False),
    ],
)
def test_strip_limits_and_exclusions(w, h, padded):
    from ocrserver import cpu_backend
    from ocrserver.element_ocr import TASK_PROMPTS

    image = np.zeros((h, w, 3), dtype=np.uint8)
    for task, query in TASK_PROMPTS.items():
        spec = dict(prompt_sha256=_digest(query.encode()))
        historical = expanded._pad_text_strip(image, spec)
        if w >= 1188:
            assert historical is image
        candidate = expanded._pad_text_strip(image, dict(spec, compact_first_pass=True))
        api = cpu_backend._pad_text(image, query)
        assert np.array_equal(candidate, api)
        if padded and task == "ocr":
            top = ((w + 5) // 6 - h) // 2
            assert api.shape == ((w + 5) // 6, w, 3)
            assert np.array_equal(api[top : top + h], image)
            assert (api[:top] == 255).all() and (api[top + h :] == 255).all()
            assert expanded.aligned(
                w, len(candidate), 112896, 501760
            ) == cpu_backend.aligned(w, len(api), 112896, 501760)
        else:
            assert api is candidate is image


@pytest.mark.parametrize(
    "text,finish,flag",
    [("x" * 2048, "length", True), ("<fcel>1<fcel>42<nl>" * 2048, "stop", False)],
    ids=["repeated-suffix", "valid-long-table"],
)
def test_expanded_diagnosis_keeps_answer(text, finish, flag):
    image = np.zeros((336, 336, 3), dtype=np.uint8)
    rows = [
        dict(
            id="first:0:1:0",
            shape=list(image.shape),
            requested_pixels=(112896, 1003520),
        )
    ]
    predictor = SimpleNamespace(
        _doc_vlm_genai_build_request_specs=lambda *args: None,
        _doc_vlm_genai_collect_responses=lambda _: [text],
    )
    future = Future()
    future.set_result(
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason=finish, message=SimpleNamespace(content=text)
                )
            ]
        )
    )
    with expanded.adapt(predictor, rows) as sent:
        predictor._doc_vlm_genai_build_request_specs(None, [dict(image=image)], "PNG")
        answers = predictor._doc_vlm_genai_collect_responses([future])
        assert answers == [text]
        if finish == "stop":
            assert answers[0].count("<fcel>") == 4096
    assert sent[0].get("repeated_suffix", False) is flag
