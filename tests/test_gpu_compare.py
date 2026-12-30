"""Decision boundaries for the GPU comparison."""

from scripts.gpu_compare import speed_verdict, quality_verdict, defect_verdict


def test_decision_rules():
    assert speed_verdict([1.08, 1.06, 1.10, 1.02, 1.07]) == "pass"
    assert speed_verdict([1.08, 1.06, 1.10]) == "inconclusive"  # fewer than five pairs
    assert speed_verdict([1.01, 0.99, 1.02, 1.00, 1.01]) == "fail"
    assert (
        quality_verdict({"formula": 97.121}, {"formula": 97.114}, {"formula": 0}) == []
    )
    assert quality_verdict({"formula": 97.98}, {"formula": 97.59}, {"formula": 0}) == [
        "formula"
    ]
    assert defect_verdict(3, 120, 9, 120) and not defect_verdict(3, 120, 10, 120)
    assert speed_verdict([1.00] * 5, gpu="4060") == "pass"


def test_regression_boundaries():
    import pytest

    assert speed_verdict([0.9999] * 5, gpu="4060") == "fail"
    assert speed_verdict([1.05] * 3 + [1, 1]) == "fail"
    assert quality_verdict({"text": 90.2}, {"text": 90.1}, {"text": 0}) == []
    assert quality_verdict({"text": 90.2}, {"text": 90}, {"text": 0.2}) == []
    with pytest.raises(ValueError):
        quality_verdict({"text": 90}, {}, {"text": 0})
    with pytest.raises(ValueError):
        speed_verdict([float("nan")] * 5)
    with pytest.raises(ValueError):
        defect_verdict(0, 0, 0, 120)
