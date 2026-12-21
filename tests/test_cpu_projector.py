"""Require server evidence for each single-image CPU resize probe."""

import pytest
from benchmarks.cpu.projector import observed_grids, increased


def test_projector_measurements_require_ordered_pairs():
    lines = ["info", "image_tokens->nx = 41", "image_tokens->ny = 30"]
    assert observed_grids(lines) == [(1148, 840)]
    for invalid in [
        [],
        lines[:2],
        lines[::-1],
        lines[1:2] * 2,
        ["image_tokens->nx = 0", "image_tokens->ny = 30"],
    ]:
        with pytest.raises(ValueError):
            observed_grids(invalid)


def test_larger_upload_with_same_grid_is_not_a_reread():
    assert not increased((1148, 840), (1148, 840))
    assert increased((504, 308), (1288, 756))
    assert not increased((1204, 812), (812, 1204))


def test_vision_profile_links_costs_and_checks_to_one_grid_at_a_time():
    from benchmarks.cpu.projector import vision_profile

    grid = ["1.000 image_tokens->nx = 118", "1.001 image_tokens->ny = 21"]
    checks = ["2.000 vision72 checked"] * 27
    cost = (
        "3.000 vision_us wall=100 attention=65 matmul=30 other=4 "
        "attn_ops=27 matmul_ops=165"
    )
    one = grid + checks + [cost]
    rows = vision_profile(one + one, checked=True)
    assert len(rows) == 2
    assert rows[0]["grid"] == (3304, 588)
    assert rows[0]["attention"] == 65
    assert vision_profile(grid + [cost], checked=False)[0]["matmul"] == 30
    with pytest.raises(ValueError):
        vision_profile(one, checked=False)
    for bad in [
        [],
        checks + grid + [cost],
        one[:-1],
        one + grid,
        grid + one,
        one + [cost],
        grid + checks[1:] + [cost],
        grid + checks + [cost.replace("ops=27", "ops=26")],
        grid + checks + [cost.replace("wall=100", "wall=50")],
    ]:
        with pytest.raises(ValueError):
            vision_profile(bad, checked=True)
