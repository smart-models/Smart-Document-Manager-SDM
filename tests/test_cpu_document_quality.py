"""Numeric and cell diagnostics for two readings of the same table."""

import json

import pytest

from benchmarks.cpu.document_quality import compare_cells


def test_reports_changes_by_position_without_logging_cell_values():
    result = compare_cells(
        [["Description", "Amount"], ["Example", "11.500"], ["Other", "3,50"]],
        [["description", "amount"], ["Example", "11,500"], ["Other", "8,50"]],
        ["11.500", "3,50"],
    )
    assert result["shape_matches"]
    assert result["changes"] == [
        dict(row=1, column=1, edits=1, digits_changed=False, numbers_changed=True),
        dict(row=2, column=1, edits=1, digits_changed=True, numbers_changed=True),
    ]
    assert result["matched"] == [2, 0]
    assert result["expected"] == 2
    for secret in ("Description", "Example", "11.500", "8,50"):
        assert secret not in json.dumps(result)


def test_same_digits_do_not_imply_same_value_or_same_cell():
    result = compare_cells(
        [["-1.20", "12,00", "1 2"]], [["+1.20", "1,200", "12"]], ["-1.20"]
    )
    assert result["matched"] == [1, 0]
    assert [r["digits_changed"] for r in result["changes"]] == [False, False, True]
    assert all(r["numbers_changed"] for r in result["changes"])


def test_matches_do_not_reuse_duplicates_or_partial_numbers():
    result = compare_cells([["12", "12", "120"]], [["12", "12.1", "120"]], ["12", "12"])
    assert result["matched"] == [2, 1]


def test_different_row_widths_cannot_be_compared_by_position():
    result = compare_cells([["food", "4"]], [["food"], ["4"]], ["4"])
    assert result["shape_matches"] is False
    assert result["changes"] is None
    assert result["matched"] == [1, 1]


@pytest.mark.parametrize("table", [[], [[]], ["raw text"], [[" "]]])
def test_missing_cells_do_not_count_as_equal_readings(table):
    with pytest.raises(ValueError):
        compare_cells(table, table, [])


def test_non_numeric_reference_is_not_silently_discarded():
    with pytest.raises(ValueError):
        compare_cells([["1"]], [["1"]], ["invalid"])
