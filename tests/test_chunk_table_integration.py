"""Table options observed through the complete chunking entry point."""

import copy

import pytest

from ocrserver.chunking.engine import chunk_document
from ocrserver.chunking.errors import ChunkError
from ocrserver.chunking.types import ChunkLimits
from ocrserver.schemas import ChunkOptions


class CharacterTokenizer:
    """Non-model test double: the count is exactly the exported text length."""

    identity = {
        "repo": "PaddlePaddle/PaddleOCR-VL-1.6",
        "revision": "c5630abae1d940eafe0697512a0325494b02ab42",
        "sha256": "c8a215a59183d0d0781adc33bacd3ce6162716f7fd568fb30234a74d69803a7d",
        "library_version": "0.23.2",
    }

    def count(self, text):
        return len(text)

    def offsets(self, text):
        return [(index, index + 1) for index in range(len(text))]

    def assert_compatible(self, label):
        assert label is None


def document(*blocks):
    return {
        "pages": [
            {
                "page": 1,
                "blocks": [
                    {"type": tag, "content": content} for tag, content in blocks
                ],
            }
        ]
    }


def run(source, **options):
    return chunk_document(source, ChunkOptions(**options), CharacterTokenizer())


@pytest.mark.parametrize("alternative", ["X", "Respinto", "Respinto " * 7 + "oggi"])
def test_oversized_figure_tag_keeps_its_alternative_and_source(alternative):
    path = "imgs/img_in_image_box_1740_2048_1934_2112.jpg"
    tag = f'<img src="{path}" alt="{alternative}"/>'
    table = f"<table><tr><td>{tag}</td></tr></table>"
    chunks = run(document(("table", table)), max_tokens=48, preserve_tables=False)[
        "chunks"
    ]
    parts = []
    for chunk in chunks:
        assert chunk["token_count"] <= 48
        for span in chunk["source_spans"]:
            assert table[span["start"] : span["end"]] == tag
            parts.append(chunk["text"][span["text_start"] : span["text_end"]])
    assert "".join(parts) == alternative
    if alternative in {"X", "Respinto"}:
        assert parts == [alternative]


def test_protected_table_conflict_is_atomic_and_permissive_overflow_is_isolated():
    table = "<table><tr><td>" + "one two three four " * 5 + "</td></tr></table>"
    source = document(("text", "before"), ("table", table), ("text", "after"))
    original = copy.deepcopy(source)
    with pytest.raises(ChunkError) as error:
        run(source, max_tokens=60)
    assert error.value.code == "protected_block_exceeds_budget"
    chunks = run(source, max_tokens=60, strictly=False)["chunks"]
    assert [chunk["text"] for chunk in chunks] == ["before", table, "after"]
    assert chunks[1]["overflow_reason"] == "protected_table"
    assert chunks[1]["overflow_tokens"] == len(table) - 60
    assert len(chunks[1]["source_spans"]) == 1
    assert chunks[1]["source_spans"][0]["role"] == "table_cell"
    assert chunks[1]["source_spans"][0]["table"]["row"] == 0
    assert source == original


def test_divided_rows_keep_titles_first_row_headers_and_primary_cells_once():
    table = (
        "<table><tr><td>Column</td></tr>"
        + "".join("<tr><td>" + letter * 25 + "</td></tr>" for letter in "ABC")
        + "</table>"
    )
    chunks = run(
        document(("paragraph_title", "Section"), ("table", table)),
        max_tokens=110,
        preserve_tables=False,
        table_header_policy="first_row",
    )["chunks"]
    assert len(chunks) > 1
    assert all(chunk["text"].startswith("Section\n\n") for chunk in chunks)
    assert all(chunk["token_count"] == len(chunk["text"]) <= 110 for chunk in chunks)
    primary = [
        span
        for chunk in chunks
        for span in chunk["source_spans"]
        if span["type"] == "table"
    ]
    assert [table[span["start"] : span["end"]] for span in primary] == [
        "Column",
        "A" * 25,
        "B" * 25,
        "C" * 25,
    ]
    headers = [
        span
        for chunk in chunks
        for span in chunk["context_spans"]
        if span["role"] == "table_header"
    ]
    assert len(headers) == 3
    assert all(table[span["start"] : span["end"]] == "Column" for span in headers)
    assert all(span["table"]["header_method"] == "first_row" for span in headers)


def test_oversized_rowspan_group_uses_cells_then_splits_values_without_losing_data():
    value = "alpha beta gamma delta epsilon. " * 3
    table = (
        '<table><tr><td rowspan="2">Left</td><td>'
        + value
        + "</td></tr><tr><td>Last</td></tr></table>"
    )
    chunks = run(
        document(("table", table)),
        max_tokens=90,
        preserve_tables=False,
        table_header_policy="none",
    )["chunks"]
    assert len(chunks) >= 3
    assert all(chunk["token_count"] == len(chunk["text"]) <= 90 for chunk in chunks)
    primary = [span for chunk in chunks for span in chunk["source_spans"]]
    assert (
        "".join(table[span["start"] : span["end"]] for span in primary)
        == "Left" + value + "Last"
    )
    assert all(span["table"]["representation"] == "cells" for span in primary)
    assert primary[0]["table"]["rowspan"] == 2
    assert all(
        any(item["code"] == "table_representation" for item in chunk["diagnostics"])
        for chunk in chunks
    )


def test_required_repeated_header_fails_explicitly_instead_of_disappearing():
    table = "<table><tr><th>" + "H" * 90 + "</th></tr><tr><td>data</td></tr></table>"
    source = document(("table", table))
    with pytest.raises(ChunkError) as error:
        run(
            source,
            max_tokens=70,
            preserve_tables=False,
            table_header_policy="declared",
        )
    assert error.value.code == "context_exceeds_budget"
    assert error.value.details["source_key"] == "p1:b0"
    assert error.value.details["conflicting_option"] == "table_header_policy"
    chunks = run(
        source,
        max_tokens=70,
        preserve_tables=False,
        table_header_policy="none",
    )["chunks"]
    assert all(chunk["token_count"] <= 70 for chunk in chunks)


@pytest.mark.parametrize("strictly", [True, False])
def test_malformed_tables_are_kept_only_when_protected(strictly):
    table = "<table><tr><td>Original unclosed value"
    source = document(("table", table))
    chunks = run(source, max_tokens=100, strictly=strictly)["chunks"]
    assert chunks[0]["text"] == table
    assert chunks[0]["source_spans"][0]["start"] == 0
    assert chunks[0]["source_spans"][0]["end"] == len(table)
    assert chunks[0]["diagnostics"][0]["code"] == "table_parse_fallback"
    with pytest.raises(ChunkError) as error:
        run(source, max_tokens=100, strictly=strictly, preserve_tables=False)
    assert error.value.code == "unsplittable_table"


@pytest.mark.parametrize("strictly", [True, False])
def test_explicit_formula_inside_an_oversized_cell_is_never_cut(strictly):
    table = r"<table><tr><td>\(" + "x + " * 30 + r"y\)</td></tr></table>"
    with pytest.raises(ChunkError) as error:
        run(
            document(("table", table)),
            max_tokens=60,
            strictly=strictly,
            preserve_tables=False,
            table_header_policy="none",
        )
    assert error.value.code == "unsplittable_content"


def test_logical_grid_limit_is_cumulative_across_tables():
    table = "<table><tr><td>A</td><td>B</td></tr></table>"
    with pytest.raises(ChunkError) as error:
        chunk_document(
            document(("table", table), ("table", table)),
            ChunkOptions(max_tokens=100),
            CharacterTokenizer(),
            limits=ChunkLimits(max_table_cells=3),
        )
    assert error.value.code == "chunk_work_limit"
    assert error.value.status_code == 413
    assert error.value.details["limit"] == "table_cells"
    assert error.value.details["maximum"] == 3
    assert error.value.details["required"] == 4


def test_missing_declared_headers_are_diagnosed_only_when_the_table_is_divided():
    table = (
        "<table>"
        + "".join("<tr><td>" + char * 25 + "</td></tr>" for char in "ABC")
        + "</table>"
    )
    source = document(("table", table))
    complete = run(source, max_tokens=300, preserve_tables=False)["chunks"]
    assert all(
        item["code"] != "table_header_missing" for item in complete[0]["diagnostics"]
    )
    divided = run(source, max_tokens=80, preserve_tables=False)["chunks"]
    assert all(
        any(item["code"] == "table_header_missing" for item in chunk["diagnostics"])
        for chunk in divided
    )
    assert all(
        not any(span["role"] == "table_header" for span in chunk["context_spans"])
        for chunk in divided
    )


def _index_row(*entries):
    """One row of a two-column table of contents: entry, page, gap, entry, page."""
    cells = []
    for position, (entry, page) in enumerate(entries):
        if position:
            cells.append("<td></td>")
        cells.append(f"<td>{entry}</td><td>Pag. {page}</td>")
    return "<tr>" + "".join(cells) + "</tr>"


# Shaped like the Gazzetta Ufficiale summary page PP-DocLayoutV4 reads as one
# table (n. 129 of 2026, page 2): headings spanning columns, then pairs of
# entries each followed by its page reference.
INDEX_ENTRIES = [(f"Left {n} decree text", n + 4) for n in range(6)]
INDEX = (
    "<table>"
    + '<tr><td colspan="5">DECRETO 18 maggio 2026.</td></tr>'
    + "".join(
        _index_row(left, (f"Right {n} notice text", n + 20))
        for n, left in enumerate(INDEX_ENTRIES)
    )
    + "</table>"
)


def test_a_table_of_contents_over_budget_is_divided_by_rows_with_its_pages():
    assert len(INDEX) > 300
    chunks = run(document(("table", INDEX)), max_tokens=150)["chunks"]
    assert len(chunks) > 1
    for n in range(6):
        for entry, page in ((f"Left {n} ", n + 4), (f"Right {n} ", n + 20)):
            holders = [chunk for chunk in chunks if entry in chunk["text"]]
            assert len(holders) == 1, entry
            assert f"Pag. {page}<" in holders[0]["text"], entry
    assert all(chunk.get("overflow_reason") is None for chunk in chunks)
    assert {item["code"] for chunk in chunks for item in chunk["diagnostics"]} >= {
        "table_index_rows"
    }


def test_a_data_table_over_budget_stays_protected():
    data = (
        "<table>"
        + "".join(
            f"<tr><td>Item {n}</td><td>{n}.5</td><td>kg</td><td>2025</td></tr>"
            for n in range(12)
        )
        + "</table>"
    )
    with pytest.raises(ChunkError) as error:
        run(document(("table", data)), max_tokens=150)
    assert error.value.code == "protected_block_exceeds_budget"


def test_image_only_status_column_keeps_a_data_table_protected():
    rows = "".join(
        f'<tr><td>Report {n}</td><td>Pag. {n}</td><td><img src="{n}.png"></td></tr>'
        for n in range(1, 5)
    )
    with pytest.raises(ChunkError) as error:
        run(document(("table", f"<table>{rows}</table>")), max_tokens=125)
    assert error.value.code == "protected_block_exceeds_budget"


def test_two_page_references_do_not_make_an_index():
    near_index = (
        "<table>"
        + _index_row(("First entry text", 3), ("Second entry text", 4))
        + "".join(
            f"<tr><td>Row {n} value</td><td>{n}</td><td></td><td>x</td><td>y</td></tr>"
            for n in range(8)
        )
        + "</table>"
    )
    with pytest.raises(ChunkError) as error:
        run(document(("table", near_index)), max_tokens=150)
    assert error.value.code == "protected_block_exceeds_budget"


def test_a_bill_of_materials_with_p_codes_stays_protected():
    # Product codes P1..P10 read like "p1" page references: a data table must
    # not be divided because its codes start with P (audit of 9ad82f8).
    rows = "".join(
        f"<tr><td>P{n}</td><td>Steel bracket {n}</td><td>{n * 4}</td></tr>"
        for n in range(1, 11)
    )
    materials = (
        "<table><tr><td>Code</td><td>Description</td><td>Qty</td></tr>" + rows
    ) + "</table>"
    with pytest.raises(ChunkError) as error:
        run(document(("table", materials)), max_tokens=150)
    assert error.value.code == "protected_block_exceeds_budget"


@pytest.mark.parametrize(
    ("text", "is_reference"),
    [
        ("Pag. 10", True),
        ("pag 5", True),
        ("Pagina 12", True),
        ("p. 3", True),
        ("pp. 120", True),
        ("page 7", True),
        ("pg. 8", True),
        ("S. 12", True),
        ("Seite 4", True),
        ("P1", False),
        ("p10", False),
        ("S3", False),
        ("12", False),
        ("Pag.", False),
        ("Pag. 10 bis", False),
    ],
)
def test_only_an_explicit_page_marker_with_a_number_is_a_page_reference(
    text, is_reference
):
    from ocrserver.chunking.tables import PAGE_REFERENCE

    assert (PAGE_REFERENCE.fullmatch(text) is not None) is is_reference


@pytest.mark.parametrize("references", [2, 3])
def test_an_index_needs_three_page_references(references):
    # Index-shaped: every cell is an entry followed by its page, or that page.
    table = (
        "<table>"
        + "".join(
            _index_row((f"Entry number {n} text", n + 1)) for n in range(references)
        )
        + "</table>"
    )
    if references == 3:
        assert len(run(document(("table", table)), max_tokens=90)["chunks"]) == 3
        return
    with pytest.raises(ChunkError) as error:
        run(document(("table", table)), max_tokens=90)
    assert error.value.code == "protected_block_exceeds_budget"


def _fragment_intervals(monkeypatch, table, **options):
    """Provenance intervals held by a table's fragments, through the chunker."""
    from ocrserver.chunking import engine

    seen = []
    original = engine.section_fragments

    def recording(section, chunk_options, work):
        fragments = original(section, chunk_options, work)
        seen.extend(fragments)
        return fragments

    monkeypatch.setattr(engine, "section_fragments", recording)
    chunks = run(document(("table", table)), **options)["chunks"]
    assert len(chunks) > 1
    return sum(len(fragment.ignored_source_ranges) for fragment in seen), seen


@pytest.mark.parametrize("rows", [10, 20, 40])
def test_divided_rows_hold_their_own_provenance_not_the_whole_table(monkeypatch, rows):
    # Audit of 9ad82f8: 210, 820 and 3,240 intervals for 10, 20 and 40 rows.
    index = (
        "<table>"
        + "".join(_index_row((f"Entry {n} text", n + 1)) for n in range(rows))
        + "</table>"
    )
    count, fragments = _fragment_intervals(monkeypatch, index, max_tokens=150)
    assert len(fragments) == rows
    # One row holds its markup between cells: three intervals at most.
    assert count <= 3 * rows + 1
    # Every character of the source is still accounted for, once.
    intervals = sorted(
        (start, end)
        for fragment in fragments
        for _, start, end in fragment.ignored_source_ranges
    )
    cells = [
        (span["start"], span["end"])
        for fragment in fragments
        for span in fragment.source_spans
        if span["role"] == "table_cell"
    ]
    position = 0
    for start, end in sorted(intervals + cells):
        assert start <= position
        position = max(position, end)
    assert position == len(index)


def test_cells_of_a_divided_row_share_one_set_of_intervals(monkeypatch):
    wide = (
        "<table>"
        + "".join(
            f"<tr><td>Row {n} " + "word " * 12 + f"</td><td>{n} kg</td></tr>"
            for n in range(6)
        )
        + "</table>"
    )
    count, fragments = _fragment_intervals(
        monkeypatch, wide, max_tokens=90, preserve_tables=False
    )
    assert len(fragments) > 6
    assert count <= 3 * 6 + 1


@pytest.mark.parametrize("max_tokens", [60, 200])
def test_rows_without_cells_do_not_become_chunks(max_tokens):
    table = (
        "<table><tr></tr><tr><td>Alpha one two</td></tr>"
        "<tr></tr><tr><td>Beta three four</td></tr><tr></tr></table>"
    )
    chunks = run(
        document(("table", table)), max_tokens=max_tokens, preserve_tables=False
    )["chunks"]
    texts = [chunk["text"] for chunk in chunks]
    assert all("<td>" in text for text in texts)
    assert len(texts) == (2 if max_tokens == 60 else 1)
    joined = "".join(texts)
    assert "Alpha one two" in joined and "Beta three four" in joined
