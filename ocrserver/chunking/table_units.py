"""Turn mapped table renderings into the structural engine's fragments."""

from dataclasses import replace

from .errors import ChunkError
from .rendering import source_fragment
from .tables import Rendered, is_page_index, parse_table, render_cell, render_rows
from .types import Fragment, budget_details, diagnostic, generated_span


def _fragment(
    source, rendered: Rendered, *, protected=None, diagnostics=(), ignored=None
):
    """A rendered table part as a fragment.

    ``ignored`` is the part's own share of the table's ignored source ranges
    (``_divisible_rows``); left out, the fragment holds the whole table's, as
    the one fragment of an undivided table does.
    """
    primary, context = [], []
    for span in rendered.spans:
        if span.start is None:
            mapped = generated_span(span.text_start, span.text_end, span.role)
        else:
            mapped = {
                **source.reference(),
                "start": span.start,
                "end": span.end,
                "text_start": span.text_start,
                "text_end": span.text_end,
                "role": span.role,
            }
        mapped["table"] = dict(span.table_position)
        if span.role == "table_cell":
            primary.append(mapped)
        else:
            mapped.pop("identifiers", None)
            context.append(mapped)
    return Fragment(
        rendered.text,
        tuple(primary),
        tuple(context),
        kind="table",
        protected=protected,
        diagnostics=tuple(diagnostics),
        ignored_source_ranges=tuple(
            (source.key, start, end) for start, end in rendered.ignored_source_ranges
        )
        if ignored is None
        else ignored,
    )


def _divisible_rows(source, table):
    """Row groups holding cells, each with its share of the ignored ranges.

    Yields ``(start, end, ranges)``. Giving every fragment of a divided table
    the whole table's ranges made them grow with the square of its rows. The
    source is cut at each group's first cell (the first group from the start,
    the last to the end) and each ignored range goes, clipped, to the groups
    it touches: the parts together are exactly the table's ranges, so
    coverage is unchanged. A group without cells has nothing to say: its
    markup goes to the neighbouring group instead of becoming a fragment.
    """
    cells = table.cells
    groups, cell = [], 0
    for start, end in table.row_groups:
        while cell < len(cells) and cells[cell].row < start:
            cell += 1
        if cell < len(cells) and cells[cell].row < end:
            groups.append((start, end, cells[cell].start))
    ranges = table.ignored_source_ranges
    index = 0
    for position, (start, end, _) in enumerate(groups):
        left = 0 if position == 0 else groups[position][2]
        last = position + 1 == len(groups)
        right = len(source.content) if last else groups[position + 1][2]
        part = []
        while index < len(ranges) and ranges[index][0] < right:
            first, stop = ranges[index]
            if stop > left:
                part.append((source.key, max(first, left), min(stop, right)))
            if stop > right:
                break  # the rest of this range belongs to the next group
            index += 1
        yield start, end, tuple(part)


def _raw_fallback(source, reason):
    raw = source_fragment(
        source, role="table_cell", kind="table", protected="protected_table"
    )
    representation = "html" if source.content.lstrip().startswith("<") else "markdown"
    spans = tuple(
        {
            **span,
            "table": {
                "row": None,
                "column": None,
                "rowspan": None,
                "colspan": None,
                "representation": representation,
                "header_method": "none",
            },
        }
        for span in raw.source_spans
    )
    return replace(
        raw,
        source_spans=spans,
        diagnostics=(diagnostic("table_parse_fallback", [source], reason=reason),),
    )


def _cell_fragments(source, table, cells, section, options, work, diagnostics):
    """Render oversized row groups as exact-token cell fragments with provenance.

    Include selected header context and preserve split diagnostics. Classify
    exhausted candidates as context or content failures only after measured
    splitting fails; prefix estimates cannot prove that no candidate fits.
    """
    from .splitting import _count, split_value

    diagnostics = (
        *diagnostics,
        diagnostic(
            "table_representation",
            [source],
            representation="cells",
        ),
    )
    result = []
    for cell in cells:

        def make(left, right, *, use_image_alt=False):
            return _fragment(
                source,
                render_cell(
                    table,
                    cell,
                    (left, right),
                    header_policy=options.table_header_policy,
                    use_image_alt=use_image_alt,
                ),
                diagnostics=diagnostics,
                ignored=(),
            )

        whole = make(0, len(cell.value))
        required = _count(section, whole, work)
        has_image_alt = any(run.markup is not None and run.text for run in cell.runs)
        if required > options.max_tokens and has_image_alt:
            whole = make(0, len(cell.value), use_image_alt=True)
            required = _count(section, whole, work)
        if required <= options.max_tokens:
            result.append(whole)
        elif not cell.value:
            raise ChunkError(
                "context_exceeds_budget",
                "Empty cell coordinates exceed the budget.",
                details=budget_details(source.reference(), options, required),
            )
        else:

            def fitting_slice(left, right):
                fragment = make(left, right)
                if (
                    has_image_alt
                    and _count(section, fragment, work) > options.max_tokens
                ):
                    return make(left, right, use_image_alt=True)
                return fragment

            try:
                result.extend(
                    split_value(cell.value, fitting_slice, section, options, work)
                )
            except ChunkError as error:
                if error.code not in (
                    "unsplittable_content",
                    "context_exceeds_budget",
                ):
                    raise
                # This classification happens only after all permitted value
                # candidates failed. A prefix count never prunes candidates.
                context = "".join(
                    whole.text[span["text_start"] : span["text_end"]]
                    for span in whole.context_spans
                )
                if section.title:
                    context = section.title + "\n\n" + context
                headers = any(
                    span["role"] == "table_header" for span in whole.context_spans
                )
                code = error.code
                work.consume("split_evaluations")
                if work.count(context) >= options.max_tokens:
                    code = "context_exceeds_budget"
                details = {
                    **error.details,
                    "source_key": source.key,
                    "page": source.page,
                    "type": "table",
                    "required_tokens": required,
                    "max_tokens": options.max_tokens,
                    "conflicting_option": "table_header_policy"
                    if headers
                    else "max_tokens",
                }
                raise ChunkError(code, error.message, details=details) from error
    return result


def table_fragments(source, section, options, work):
    """Prepare a table; the packer alone decides protected overflow admission."""
    remaining = work.limits.max_table_cells - work.counters.get("table_cells", 0)
    try:
        table = parse_table(source.content, max_logical_cells=remaining)
    except ChunkError as error:
        if error.code == "chunk_work_limit":
            raise ChunkError(
                error.code,
                error.message,
                status_code=error.status_code,
                details={
                    **error.details,
                    "source_key": source.key,
                    "maximum": work.limits.max_table_cells,
                    "required": work.counters.get("table_cells", 0)
                    + error.details["required"],
                },
            ) from error
        if error.code != "unsplittable_table" or not options.preserve_tables:
            raise
        return [_raw_fallback(source, error.details.get("reason", "unsupported_table"))]
    work.consume("table_cells", table.logical_cells)
    whole = _fragment(
        source,
        render_rows(table, 0, table.row_count, header_policy="none"),
        protected="protected_table" if options.preserve_tables else None,
    )
    index = options.preserve_tables and is_page_index(table)
    if options.preserve_tables and not index:
        return [whole]
    from .splitting import _count

    if _count(section, whole, work) <= options.max_tokens:
        return [whole]
    if index:
        return _index_rows(source, table, section, options, work) or [whole]
    try:
        return _divide_table(source, table, section, options, work)
    except ChunkError as error:
        if error.code not in {
            "context_exceeds_budget",
            "unsplittable_content",
        }:
            raise
        return [replace(whole, failure=error)]


def _index_rows(source, table, section, options, work):
    """A table of contents as one fragment per row group, or ``None``.

    Tables stay whole under ``preserve_tables``; an index is not a data
    table (``tables.is_page_index``), so it may be divided between rows,
    never inside one: each entry stays with its page reference. When one
    row group alone exceeds the budget, the caller keeps the protected
    whole table, as for any table.
    """
    from .splitting import _count

    note = [diagnostic("table_index_rows", [source], severity="info")]
    fragments = [
        _fragment(
            source,
            render_rows(table, start, end, header_policy="none"),
            diagnostics=note,
            ignored=ignored,
        )
        for start, end, ignored in _divisible_rows(source, table)
    ]
    if any(_count(section, rows, work) > options.max_tokens for rows in fragments):
        return None
    return fragments


def _divide_table(source, table, section, options, work):
    from .splitting import _count

    declared = any(cell.header for cell in table.cells)
    diagnostics = []
    if not declared and options.table_header_policy == "declared":
        diagnostics.append(diagnostic("table_header_missing", [source]))
    elif not declared and options.table_header_policy == "first_row":
        diagnostics.append(diagnostic("table_header_first_row", [source]))
    fragments = []
    position = 0
    for start, end, ignored in _divisible_rows(source, table):
        rows = _fragment(
            source,
            render_rows(table, start, end, header_policy=options.table_header_policy),
            diagnostics=diagnostics,
            ignored=ignored,
        )
        first_cell = position
        while position < len(table.cells) and table.cells[position].row < end:
            position += 1
        if _count(section, rows, work) <= options.max_tokens:
            fragments.append(rows)
        else:
            cells = _cell_fragments(
                source,
                table,
                table.cells[first_cell:position],
                section,
                options,
                work,
                diagnostics,
            )
            # The group's markup is recorded once, with its first cell.
            fragments.append(replace(cells[0], ignored_source_ranges=ignored))
            fragments.extend(cells[1:])
    return fragments
