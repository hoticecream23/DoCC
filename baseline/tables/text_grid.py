"""The text grid strategy: columns from whitespace in the canonical text.

The only signal available for .txt and .docx, which carry no geometry at all.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass
from typing import Any

from ..schema import Table, TableCell, TableMethod
from .assemble import _assemble

# A row straddles a separator when it has at least this many cells.
MULTI_CELL_ROW = 2


@dataclass(frozen=True)
class _GridParams:
    """Thresholds for one page, read once from the tables config."""

    min_sep: int
    min_rows: int
    min_cols: int
    min_cells: int
    min_multi: float
    max_band_lines: int
    tcfg: dict[str, Any]

    @classmethod
    def from_config(cls, tcfg: dict[str, Any]) -> _GridParams:
        """Read the thresholds, with their defaults, from the tables config."""
        tcg = dict(tcfg.get("text_grid", {}))
        return cls(
            min_sep=int(tcg.get("min_separator_width", 2)),
            min_rows=int(tcfg.get("min_rows", 2)),
            min_cols=int(tcfg.get("min_cols", 2)),
            min_cells=int(tcfg.get("min_cells", 6)),
            min_multi=float(tcg.get("min_multi_cell_rows", 0.75)),
            max_band_lines=int(tcg.get("max_band_lines", 400)),
            tcfg=tcfg,
        )


@dataclass(frozen=True)
class _PageText:
    """One page split into lines, with the canonical offset of each line."""

    page: int
    lines: list[str]
    offsets: list[int]


def _content_mask(line: str) -> int:
    """Bit j is set when column j of the line holds anything but a space."""
    return int("".join("0" if ch == " " else "1" for ch in reversed(line)) or "0", 2)


def _mask_runs(mask: int, width: int, min_width: int) -> list[tuple[int, int]]:
    """Column ranges below width, at least min_width wide, with no bit set."""
    bits = format(mask, f"0{width}b")[::-1][:width]
    return [m.span() for m in re.finditer(f"0{{{max(min_width, 1)},}}", bits)]


def _blank_runs(lines: list[str], width: int, min_width: int) -> list[tuple[int, int]]:
    """Column ranges that are blank on every line of the band."""
    mask = 0
    for ln in lines:
        mask |= _content_mask(ln)
    return _mask_runs(mask, width, min_width)


def detect_text_grid(page: int, page_text: str, page_start: int, tcfg: dict[str, Any]) -> tuple[list[Table], list[str]]:
    """Tables on one page from whitespace columns in the canonical text.

    Works on anything with text, including documents that carry no geometry
    at all. It relies on the alignment surviving into the text, which is true
    of plain text and of most text layers, and false the moment a renderer
    reflows the content.

    Args:
        page: Page number.
        page_text: Canonical text of the page.
        page_start: Offset of the page in the canonical text.
        tcfg: Tables config.

    Returns:
        The tables found, and reasons for bands that looked like tables but
        were rejected.
    """
    params = _GridParams.from_config(tcfg)
    raw_lines = page_text.split("\n")
    offsets = []
    cursor = page_start
    for ln in raw_lines:
        offsets.append(cursor)
        cursor += len(ln) + 1
    text = _PageText(page, raw_lines, offsets)

    tables: list[Table] = []
    abstained: list[str] = []

    # Bands are runs of non blank lines. A blank line ends a block.
    band: list[int] = []
    for i, ln in enumerate(raw_lines + [""]):
        if ln.strip():
            band.append(i)
            continue
        if len(band) >= params.min_rows:
            t, a = _search_band(text, band, params)
            tables.extend(t)
            abstained.extend(a)
        band = []

    return tables, abstained


def _best_sub_run(text: _PageText, band: list[int], params: _GridParams) -> tuple[int, int, int | None] | None:
    """Best sub run of the band as (start, end, spanning line), or None.

    Each run grows one line at a time and keeps the union of its lines'
    content, so its separators update in one step rather than being judged
    again from scratch. Cells are counted only for a run that could still beat
    the best so far, and only for the lines added since the last count, which
    keeps a long band roughly quadratic rather than cubic.
    """
    lines = [text.lines[k] for k in band]
    masks = [_content_mask(ln) for ln in lines]
    best_key = (0, 0)
    best: tuple[int, int, int | None] | None = None
    for i in range(len(band)):
        mask = width = cells = multi = 0
        spanning: int | None = None
        seps: list[tuple[int, int]] = []
        bounds: list[tuple[int, int]] = []
        counted: list[tuple[int, int]] = []  # the bounds `counts` were taken under
        counts: list[int] = []
        occupied: set[int] = set()
        for j in range(i, len(band)):
            new_mask, new_width = mask | masks[j], max(width, len(lines[j]))
            if (new_mask, new_width) != (mask, width):
                new_seps = _mask_runs(new_mask, new_width, params.min_sep)
                new_bounds = _column_bounds(new_seps, new_width)
                if j > i and spanning is None and len(new_bounds) < len(bounds):
                    # One line that would merge the run's columns is carried as
                    # a spanning row instead, so it neither splits the table
                    # nor coarsens every other row of it.
                    spanning = j
                    continue
                mask, width, seps, bounds = new_mask, new_width, new_seps, new_bounds
            rows = j + 1 - i
            if rows < params.min_rows or not seps or (len(bounds), rows) <= best_key:
                continue
            if counted != bounds:
                counted, counts, occupied, cells, multi = bounds, [], set(), 0, 0
            for k in range(i + len(counts), j + 1):
                slots = _row_slots(lines[k], bounds, k == spanning, params.min_sep)
                counts.append(len(slots))
                occupied.update(c for c, _, _ in slots)
                cells += len(slots)
                multi += len(slots) >= MULTI_CELL_ROW
            key = (len(occupied), rows)
            if (
                key > best_key
                and key[0] >= params.min_cols
                and cells >= params.min_cells
                and multi / rows >= params.min_multi
            ):
                best_key, best = key, (i, j + 1, None if spanning is None else band[spanning])
    return best


def _search_band(text: _PageText, band: list[int], params: _GridParams) -> tuple[list[Table], list[str]]:
    """Find the table inside a band, which is rarely the whole band.

    A blank line is the obvious boundary, but PDF text layers routinely drop
    blank lines, so a whole page arrives as one band with its letterhead and
    its table fused together. Any line that is not part of the table destroys
    the separators the table depends on, so the run has to be found rather
    than assumed.

    Objective: the most columns, then the most rows. Adding a line can only
    remove separators, never add one, so a candidate with more columns is
    always the finer reading of the same region. The exception is one line
    inside a run that crosses separators every other line keeps, a note or a
    long description. It rides along as a spanning row, so it does not split
    the table in two or drop out of it.
    """
    if len(band) > params.max_band_lines:
        # Quadratic search is not worth it on a wall of text, and a wall of
        # text is not a table. Judge the band as it stands and move on.
        return _text_grid_band(text, band, params)

    best = _best_sub_run(text, band, params)
    # Nothing anywhere inside the band. Report why the band as a whole failed,
    # rather than one reason per rejected sub run, which would be noise.
    if best is None:
        _, why = _text_grid_band(text, band, params)
        return [], why

    # Take the best candidate, then look either side of it for another table.
    start, end, spanning = best
    table = _text_grid_band(text, band[start:end], params, spanning)[0][0]
    used = {c.row + start for c in table.cells}
    lo, hi = min(used), max(used)
    tables = [table]
    abstained: list[str] = []
    for side in (band[:lo], band[hi + 1 :]):
        if len(side) >= params.min_rows:
            got, why = _search_band(text, side, params)
            tables.extend(got)
            abstained.extend(why)
    tables.sort(key=lambda t: (t.char_start if t.char_start is not None else 0))
    return tables, abstained


def _column_bounds(seps: list[tuple[int, int]], width: int) -> list[tuple[int, int]]:
    """Segments between separators. Margins fall out as empty columns later."""
    bounds: list[tuple[int, int]] = []
    cursor = 0
    for s0, s1 in seps:
        if s0 > cursor:
            bounds.append((cursor, s0))
        cursor = s1
    if cursor < width:
        bounds.append((cursor, width))
    return bounds


def _row_slots(line: str, bounds: list[tuple[int, int]], spanning: bool, min_sep: int) -> list[tuple[int, int, int]]:
    """The cells of one line as (column, start, end), offsets within the line.

    A line that keeps to the separators is cut at the column bounds. A
    spanning line crosses them, so it is cut at its own gaps instead, each
    piece going to the first column that ends after the piece starts, and
    pieces that land in one column joined. Cutting it at the bounds would
    lose whatever text sits in a separator.
    """
    if not spanning:
        slots = []
        for c, (c0, c1) in enumerate(bounds):
            raw = line[c0:c1]
            content = raw.strip()
            if content:
                start = c0 + len(raw) - len(raw.lstrip())
                slots.append((c, start, start + len(content)))
        return slots
    ends = [c1 for _, c1 in bounds]
    joined: dict[int, tuple[int, int]] = {}
    for p0, p1 in _column_bounds(_blank_runs([line], len(line), min_sep), len(line)):
        raw = line[p0:p1]
        start = p0 + len(raw) - len(raw.lstrip())
        col = min(bisect_right(ends, start), len(bounds) - 1)
        joined[col] = (joined[col][0] if col in joined else start, p0 + len(raw.rstrip()))
    return [(c, s, e) for c, (s, e) in joined.items()]


def _grid_rows(
    text: _PageText, band: list[int], bounds: list[tuple[int, int]], spanning: int | None, min_sep: int
) -> list[list[TableCell | None]]:
    """Cut each band line into its cells. None where a slot is blank."""
    grid: list[list[TableCell | None]] = []
    for r, line_idx in enumerate(band):
        line = text.lines[line_idx]
        row_cells: list[TableCell | None] = [None] * len(bounds)
        for c, s, e in _row_slots(line, bounds, line_idx == spanning, min_sep):
            start = text.offsets[line_idx] + s
            row_cells[c] = TableCell(
                row=r, col=c, text=line[s:e], page=text.page, char_start=start, char_end=start + e - s
            )
        grid.append(row_cells)
    return grid


def _compact(grid: list[list[TableCell | None]], keep: list[int]) -> tuple[list[TableCell], int]:
    """Renumber cells onto the kept columns. Also counts multi cell rows."""
    cells = []
    multi = 0
    for row in grid:
        present = [row[c] for c in keep if row[c] is not None]
        if len(present) >= MULTI_CELL_ROW:
            multi += 1
        for new_c, c in enumerate(keep):
            cell = row[c]
            if cell is None:
                continue
            cell.col = new_c
            cells.append(cell)
    return cells, multi


def _text_grid_band(
    text: _PageText, band: list[int], params: _GridParams, spanning: int | None = None
) -> tuple[list[Table], list[str]]:
    """Judge one band as a single table. Returns it, or why it was rejected.

    The spanning line, when given, takes no part in finding the separators.
    """
    body = [text.lines[i] for i in band if i != spanning]
    width = max(len(ln) for ln in body)
    seps = _blank_runs(body, width, params.min_sep)
    if not seps:
        return [], []

    bounds = _column_bounds(seps, width)
    grid = _grid_rows(text, band, bounds, spanning, params.min_sep)

    # Drop columns nothing lands in, which is what a margin looks like.
    keep = [c for c in range(len(bounds)) if any(row[c] is not None for row in grid)]
    if len(keep) < params.min_cols:
        return [], []

    cells, multi = _compact(grid, keep)
    where = f"page {text.page} lines {band[0]}-{band[-1]}"
    if len(cells) < params.min_cells:
        return [], []
    if multi / len(grid) < params.min_multi:
        # Alignment that only one or two lines take part in is a coincidence
        # in a block of prose, not a column structure.
        return [], [f"{where}: only {multi} of {len(grid)} rows straddle a separator"]

    cells.sort(key=lambda c: (c.row, c.col))
    return [_assemble(text.page, len(grid), len(keep), TableMethod.TEXT_GRID, cells, params.tcfg)], []
