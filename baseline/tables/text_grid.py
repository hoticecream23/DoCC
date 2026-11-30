"""The text grid strategy: columns from whitespace in the canonical text.

The only signal available for .txt and .docx, which carry no geometry at all.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from dataclasses import dataclass
from itertools import accumulate
from typing import Any

from ..logging_setup import get_logger
from ..schema import Table, TableCell, TableMethod
from .assemble import _assemble

log = get_logger(__name__)

# A row straddles a separator when it has at least this many cells.
MULTI_CELL_ROW = 2
# Float slack on the rows-straddling bound, so rounding never prunes a run
# that min_multi_cell_rows would accept.
_SLACK = 1e-9
# ponytail: a band's search stops after this many units of work and the band
# is abstained, with its reason, rather than given a table that a full search
# might not pick. That is about a second at worst; a 400 line table of 100
# columns uses under 200,000, so only adversarial bands get near it. If a
# real page does, make the search share work across start lines instead of
# raising this.
_SEARCH_BUDGET = 1_000_000


@dataclass(frozen=True)
class _GridParams:
    """Thresholds for one page, read once from the tables config."""

    min_sep: int
    min_rows: int
    min_cols: int
    min_cells: int
    min_multi: float
    max_band_lines: int
    spanning: bool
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
            spanning=bool(tcg.get("spanning_rows", False)),
            tcfg=tcfg,
        )


@dataclass(frozen=True)
class _PageText:
    """One page split into lines, with each line's offset, content mask and pieces.

    The masks and pieces are worked out once per page, so the searches
    either side of a table do not work them out again.
    """

    page: int
    lines: list[str]
    offsets: list[int]
    masks: list[int]
    pieces: list[list[tuple[int, int]]]


def _content_mask(line: str) -> int:
    """Bit j is set when column j of the line holds anything but a space."""
    return int("".join("0" if ch == " " else "1" for ch in reversed(line)) or "0", 2)


def _mask_runs(mask: int, width: int, min_width: int) -> list[tuple[int, int]]:
    """Column ranges below width, at least min_width wide, with no bit set."""
    bits = format(mask, f"0{width}b")[::-1][:width]
    return [m.span() for m in re.finditer(f"0{{{max(min_width, 1)},}}", bits)]


def _column_count(mask: int, width: int, min_width: int) -> tuple[bool, int, int]:
    """Whether the mask has a separator, how many column bounds it has, and where they start.

    Bit k of the third value is set when a column starts at k. The same
    answer as listing them with _mask_runs and _column_bounds, from a few
    whole-int operations, so a run can be judged on every line it grows by
    without listing its columns.
    """
    full = (1 << width) - 1
    sep = full & ~mask
    for _ in range(max(min_width, 1) - 1):
        sep &= sep >> 1  # bit k: blank from k to k + min_width - 1
    found = sep != 0
    for _ in range(max(min_width, 1) - 1):
        sep |= sep << 1  # back out to the whole blank run
    cols = full & ~sep
    starts = cols & ~(cols << 1)
    return found, starts.bit_count(), starts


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
    masks = [_content_mask(ln) for ln in raw_lines]
    text = _PageText(page, raw_lines, offsets, masks, [_pieces(ln, params.min_sep) for ln in raw_lines])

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


def _best_sub_run(
    text: _PageText, band: list[int], params: _GridParams, budget: list[int]
) -> tuple[int, int, int | None] | None:
    """Best sub run of the band as (start, end, spanning line), or None.

    Each run grows one line at a time and keeps the union of its lines'
    content, so its column count updates in one step rather than being judged
    again from scratch. Columns are listed and lines cut into cells only for
    a run that could still beat the best so far, and only the lines added
    since the last cut. A line's cells hang on the column starts alone, so
    the cut lines are kept until a start below the run's old width moves,
    which keeps a long band roughly quadratic rather than cubic. A run stops
    growing once no longer run from its start can have enough rows straddling
    a separator, which only a line with two pieces of its own can do.

    Plain runs are searched first, exactly as without spanning rows. Runs that
    carry a spanning row are searched after, win only with a strictly better
    table, and must hold the best plain run, so they never strand its rows.

    Each step spends one unit of budget[0], and each judgement one more per
    column and per piece it cuts. Once it is spent the search stops and the
    caller abstains.
    """
    pieces = [text.pieces[k] for k in band]
    # gain[t] - gain[i] bounds how far rows i..t-1 can clear min_multi, and
    # reach[t] is the best gain at or after t.
    gain = list(accumulate((float(len(p) >= MULTI_CELL_ROW) - params.min_multi for p in pieces), initial=0.0))
    reach = list(accumulate(reversed(gain), max))[::-1]
    cut = list(accumulate(map(len, pieces), initial=0))  # cut[t] - cut[k]: pieces in rows k..t-1
    best_key = (0, 0)
    best: tuple[int, int, int | None] | None = None
    merging: set[int] = set()  # starts whose plain run met a line merging its columns
    for allow in (False, True) if params.spanning else (False,):
        plain = best[:2] if best else (-1, 0)  # the best plain run, (start, end)
        for i in range(len(band)):
            if allow and (i not in merging or i > plain[0]):
                continue  # its run with a spanning row is the plain run, or misses the best one
            mask, width, n_cols, starts, has_seps, filled, cells, multi = 0, 0, 0, 0, False, set[int](), 0, 0
            spanning: int | None = None
            bounds: list[tuple[int, int]] = []  # listed when first needed
            got: list[list[tuple[int, int, int]]] = []  # each row's slots, cut at bounds
            for rows, j in enumerate(range(i, len(band)), start=1):
                budget[0] -= 1
                if budget[0] < 0:
                    return None
                if reach[j + 1] < gain[i] - _SLACK:
                    break
                new_mask, new_width = mask | text.masks[band[j]], max(width, len(text.lines[band[j]]))
                if (new_mask, new_width) != (mask, width):
                    new_has_seps, new_cols, new_starts = _column_count(new_mask, new_width, params.min_sep)
                    if not allow and j - i >= params.min_rows and new_cols < n_cols:
                        merging.add(i)
                    if allow and spanning is None and j - i >= params.min_rows and new_cols < n_cols:
                        bounds = bounds or _column_bounds(_mask_runs(mask, width, params.min_sep), width)
                        budget[0] -= len(bounds)
                        if _row_slots(pieces[j], bounds, spanning=True):
                            # One line that would merge the run's columns is
                            # carried as a spanning row instead, so it neither
                            # splits the table nor coarsens every other row.
                            spanning = j
                            continue
                    if (new_starts ^ starts) & ((1 << width) - 1) or spanning is not None:
                        # A plain row's cells hang on the column starts below
                        # its end alone, so it is cut again only when one moves.
                        got, filled, cells, multi = [], set(), 0, 0
                    mask, width, has_seps, n_cols, starts = new_mask, new_width, new_has_seps, new_cols, new_starts
                    bounds = []
                if allow and (spanning is None or j - spanning < params.min_rows):
                    # Still the plain run, judged already, or too few table
                    # lines below the spanning row to call it inside a table.
                    continue
                if rows < params.min_rows or not has_seps or n_cols < params.min_cols or (n_cols, rows) <= best_key:
                    continue
                bounds = bounds or _column_bounds(_mask_runs(mask, width, params.min_sep), width)
                budget[0] -= len(bounds) + cut[j + 1] - cut[i + len(got)]
                new_rows = [_row_slots(pieces[k], bounds, k == spanning) for k in range(i + len(got), j + 1)]
                got += new_rows
                # The run's filled columns, cells and multi cell rows, kept up
                # as it grows: _table_columns on every row each time is cubic.
                filled, cells, multi = (
                    filled.union(*({c for c, _, _ in slots} for slots in new_rows)),
                    cells + sum(map(len, new_rows)),
                    multi + sum(len(slots) >= MULTI_CELL_ROW for slots in new_rows),
                )
                if spanning is not None and not got[spanning - i]:
                    break  # a later line moved the columns out from under it
                if (
                    len(filled) < params.min_cols
                    or cells < params.min_cells
                    or multi / rows < params.min_multi
                    or (len(filled), rows) <= best_key
                ):
                    continue
                if spanning is not None and (
                    j + 1 < plain[1]
                    or (above := _table_columns(got[: spanning - i], params)) is None
                    or above != _table_columns(got[spanning - i + 1 :], params)
                ):
                    # A spanning row only joins two tables that fill the same
                    # columns. It never pulls in lines, a letterhead, a
                    # sentence or a different table, that are not that table
                    # without it.
                    continue
                best_key, best = (len(filled), rows), (i, j + 1, None if spanning is None else band[spanning])
    return best


def _table_columns(rows: list[list[tuple[int, int, int]]], params: _GridParams) -> set[int] | None:
    """Columns that rows already cut into slots fill, or None if they are no table alone."""
    cols = {c for slots in rows for c, _, _ in slots}
    cells = sum(len(slots) for slots in rows)
    multi = sum(len(slots) >= MULTI_CELL_ROW for slots in rows)
    if (
        len(rows) >= max(params.min_rows, 1)
        and len(cols) >= params.min_cols
        and cells >= params.min_cells
        and multi / len(rows) >= params.min_multi
    ):
        return cols
    return None


def _search_band(
    text: _PageText, band: list[int], params: _GridParams, budget: list[int] | None = None
) -> tuple[list[Table], list[str]]:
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
    long description in its last cell. It rides along as a spanning row, so
    it does not split the table in two or drop out of it.

    The band and the searches either side of its table share one budget.
    """
    if len(band) > params.max_band_lines:
        # Quadratic search is not worth it on a wall of text, and a wall of
        # text is not a table. Judge the band as it stands and move on.
        return _text_grid_band(text, band, params)
    if budget is None:
        budget = [_SEARCH_BUDGET]

    best = _best_sub_run(text, band, params, budget)
    if budget[0] < 0:
        # A search cut short may hold a run a full search would not pick.
        where = f"page {text.page} lines {band[0]}-{band[-1]}"
        log.warning("text grid search budget spent, band abstained", extra={"where": where})
        return [], [f"{where}: search budget spent, band abstained"]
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
            got, why = _search_band(text, side, params, budget)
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


def _pieces(line: str, min_sep: int) -> list[tuple[int, int]]:
    """The line cut at its own gaps, as (start, end) of each stripped piece.

    Pieces that are only whitespace, a tab or a no-break space, are left out.
    """
    out = []
    for p0, p1 in _column_bounds(_blank_runs([line], len(line), min_sep), len(line)):
        raw = line[p0:p1]
        if raw.strip():
            out.append((p0 + len(raw) - len(raw.lstrip()), p0 + len(raw.rstrip())))
    return out


def _row_slots(
    pieces: list[tuple[int, int]], bounds: list[tuple[int, int]], spanning: bool
) -> list[tuple[int, int, int]]:
    """The cells of one line as (column, start, end), from its pieces.

    A line that keeps to the separators has each piece inside one column, and
    pieces in one column are joined, which is the line cut at the bounds and
    stripped. A spanning line crosses the separators. It is taken only when
    it keeps to the columns up to its last piece, which runs on past the
    table's right edge: two pieces or more, each starting inside a column of
    its own, each but the last ending inside it. Anything else, a sentence,
    values pushed out of their columns, or two values one space apart, gives
    no cells, so it is never carried.
    """
    slots: list[tuple[int, int, int]] = []
    for n, (s, e) in enumerate(pieces):
        c = bisect_left(bounds, (s + 1, 0)) - 1  # the last column starting at or before s
        if not spanning and slots and slots[-1][0] == c:
            slots[-1] = (c, slots[-1][1], e)
        elif not spanning:
            slots.append((c, s, e))
        elif (
            c < 0
            or s >= bounds[c][1]
            or (slots and c == slots[-1][0])
            or (e > bounds[c][1] and (n < len(pieces) - 1 or e <= bounds[-1][1]))
        ):
            return []
        else:
            slots.append((c, s, e))
    return [] if spanning and len(slots) < MULTI_CELL_ROW else slots


def _grid_rows(
    text: _PageText, band: list[int], bounds: list[tuple[int, int]], spanning: int | None
) -> list[list[TableCell | None]]:
    """Cut each band line into its cells. None where a slot is blank."""
    grid: list[list[TableCell | None]] = []
    for r, line_idx in enumerate(band):
        line = text.lines[line_idx]
        row_cells: list[TableCell | None] = [None] * len(bounds)
        for c, s, e in _row_slots(text.pieces[line_idx], bounds, line_idx == spanning):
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
    body = [i for i in band if i != spanning]
    width = max(len(text.lines[i]) for i in body)
    mask = 0
    for i in body:
        mask |= text.masks[i]
    seps = _mask_runs(mask, width, params.min_sep)
    if not seps:
        return [], []

    bounds = _column_bounds(seps, width)
    grid = _grid_rows(text, band, bounds, spanning)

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
