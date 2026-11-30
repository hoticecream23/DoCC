"""Table extraction v0.

The premise matches the knowledge graph: a wrong grid is worse than no grid.
So most of these tests assert that a cell lands exactly where it should, or
that a band the extractor cannot read is refused rather than guessed at.
"""

import json

import pytest

from baseline.pipeline import dumps, process_document
from baseline.schema import TableMethod
from baseline.tables import build_record, detect_tab_delimited, detect_text_grid
from baseline.tables.assemble import _is_header_row
from baseline.tables.geometry import _build_columns, _Cell, _Line, _segment_cells
from baseline.tables.text_grid import _blank_runs


@pytest.fixture(scope="module")
def tcfg(cfg):
    return cfg.tables


@pytest.fixture(scope="module")
def span_cfg(tcfg):
    """The tables config with the experimental spanning rows turned on."""
    return {**tcfg, "text_grid": {**tcfg["text_grid"], "spanning_rows": True}}


def _tables_for(path, cfg):
    """Run the pipeline on one file, then the table pass over its output."""
    record, sidecar = process_document(path, cfg)
    row = json.loads(dumps(record))
    words = [w.model_dump(mode="json") for w in sidecar.words]
    return row, build_record(row, words, cfg.tables)


def _grid(table):
    cells = {(c.row, c.col): c.text for c in table.cells}
    return [[cells.get((r, c), "") for c in range(table.n_cols)] for r in range(table.n_rows)]


# ------------------------------------------------------------- primitives


def _w(text, x0, x1, y0=0.0, y1=10.0, start=None):
    return {
        "text": text,
        "x0": x0,
        "x1": x1,
        "y0": y0,
        "y1": y1,
        "char_start": start,
        "char_end": None if start is None else start + len(text),
    }


def test_a_wide_gap_ends_a_cell_and_a_space_does_not():
    line = _Line(y0=0, y1=10, words=[_w("Widget", 0, 30), _w("assembly", 33, 70), _w("2500.00", 120, 160)])
    cells = _segment_cells(line, 0, gap_limit=8.0)
    assert [len(c.words) for c in cells] == [2, 1]


def test_a_column_needs_every_member_to_agree_not_just_one():
    """Complete linkage. Single linkage chains two columns through a straddler."""
    left = _Cell(row=0, x0=0, x1=40, y0=0, y1=10)
    straddler = _Cell(row=1, x0=30, x1=70, y0=10, y1=20)
    right = _Cell(row=2, x0=60, x1=100, y0=20, y1=30)
    cols, ambiguous = _build_columns([left, straddler, right], ratio=0.4)
    assert len(cols) > 1, "left and right must not be chained into one column"
    assert ambiguous == 0


def test_two_cells_from_one_row_never_share_a_column():
    a = _Cell(row=0, x0=0, x1=50, y0=0, y1=10)
    b = _Cell(row=0, x0=10, x1=60, y0=0, y1=10)
    cols, _ = _build_columns([a, b], ratio=0.4)
    assert len(cols) == 2


def test_blank_runs_are_the_columns_blank_on_every_line():
    lines = ["Date        Description   Debit", "01/03/2024  Opening        22.00"]
    runs = _blank_runs(lines, max(len(x) for x in lines), min_width=2)
    assert (10, 12) in runs


def test_a_row_of_numbers_is_not_a_header():
    from baseline.schema import TableCell

    row = [TableCell(row=0, col=0, text="45000.00", page=0), TableCell(row=0, col=1, text="7200.00", page=0)]
    assert not _is_header_row(row, 2, {"require_full_row": True, "max_digit_ratio": 0.1})


def test_a_full_row_of_labels_is_a_header():
    from baseline.schema import TableCell

    row = [TableCell(row=0, col=0, text="Qty", page=0), TableCell(row=0, col=1, text="Description", page=0)]
    assert _is_header_row(row, 2, {"require_full_row": True, "max_digit_ratio": 0.1})


# ------------------------------------------------------ geometry strategy


def test_invoice_line_items_come_out_of_the_boxes(corpus, cfg):
    row, rec = _tables_for(corpus / "invoice_native.pdf", cfg)
    assert len(rec.tables) == 1
    t = rec.tables[0]
    assert t.method == TableMethod.GEOMETRY
    assert (t.n_rows, t.n_cols) == (3, 4)
    assert t.header == ["Qty", "Description", "Rate", "Amount"]
    assert _grid(t)[1] == ["2", "Widget assembly", "2500.00", "5000.00"]
    assert _grid(t)[2] == ["1", "Freight and handling", "5000.00", "5000.00"]


def test_a_two_row_table_still_counts(corpus, cfg):
    """The purchase order has one line item. min_cells, not min_rows, is the gate."""
    _, rec = _tables_for(corpus / "purchase_order.pdf", cfg)
    assert len(rec.tables) == 1
    assert (rec.tables[0].n_rows, rec.tables[0].n_cols) == (2, 4)


def test_table_cells_slice_the_canonical_text_back(corpus, cfg):
    """The contract every offset in this repo lives under."""
    for name in ("invoice_native.pdf", "bank_statement.pdf", "purchase_order.pdf", "salary_slip.docx"):
        row, rec = _tables_for(corpus / name, cfg)
        full = row["text"]["full"]
        assert rec.verify_offsets(full) == [], name
        placed = [c for t in rec.tables for c in t.cells if c.char_start is not None]
        assert placed, name
        for c in placed:
            assert full[c.char_start : c.char_end] == c.text


# ----------------------------------------------------- text grid strategy


def test_the_table_is_found_inside_a_band_with_no_blank_lines(corpus, cfg):
    """A PDF text layer drops blank lines, so the whole page arrives fused.

    The letterhead above the table destroys the separators, so the run has to
    be searched for rather than assumed to be the band.
    """
    _, rec = _tables_for(corpus / "bank_statement.pdf", cfg)
    assert len(rec.tables) == 1
    t = rec.tables[0]
    assert t.method == TableMethod.TEXT_GRID
    assert t.header == ["Date", "Description", "Debit", "Credit", "Balance"]
    assert (t.n_rows, t.n_cols) == (5, 5)
    # The letterhead lines above the table are not rows of it.
    assert all("IFSC" not in c.text for c in t.cells)


def test_sparse_cells_stay_in_their_own_column(corpus, cfg):
    """Debit and Credit are mostly empty. Nothing may slide between them."""
    _, rec = _tables_for(corpus / "bank_statement.pdf", cfg)
    grid = _grid(rec.tables[0])
    assert grid[3] == ["12/03/2024", "Vendor payment", "22000.00", "", "114800.00"]
    assert grid[2] == ["05/03/2024", "NEFT Globex", "", "11800.00", "136800.00"]


def test_a_document_with_no_geometry_at_all_still_gets_tables(corpus, cfg):
    """docx has no boxes, so text_grid is the only strategy that can run."""
    _, rec = _tables_for(corpus / "salary_slip.docx", cfg)
    assert len(rec.tables) == 1
    t = rec.tables[0]
    assert t.method == TableMethod.TEXT_GRID
    assert (t.n_rows, t.n_cols) == (5, 2)
    # No digits-only header was invented for a table that has no header.
    assert t.header == []
    assert _grid(t)[0] == ["Basic Pay", "45000.00"]


def test_text_grid_cells_pick_up_geometry_when_the_document_has_any(corpus, cfg):
    """Offsets already place the cell, so the boxes are looked up, not guessed."""
    _, rec = _tables_for(corpus / "bank_statement.pdf", cfg)
    cells = rec.tables[0].cells
    assert all(c.x0 is not None for c in cells)


def test_prose_does_not_become_a_table(corpus, cfg):
    _, rec = _tables_for(corpus / "contract.txt", cfg)
    assert rec.tables == []


def test_a_label_value_block_is_not_a_table(corpus, cfg):
    _, rec = _tables_for(corpus / "id_card.txt", cfg)
    assert rec.tables == []


def test_alignment_only_a_couple_of_rows_share_is_refused(tcfg):
    """Two aligned lines in a block of prose is a coincidence, not a column."""
    body = "\n".join(
        [
            "alpha beta gamma delta epsilon zeta",
            "one  two",
            "three  four",
            "a much longer line of ordinary prose that runs on",
            "another long line of ordinary prose running on too",
        ]
    )
    tables, _ = detect_text_grid(0, body, 0, tcfg)
    assert tables == []


def _item_rows(n):
    return [f"Item{i:04d}      Widget      {i * 3:>6}      {i * 7.5:>9.2f}" for i in range(n)]


def test_a_long_table_band_is_searched_in_well_under_a_second_per_hundred_lines(tcfg):
    """The search once re-judged every sub run, cubic in band length: 200 lines took a minute."""
    import time

    n = tcfg["text_grid"]["max_band_lines"]
    body = "\n".join(_item_rows(n))
    t0 = time.perf_counter()
    tables, _ = detect_text_grid(0, body, 0, tcfg)
    assert time.perf_counter() - t0 < 5.0
    assert [(t.n_rows, t.n_cols) for t in tables] == [(n, 4)]


def _wide_row_body():
    rows = _item_rows(10)
    rows[4] = "Item0004      Combined-description-spanning-columns-two-and-three"
    return "\n".join(rows)


def test_spanning_rows_are_off_by_default_and_the_wide_row_splits_the_table(tcfg):
    """Spanning rows are experimental. Off, the output is the search before they existed."""
    assert tcfg["text_grid"]["spanning_rows"] is False
    tables, _ = detect_text_grid(0, _wide_row_body(), 50, tcfg)
    assert [(t.n_rows, t.n_cols) for t in tables] == [(4, 4), (5, 4)]
    assert all("Combined" not in c.text for t in tables for c in t.cells)


def test_one_wide_row_rides_along_instead_of_splitting_the_table(span_cfg):
    """A row that crosses the separators once split this table in two and was dropped."""
    body = _wide_row_body()
    tables, _ = detect_text_grid(0, body, 50, span_cfg)
    assert [(t.n_rows, t.n_cols) for t in tables] == [(10, 4)]
    wide = sorted((c.col, c.text) for c in tables[0].cells if c.row == 4)
    assert wide == [(0, "Item0004"), (1, "Combined-description-spanning-columns-two-and-three")]
    assert all(body[c.char_start - 50 : c.char_end - 50] == c.text for c in tables[0].cells)


_ITEMS = [
    "Item                  Qty       Amount",
    "Widget                  2        20.00",
    "Gadget                  1         5.00",
    "Sprocket                4        12.00",
]


def test_a_spanning_row_never_pulls_in_prose_letterhead_or_a_second_table(span_cfg):
    """A sentence or letterhead line once rode along as the spanning row, joining lines that are no table."""
    above = ["Tax Invoice           No. 4471", "This invoice is issued under the terms of the master supply agreement."]
    below = ["Bill To:              Ship To: ACME Trading LLC", "Page 1 of 2", "INVOICE"]
    vat = [
        "VAT rate              Net          VAT",
        "5%                  37.00         1.85",
        "0%                   0.00         0.00",
    ]
    between = "Payment is due within thirty days. VAT summary for this invoice follows."
    for lines, want in [
        (above + _ITEMS, [(4, 3)]),
        (_ITEMS + below, [(4, 3)]),
        (_ITEMS + [between] + vat, [(4, 3), (3, 3)]),
    ]:
        tables, _ = detect_text_grid(0, "\n".join(lines), 0, span_cfg)
        assert [(t.n_rows, t.n_cols) for t in tables] == want
        assert tables[0].header == ["Item", "Qty", "Amount"]


def test_values_pushed_out_of_their_columns_are_not_joined_into_one_cell(span_cfg):
    """An overflowing description once put Qty, Price and Amount into one Amount cell."""
    body = "\n".join(
        [
            "Description          Qty     Price    Amount",
            "Widget                 2     10.00     20.00",
            "Gadget                 1      5.00      5.00",
            "Extra long description text here   3   5.00   15.00",
            "Sprocket               4      3.00     12.00",
            "Bolt                   9      1.00      9.00",
        ]
    )
    tables, _ = detect_text_grid(0, body, 0, span_cfg)
    assert [(t.n_rows, t.n_cols) for t in tables] == [(3, 4), (2, 4)]
    assert all("15.00" not in c.text for t in tables for c in t.cells)


def test_a_header_and_one_row_that_merges_its_columns_is_still_a_table(span_cfg):
    """The merging last line was taken as a spanning row and never judged, so this gave nothing."""
    body = "Inv  No      Date          Amount\nINV-2231     2026-01-03    1,200.00"
    tables, _ = detect_text_grid(0, body, 0, span_cfg)
    assert [_grid(t) for t in tables] == [[["Inv  No", "Date", "Amount"], ["INV-2231", "2026-01-03", "1,200.00"]]]


def test_a_tab_or_no_break_space_in_a_spanning_row_gives_no_empty_cell(span_cfg):
    """A piece that was only a tab became an empty cell whose end came before its start."""
    for tail in ["   \t", "   \xa0", "   \t   more"]:
        rows = _item_rows(6)
        rows[3] = "Item0003      Combined-description-spanning-past-the-edge" + tail
        body = "\n".join(rows)
        tables, _ = detect_text_grid(0, body, 7, span_cfg)
        cells = [c for t in tables for c in t.cells]
        assert cells
        assert all(c.char_start < c.char_end and c.text == c.text.strip() for c in cells)
        assert all(body[c.char_start - 7 : c.char_end - 7] == c.text for c in cells)
        if "more" not in tail:
            wide = sorted((c.col, c.text) for c in cells if c.row == 3)
            assert wide == [(0, "Item0003"), (1, "Combined-description-spanning-past-the-edge")]


def test_a_staircase_band_with_nothing_to_find_is_searched_quickly(tcfg):
    """Every line opened a new column and nothing was accepted, so nothing was pruned: 400 lines took 422 s."""
    import time

    n = tcfg["text_grid"]["max_band_lines"]
    for lines in ([" " * (3 * k) + "x" for k in range(n)], ["x" + " " * (3 * k + 2) + "x" for k in range(n)]):
        t0 = time.perf_counter()
        detect_text_grid(0, "\n".join(lines), 0, tcfg)
        assert time.perf_counter() - t0 < 5.0


def test_a_wide_amount_one_space_from_its_price_is_not_carried_as_a_spanning_row(span_cfg):
    """The last piece ran on inside the table, so Unit Price got two numbers and Amount none."""
    rows = [
        ("No", "Description", "Qty", "Unit Price", "Amount"),
        ("1", "Steel pipe 2in schedule 40", "120", "45.50", "5,460.00"),
        ("2", "Cement OPC 50kg bag", "300", "18.25", "5,475.00"),
        ("3", "Scaffolding rental 30 days", "950", "1,250.00", "1,187,500.00"),
        ("4", "Labour charges site work", "40", "95.00", "3,800.00"),
        ("5", "Transport Dubai to Abu Dhabi", "2", "750.00", "1,500.00"),
    ]
    body = "\n".join(f"{a:<4}{b:<30}{c:>6}{d:>12}{e:>13}" for a, b, c, d, e in rows)
    tables, _ = detect_text_grid(0, body, 0, span_cfg)
    assert [(t.n_rows, t.n_cols) for t in tables] == [(3, 5), (2, 5)]
    assert all("1,187,500.00" not in c.text for t in tables for c in t.cells)


def test_a_spanning_run_never_strands_a_row_the_plain_search_keeps(span_cfg):
    """A five row run through the wrapped line won and left the last row alone, below min_rows."""
    body = "\n".join(
        [
            "2   Fuel surcharge                      41      822.40   33,718.37",
            "3   Fuel surcharge                     480      289.75  139,078.03",
            "4   Electrical cable 4mm copper with extended specification and delivery to site",
            "                                       184      492.62    90,642.44",
            "5   Consulting services November        18      537.31     9,671.55",
            "6   Printer toner HP 85A                 9       566.24    5,096.12",
        ]
    )
    tables, _ = detect_text_grid(0, body, 0, span_cfg)
    assert [(t.n_rows, t.n_cols) for t in tables] == [(2, 5), (3, 5)]
    assert any(c.text == "5,096.12" for t in tables for c in t.cells)


def _statement_after_prose(prose, rows):
    words = "pos purchase transfer atm withdrawal salary fee interest cheque".split()
    lines = ["  " + " ".join(words[(k + m) % len(words)] for m in range(7)) + ".  see terms" for k in range(prose)]
    lines.append(f"{'Date':<12}{'Description':<40}{'Debit':>12}{'Credit':>12}{'Balance':>14}")
    for k in range(rows):
        desc = f"CARD PURCHASE {k}"
        lines.append(f"{k % 28 + 1:02d}/11/2026  {desc:<40}{k + 1:>12,.2f}{'':>12}{9000 - k:>14,.2f}")
    return "\n".join(lines)


def test_a_statement_after_long_indented_prose_in_one_band_is_found(tcfg):
    """Judging every one column prose run spent the search budget, and the statement was lost."""
    import time

    t0 = time.perf_counter()
    tables, _ = detect_text_grid(0, _statement_after_prose(250, 30), 0, tcfg)
    assert time.perf_counter() - t0 < 5.0
    assert [(t.n_rows, t.n_cols) for t in tables] == [(31, 5)]


def test_a_band_that_spends_the_search_budget_is_abstained_with_its_reason(tcfg, monkeypatch, caplog):
    """A search cut short once returned the best table so far, which could be the wrong one."""
    import logging

    from baseline.tables import text_grid

    monkeypatch.setattr(text_grid, "_SEARCH_BUDGET", 500)
    with caplog.at_level(logging.WARNING):
        tables, why = detect_text_grid(3, _statement_after_prose(40, 30), 0, tcfg)
    assert tables == []
    assert why == ["page 3 lines 0-70: search budget spent, band abstained"]
    assert [r.getMessage() for r in caplog.records] == ["text grid search budget spent, band abstained"]
    assert caplog.records[0].where == "page 3 lines 0-70"


# ------------------------------------------------------------- abstention


def test_a_band_that_does_not_line_up_is_refused_not_guessed(corpus, cfg):
    """Space aligned text rendered in a proportional font loses its columns.

    The header drifts off its own data, so geometry finds more columns than
    the widest row has cells. That is unreadable, and it must say so.
    """
    row, sidecar = process_document(corpus / "bank_statement.pdf", cfg)
    words = [w.model_dump(mode="json") for w in sidecar.words]
    from baseline.tables import detect_geometry

    tables, abstained = detect_geometry(0, words, row.text.full, cfg.tables)
    assert tables == []
    assert any("columns but the widest row holds" in a for a in abstained)


def test_an_abstention_is_recorded_with_its_reason(corpus, cfg):
    _, rec = _tables_for(corpus / "bank_statement.pdf", cfg)
    assert rec.diagnostics.abstained, "a refusal must leave a trace"


def test_geometry_declining_hands_over_to_text_grid(corpus, cfg):
    """First hit wins, so a strategy that abstains does not block the next."""
    _, rec = _tables_for(corpus / "bank_statement.pdf", cfg)
    assert rec.diagnostics.strategies_tried == ["tab_delimited", "geometry", "text_grid"]
    assert rec.tables and rec.tables[0].method == TableMethod.TEXT_GRID


def test_a_missing_sidecar_is_not_an_error(corpus, cfg):
    """Boxes are optional. Without them text_grid simply carries the load."""
    row, _ = _tables_for(corpus / "bank_statement.pdf", cfg)
    rec = build_record(row, [], cfg.tables)
    assert rec.diagnostics.errors == []
    assert len(rec.tables) == 1
    assert all(c.x0 is None for c in rec.tables[0].cells)


# ------------------------------------------------------------- guarantees


def test_the_pass_is_reproducible(corpus, cfg):
    row, _ = _tables_for(corpus / "invoice_native.pdf", cfg)
    record, sidecar = process_document(corpus / "invoice_native.pdf", cfg)
    words = [w.model_dump(mode="json") for w in sidecar.words]
    a = build_record(row, words, cfg.tables).model_dump(mode="json")
    b = build_record(row, words, cfg.tables).model_dump(mode="json")
    a["diagnostics"]["timings_ms"] = b["diagnostics"]["timings_ms"] = {}
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_the_document_record_is_not_touched(corpus, cfg):
    """Tables are a separate pass. The frozen record must come back unchanged."""
    record, sidecar = process_document(corpus / "invoice_native.pdf", cfg)
    before = dumps(record)
    words = [w.model_dump(mode="json") for w in sidecar.words]
    build_record(json.loads(before), words, cfg.tables)
    assert dumps(record) == before


def test_no_column_or_table_vocabulary_is_hardcoded():
    """Config over code, same rule the rest of the pipeline lives under."""
    from pathlib import Path

    pkg = Path(__file__).resolve().parents[2] / "baseline" / "tables"
    files = sorted(pkg.glob("*.py"))
    # An empty glob would pass this test vacuously, so insist the package is there.
    assert files, "baseline/tables/ has moved; point this test at it"
    body = "".join(p.read_text(encoding="utf-8") for p in files).lower()
    for word in ("qty", "invoice", "debit", "credit", "balance", "hsn"):
        assert word not in body, f"{word!r} is domain vocabulary, it belongs in yaml"


def test_thresholds_come_from_config_not_defaults(corpus, cfg):
    """Raising min_cells past the table's size must suppress it."""
    strict = dict(cfg.tables)
    strict["min_cells"] = 999
    row, _ = _tables_for(corpus / "invoice_native.pdf", cfg)
    record, sidecar = process_document(corpus / "invoice_native.pdf", cfg)
    words = [w.model_dump(mode="json") for w in sidecar.words]
    assert build_record(row, words, strict).tables == []


def test_v0_never_claims_a_merged_cell(corpus, cfg):
    """Spans are in the schema and always 1. Saying so is the point of them."""
    for name in ("invoice_native.pdf", "bank_statement.pdf", "salary_slip.docx"):
        _, rec = _tables_for(corpus / name, cfg)
        for t in rec.tables:
            assert all(c.row_span == 1 and c.col_span == 1 for c in t.cells), name


# ------------------------------------------------------------- .docx tables


def test_a_word_table_comes_out_cell_for_cell(tmp_path, cfg):
    """A .docx table reaches the text tab joined, which text_grid cannot see."""
    import docx

    d = docx.Document()
    d.add_paragraph("Annealing cycles, revised")
    t = d.add_table(rows=3, cols=3)
    for r, row in enumerate(
        [["Work Center", "Thk", "Cycle"], ["SPD-Bell", "<=6mm", "600C/2hrs"], ["HRD-Bell", "6-10 mm", "680C/1hr"]]
    ):
        for c, text in enumerate(row):
            t.cell(r, c).text = text
    path = tmp_path / "plan.docx"
    d.save(path)

    row, rec = _tables_for(path, cfg)
    assert [tb.method for tb in rec.tables] == [TableMethod.TAB_DELIMITED]
    table = rec.tables[0]
    assert _grid(table) == [
        ["Work Center", "Thk", "Cycle"],
        ["SPD-Bell", "<=6mm", "600C/2hrs"],
        ["HRD-Bell", "6-10 mm", "680C/1hr"],
    ]
    assert table.header == ["Work Center", "Thk", "Cycle"]
    full = row["text"]["full"]
    assert all(full[c.char_start : c.char_end] == c.text for c in table.cells)
    assert rec.diagnostics.errors == []


def test_a_change_in_tab_count_ends_the_table(tcfg):
    """Rows of one table share a column count. A line that differs is not in it."""
    body = "\n".join(
        [
            "Name\tQty\tRate",
            "Bolt\t2\t10.00",
            "Nut\t4\t2.50",
            "Signed:\tA. Person",
            "Prepared by the stores team",
        ]
    )
    tables, _ = detect_tab_delimited(0, body, 0, tcfg)
    assert [_grid(t) for t in tables] == [[["Name", "Qty", "Rate"], ["Bolt", "2", "10.00"], ["Nut", "4", "2.50"]]]


def test_one_tabbed_line_is_not_a_table(tcfg):
    body = "HOD QA\t\t\tHOD Operations\t\t\tHOD R&D\nPlain prose follows here."
    tables, _ = detect_tab_delimited(0, body, 0, tcfg)
    assert tables == []


# ------------------------------------------------------------- failure paths


def test_a_strategy_that_raises_is_recorded_not_raised(corpus, cfg, tcfg, monkeypatch):
    import baseline.tables.records as records

    def boom(*a, **k):
        raise ValueError("bad page")

    monkeypatch.setattr(records, "detect_text_grid", boom)
    row, _ = _tables_for(corpus / "bank_statement.pdf", cfg)
    rec = build_record(row, [], {**tcfg, "strategies": ["text_grid", "nonsense"]})
    assert rec.tables == []
    assert rec.diagnostics.errors == ["text_grid: ValueError: bad page", "unknown strategy 'nonsense'"]
    assert rec.diagnostics.strategies_tried == ["text_grid"]


def test_a_corrupt_sidecar_reads_as_no_words(tmp_path):
    from baseline.tables import load_words

    (tmp_path / "abc.json.gz").write_bytes(b"not gzip")
    assert load_words(tmp_path, "abc") == []
    assert load_words(tmp_path, "missing") == []


def test_the_whole_pass_writes_records_and_a_report(corpus, cfg, tmp_path):
    from baseline.tables import build

    row, _ = _tables_for(corpus / "bank_statement.pdf", cfg)
    inp = tmp_path / "results.jsonl"
    inp.write_text(json.dumps(row) + "\n", encoding="utf-8")
    bdir = tmp_path / "results.jsonl.bboxes"
    bdir.mkdir()
    (bdir / f"{row['doc_id']}.json.gz").write_bytes(b"corrupt")  # falls back to no boxes
    res = build(
        inp, tmp_path / "tables.jsonl", cfg.tables, report_path=tmp_path / "tables.md", deterministic_timings=True
    )
    st = res["stats"]
    assert (st["documents"], st["documents_with_tables"], st["tables"], st["errors"]) == (1, 1, 1, 0)
    assert sum(st["by_method"].values()) == 1
    lines = (tmp_path / "tables.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["doc_id"] == row["doc_id"]
    assert (tmp_path / "tables.md").read_text(encoding="utf-8").startswith("# Tables")
