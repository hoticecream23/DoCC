"""Offset correctness on synthetic documents.

The whole contract rests on text.full[char_start:char_end] == value. If these
fail, every downstream score is measuring the wrong span.
"""

import re
import time
from dataclasses import replace

import pytest

from baseline.metadata import OffsetMismatch, extract_fields
from baseline.schema import (
    PAGE_SEP,
    MetadataMethod,
    build_canonical_text,
    page_for_offset,
    page_spans,
)

PAGE_A = (
    "TAX INVOICE\n"
    "Invoice No: INV-2024-0042\n"
    "Invoice Date: 14/03/2024\n"
    "GSTIN: 27AAPFU0939F1ZV\n"
    "PAN: AAPFU0939F\n"
)
PAGE_B = "Grand Total: Rs. 11,800.00\n" "IFSC: HDFC0001234\n" "Aadhaar: 2698 3765 4322\n"
PAGE_C = "Account Number: 502010123456789\nEmail: pay@acme.example\n"


# ---------------------------------------------------------------- canonical text


def test_canonical_text_is_pages_joined_by_the_separator():
    pages = [PAGE_A, PAGE_B, PAGE_C]
    full = build_canonical_text(pages)
    assert full == PAGE_SEP.join(pages)
    assert full.count(PAGE_SEP) == len(pages) - 1


def test_page_spans_slice_back_to_the_pages():
    pages = [PAGE_A, PAGE_B, PAGE_C]
    full = build_canonical_text(pages)
    for i, (s, e) in enumerate(page_spans(pages)):
        assert full[s:e] == pages[i]


def test_page_spans_handle_empty_pages():
    pages = ["", "abc", "", "de"]
    full = build_canonical_text(pages)
    for i, (s, e) in enumerate(page_spans(pages)):
        assert full[s:e] == pages[i]


def test_page_for_offset_maps_into_the_right_page():
    pages = [PAGE_A, PAGE_B, PAGE_C]
    spans = page_spans(pages)
    for i, (s, e) in enumerate(spans):
        assert page_for_offset(spans, s) == i
        assert page_for_offset(spans, max(s, e - 1)) == i


def test_single_page_canonical_text_has_no_separator():
    assert build_canonical_text([PAGE_A]) == PAGE_A


# ---------------------------------------------------------------- extraction offsets


@pytest.mark.parametrize(
    "pages",
    [
        [PAGE_A],
        [PAGE_A, PAGE_B],
        [PAGE_A, PAGE_B, PAGE_C],
        ["", PAGE_A, "", PAGE_B],  # empty pages must not shift anything
        [PAGE_C, PAGE_A, PAGE_B],  # order must not matter
    ],
)
def test_every_field_offset_slices_back_to_its_value(cfg, pages):
    full = build_canonical_text(pages)
    fields, errors = extract_fields(full, pages, cfg, doc_class="invoice")
    assert fields, "expected at least one field"
    for f in fields:
        assert full[f.char_start : f.char_end] == f.value


def test_offsets_stay_correct_past_a_page_break(cfg):
    """Fields on page 2 are the ones a naive implementation gets wrong."""
    pages = [PAGE_A, PAGE_B]
    full = build_canonical_text(pages)
    fields, _ = extract_fields(full, pages, cfg, doc_class="invoice")
    by_name = {f.field: f for f in fields}

    assert by_name["ifsc"].page == 1
    assert by_name["total_amount"].page == 1
    assert by_name["gstin"].page == 0
    for f in fields:
        assert full[f.char_start : f.char_end] == f.value


def test_page_attribution_matches_the_span_table(cfg):
    pages = [PAGE_A, PAGE_B, PAGE_C]
    full = build_canonical_text(pages)
    spans = page_spans(pages)
    fields, _ = extract_fields(full, pages, cfg, doc_class="invoice")
    for f in fields:
        s, e = spans[f.page]
        assert s <= f.char_start <= e, f"{f.field} attributed to the wrong page"


def test_leading_page_shifts_offsets_by_exactly_the_separator(cfg):
    """Prepending a page must move every offset by len(page) + len(PAGE_SEP)."""
    base_pages = [PAGE_A]
    base_full = build_canonical_text(base_pages)
    base, _ = extract_fields(base_full, base_pages, cfg, doc_class="invoice")

    prefix = "COVER SHEET"
    pages = [prefix, PAGE_A]
    full = build_canonical_text(pages)
    shifted, _ = extract_fields(full, pages, cfg, doc_class="invoice")

    delta = len(prefix) + len(PAGE_SEP)
    a = {f.field: f.char_start for f in base}
    b = {f.field: f.char_start for f in shifted}
    for name in set(a) & set(b):
        assert b[name] == a[name] + delta, name


def test_no_field_offset_runs_past_the_text(cfg):
    pages = [PAGE_A, PAGE_B]
    full = build_canonical_text(pages)
    fields, _ = extract_fields(full, pages, cfg, doc_class="invoice")
    for f in fields:
        assert 0 <= f.char_start <= f.char_end <= len(full)


def test_a_char_that_lengthens_when_lowered_does_not_shift_offsets(cfg):
    """U+0130 lowers to two chars; label hits must still index the original text."""
    full = "İ" * 5 + " Invoice No: INV-2024-0042\nDue Date: 15/03/2025\nTotal Amount: 1,250.00\n"
    fields, _ = extract_fields(full, [full], cfg, doc_class="invoice")
    got = {f.field: f.value for f in fields}
    assert got["invoice_number"] == "INV-2024-0042"
    assert got["due_date"] == "15/03/2025"
    assert got["total_amount"] == "1,250.00"


def test_a_value_across_the_anchor_window_edge_is_read_whole(cfg):
    """A cut at the window edge let 15/03/2025 read as 15/03/20 (2020)."""
    full = "Due Date:" + " " * 51 + "15/03/2025\n"
    fields, _ = extract_fields(full, [full], cfg, doc_class="invoice")
    assert [f.value for f in fields if f.field == "due_date"] == ["15/03/2025"]


def test_a_label_followed_by_a_megabyte_without_a_value_reads_only_a_bounded_slice(cfg):
    """Each label hit here has about 1 MB after it and no value; reading the rest per hit took hours."""
    due = next(f for f in cfg.field_defs if f["name"] == "due_date")
    one = replace(cfg, fields={**cfg.fields, "fields": [due], "templates": []})
    full = "Due Date: n/a\n" * 75_000
    start = time.perf_counter()
    assert extract_fields(full, [full], one, doc_class="invoice") == ([], [])
    assert time.perf_counter() - start < 10


def test_a_value_far_past_the_window_is_not_read_through_a_caret_prefix(cfg):
    """The window bounds the value start: a ^ pattern took a number 150 spaces past the label."""
    full = "Invoice No:" + " " * 150 + "4500012345\nTotal: 100.00\n"
    fields, _ = extract_fields(full, [full], cfg, doc_class="invoice")
    assert [f.value for f in fields if f.field == "invoice_number"] == []


def test_a_long_one_line_text_is_not_rescanned_for_every_label(cfg):
    """200 KB with no line breaks and a refused "Sub Total" in every row took 33 s."""
    total = next(f for f in cfg.field_defs if f["name"] == "total_amount")
    one = replace(cfg, fields={**cfg.fields, "fields": [total], "templates": []})
    full = "Item 4471 Steel bolts M8 x 40 qty 200 unit 0.35 amount 70.00 | Sub Total: 70.00 | Total Qty 200 | " * 2000
    start = time.perf_counter()
    extract_fields(full, [full], one, doc_class="invoice")
    assert time.perf_counter() - start < 5


def test_an_email_is_read_from_the_start_of_its_run_or_not_at_all(cfg):
    """A local part over 64 characters gave a suffix starting with a dot, marked validated."""
    email = next(f for f in cfg.field_defs if f["name"] == "email")
    one = replace(cfg, fields={**cfg.fields, "fields": [email], "templates": []})

    def read(full):
        return [(f.value, f.validated) for f in extract_fields(full, [full], one, doc_class="invoice")[0]]

    assert read("Forqueries.contact.the.accounts.receivable.team.at.head.office.or.write.to.billing@alnoor.ae\n") == []
    assert read("Email: .billing@alnoor.ae\n") == [("billing@alnoor.ae", True)]


def test_every_field_regex_stays_fast_on_long_runs(cfg):
    """Quantifiers over overlapping classes took seconds on 5,000 spaces, digits, dashes or "vs" words."""
    texts = [" " * 5000, "1" * 5000, "a" * 5000, "A" + "1" * 5000, "A1 " * 1700, "a vs " * 1000, "1." * 2500]
    texts.append("-" * 5000)
    keys = ("regex", "value_regex", "reject_before", "reject_after", "reject_value")
    for fdef in cfg.field_defs:
        for spec in (fdef.get("pattern") or {}, fdef.get("anchor") or {}):
            for rx in (re.compile(spec[k], re.IGNORECASE) for k in keys if spec.get(k)):
                for text in texts:
                    start = time.perf_counter()
                    list(rx.finditer(text))
                    assert time.perf_counter() - start < 1.0, (fdef["name"], rx.pattern[:60])


def test_empty_document_yields_no_fields_and_no_errors(cfg):
    fields, errors = extract_fields("", [""], cfg, doc_class="invoice")
    assert fields == []
    assert errors == []


# ---------------------------------------------------------------- normalisation


def test_normalized_value_is_separate_from_the_raw_span(cfg):
    """Offsets point at raw text. Normalisation must never move them."""
    pages = [PAGE_B]
    full = build_canonical_text(pages)
    fields, _ = extract_fields(full, pages, cfg, doc_class="invoice")
    by_name = {f.field: f for f in fields}

    aadhaar = by_name["aadhaar"]
    assert aadhaar.value == "2698 3765 4322"  # raw, with spaces
    assert aadhaar.normalized_value == "269837654322"
    assert full[aadhaar.char_start : aadhaar.char_end] == aadhaar.value

    total = by_name["total_amount"]
    assert total.value == "11,800.00"
    assert total.normalized_value == "11800.00"
    assert total.currency == "INR"


def test_dates_normalise_to_iso_without_moving_offsets(cfg):
    pages = [PAGE_A]
    full = build_canonical_text(pages)
    fields, _ = extract_fields(full, pages, cfg, doc_class="invoice")
    d = {f.field: f for f in fields}["invoice_date"]
    assert d.value == "14/03/2024"
    assert d.normalized_value == "2024-03-14"
    assert full[d.char_start : d.char_end] == "14/03/2024"


def test_normalizer_version_is_recorded(cfg):
    pages = [PAGE_A]
    fields, _ = extract_fields(build_canonical_text(pages), pages, cfg, doc_class="invoice")
    assert all(f.normalizer_version == cfg.normalizer_version for f in fields)


# ---------------------------------------------------------------- strict mode


def test_strict_mode_raises_on_a_deliberately_broken_offset(cfg):
    """Prove the guard fires rather than silently passing bad spans through."""
    import baseline.metadata.fields as md

    strict = dict(cfg.pipeline)
    strict["metadata"] = {**strict.get("metadata", {}), "strict_offsets": True}
    broken = type(cfg)(
        config_dir=cfg.config_dir,
        pipeline=strict,
        classes=cfg.classes,
        fields=cfg.fields,
        tags=cfg.tags,
    )
    full = "Invoice No: INV-1"
    # Shifted by one, so the slice no longer matches the value.
    bad = md.Candidate(
        value="INV-1", start=13, end=18, confidence=1.0, method=MetadataMethod.REGEX_FORMAT, validated=False
    )
    with pytest.raises(OffsetMismatch):
        md._emit_fields(full, {"name": "invoice_number"}, [bad], [(0, len(full))], md._extract_opts(broken), [])


def test_verify_offsets_rejects_a_reversed_or_negative_span():
    from baseline.schema import DocumentRecord, TableRecord

    full = "xx abc"
    cells = [{"row": 0, "col": 0, "text": "", "page": 0, "char_start": 5, "char_end": 3}]
    cells.append({"row": 0, "col": 1, "text": "abc", "page": 0, "char_start": -3, "char_end": 6})  # slices the tail
    table = {"table_id": "t0", "page": 0, "n_rows": 1, "n_cols": 2, "method": "text_grid", "confidence": 1.0}
    ids = {"doc_id": "0" * 16, "source_path": "a.pdf", "filename": "a.pdf"}
    rec = TableRecord.model_validate({**ids, "tables": [{**table, "cells": cells}], "diagnostics": {}})
    assert [p.split(":")[0] for p in rec.verify_offsets(full)] == ["t0 r0c0", "t0 r0c1"]
    field = {"field": "f", "value": "", "normalized_value": None, "page": 0, "char_start": 3, "char_end": 3}
    doc = DocumentRecord.model_validate(
        {
            **ids,
            "text": {"full": full, "pages": [full], "method": "native", "char_count": 6, "extraction_confidence": 1.0},
            "classification": {"label": "other", "confidence": 1.0, "method": "rule"},
            "metadata": [{**field, "confidence": 1.0, "method": "anchor", "validated": False}],
            "diagnostics": {"page_count": 1, "is_scanned": False, "has_native_text": True},
        }
    )
    assert doc.verify_offsets() == []
    doc.metadata[0].char_start = 5  # assignment does not re-run the char_end check
    assert doc.verify_offsets() == ["f: offsets 5:3 out of order"]
