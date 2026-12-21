"""The DCS MES view helpers: modes and 0-1000 field boxes."""

import pytest

pytest.importorskip("fastapi")

from api.dcs import Mode, field_boxes, parse_mode  # noqa: E402
from baseline.errors import BadInput  # noqa: E402
from baseline.schema import BBoxSidecar, MetadataField, WordBox  # noqa: E402


class _Rec:  # field_boxes reads only .metadata
    def __init__(self, *fields):
        self.metadata = list(fields)


def _field(page, start, end):
    return MetadataField(
        field="f",
        value="x" * (end - start),
        normalized_value=None,
        page=page,
        char_start=start,
        char_end=end,
        confidence=1.0,
        method="anchor",
        validated=True,
    )


def _word(page, start, end, x0, y0, x1, y1):
    return WordBox(page=page, text="w", x0=x0, y0=y0, x1=x1, y1=y1, char_start=start, char_end=end)


def test_mode_names_and_aliases():
    assert parse_mode(None, Mode.HYBRID_5B) is Mode.HYBRID_5B
    assert parse_mode("hybrid_design_decision_5b", Mode.CURRENT_DESIGNED) is Mode.HYBRID_5B
    for bad in ("DECISION_2B", "nope"):
        with pytest.raises(BadInput):
            parse_mode(bad, Mode.CURRENT_DESIGNED)


def test_box_is_the_union_of_overlapping_words_on_the_grid():
    words = [_word(0, 0, 3, 10, 20, 30, 40), _word(0, 4, 7, 40, 20, 60, 50), _word(0, 8, 9, 0, 0, 200, 400)]
    side = BBoxSidecar(doc_id="d", page_sizes=[(200.0, 400.0)], words=words)
    boxes = field_boxes(_Rec(_field(0, 1, 6)), side)
    assert boxes[(0, 1, 6)] == [50, 50, 300, 125]


@pytest.mark.parametrize(
    "side",
    [
        None,
        BBoxSidecar(doc_id="d", page_sizes=[(200.0, 400.0)], words=[_word(1, 0, 5, 1, 1, 2, 2)]),  # other page
        BBoxSidecar(doc_id="d", page_sizes=[(0.0, 0.0)], words=[_word(0, 0, 5, 1, 1, 2, 2)]),  # no page size
        BBoxSidecar(doc_id="d", page_sizes=[(200.0, 400.0)], words=[_word(0, 9, 12, 1, 1, 2, 2)]),  # no overlap
    ],
)
def test_no_box_is_guessed(side):
    assert field_boxes(_Rec(_field(0, 0, 5)), side) == {(0, 0, 5): None}


def test_box_is_clamped_to_the_grid():
    side = BBoxSidecar(doc_id="d", page_sizes=[(100.0, 100.0)], words=[_word(0, 0, 5, -5, -5, 120, 120)])
    assert field_boxes(_Rec(_field(0, 0, 5)), side)[(0, 0, 5)] == [0, 0, 1000, 1000]


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_boxes_on_a_rotated_native_page_are_where_the_page_shows_them(corpus, cfg, tmp_path, rotation):
    import fitz

    from baseline.pipeline import process_document

    path = tmp_path / f"rot{rotation}.pdf"
    with fitz.open(corpus / "invoice_native.pdf") as src, fitz.open() as doc:
        doc.insert_pdf(src)
        doc[0].set_rotation(rotation)
        doc.save(path)
    record, sidecar = process_document(path, cfg)
    m = next(m for m in record.metadata if m.field == "gstin")
    with fitz.open(path) as doc:
        page = doc[0]
        hit = page.search_for(m.value)[0] * page.rotation_matrix  # the value as the page is displayed
        w, h = page.rect.width, page.rect.height
    truth = [hit.x0 / w * 1000, hit.y0 / h * 1000, hit.x1 / w * 1000, hit.y1 / h * 1000]
    assert field_boxes(record, sidecar)[(m.page, m.char_start, m.char_end)] == pytest.approx(truth, abs=2)
