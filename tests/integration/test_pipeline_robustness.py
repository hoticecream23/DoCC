"""Batch runner and PDF extraction stay sound when parts fail, and do no repeat work."""

from pathlib import Path

import fitz
import pytest

from baseline import db, packmode, pipeline
from baseline import extract as extract_mod
from baseline.schema import compute_doc_id


def _docs(tmp_path: Path, n: int = 3) -> Path:
    docs = tmp_path / "in"
    docs.mkdir()
    for i in range(n):
        (docs / f"d{i}.txt").write_text(f"INVOICE\nInvoice No: INV-{i}\nTotal: 100.00\n", encoding="utf-8")
    return docs


@pytest.mark.parametrize("resume", [True, False])
def test_each_file_is_hashed_once_per_run(tmp_path, monkeypatch, resume):
    docs = _docs(tmp_path)
    calls = []

    def spy(path):
        calls.append(Path(path).name)
        return compute_doc_id(path)

    monkeypatch.setattr(pipeline, "compute_doc_id", spy)
    monkeypatch.setattr(packmode, "compute_doc_id", spy)
    stats = pipeline.run_batch(docs, tmp_path / "out.jsonl", workers=1, resume=resume)
    assert stats["written"] == 3
    assert sorted(calls) == ["d0.txt", "d1.txt", "d2.txt"]


def test_store_error_does_not_stop_the_jsonl(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("store broke")

    monkeypatch.setattr(db, "upsert_document", boom)
    out = tmp_path / "out.jsonl"
    stats = pipeline.run_batch(_docs(tmp_path), out, workers=1)
    assert stats["written"] == 3
    assert len(out.read_text(encoding="utf-8").splitlines()) == 3


def test_worker_state_holds_only_what_is_read():
    pipeline._init_worker(None, ".", "INFO")
    assert set(pipeline._STATE) == {"cfg", "models"}


@pytest.mark.parametrize("target", ["_rescue_page", "_map_words_to_offsets"])
def test_page_lists_stay_in_step_when_page_two_raises(cfg, tmp_path, monkeypatch, target):
    pdf = tmp_path / "two.pdf"
    with fitz.open() as doc:
        for i in range(2):
            doc.new_page().insert_text((72, 72), f"hello world page {i} " * 40)
        doc.save(pdf)
    real = getattr(extract_mod, target)
    calls = []

    def raise_on_second(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("page two broke")
        return real(*args, **kwargs)

    monkeypatch.setattr(extract_mod, target, raise_on_second)
    res = extract_mod.extract(pdf, cfg)
    assert res.errors
    assert len(res.page_sizes) == len(res.pages) == len(res.page_methods) == len(res.page_confidences)


def test_a_raise_in_ocr_word_capture_keeps_the_page_once(cfg, tmp_path, monkeypatch):
    from concurrent.futures import Future

    from baseline.ocr import OCRPage

    pdf = tmp_path / "scan.pdf"
    with fitz.open() as doc:
        doc.new_page()  # no text layer, so the page goes to OCR
        doc.save(pdf)

    def done(*args, **kwargs):
        f: Future[OCRPage] = Future()
        f.set_result(OCRPage(text="SCANNED TEXT", words=[]))
        return f

    def boom(*args, **kwargs):
        raise ValueError("bad word box")

    monkeypatch.setattr(extract_mod, "_submit_ocr", done)
    monkeypatch.setattr(extract_mod, "_ocr_words", boom)
    res = extract_mod.extract(pdf, cfg)
    assert res.errors
    assert len(res.pages) == len(res.page_sizes) == len(res.page_methods) == len(res.page_confidences) == 1
