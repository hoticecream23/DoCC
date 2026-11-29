"""Batch runner and PDF extraction stay sound when parts fail, and do no repeat work."""

import json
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


def test_each_file_is_hashed_once_per_run_without_resume(tmp_path, monkeypatch):
    docs = _docs(tmp_path)
    calls = []

    def spy(path):
        calls.append(Path(path).name)
        return compute_doc_id(path)

    monkeypatch.setattr(pipeline, "compute_doc_id", spy)
    monkeypatch.setattr(packmode, "compute_doc_id", spy)
    stats = pipeline.run_batch(docs, tmp_path / "out.jsonl", workers=1, resume=False)
    assert stats["written"] == 3
    assert sorted(calls) == ["d0.txt", "d1.txt", "d2.txt"]


def test_a_file_changed_after_the_resume_check_gets_the_hash_of_the_bytes_read(tmp_path, monkeypatch):
    docs, out = _docs(tmp_path, 1), tmp_path / "out.jsonl"
    real = pipeline._pending

    def pending_then_edit(*args):
        todo = real(*args)
        (docs / "d0.txt").write_text("INVOICE\nInvoice No: INV-9\n", encoding="utf-8")
        return todo

    monkeypatch.setattr(pipeline, "_pending", pending_then_edit)
    pipeline.run_batch(docs, out, workers=1, resume=True)
    monkeypatch.setattr(pipeline, "_pending", real)
    again = pipeline.run_batch(docs, out, workers=1, resume=True)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and again["written"] == 0
    assert json.loads(lines[0])["doc_id"] == compute_doc_id(docs / "d0.txt")


@pytest.mark.parametrize("resume", [True, False])
def test_an_unreadable_file_counts_as_failed_with_or_without_resume(tmp_path, monkeypatch, resume):
    def unreadable_d1(path):
        if Path(path).name == "d1.txt":
            raise PermissionError(13, "denied")
        return compute_doc_id(path)

    monkeypatch.setattr(pipeline, "compute_doc_id", unreadable_d1)
    monkeypatch.setattr(packmode, "compute_doc_id", unreadable_d1)
    stats = pipeline.run_batch(_docs(tmp_path, 2), tmp_path / "out.jsonl", workers=1, resume=resume)
    assert (stats["skipped"], stats["written"], stats["failed"]) == (0, 1, 1)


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


def test_a_native_pdf_is_read_while_another_thread_waits_on_ocr(corpus, cfg, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from baseline.ocr import OCRPage

    started, release = threading.Event(), threading.Event()

    def held_ocr(image, opts):
        started.set()
        release.wait(30)
        return OCRPage(text="", words=[])

    monkeypatch.setattr(extract_mod, "_ocr_image", held_ocr)
    with ThreadPoolExecutor(2) as pool:
        scanned = pool.submit(extract_mod.extract, corpus / "receipt_scanned.pdf", cfg)
        assert started.wait(30)
        native = pool.submit(extract_mod.extract, corpus / "invoice_native.pdf", cfg)
        try:
            # Held PYMUPDF_LOCK across the OCR wait would block this read until the OCR returns.
            assert native.result(timeout=10).pages
        finally:
            release.set()
        assert scanned.result().pages
