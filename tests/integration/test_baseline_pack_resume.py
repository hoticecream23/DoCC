"""Pack-mode baseline batches resume by manifest document, so byte-identical twins each get a record."""

import json
import logging
from pathlib import Path

import make_pack
import pytest

from baseline import db
from baseline.clientpack import materialize
from baseline.config import DEFAULT_DB_NAME
from baseline.evaluate.client_eval import score_cabinet
from baseline.pipeline import run_batch
from baseline.schema import DocumentRecord

# A second manifest document with the same bytes as the first.
TWIN = ("a000000000000005", "invoice_native.pdf", "Supplier Bill", "INV-2024-0042")


@pytest.fixture(scope="module")
def twin_pack(corpus, tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(make_pack, "MANIFEST", [*make_pack.MANIFEST, TWIN])
        pack = make_pack.build(tmp_path_factory.mktemp("pack"))
    work = tmp_path_factory.mktemp("work")
    materialize(pack, make_pack.CABINET, corpus, work)
    return pack, work / make_pack.SLUG


def _run(twin_pack, out):
    return run_batch(twin_pack[1], out, client_pack=(str(twin_pack[0]), make_pack.CABINET))


def _stems(out):
    return [Path(json.loads(line)["filename"]).stem for line in out.read_text(encoding="utf-8").splitlines()]


def test_a_byte_identical_twin_is_not_skipped_on_resume(twin_pack, tmp_path):
    out = tmp_path / "out.jsonl"
    _run(twin_pack, out)
    lines = out.read_text(encoding="utf-8").splitlines(keepends=True)
    out.write_text("".join(line for line in lines if TWIN[0] not in line), encoding="utf-8", newline="")
    _run(twin_pack, out)
    assert {"a000000000000001", TWIN[0]} <= set(_stems(out))


def test_the_store_takes_a_twin_without_an_error(twin_pack, tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        _run(twin_pack, tmp_path / "out.jsonl")
    store_noise = ("db write failed", "db unavailable", "another cabinet")
    assert not [r for r in caplog.records if any(s in r.getMessage() for s in store_noise)]


def test_a_restart_after_a_crash_neither_duplicates_nor_skips(twin_pack, tmp_path):
    out = tmp_path / "out.jsonl"
    first = _run(twin_pack, out)
    lines = out.read_text(encoding="utf-8").splitlines(keepends=True)
    out.write_text("".join(lines[:-2]) + lines[-2][:20], encoding="utf-8", newline="")
    again = _run(twin_pack, out)
    stems = _stems(out)
    assert again["written"] == 2 and sorted(stems) == sorted(set(stems)) and len(stems) == first["written"]


def test_a_failed_record_is_replaced_by_its_retry_and_only_the_retry_is_scored_and_stored(twin_pack, tmp_path):
    pack, stem, out = twin_pack[0], "a000000000000002", tmp_path / "out.jsonl"
    _run(twin_pack, out)
    clean = score_cabinet(pack, make_pack.CABINET, out)
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    bad = next(r for r in records if Path(r["filename"]).stem == stem)
    bad["diagnostics"]["errors"], bad["classification"]["label"] = ["ocr: boom"], "failed"
    out.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8", newline="")
    conn = db.connect(out.with_name(DEFAULT_DB_NAME))
    db.upsert_document(conn, DocumentRecord.model_validate(bad))  # as the mirror stored the failed line

    again = _run(twin_pack, out)
    third = _run(twin_pack, out)

    score = score_cabinet(pack, make_pack.CABINET, out)
    stored = db.get_document(conn, bad["doc_id"])
    conn.close()
    assert again["written"] == 1 and third["written"] == 0 and _stems(out).count(stem) == 1
    assert len(_stems(out)) == len(records)
    assert (score.failed, score.missing, score.duplicates) == (0, 0, 0)
    assert (score.documents, score.scored, score.correct) == (clean.documents, clean.scored, clean.correct)
    assert stored is not None and not stored.diagnostics.errors and stored.classification.label != "failed"


def test_errored_records_in_a_locked_results_file_are_not_run_again(twin_pack, tmp_path, monkeypatch):
    from baseline import packmode

    out = tmp_path / "out.jsonl"
    _run(twin_pack, out)
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    records[0]["diagnostics"]["errors"] = ["ocr: boom"]
    out.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8", newline="")

    def locked(*_: object, **__: object) -> None:
        raise PermissionError(13, "Access is denied")  # what Windows raises while a reader holds the file open

    monkeypatch.setattr(packmode, "atomic_open", locked)
    assert _run(twin_pack, out)["written"] == 0
    assert sorted(_stems(out)) == sorted(set(_stems(out))) and len(_stems(out)) == len(records)
