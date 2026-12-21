import json
from pathlib import Path

import pytest

from baseline.pipeline import process_document as baseline_process
from baseline.schema import ClassifyMethod, MetadataMethod

INVOICE_ANSWER = {
    "class": "invoice",
    "fields": {
        "invoice_number": ["INV-2024-0042"],
        "invoice_date": ["2024-03-14"],  # model reformatted it
        "total_amount": ["11800.00"],  # printed as 11,800.00
        "vendor_name": ["Acme Traders Private Limited"],  # printed twice
        "buyer_name": ["Hallucinated Holdings"],  # not on the document
        "gstin": ["27AAPFU0939F1ZV"],
        "pan": ["AAPFU0939F"],
    },
}
NOTHING = {"class": "unknown", "fields": {}}


class FakeBackend:
    """Answers from the page text it is sent. No GPU, no network."""

    def __init__(self, answer_for):
        self.answer_for = answer_for
        self.calls = 0

    def complete(self, messages, schema):
        from cascade.vlm import VLMReply

        self.calls += 1
        text = "".join(p.get("text", "") for p in messages[1]["content"])
        answer = self.answer_for(text)
        # the schema requires every declared field, so a real server always sends them all
        names = schema["properties"]["fields"]["required"]
        answer = {**answer, "fields": {n: answer["fields"].get(n, []) for n in names}}
        return VLMReply(content=json.dumps(answer), model="fake", finish_reason="stop")


class DownBackend:
    def complete(self, messages, schema):
        from cascade.vlm import VLMError

        raise VLMError("server down")


def _invoice_or_nothing(text):
    return INVOICE_ANSWER if "INV-2024-0042" in text else NOTHING


@pytest.fixture(scope="module")
def ccfg():
    from cascade.config import load_cascade_config

    return load_cascade_config(Path(__file__).resolve().parents[2] / "config")


def test_invoice_end_to_end(corpus, cfg, ccfg):
    from cascade.runner import process_document

    r = process_document(corpus / "invoice_native.pdf", cfg, ccfg, FakeBackend(_invoice_or_nothing))
    rec, prov = r.record, r.provenance
    assert rec.verify_offsets() == []
    assert rec.classification.label == "invoice" and rec.classification.method is ClassifyMethod.RULE
    by = {m.field: m for m in rec.metadata}

    assert (by["invoice_number"].value, by["invoice_number"].method) == ("INV-2024-0042", MetadataMethod.VLM_RULE_AGREE)
    assert (by["invoice_date"].value, by["invoice_date"].normalized_value) == ("14/03/2024", "2024-03-14")
    assert (by["total_amount"].value, by["total_amount"].normalized_value) == ("11,800.00", "11800.00")

    base, _ = baseline_process(corpus / "invoice_native.pdf", cfg)
    base_vendor = next(m for m in base.metadata if m.field == "vendor_name")
    assert by["vendor_name"].char_start == base_vendor.char_start  # the rule's occurrence

    for proven in ("gstin", "pan", "ifsc"):  # ifsc kept although the model omitted it
        assert by[proven].method is MetadataMethod.REGEX_CHECKSUM and by[proven].validated
    assert "buyer_name" not in by
    assert "tax_amount" not in by  # rule only, the model did not confirm it
    for m in rec.metadata:
        assert m.validated == (m.method is MetadataMethod.REGEX_CHECKSUM)

    outcomes = {(p["field"], p["outcome"]) for p in prov["fields"]}
    assert ("buyer_name", "ungrounded") in outcomes
    assert ("tax_amount", "rule_only") in outcomes
    assert prov["fallback"] is False and prov["model"] == "fake"
    assert prov["class"]["source"] == "rule"
    assert rec.schema_version == "1.3.0"


def test_a_down_server_falls_back_to_the_baseline_answer(corpus, cfg, ccfg):
    from cascade.runner import process_document

    r = process_document(corpus / "invoice_native.pdf", cfg, ccfg, DownBackend())
    base, _ = baseline_process(corpus / "invoice_native.pdf", cfg)
    assert r.record.classification == base.classification
    assert r.record.metadata == base.metadata
    assert r.record.tags == base.tags
    assert any(e.startswith("cascade: VLMError: server down") for e in r.record.diagnostics.errors)
    assert r.provenance["fallback"] is True


def test_a_malformed_answer_falls_back_too(corpus, cfg, ccfg):
    from cascade.runner import process_document

    r = process_document(
        corpus / "invoice_native.pdf", cfg, ccfg, FakeBackend(lambda text: {"class": "not_a_class", "fields": {}})
    )
    assert r.provenance["fallback"] is True
    assert any("VLMOutputError" in e for e in r.record.diagnostics.errors)


def test_a_document_with_no_image_is_sent_as_text_only(corpus, cfg, ccfg):
    from cascade.runner import process_document

    backend = FakeBackend(lambda text: NOTHING)
    r = process_document(corpus / "contract.txt", cfg, ccfg, backend)
    assert backend.calls == 1
    assert r.provenance["fallback"] is False
    assert r.provenance["images_sent"] == 0 and r.provenance["pages_sent"] == 1


def test_image_mode_text_past_the_budget_of_a_page_with_no_image_is_not_sent(cfg, ccfg, tmp_path):
    from cascade.runner import process_document

    value = "INV-2024-0099"
    small = ccfg.model_copy(update={"render": ccfg.render.model_copy(update={"max_text_chars": 200})})
    path = tmp_path / "long_invoice.txt"
    path.write_text("TAX INVOICE\n" + "Item line, quantity 1, rate 100.00\n" * 20 + f"Invoice No: {value}\n", "utf-8")
    seen = []
    backend = FakeBackend(lambda text: seen.append(text) or {"class": "invoice", "fields": {"invoice_number": [value]}})
    r = process_document(path, cfg, small, backend)
    assert value not in seen[0] and r.provenance["images_sent"] == 0
    outcomes = [p["outcome"] for p in r.provenance["fields"] if p.get("vlm_value") == value]
    assert outcomes == ["not_sent"]
    assert not [m for m in r.record.metadata if m.method is MetadataMethod.VLM_RULE_AGREE]


def test_resume_keeps_a_provenance_line_with_a_line_separator_in_a_value(tmp_path):
    from cascade.runner import _prepare_resume

    out, prov = tmp_path / "out.jsonl", tmp_path / "out.jsonl.provenance"
    out.write_text(json.dumps({"doc_id": "d1", "filename": "a.pdf"}) + "\n", encoding="utf-8", newline="")
    # ensure_ascii=False, as the runner writes it, leaves U+2028 raw; str.splitlines would cut the line there.
    line = json.dumps({"doc_id": "d1", "filename": "a.pdf", "errors": ["a\u2028b"]}, ensure_ascii=False) + "\n"
    prov.write_bytes(line.encode("utf-8"))
    assert _prepare_resume(out, prov) == {"d1"}
    assert prov.read_bytes() == line.encode("utf-8")


def test_batch_writes_one_record_and_one_provenance_line_per_document(corpus, cfg, ccfg, tmp_path):
    from cascade.runner import run_batch

    out = tmp_path / "cascade.jsonl"
    stats = run_batch(corpus, out, cfg, ccfg, FakeBackend(_invoice_or_nothing))
    assert stats["written"] + stats["failed"] == stats["found"]
    assert stats["failed"] == 0
    assert stats["fallback"] >= 1  # broken.pdf cannot be rendered
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    provs = [
        json.loads(line) for line in (tmp_path / "cascade.jsonl.provenance").read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == stats["written"] == len(provs)
    assert [r["doc_id"] for r in records] == [p["doc_id"] for p in provs]

    from baseline.schema import DocumentRecord

    for r in records:
        assert DocumentRecord.model_validate(r).verify_offsets() == []

    again = run_batch(corpus, out, cfg, ccfg, FakeBackend(_invoice_or_nothing))
    assert again["written"] == 0 and again["skipped"] == stats["written"]


def test_a_tagging_failure_falls_back_instead_of_losing_the_document(corpus, cfg, ccfg, monkeypatch):
    from cascade import runner

    def boom(*a, **k):
        raise RuntimeError("tagger broke")

    monkeypatch.setattr(runner, "apply_tags", boom)
    r = runner.process_document(corpus / "invoice_native.pdf", cfg, ccfg, FakeBackend(_invoice_or_nothing))
    base, _ = baseline_process(corpus / "invoice_native.pdf", cfg)
    assert r.provenance["fallback"] is True
    assert r.record.classification == base.classification
    assert r.record.metadata == base.metadata
    assert r.record.tags == base.tags
    assert any("RuntimeError: tagger broke" in e for e in r.record.diagnostics.errors)


def test_the_fallback_also_drops_a_bad_offset(corpus, cfg, ccfg, monkeypatch):
    from cascade import runner

    real = baseline_process

    def shifted(path, cfg, models=None, cabinet_id=None, doc_id=None):
        rec, side = real(path, cfg, models, cabinet_id, doc_id)
        first = rec.metadata[0]
        bad = first.model_copy(update={"char_start": first.char_start + 1, "char_end": first.char_end + 1})
        return rec.model_copy(update={"metadata": [bad, *rec.metadata[1:]]}), side

    monkeypatch.setattr(runner.baseline_pipeline, "process_document", shifted)
    r = runner.process_document(corpus / "invoice_native.pdf", cfg, ccfg, DownBackend())
    bad_field = shifted(corpus / "invoice_native.pdf", cfg)[0].metadata[0]
    assert bad_field not in r.record.metadata
    assert r.record.verify_offsets() == []
    assert any("dropped" in e for e in r.record.diagnostics.errors)


def _stub_client(url):
    from cascade.config import VLMSettings
    from cascade.vlm import VLMClient

    return VLMClient(
        VLMSettings(base_url=url, model="m", timeout_s=2, retries=0, backoff_s=0, max_tokens=100), sleep=lambda s: None
    )


def test_a_400_is_retried_once_with_half_the_pages(corpus, cfg, ccfg):
    from vlm_stub import chat, serve

    from cascade.prompt import response_schema
    from cascade.runner import process_document

    names = response_schema(cfg)["properties"]["fields"]["required"]
    ok = chat(json.dumps({"class": "unknown", "fields": {n: [] for n in names}}))
    with serve([(400, '{"error": "context"}', 0, None), (200, ok, 0, None)]) as (url, reqs):
        r = process_document(corpus / "invoice_native.pdf", cfg, ccfg, _stub_client(url))
    assert len(reqs) == 2
    assert r.provenance["fallback"] is False
    assert r.provenance["reduced_pages"] == max(1, ccfg.render.max_pages // 2)


@pytest.mark.parametrize(("max_pages", "replies"), [(1, []), (2, [(400, '{"error": "context"}', 0, None)])])
def test_values_on_pages_not_sent_ground_only_in_the_pages_sent(corpus, cfg, ccfg, max_pages, replies):
    from vlm_stub import chat, serve

    from cascade.prompt import response_schema
    from cascade.runner import process_document

    page_two = {"total_amount": ["11,800.00"], "account_number": ["502010123456789"]}
    names = response_schema(cfg)["properties"]["fields"]["required"]
    ok = chat(json.dumps({"class": "invoice", "fields": {n: page_two.get(n, []) for n in names}}))
    small = ccfg.model_copy(update={"render": ccfg.render.model_copy(update={"max_pages": max_pages})})
    with serve([*replies, (200, ok, 0, None)]) as (url, _):
        r = process_document(corpus / "invoice_native.pdf", cfg, small, _stub_client(url))
    assert r.provenance["pages_sent"] == 1
    outcomes = {p["field"]: p["outcome"] for p in r.provenance["fields"] if "vlm_value" in p}
    assert outcomes == {"total_amount": "not_sent", "account_number": "not_sent"}
    assert not [m for m in r.record.metadata if m.method is MetadataMethod.VLM_RULE_AGREE]


def test_an_answer_cut_at_max_tokens_falls_back_with_a_truncation_error(corpus, cfg, ccfg):
    from vlm_stub import chat, serve

    from cascade.runner import process_document

    with serve([(200, chat('{"class": "invoice", "fields": {"gstin": ["27AAP', finish="length"), 0, None)]) as (url, _):
        r = process_document(corpus / "invoice_native.pdf", cfg, ccfg, _stub_client(url))
    assert r.provenance["fallback"] is True and r.provenance["finish_reason"] == "length"
    assert any("VLMOutputError" in e and "truncated at max_tokens" in e for e in r.record.diagnostics.errors)


def test_a_second_400_falls_back(corpus, cfg, ccfg):
    from vlm_stub import serve

    from cascade.runner import process_document

    with serve([(400, '{"error": "context"}', 0, None)]) as (url, reqs):
        r = process_document(corpus / "invoice_native.pdf", cfg, ccfg, _stub_client(url))
    assert len(reqs) == 2
    assert r.provenance["fallback"] is True
    assert any(e.startswith("cascade: VLMBadRequest: HTTP 400") for e in r.record.diagnostics.errors)


def test_resume_repairs_a_crash_between_the_provenance_and_results_lines(corpus, cfg, ccfg, tmp_path):
    from cascade.runner import run_batch

    out = tmp_path / "cascade.jsonl"
    prov = tmp_path / "cascade.jsonl.provenance"
    first = run_batch(corpus, out, cfg, ccfg, FakeBackend(_invoice_or_nothing))
    records = out.read_text(encoding="utf-8").splitlines(keepends=True)
    # Crash after the last document's provenance line, halfway through its results line.
    out.write_text("".join(records[:-1]) + records[-1][:20], encoding="utf-8", newline="")

    again = run_batch(corpus, out, cfg, ccfg, FakeBackend(_invoice_or_nothing))
    assert again["written"] == 1 and again["skipped"] == first["written"] - 1
    ids = [json.loads(line)["doc_id"] for line in out.read_text(encoding="utf-8").splitlines()]
    prov_ids = [json.loads(line)["doc_id"] for line in prov.read_text(encoding="utf-8").splitlines()]
    assert sorted(ids) == sorted(prov_ids) and len(set(ids)) == len(ids) == first["written"]


def test_batch_mirrors_records_with_their_cabinet_and_provenance_into_the_store(corpus, cfg, ccfg, tmp_path):
    from contextlib import closing
    from dataclasses import replace

    from baseline import db
    from cascade.runner import run_batch

    cab_cfg = replace(cfg, pipeline={**cfg.pipeline, "cabinet_id": "c2"})
    out = tmp_path / "cascade.jsonl"
    stats = run_batch(corpus, out, cab_cfg, ccfg, FakeBackend(_invoice_or_nothing))
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert {r["cabinet_id"] for r in records} == {"c2"}
    with closing(db.connect(tmp_path / "docc.sqlite")) as conn:
        rows = db.list_documents(conn, limit=1000)
        prov = conn.execute("SELECT doc_id, fallback FROM provenance").fetchall()
        run_cabinets = {r[0] for r in conn.execute("SELECT cabinet_id FROM runs")}
    assert {r["doc_id"]: r["cabinet_id"] for r in rows} == {r["doc_id"]: "c2" for r in records}
    assert {p["doc_id"] for p in prov} == {r["doc_id"] for r in records}
    assert sum(p["fallback"] for p in prov) == stats["fallback"]
    assert run_cabinets == {"c2"}


def test_a_broken_store_never_blocks_the_cascade_jsonl(corpus, cfg, ccfg, tmp_path):
    from cascade.runner import run_batch

    (tmp_path / "docc.sqlite").mkdir()  # a directory where the store file should go
    out = tmp_path / "cascade.jsonl"
    stats = run_batch(corpus, out, cfg, ccfg, FakeBackend(_invoice_or_nothing))
    assert stats["written"] == len(out.read_text(encoding="utf-8").splitlines()) > 0


def test_the_model_manifest_resolves_from_the_config_root_not_the_working_directory(
    corpus, cfg, ccfg, tmp_path, monkeypatch
):
    from contextlib import closing

    from baseline import db
    from baseline.classify import MANIFEST, read_manifest
    from cascade.runner import run_batch

    want = read_manifest(cfg.config_dir.parent / "models" / MANIFEST)
    assert want  # the manifest is tracked, so CI has it too
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out" / "cascade.jsonl"
    run_batch(corpus, out, cfg, ccfg, FakeBackend(_invoice_or_nothing), cabinet_id="x")
    with closing(db.connect(out.parent / "docc.sqlite")) as conn:
        models = {r["name"]: r["sha256"] for r in conn.execute("SELECT name, sha256 FROM models")}
        cabinets = {r["cabinet_id"] for r in db.list_documents(conn, limit=1000)}
    assert models == want and cabinets == {"x"}


def test_each_file_is_hashed_once_per_document(corpus, cfg, ccfg, tmp_path, monkeypatch):
    from collections import Counter

    import baseline.pipeline as baseline_pipeline
    from baseline import packmode, schema
    from cascade.runner import run_batch

    hashed = Counter()

    def spy(path):
        hashed[str(path)] += 1
        return schema.compute_doc_id(path)

    monkeypatch.setattr(packmode, "compute_doc_id", spy)  # the resume key
    monkeypatch.setattr(baseline_pipeline, "compute_doc_id", spy)  # the baseline record
    stats = run_batch(corpus, tmp_path / "out.jsonl", cfg, ccfg, FakeBackend(_invoice_or_nothing), workers=4)
    assert stats["written"] == stats["found"] == len(hashed)
    assert set(hashed.values()) == {1}


def _without_timings(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for r in rows:
        r.pop("timings_ms", None)  # provenance
        r.get("diagnostics", {}).pop("timings_ms", None)  # record
    return rows


def test_with_workers_a_failure_and_a_fallback_leave_the_other_documents_as_a_serial_run(
    corpus, cfg, ccfg, tmp_path, monkeypatch
):
    import time

    from cascade import runner
    from cascade.vlm import VLMError

    real = runner.process_document

    def unreadable_contract(path, *args):
        if Path(path).name == "contract.txt":
            raise OSError("unreadable")
        return real(path, *args)

    def invoice_server_down(text):
        time.sleep(0.05)  # so documents overlap
        if "INV-2024-0042" in text:
            raise VLMError("server down")
        return NOTHING

    monkeypatch.setattr(runner, "process_document", unreadable_contract)
    backend = FakeBackend(invoice_server_down)
    stats = {n: runner.run_batch(corpus, tmp_path / f"w{n}.jsonl", cfg, ccfg, backend, workers=n) for n in (1, 4)}
    assert stats[4] == stats[1] and stats[4]["failed"] == 1 and stats[4]["written"] == stats[4]["found"] - 1
    for suffix in ("", ".provenance"):
        assert _without_timings(tmp_path / f"w4.jsonl{suffix}") == _without_timings(tmp_path / f"w1.jsonl{suffix}")
    provs = _without_timings(tmp_path / "w4.jsonl.provenance")
    down = [p for p in provs if any("server down" in e for e in p["errors"])]
    assert "invoice_native.pdf" in {p["filename"] for p in down} and all(p["fallback"] for p in down)
    assert "contract.txt" not in {p["filename"] for p in provs}
    assert any(not p["fallback"] for p in provs)  # the other documents still got the model's answer


# The agreeing invoice passes the class gate, but the empty answer drops its key fields
# (invoice_number, total_amount), so it stays in review; before the key field rule it auto-filed.
@pytest.mark.parametrize(("vlm_label", "confidence", "route"), [("invoice", 0.9, "review"), ("receipt", 0.8, "review")])
def test_a_model_class_agreeing_with_the_baseline_gets_the_agree_tier(
    corpus, cfg, ccfg, monkeypatch, vlm_label, confidence, route
):
    from baseline.db_registry import routing_status
    from cascade import runner

    monkeypatch.setattr(runner, "rule_scores", lambda *a: {})  # no short circuit: the model decides the class
    backend = FakeBackend(lambda text: {"class": vlm_label, "fields": {}})
    r = runner.process_document(corpus / "invoice_native.pdf", cfg, ccfg, backend)
    c = r.record.classification
    assert (c.label, c.method, c.confidence) == (vlm_label, ClassifyMethod.VLM, confidence)
    assert r.provenance["class"]["baseline_agrees"] is (vlm_label == "invoice")
    assert routing_status(r.record) == route
    assert {m.field for m in r.record.metadata}.isdisjoint({"invoice_number", "total_amount"})
