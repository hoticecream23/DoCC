"""The FastAPI shell over the synthetic corpus, with no models/ directory (as on CI)."""

import json
import threading
import time
from contextlib import closing

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

import api.app as api_app  # noqa: E402
from api.app import create_app  # noqa: E402
from baseline import db  # noqa: E402

V1 = "/api/v1"


def _client(cfg, tmp_path, monkeypatch, base_url=None, model=None):
    for name, value in (("DOCC_VLM_BASE_URL", base_url), ("DOCC_VLM_MODEL", model)):
        if value:
            monkeypatch.setenv(name, value)
        else:
            monkeypatch.delenv(name, raising=False)
    app = create_app(cfg.config_dir, root=tmp_path, upload_dir=tmp_path / "uploads")
    return TestClient(app)


@pytest.fixture
def client(cfg, tmp_path, monkeypatch):
    with _client(cfg, tmp_path, monkeypatch) as c:
        yield c


def _upload(client, route, name, data):
    return client.post(f"{V1}/documents/{route}", files={"file": (name, data)})


def test_health(client, cfg):
    body = client.get(f"{V1}/health").json()
    assert body["status"] == "ok" and body["baseline"] is True and isinstance(body["cascade"], bool)


def test_process_pdf_returns_a_record(client, corpus):
    data = (corpus / "invoice_native.pdf").read_bytes()
    r = client.post(f"{V1}/documents/process?view=full", files={"file": ("invoice_native.pdf", data)})
    assert r.status_code == 200
    assert r.json()["filename"] == "invoice_native.pdf" and r.json()["classification"]["label"]


def test_upload_dir_is_emptied_after_processing(client, tmp_path):
    _upload(client, "process", "x.txt", b"Invoice No: 123")
    assert list((tmp_path / "uploads").iterdir()) == []


def test_wrong_extension_is_400(client):
    r = _upload(client, "process", "x.exe", b"MZ")
    assert r.status_code == 400 and "unsupported file type" in r.json()["error"]


def test_empty_file_is_400(client):
    assert _upload(client, "process", "x.txt", b"").status_code == 400


def test_oversize_is_400(client, monkeypatch):
    monkeypatch.setattr(api_app, "MAX_UPLOAD_BYTES", 4)
    r = _upload(client, "process", "x.txt", b"12345")
    assert r.status_code == 400 and "larger than" in r.json()["error"]


def test_process_async_without_a_model_is_503(client):
    if client.get(f"{V1}/health").json()["cascade"]:
        pytest.skip("cascade.yaml sets a model")
    r = _upload(client, "process_async", "x.txt", b"Invoice No: 123")
    assert r.status_code == 503 and "DOCC_VLM_MODEL" in r.json()["error"]


def test_sync_process_over_the_cap_is_503_with_retry_after(cfg, tmp_path, monkeypatch):
    real, entered, release = api_app.process_document, threading.Event(), threading.Event()

    def slow(*args, **kwargs):
        entered.set()
        release.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(api_app, "MAX_PENDING_JOBS", 1)
    monkeypatch.setattr(api_app, "process_document", slow)
    first = []
    with _client(cfg, tmp_path, monkeypatch) as c:
        t = threading.Thread(target=lambda: first.append(_upload(c, "process", "a.txt", b"Invoice No: 1")))
        t.start()
        assert entered.wait(10)
        busy = _upload(c, "process", "b.txt", b"Invoice No: 2")
        release.set()
        t.join(10)
        again = _upload(c, "process", "c.txt", b"Invoice No: 3")
    assert busy.status_code == 503 and busy.headers["Retry-After"] == str(api_app.RETRY_AFTER_S)
    assert first[0].status_code == 200 and again.status_code == 200


def test_unknown_job_is_404(client):
    assert client.get(f"{V1}/jobs/nope").status_code == 404


def test_request_id_is_echoed(client):
    r = client.get(f"{V1}/health", headers={"X-Request-ID": "abc-123"})
    assert r.headers["X-Request-ID"] == "abc-123"


def test_unsafe_request_id_is_replaced(client):
    r = client.get(f"{V1}/health", headers={"X-Request-ID": "a b<c>"})
    assert r.headers["X-Request-ID"] not in ("", "a b<c>")


def test_other_docc_error_is_a_generic_500(client, monkeypatch):
    from baseline.errors import DoccError

    def boom(*args):
        raise DoccError("secret document text")

    monkeypatch.setattr(api_app, "process_document", boom)
    r = _upload(client, "process", "x.txt", b"Invoice No: 123")
    assert r.status_code == 500 and "secret" not in r.text


def test_disallowed_vlm_host_is_503(cfg, tmp_path, monkeypatch):
    with _client(cfg, tmp_path, monkeypatch, "http://evil.example/v1", "test-model") as c:
        r = _upload(c, "process_async", "x.txt", b"Invoice No: 123")
    assert r.status_code == 503 and "VLM settings rejected" in r.json()["error"]


def test_process_async_runs_a_cascade_job(cfg, corpus, tmp_path, monkeypatch):
    from vlm_stub import chat, serve

    from cascade.prompt import response_schema

    names = response_schema(cfg)["properties"]["fields"]["required"]
    answer = chat(json.dumps({"class": "unknown", "fields": {n: [] for n in names}}))
    with serve([(200, answer, 0, None)]) as (url, _), _client(cfg, tmp_path, monkeypatch, url, "test-model") as c:
        r = _upload(c, "process_async", "invoice_native.pdf", (corpus / "invoice_native.pdf").read_bytes())
        assert r.status_code == 202
        job = _poll(c, r.json()["job_id"])
    assert job["state"] == "done" and job["error"] is None and job["result"]["filename"] == "invoice_native.pdf"
    assert list((tmp_path / "uploads").iterdir()) == []
    with closing(db.connect(tmp_path / "docc.sqlite")) as conn:
        assert [r["doc_id"] for r in db.list_documents(conn)] == [job["result"]["doc_id"]]
        prov = conn.execute("SELECT doc_id FROM provenance").fetchall()
    assert [r["doc_id"] for r in prov] == [job["result"]["doc_id"]]


def test_chunked_oversize_body_is_cut_off_with_413(client, tmp_path, monkeypatch):
    monkeypatch.setattr(api_app, "MAX_UPLOAD_BYTES", 10)
    monkeypatch.setattr(api_app, "MULTIPART_OVERHEAD_BYTES", 0)
    head = b'--b\r\nContent-Disposition: form-data; name="file"; filename="x.txt"\r\n\r\n'
    body = iter([head, b"x" * 1000, b"\r\n--b--\r\n"])
    r = client.post(
        f"{V1}/documents/process", content=body, headers={"Content-Type": "multipart/form-data; boundary=b"}
    )
    assert r.status_code == 413 and "larger than" in r.json()["error"]
    assert list((tmp_path / "uploads").iterdir()) == []


def test_full_queue_is_503_with_retry_after_and_drops_the_upload(cfg, tmp_path, monkeypatch):
    from api.jobs import Busy

    def busy(*args, **kwargs):
        raise Busy("job queue is full; retry later")

    monkeypatch.setattr(api_app.JobRunner, "submit", busy)
    with _client(cfg, tmp_path, monkeypatch, "http://127.0.0.1:9/v1", "test-model") as c:
        r = _upload(c, "process_async", "x.txt", b"Invoice No: 123")
    assert r.status_code == 503 and r.headers["Retry-After"] == str(api_app.RETRY_AFTER_S)
    assert list((tmp_path / "uploads").iterdir()) == []


def _poll(client, job_id, timeout=60.0):
    end = time.monotonic() + timeout
    while True:
        job = client.get(f"{V1}/jobs/{job_id}").json()
        if job["state"] in ("done", "failed") or time.monotonic() > end:
            return job
        time.sleep(0.1)


def _process(client, corpus, name, cabinet=None):
    data = {"cabinet_id": cabinet} if cabinet else None
    files = {"file": (name, (corpus / name).read_bytes())}
    r = client.post(f"{V1}/documents/process", files=files, data=data, params={"view": "full"})
    assert r.status_code == 200
    return r.json()


def test_processed_record_is_stored_under_its_cabinet(client, corpus, tmp_path):
    rec = _process(client, corpus, "invoice_native.pdf", "x")
    assert rec["cabinet_id"] == "x"
    with closing(db.connect(tmp_path / "docc.sqlite")) as conn:
        assert [r["doc_id"] for r in db.list_documents(conn, cabinet_id="x")] == [rec["doc_id"]]


def test_bad_cabinet_id_is_400(client, corpus):
    r = client.post(f"{V1}/documents/process", files={"file": ("x.txt", b"Invoice No: 1")}, data={"cabinet_id": "a b"})
    assert r.status_code == 400 and "cabinet_id" in r.json()["error"]


def test_list_filters_by_cabinet_and_pages(client, corpus):
    a = _process(client, corpus, "invoice_native.pdf", "x")
    b = _process(client, corpus, "receipt.txt")
    rows = client.get(f"{V1}/documents").json()
    assert sorted(r["doc_id"] for r in rows) == sorted([a["doc_id"], b["doc_id"]])
    assert set(rows[0]) == set(api_app.LIST_COLUMNS) and rows[0]["filename"] in ("invoice_native.pdf", "receipt.txt")
    only_x = client.get(f"{V1}/documents", params={"cabinet_id": "x"}).json()
    assert [r["doc_id"] for r in only_x] == [a["doc_id"]]
    assert len(client.get(f"{V1}/documents", params={"limit": 1}).json()) == 1
    assert client.get(f"{V1}/documents", params={"offset": 2}).json() == []


def test_list_rejects_out_of_bounds_paging(client):
    for params in ({"limit": 0}, {"limit": api_app.MAX_PAGE_LIMIT + 1}, {"offset": -1}):
        assert client.get(f"{V1}/documents", params=params).status_code == 422


def test_get_document_returns_the_stored_record_or_404(client, corpus):
    rec = _process(client, corpus, "invoice_native.pdf")
    got = client.get(f"{V1}/documents/{rec['doc_id']}")
    assert got.status_code == 200 and got.json() == rec
    assert client.get(f"{V1}/documents/nope").status_code == 404


def test_review_events_of_a_document(client, corpus, tmp_path):
    rec = _process(client, corpus, "invoice_native.pdf")
    event = db.ReviewEvent(rec["doc_id"], "class", "invoice", "receipt", "review.xlsx")
    with closing(db.connect(tmp_path / "docc.sqlite")) as conn:
        db.record_review_events(conn, [event])
    events = client.get(f"{V1}/documents/{rec['doc_id']}/review_events").json()
    assert [(e["field"], e["old_value"], e["new_value"]) for e in events] == [("class", "invoice", "receipt")]


def test_jobs_survive_a_restart_of_the_app(cfg, tmp_path, monkeypatch):
    from api.jobs import STALE_JOB_ERROR, SqliteJobStore

    store = SqliteJobStore(tmp_path / "docc.sqlite", boot_id="old-boot")
    job_id = store.create()
    store.close()
    with _client(cfg, tmp_path, monkeypatch) as c:
        job = c.get(f"{V1}/jobs/{job_id}").json()
    assert job["state"] == "failed" and job["error"] == STALE_JOB_ERROR


def test_without_a_db_path_jobs_stay_in_memory_and_reads_are_503(cfg, tmp_path, monkeypatch):
    from baseline.config import Config

    monkeypatch.setattr(Config, "db_path", lambda self, results: None)
    with _client(cfg, tmp_path, monkeypatch) as c:
        assert c.post(f"{V1}/documents/process", files={"file": ("x.txt", b"Invoice No: 1")}).status_code == 200
        r = c.get(f"{V1}/documents")
    assert r.status_code == 503 and "db.path" in r.json()["error"]
    assert not (tmp_path / "docc.sqlite").exists()


def test_a_processed_document_is_tied_to_its_request_trace_id(client, corpus, tmp_path):
    r = client.post(
        f"{V1}/documents/process",
        files={"file": ("receipt.txt", (corpus / "receipt.txt").read_bytes())},
        headers={"X-Request-ID": "req-42"},
    )
    with closing(db.connect(tmp_path / "docc.sqlite")) as conn:
        sql = "SELECT r.trace_id FROM documents d JOIN runs r ON r.run_id = d.run_id WHERE d.doc_id = ?"
        assert conn.execute(sql, (r.json()["doc_id"],)).fetchone()[0] == "req-42"


def test_a_processed_document_writes_an_api_audit_row(client, corpus, tmp_path):
    from baseline import db_registry

    rec = _process(client, corpus, "receipt.txt")
    with closing(db.connect(tmp_path / "docc.sqlite")) as conn:
        rows = db_registry.list_audit(conn, doc_id=rec["doc_id"])
    assert [(r["actor"], r["action"]) for r in rows] == [("api", "document.create")]


def test_list_filters_by_routing_status_and_case_id(client, corpus):
    rec = _process(client, corpus, "receipt.txt")
    status = client.get(f"{V1}/documents").json()[0]["routing_status"]
    assert [r["doc_id"] for r in client.get(f"{V1}/documents", params={"routing_status": status}).json()] == [
        rec["doc_id"]
    ]
    assert client.get(f"{V1}/documents", params={"case_id": "none"}).json() == []
    assert client.get(f"{V1}/documents", params={"routing_status": "bogus"}).status_code == 422


def test_cabinets_lists_each_cabinet_with_its_count(client, corpus):
    _process(client, corpus, "receipt.txt", "x")
    assert [(c["cabinet_id"], c["documents"]) for c in client.get(f"{V1}/cabinets").json()] == [("x", 1)]


def test_doc_types_carry_their_field_definitions(client, tmp_path):
    from baseline import db_registry
    from baseline.clientpack import CabinetEntry, ClientPack, FieldSpec, TaxonomyClass

    pack = ClientPack(
        cabinet=CabinetEntry(slug="acme", name="Acme Bills", documents=0, types_with_samples=1),
        classes=[TaxonomyClass(name="Supplier Bill", has_samples=True)],
        fields={"Supplier Bill": [FieldSpec(name="Bill No", dtype="text", role="key", origin="document")]},
        manifest=[],
    )
    with closing(db.connect(tmp_path / "docc.sqlite")) as conn:
        db_registry.register_pack(conn, pack)
    got = client.get(f"{V1}/cabinets/acme/doc_types").json()
    assert [(t["name"], [f["name"] for f in t["fields"]]) for t in got] == [("Supplier Bill", ["Bill No"])]


def test_fields_of_a_document_show_the_latest_correction(client, corpus, tmp_path):
    rec = _process(client, corpus, "invoice_native.pdf")
    name = rec["metadata"][0]["field"]
    event = db.ReviewEvent(rec["doc_id"], name, None, "FIXED-1", "review.xlsx#Metadata", "corrected")
    with closing(db.connect(tmp_path / "docc.sqlite")) as conn:
        db.record_review_events(conn, [event])
    got = {f["name"]: f for f in client.get(f"{V1}/documents/{rec['doc_id']}/fields").json()}
    assert got[name]["effective_value"] == "FIXED-1" and got[name]["corrected"] is True


def test_registry_reads_are_503_without_a_store(cfg, tmp_path, monkeypatch):
    from baseline.config import Config

    monkeypatch.setattr(Config, "db_path", lambda self, results: None)
    with _client(cfg, tmp_path, monkeypatch) as c:
        codes = [c.get(f"{V1}{p}").status_code for p in ("/cabinets", "/cabinets/x/doc_types", "/documents/x/fields")]
    assert codes == [503, 503, 503]


# DCS MES contract (api/dcs.py).

VIEW_KEYS = {"doc_id", "doctype", "confidence", "status", "fields", "tags", "dms_path"}
FIELD_KEYS = {"name", "value", "normalized_value", "confidence", "validated", "page", "bbox"}


def _post(client, route, name, data, mode=None, params=None):
    form = {"classification_mode": mode} if mode else None
    return client.post(f"{V1}/documents/{route}", files={"file": (name, data)}, data=form, params=params)


def _poll_status(client, ref, timeout=60.0):
    end = time.monotonic() + timeout
    while True:
        body = client.get(f"{V1}/documents/status/{ref}").json()
        if body["status"] != "IN_PROGRESS" or time.monotonic() > end:
            return body
        time.sleep(0.1)


def test_sync_process_answers_the_dcs_view_with_boxes_on_the_grid(client, corpus):
    body = _post(client, "process", "invoice_native.pdf", (corpus / "invoice_native.pdf").read_bytes()).json()
    assert set(body) == VIEW_KEYS and body["dms_path"] is None
    assert body["status"] in ("AUTO_FILED", "HITL_REVIEW", "FAILED") and isinstance(body["tags"], list)
    assert body["fields"] and all(set(f) == FIELD_KEYS for f in body["fields"])
    boxes = [f["bbox"] for f in body["fields"] if f["bbox"] is not None]
    assert boxes and all(len(b) == 4 and all(isinstance(v, int) and 0 <= v <= 1000 for v in b) for b in boxes)
    assert all(b[0] <= b[2] and b[1] <= b[3] for b in boxes)


def test_a_text_upload_has_no_boxes(client, corpus):
    body = _post(client, "process", "receipt.txt", (corpus / "receipt.txt").read_bytes()).json()
    assert body["fields"] and all(f["bbox"] is None for f in body["fields"])


@pytest.mark.parametrize(
    ("mode", "code", "text"),
    [
        ("CURRENT_DESIGNED", 200, None),
        ("HYBRID_5B", 400, "process_async"),
        ("HYBRID_DESIGN_DECISION_2B", 400, "process_async"),
        ("DECISION_2B", 400, "not supported"),
        ("BOGUS", 400, "unknown classification_mode"),
    ],
)
def test_sync_modes(client, mode, code, text):
    r = _post(client, "process", "x.txt", b"Invoice No: 123", mode)
    assert r.status_code == code and (text is None or text in r.json()["error"])


def test_async_decision_mode_is_400(client):
    r = _post(client, "process_async", "x.txt", b"Invoice No: 123", "DECISION_5B")
    assert r.status_code == 400 and "not supported" in r.json()["error"]


def test_async_current_designed_runs_the_baseline_without_a_vlm(client, corpus, tmp_path):
    from baseline.schema import compute_doc_id

    assert not client.get(f"{V1}/health").json()["cascade"]
    pdf = corpus / "invoice_native.pdf"
    r = _post(client, "process_async", "invoice_native.pdf", pdf.read_bytes(), "CURRENT_DESIGNED")
    assert r.status_code == 202
    accepted = r.json()
    assert accepted["doc_id"] == compute_doc_id(pdf) and accepted["status"] == "IN_PROGRESS"
    assert accepted["progress"] == 10 and accepted["job_id"]
    by_job = _poll_status(client, accepted["job_id"])
    assert by_job["status"] == "COMPLETED" and by_job["progress"] == 100 and by_job["doc_id"] == accepted["doc_id"]
    assert set(by_job["result"]) == VIEW_KEYS and any(f["bbox"] for f in by_job["result"]["fields"])
    by_doc = client.get(f"{V1}/documents/status/{accepted['doc_id']}").json()
    assert by_doc["job_id"] == accepted["job_id"] and by_doc["result"] == by_job["result"]
    full = client.get(f"{V1}/documents/status/{accepted['job_id']}", params={"view": "full"}).json()
    assert full["result"]["filename"] == "invoice_native.pdf" and "classification" in full["result"]
    assert client.get(f"{V1}/jobs/{accepted['job_id']}").json()["state"] == "done"
    assert list((tmp_path / "uploads").iterdir()) == []


def test_status_after_a_restart_reads_the_job_and_the_store(cfg, corpus, tmp_path, monkeypatch):
    pdf = (corpus / "invoice_native.pdf").read_bytes()
    with _client(cfg, tmp_path, monkeypatch) as c:
        accepted = _post(c, "process_async", "invoice_native.pdf", pdf, "CURRENT_DESIGNED").json()
        assert _poll_status(c, accepted["job_id"])["status"] == "COMPLETED"
    with _client(cfg, tmp_path, monkeypatch) as c:
        by_job = c.get(f"{V1}/documents/status/{accepted['job_id']}").json()
        by_doc = c.get(f"{V1}/documents/status/{accepted['doc_id']}").json()
        unknown = c.get(f"{V1}/documents/status/nope")
    assert by_job["status"] == "COMPLETED" and by_job["doc_id"] == accepted["doc_id"]
    assert by_doc["status"] == "COMPLETED" and by_doc["job_id"] is None and set(by_doc["result"]) == VIEW_KEYS
    assert by_doc["result"]["doc_id"] == accepted["doc_id"] and unknown.status_code == 404


def _in_cabinet(client, route, data, cabinet, mode=None):
    form = {"cabinet_id": cabinet, **({"classification_mode": mode} if mode else {})}
    return client.post(f"{V1}/documents/{route}", files={"file": ("invoice_native.pdf", data)}, data=form).json()


def test_a_failed_job_does_not_hide_the_stored_document(client, corpus):
    pdf = (corpus / "invoice_native.pdf").read_bytes()
    doc_id = _in_cabinet(client, "process", pdf, "alpha")["doc_id"]
    job = _in_cabinet(client, "process_async", pdf, "beta", "CURRENT_DESIGNED")  # same file, other cabinet: fails
    assert _poll_status(client, job["job_id"])["status"] == "FAILED"
    by_doc = client.get(f"{V1}/documents/status/{doc_id}").json()
    assert by_doc["status"] == "COMPLETED" and by_doc["job_id"] is None and by_doc["result"]["doc_id"] == doc_id


def test_status_takes_the_cabinet_scope_of_the_document_routes(client, corpus):
    pdf = (corpus / "invoice_native.pdf").read_bytes()
    job = _in_cabinet(client, "process_async", pdf, "alpha", "CURRENT_DESIGNED")
    assert _poll_status(client, job["job_id"])["status"] == "COMPLETED"
    for ref in (job["doc_id"], job["job_id"]):
        assert client.get(f"{V1}/documents/status/{ref}", params={"cabinet_id": "beta"}).status_code == 404
        assert client.get(f"{V1}/documents/status/{ref}", params={"cabinet_id": "alpha"}).status_code == 200


def test_status_of_a_running_job_takes_the_cabinet_scope(client, corpus, monkeypatch):
    real, entered, release = api_app.process_document, threading.Event(), threading.Event()

    def slow(*args, **kwargs):
        entered.set()
        release.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(api_app, "process_document", slow)
    job = _in_cabinet(
        client, "process_async", (corpus / "invoice_native.pdf").read_bytes(), "alpha", "CURRENT_DESIGNED"
    )
    assert entered.wait(10)
    try:
        for ref in (job["doc_id"], job["job_id"]):
            assert client.get(f"{V1}/documents/status/{ref}", params={"cabinet_id": "beta"}).status_code == 404
            assert client.get(f"{V1}/documents/status/{ref}", params={"cabinet_id": "alpha"}).status_code == 200
    finally:
        release.set()
    assert _poll_status(client, job["job_id"])["status"] == "COMPLETED"


def test_hybrid_async_records_the_requested_mode(cfg, corpus, tmp_path, monkeypatch):
    from vlm_stub import chat, serve

    from cascade.prompt import response_schema

    names = response_schema(cfg)["properties"]["fields"]["required"]
    answer = chat(json.dumps({"class": "unknown", "fields": {n: [] for n in names}}))
    with serve([(200, answer, 0, None)]) as (url, _), _client(cfg, tmp_path, monkeypatch, url, "test-model") as c:
        pdf = (corpus / "invoice_native.pdf").read_bytes()
        accepted = _post(c, "process_async", "invoice_native.pdf", pdf, "HYBRID_DESIGN_DECISION_2B").json()
        done = _poll_status(c, accepted["job_id"])
    assert done["status"] == "COMPLETED" and set(done["result"]) == VIEW_KEYS
    with closing(db.connect(tmp_path / "docc.sqlite")) as conn:
        prov = json.loads(conn.execute("SELECT prov_json FROM provenance").fetchone()[0])
    assert prov["classification_mode"] == "HYBRID_2B"


def test_ocr_text_is_the_stored_text(client, corpus):
    rec = _process(client, corpus, "receipt.txt")
    got = client.get(f"{V1}/documents/{rec['doc_id']}/ocr_text").json()
    assert got == {"doc_id": rec["doc_id"], "ocr_text": rec["text"]["full"]}
    assert client.get(f"{V1}/documents/nope/ocr_text").status_code == 404


def test_schemas_list_each_doc_type_with_its_fields(client, cfg):
    got = {s["doc_type"]: s["fields"] for s in client.get(f"{V1}/schemas").json()}
    assert list(got) == cfg.class_names
    for fields in got.values():
        assert all({"name", "type", "regex", "validator", "normalizer", "multi"} <= set(f) for f in fields)
    scoped = next(f for f in cfg.field_defs if f.get("classes"))
    for doc_type, fields in got.items():
        assert (scoped["name"] in [f["name"] for f in fields]) == (doc_type in scoped["classes"])
