"""FastAPI shell over the baseline and cascade pipelines.

Over 400 lines: the routes, the error mapping and the body limit form one HTTP surface.

Baseline runs synchronously in the request. Cascade runs as a background job
(12-40 s per document), polled at GET /jobs/{job_id}. Without a VLM model the
cascade route answers 503, like the demo server.

The DCS MES contract (api/dcs.py): `classification_mode` picks the pipeline
(CURRENT_DESIGNED baseline, HYBRID_* cascade, async only), the process routes
and GET /documents/status/{id} answer the spec's view unless `?view=full`, and
GET /schemas and /documents/{doc_id}/ocr_text are the spec's read routes.
preview_image is not served: uploads are deleted after processing (later phase).

With `db.path` set (a relative path resolves in `root`), every record the API
produces is upserted into the SQLite store, jobs live in its `jobs` table, and
the document read routes serve from it. With `db.path: null` jobs stay in
memory and the read routes answer 503. One API instance per store: a second
app on the same store, in this process or another, fails at startup with
ConfigError (api/jobs.py).

Server upload paths never leave the API: they are replaced by the client's
file name in diagnostics.errors, in cascade provenance errors and in the
API's own log lines (the `uploads` context variable feeds that log filter).

Security limits: no authentication and no tenant check. Bind to loopback (the
default); any caller can read every cabinet. The optional `cabinet_id` query
on the document routes is a guard against mix-ups, not access control.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import unicodedata
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote

from fastapi import APIRouter, FastAPI, Form, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from api import dcs
from api.dcs import HYBRID_MODES, BoxKey, DcsStatus, DcsView, Mode, field_boxes, parse_mode
from api.jobs import (
    DEFAULT_WORKERS,
    MAX_FINISHED_JOBS,
    MAX_PENDING_JOBS,
    Busy,
    InMemoryJobStore,
    Job,
    JobRunner,
    SqliteJobStore,
)
from baseline import db, db_registry
from baseline.config import DEFAULT_DB_NAME, Config, load_config
from baseline.errors import (
    BadInput,
    ConfigError,
    DoccError,
    DocumentInOtherCabinet,
    Unavailable,
    summarize_exception,
)
from baseline.extract import SUPPORTED_EXT
from baseline.pipeline import Models, process_document
from baseline.schema import DocumentRecord, compute_doc_id
from cascade.config import CascadeConfig, VLMSettings, load_cascade_config, require_model, vlm_settings
from cascade.runner import process_document as cascade_process
from cascade.vlm import Backend, VLMClient

log = logging.getLogger(__name__)

PREFIX = "/api/v1"
MEGABYTE = 1024 * 1024
MAX_UPLOAD_MB = 50
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * MEGABYTE
CHUNK_BYTES = MEGABYTE
# Room for multipart boundaries and part headers on top of the file itself.
MULTIPART_OVERHEAD_BYTES = 64 * 1024
RETRY_AFTER_S = 30
HTTP_TOO_LARGE = 413
HTTP_UNREADABLE = 422
TRACE_HEADER = "X-Request-ID"
# A client id is echoed in a header and logged, so only a plain token is kept.
TRACE_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")
# A cabinet id is a slug, as client packs make them: lower-case letters, digits, '_' or '-'.
# The store compares ids case-sensitively, so "Acme" would be a second cabinet; it is refused.
CABINET_ID_MAX_CHARS = 64
CABINET_ID_RE = re.compile(rf"[\w-]{{1,{CABINET_ID_MAX_CHARS}}}")
CABINET_ID_ERROR = f"cabinet_id must be 1-{CABINET_ID_MAX_CHARS} lower-case letters, digits, '_' or '-'"
DEFAULT_PAGE_LIMIT = 50
ROUTING_PATTERN = "^(auto|review|failed)$"
MAX_PAGE_LIMIT = 500
ACTIVE_JOB_STATES = ("queued", "running")  # a doc_id's status shows such a job before its stored record
LIST_COLUMNS = ("doc_id", "cabinet_id", "doc_type", "confidence", "filename", "updated_at", "routing_status", "case_id")
API_ACTOR = "api"
MAX_FILENAME_CHARS = 255
# A client file name is kept as metadata only; it may not hold control or path characters.
SAFE_FILENAME_RE = re.compile(r'[^<>:"/\\|?*\x00-\x1f\x7f]+')
# Unicode control, format and line/paragraph separators (U+202E, U+2028, "\x85"...) are removed from a name.
STRIPPED_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp"})
# Every upload is written under this stem plus its extension, never under the client's name.
UPLOAD_STEM = "upload"
UPLOAD_PREFIX = "docc_api_"
OTHER_CABINET_ERROR = "document already stored under another cabinet"
UNREADABLE_RECORD_ERROR = "the stored record is unreadable"
# Windows paths compare case-insensitively, so their scrubbing does too.
_PATH_FLAGS = re.IGNORECASE if os.name == "nt" else 0
# A generated upload directory name: UPLOAD_PREFIX plus tempfile's random suffix.
_TEMP_NAME = re.escape(UPLOAD_PREFIX) + r"[A-Za-z0-9_]+"
# Buffer size, in characters, for a Windows short path (the long-path limit).
SHORT_PATH_CHARS = 32768
# Characters left unencoded in the percent-encoded path forms that are scrubbed.
PERCENT_SAFE_SETS = ("/:", "/", "")
# Response shapes: the DCS MES view (dcs.DcsView) or the full DocumentRecord.
VIEW_DCS, VIEW_FULL = "dcs", "full"
VIEW_PATTERN = f"^({VIEW_DCS}|{VIEW_FULL})$"
# Field boxes and job -> doc_id links kept in memory for the status route; a restart drops them.
MAX_REMEMBERED = MAX_FINISHED_JOBS + MAX_PENDING_JOBS

trace_id: ContextVar[str] = ContextVar("trace_id", default="")
# This request's uploads: saved file -> client file name. A dict set per request, filled by save().
uploads: ContextVar[dict[Path, str] | None] = ContextVar("uploads", default=None)


def _discard(path: Path) -> None:
    shutil.rmtree(path.parent, ignore_errors=True)


def _short_path(path: Path) -> Path | None:
    """The Windows 8.3 short form of an existing path; None elsewhere, or when there is none."""
    if os.name != "nt" or not path.exists():
        return None
    import ctypes  # Windows only: GetShortPathNameW

    buf = ctypes.create_unicode_buffer(SHORT_PATH_CHARS)
    size = ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, SHORT_PATH_CHARS)  # type: ignore[attr-defined]
    return Path(buf.value) if 0 < size < SHORT_PATH_CHARS else None


def _path_forms(path: Path) -> set[str]:
    """How a path can appear in a message.

    Both slash styles, the repr() doubled backslashes, the file:// URI,
    percent-encoded forms, and the same for the Windows 8.3 short path.
    """
    forms = set()
    candidates = {path, path.resolve()}
    candidates |= {short for p in list(candidates) if (short := _short_path(p)) is not None}
    for p in candidates:
        s, posix = str(p), p.as_posix()
        forms |= {s, posix, s.replace("\\", "\\\\"), quote(s, safe="")}
        forms |= {quote(posix, safe=safe) for safe in PERCENT_SAFE_SETS}
        if p.is_absolute():
            forms.add(p.as_uri())
    return forms


def scrub(text: str, names: Mapping[Path, str]) -> str:
    """Replace each saved upload's path, temp directory and upload root with the client's file name.

    Whole path matches only: a path must not run on into a longer name. A
    generated temp directory name (UPLOAD_PREFIX plus its random suffix) is
    replaced on its own too; no other bare directory name is.

    Args:
        text: A message, such as an extractor error.
        names: Saved file -> client file name.

    Returns:
        The text with no server upload path left in it.
    """
    for path, name in names.items():
        targets = _path_forms(path) | _path_forms(path.parent) | _path_forms(path.parent.parent)
        # Longest first, so the file path goes before the directory it sits in.
        alternatives = [re.escape(t) for t in sorted(targets, key=len, reverse=True)] + [_TEMP_NAME]
        pattern = "(?:" + "|".join(alternatives) + r")(?![\w-])"
        text = re.sub(pattern, lambda _, n=name: n, text, flags=_PATH_FLAGS)  # a function: no backslash escapes
    return text


class _ScrubUploads(logging.Filter):
    """Removes the current request's upload paths from the API's own log lines."""

    def filter(self, record: logging.LogRecord) -> bool:
        names = uploads.get()
        if names:
            for key, value in list(vars(record).items()):
                if isinstance(value, str):
                    setattr(record, key, scrub(value, names))
            if isinstance(record.args, tuple):
                record.args = tuple(scrub(a, names) if isinstance(a, str) else a for a in record.args)
        return True


for _logger in (log, logging.getLogger("api.jobs")):
    _logger.addFilter(_ScrubUploads())


def _clean_name(raw: str) -> str:
    """The client's base name without control or format characters, NFC; "upload" plus the extension if empty."""
    base = Path(raw.replace("\\", "/")).name
    kept = "".join(c for c in base if unicodedata.category(c) not in STRIPPED_CATEGORIES)
    name = unicodedata.normalize("NFC", kept).strip()
    stem, dot, ext = name.rpartition(".")
    return name if stem.strip() or not dot else UPLOAD_STEM + dot + ext


def _copy_limited(upload: UploadFile, target: Path) -> None:
    size = 0
    with target.open("wb") as out:
        while chunk := upload.file.read(CHUNK_BYTES):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise BadInput(f"file larger than {MAX_UPLOAD_MB} MB")
            out.write(chunk)
    if size == 0:
        raise BadInput("empty file")


@dataclass
class ApiState:
    """Config, models, the job runner, the store and the lazily built VLM backend."""

    cfg: Config
    ccfg: CascadeConfig
    models: Models
    vlm: VLMSettings
    upload_dir: Path | None
    runner: JobRunner
    conn: sqlite3.Connection | None = None
    _backend: list[Backend] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    db_lock: threading.Lock = field(default_factory=threading.Lock)
    # doc_id -> field boxes, job_id -> doc_id and job_id -> cabinet; each bounded by MAX_REMEMBERED, oldest out first.
    boxes: dict[str, dict[BoxKey, list[int] | None]] = field(default_factory=dict)
    job_docs: dict[str, str] = field(default_factory=dict)
    job_cabinets: dict[str, str] = field(default_factory=dict)
    _seen_lock: threading.Lock = field(default_factory=threading.Lock)

    def remember(
        self, doc_id: str, boxes: dict[BoxKey, list[int] | None] | None = None, job_id: str = "", cabinet: str = ""
    ) -> None:
        """Keep a document's field boxes, or the job that makes it, for the status route.

        Args:
            doc_id: The document.
            boxes: From dcs.field_boxes; merged into what is kept.
            job_id: The job producing the document; empty for none.
            cabinet: The cabinet that job writes into.
        """
        with self._seen_lock:
            if boxes is not None:
                self.boxes[doc_id] = {**self.boxes.pop(doc_id, {}), **boxes}
            if job_id:
                self.job_docs[job_id] = doc_id
                self.job_cabinets[job_id] = cabinet
            for kept in (self.boxes, self.job_docs, self.job_cabinets):
                while len(kept) > MAX_REMEMBERED:
                    kept.pop(next(iter(kept)))

    def latest_job(self, doc_id: str) -> str | None:
        """The newest remembered job for a doc_id, or None."""
        with self._seen_lock:
            return next((j for j, d in reversed(self.job_docs.items()) if d == doc_id), None)

    def shown(self, record: DocumentRecord, view: str) -> DcsView | DocumentRecord:
        """The record in the requested view."""
        if view == VIEW_FULL:
            return record
        with self._seen_lock:
            boxes = self.boxes.get(record.doc_id)
        return dcs.view(record, boxes)

    def backend(self) -> Backend:
        """Return the VLM backend, building it on first use.

        Returns:
            The shared backend.

        Raises:
            ConfigError: No model or endpoint is set, or the host is not allowed.
        """
        require_model(self.vlm)
        with self._lock:
            if not self._backend:
                try:
                    self._backend.append(VLMClient(self.vlm))
                except ValueError as e:
                    raise ConfigError(f"VLM settings rejected: {e}") from e
        return self._backend[0]

    def cabinet(self, value: str | None) -> str:
        """The cabinet a request writes into.

        Args:
            value: The form field; None or empty for the config's cabinet_id.

        Returns:
            The cabinet id.

        Raises:
            BadInput: The id is not a slug (CABINET_ID_RE, no upper case).
        """
        if not value:
            return self.cfg.cabinet_id
        if not CABINET_ID_RE.fullmatch(value) or value != value.lower():
            raise BadInput(CABINET_ID_ERROR)
        return value

    def persist(self, record: DocumentRecord, provenance: Mapping[str, Any] | None = None, *, trace: str = "") -> None:
        """Upsert a record, and its cascade provenance, into the store if there is one.

        Each record gets its own run carrying the request trace id, and an
        audit row. The run, cabinet, document and provenance rows are one
        transaction, so a refused document leaves none of them. A store
        failure is logged, never raised: the caller still gets the record. The
        one exception is a document stored under another cabinet, which the
        API answers with 409.

        Args:
            record: The record the API produced.
            provenance: The cascade provenance line, if any.
            trace: The request trace id; empty for the current request's.

        Raises:
            DocumentInOtherCabinet: The doc_id is stored under another cabinet.
        """
        if self.conn is None:
            return
        tid = trace or trace_id.get() or None
        try:
            with self.db_lock:
                prov = None if provenance is None else dict(provenance)
                run_id = db.store_record(self.conn, record, self.cfg.dump(), trace_id=tid, provenance=prov)
                detail = {"run_id": run_id, "trace_id": tid}
                db_registry.record_audit(
                    self.conn,
                    actor=API_ACTOR,
                    action="document.create",
                    cabinet_id=record.cabinet_id,
                    doc_id=record.doc_id,
                    detail=detail,
                )
        except DocumentInOtherCabinet:
            raise
        except sqlite3.Error as exc:
            extra = {"trace_id": tid, "doc_id": record.doc_id, "error": summarize_exception(exc)}
            log.error("db write failed, record returned but not stored", extra=extra)

    def read(self, fn: Callable[[sqlite3.Connection], Any]) -> Any:
        """Run a read against the store under its lock.

        Args:
            fn: Takes the connection and returns the result.

        Returns:
            What fn returns.

        Raises:
            Unavailable: db.path is null, so there is no store.
        """
        if self.conn is None:
            raise Unavailable("document store is off; set db.path in pipeline.yaml")
        with self.db_lock:
            return fn(self.conn)

    def save(self, upload: UploadFile) -> tuple[Path, str]:
        """Write an upload to a new temp directory under a generated name.

        The client's name never reaches the file system: the file is
        UPLOAD_STEM plus the validated extension. The client's base name,
        cleaned by _clean_name, is returned only as metadata, for the record,
        and is noted in `uploads` so the API's logs show it, not the server path.

        Args:
            upload: The uploaded file.

        Returns:
            The saved file (remove its parent directory when done) and the client's base name.

        Raises:
            BadInput: Bad or over-long name, unsupported extension, empty, or over MAX_UPLOAD_BYTES.
        """
        name = _clean_name(upload.filename or "")
        if len(name) > MAX_FILENAME_CHARS:
            raise BadInput(f"file name longer than {MAX_FILENAME_CHARS} characters")
        if name.startswith(".") or not SAFE_FILENAME_RE.fullmatch(name):
            raise BadInput('invalid file name; control characters and <>:"/\\|?* are not allowed')
        suffix = Path(name).suffix.lower()
        if suffix not in SUPPORTED_EXT:
            raise BadInput(f"unsupported file type; use one of {sorted(SUPPORTED_EXT)}")
        target = Path(tempfile.mkdtemp(prefix=UPLOAD_PREFIX, dir=self.upload_dir)) / (UPLOAD_STEM + suffix)
        names = uploads.get()
        if names is not None:
            names[target] = name
        try:
            _copy_limited(upload, target)
        except BaseException:
            _discard(target)
            raise
        return target, name


CabinetForm = Annotated[str | None, Form()]
ModeForm = Annotated[str | None, Form()]
ViewQuery = Annotated[str, Query(pattern=VIEW_PATTERN)]


def _routes(api: ApiState) -> APIRouter:
    router = APIRouter(prefix=PREFIX)
    # Sync calls held at once, the same cap as the job queue; one more answers 503 with Retry-After.
    sync_slots = threading.BoundedSemaphore(MAX_PENDING_JOBS)

    @router.get("/health")
    def health() -> dict[str, bool | str]:
        return {"status": "ok", "baseline": True, "cascade": bool(api.vlm.model and api.vlm.base_url)}

    @router.post("/documents/process", response_model=DcsView | DocumentRecord)
    def process(
        file: UploadFile,
        cabinet_id: CabinetForm = None,
        classification_mode: ModeForm = None,
        view: ViewQuery = VIEW_DCS,
    ) -> DcsView | DocumentRecord:
        mode = parse_mode(classification_mode, Mode.CURRENT_DESIGNED)
        if mode in HYBRID_MODES:
            raise BadInput(
                f"{mode.value} runs the VLM (11-40 s per document); use POST {PREFIX}/documents/process_async"
            )
        if not sync_slots.acquire(blocking=False):
            raise Busy("too many documents in process; retry later")
        try:
            cabinet = api.cabinet(cabinet_id)
            path, name = api.save(file)
            try:
                record, sidecar = process_document(path, api.cfg, api.models, cabinet)
            finally:
                _discard(path)
            record = _cleaned(record, path, name)
            api.persist(record)
            api.remember(record.doc_id, field_boxes(record, sidecar))
            return api.shown(record, view)
        finally:
            sync_slots.release()

    @router.post("/documents/process_async", status_code=status.HTTP_202_ACCEPTED)
    def process_async(
        file: UploadFile, cabinet_id: CabinetForm = None, classification_mode: ModeForm = None
    ) -> dict[str, str | int]:
        mode = parse_mode(classification_mode, Mode.HYBRID_5B)
        cabinet = api.cabinet(cabinet_id)
        backend = api.backend() if mode in HYBRID_MODES else None  # 503 before anything is saved
        path, name = api.save(file)
        tid = trace_id.get()  # the job thread does not see this request's context

        def work() -> DocumentRecord:
            if backend is None:  # CURRENT_DESIGNED: the baseline, no VLM
                record, sidecar = process_document(path, api.cfg, api.models, cabinet, doc_id)
                record = _cleaned(record, path, name)
                api.persist(record, trace=tid)
            else:  # both hybrids run the configured VLM; the requested mode is kept in the provenance
                result = cascade_process(path, api.cfg, api.ccfg, backend, api.models, cabinet, doc_id)
                record, sidecar = _cleaned(result.record, path, name), result.sidecar
                result.provenance["filename"] = name
                errors = result.provenance.get("errors") or []
                result.provenance["errors"] = [scrub(e, {path: name}) for e in errors]
                api.persist(record, {**result.provenance, "classification_mode": mode.value}, trace=tid)
            api.remember(record.doc_id, field_boxes(record, sidecar))
            return record

        try:
            doc_id = compute_doc_id(path)
            # The runner removes the upload when the job ends, even one that never ran.
            job_id = api.runner.submit(work, tid, cabinet, cleanup=lambda: _discard(path))
        except BaseException:  # the job never started, so the upload is this route's to remove
            _discard(path)
            raise
        api.remember(doc_id, job_id=job_id, cabinet=cabinet)
        return {"doc_id": doc_id, "job_id": job_id, "status": "IN_PROGRESS", "progress": dcs.PROGRESS_QUEUED}

    router.include_router(_read_routes(api))
    return router


def _read_routes(api: ApiState) -> APIRouter:
    router = APIRouter()

    @router.get("/jobs/{job_id}", response_model=Job)
    def job(job_id: str) -> Job:
        found = api.runner.get(job_id)
        if found is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown job id")
        return found

    @router.get("/documents/status/{ref}", response_model=DcsStatus)
    def document_status(ref: str, view: ViewQuery = VIEW_DCS, cabinet_id: str | None = None) -> DcsStatus:
        """A job_id: its job. A doc_id: its job while queued or running, else the stored record, else its job.

        With cabinet_id, a document or job result held by another cabinet is 404, as on the other document routes.
        """
        found = api.runner.get(ref)
        if found is None:
            job_id = api.latest_job(ref)
            found = api.runner.get(job_id) if job_id else None
            if found is None or found.state not in ACTIVE_JOB_STATES:
                stored, record = _stored(api, ref, cabinet_id, db.get_document) if api.conn else (False, None)
                if stored:
                    return _record_status(api, ref, record, found, view)
        # A job not yet done has no record: its cabinet is the one this process remembered (none after a restart).
        owner = found.result.cabinet_id if found and found.result else found and api.job_cabinets.get(found.job_id)
        if found is None or (cabinet_id is not None and owner != cabinet_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown job_id or doc_id")
        return _job_status(api, found, view)

    @router.get("/documents/{doc_id}/ocr_text")
    def ocr_text(doc_id: str, cabinet_id: str | None = None) -> dict[str, str]:
        found: DocumentRecord | None = _of_document(api, doc_id, cabinet_id, db.get_document)
        if found is None:  # stored, but its record_json no longer parses
            raise HTTPException(HTTP_UNREADABLE, UNREADABLE_RECORD_ERROR)
        return {"doc_id": doc_id, "ocr_text": found.text.full}

    @router.get("/documents")
    def documents(
        cabinet_id: str | None = None,
        limit: Annotated[int, Query(ge=1, le=MAX_PAGE_LIMIT)] = DEFAULT_PAGE_LIMIT,
        offset: Annotated[int, Query(ge=0)] = 0,
        routing_status: Annotated[str | None, Query(pattern=ROUTING_PATTERN)] = None,
        case_id: str | None = None,
    ) -> list[dict[str, Any]]:
        rows = api.read(
            lambda conn: db.list_documents(
                conn, cabinet_id, limit, offset, routing_status=routing_status, case_id=case_id
            )
        )
        return [{k: row[k] for k in LIST_COLUMNS} for row in rows]

    @router.get("/documents/{doc_id}", response_model=DocumentRecord)
    def document(doc_id: str, cabinet_id: str | None = None) -> DocumentRecord:
        found: DocumentRecord | None = _of_document(api, doc_id, cabinet_id, db.get_document)
        if found is None:  # stored, but its record_json no longer parses
            raise HTTPException(HTTP_UNREADABLE, UNREADABLE_RECORD_ERROR)
        return _named(found, found.filename)

    @router.get("/documents/{doc_id}/review_events")
    def review_events(doc_id: str, cabinet_id: str | None = None) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = _of_document(api, doc_id, cabinet_id, db.list_review_events)
        return events

    @router.get("/documents/{doc_id}/fields")
    def fields(doc_id: str, cabinet_id: str | None = None) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = _of_document(api, doc_id, cabinet_id, db_registry.effective_fields)
        return found

    router.include_router(_cabinet_routes(api))
    return router


def _cabinet_routes(api: ApiState) -> APIRouter:
    router = APIRouter()

    @router.get("/schemas")
    def schemas() -> list[dict[str, Any]]:
        return dcs.schemas(api.cfg)

    @router.get("/cabinets")
    def cabinets() -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = api.read(db_registry.list_cabinets)
        return found

    @router.get("/cabinets/{cabinet_id}/doc_types")
    def doc_types(cabinet_id: str) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] | None = api.read(lambda conn: _doc_types(conn, cabinet_id))
        if found is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown cabinet_id")
        return found

    return router


def _named(record: DocumentRecord, name: str) -> DocumentRecord:
    """The record as the API shows and stores it: the client's file name, never a server path."""
    return record.model_copy(update={"filename": name, "source_path": name})


def _cleaned(record: DocumentRecord, path: Path, name: str) -> DocumentRecord:
    """_named, with the upload's server paths in diagnostics.errors replaced by the client's name."""
    errors = [scrub(e, {path: name}) for e in record.diagnostics.errors]
    diagnostics = record.diagnostics.model_copy(update={"errors": errors})
    return _named(record, name).model_copy(update={"diagnostics": diagnostics})


def _job_status(api: ApiState, job: Job, view: str) -> DcsStatus:
    """A job as the spec's status: coarse progress and stage from its state."""
    progress, stage = dcs.JOB_PROGRESS[job.state]
    doc_id = api.job_docs.get(job.job_id) or (job.result.doc_id if job.result is not None else None)
    return DcsStatus(
        doc_id=doc_id,
        job_id=job.job_id,
        status=dcs.JOB_STATUS.get(job.state, "IN_PROGRESS"),
        progress=progress,
        current_stage=stage,
        result=None if job.result is None else api.shown(job.result, view),
        error=job.error,
    )


def _record_status(api: ApiState, doc_id: str, record: DocumentRecord | None, job: Job | None, view: str) -> DcsStatus:
    """A stored record as COMPLETED, with the job that wrote it when that job is done."""
    if record is None:  # stored, but its record_json no longer parses
        raise HTTPException(HTTP_UNREADABLE, UNREADABLE_RECORD_ERROR)
    return DcsStatus(
        doc_id=doc_id,
        job_id=job.job_id if job is not None and job.state == "done" else None,
        status="COMPLETED",
        progress=dcs.PROGRESS_DONE,
        current_stage=dcs.STAGE_DONE,
        result=api.shown(_named(record, record.filename), view),
    )


def _stored(
    api: ApiState, doc_id: str, cabinet_id: str | None, fn: Callable[[sqlite3.Connection, str], Any]
) -> tuple[bool, Any]:
    """(True, fn(conn, doc_id)) for a stored document; (False, None) when unknown or held by another cabinet."""

    def read(conn: sqlite3.Connection) -> tuple[bool, Any]:
        stored = db.document_cabinet(conn, doc_id)
        if stored is None or (cabinet_id is not None and cabinet_id != stored):
            return False, None
        return True, fn(conn, doc_id)

    found: tuple[bool, Any] = api.read(read)
    return found


def _of_document(
    api: ApiState, doc_id: str, cabinet_id: str | None, fn: Callable[[sqlite3.Connection, str], Any]
) -> Any:
    """fn(conn, doc_id) for a stored document; 404 when it is unknown or held by a cabinet other than cabinet_id."""
    found, value = _stored(api, doc_id, cabinet_id, fn)
    if not found:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown doc_id")
    return value


def _doc_types(conn: sqlite3.Connection, cabinet_id: str) -> list[dict[str, Any]] | None:
    """A cabinet's document types, each with its field definitions; None for an unknown cabinet."""
    if not db_registry.cabinet_exists(conn, cabinet_id):
        return None
    by_type: dict[str, list[dict[str, Any]]] = {}
    for f in db_registry.list_field_defs(conn, cabinet_id):
        by_type.setdefault(f.pop("doc_type"), []).append(f)
    return [{**t, "fields": by_type.get(t["name"], [])} for t in db_registry.list_doc_types(conn, cabinet_id)]


async def _on_docc_error(request: Request, exc: Exception) -> JSONResponse:
    """The one error mapping. Messages of 400 and 503 are ours; a 500 shows nothing."""
    body: dict[str, str] = {}
    if isinstance(exc, DocumentInOtherCabinet):
        # The owning cabinet is not the caller's, so it is not named.
        code, msg, body = status.HTTP_409_CONFLICT, OTHER_CABINET_ERROR, {"doc_id": exc.doc_id}
    elif isinstance(exc, BadInput):
        code, msg = status.HTTP_400_BAD_REQUEST, str(exc)
    elif isinstance(exc, (Unavailable, ConfigError)):
        code, msg = status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)
    else:
        code, msg = status.HTTP_500_INTERNAL_SERVER_ERROR, "request failed; see server log"
    extra = {"trace_id": trace_id.get(), "path": request.url.path, "status": code, "error": summarize_exception(exc)}
    log.warning("request failed", extra=extra)
    headers = {"Retry-After": str(RETRY_AFTER_S)} if isinstance(exc, Busy) else None
    return JSONResponse({"error": msg, **body}, status_code=code, headers=headers)


class _TooLarge(Exception):  # noqa: N818 - internal signal, never leaves BodyLimit
    """The request body passed the limit while it was read."""


class BodyLimit:
    """Answer 413 for a body over MAX_UPLOAD_BYTES plus multipart overhead.

    A Content-Length over the limit is refused before any body is read. A
    body without one (chunked) is counted as it streams and cut off at the limit.
    """

    def __init__(self, app: ASGIApp) -> None:
        """Wrap an ASGI app.

        Args:
            app: The inner app.
        """
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Run the inner app with a counting receive.

        Args:
            scope: The ASGI scope.
            receive: The ASGI receive channel.
            send: The ASGI send channel.
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD_BYTES
        length = dict(scope["headers"]).get(b"content-length", b"")
        if length.isdigit() and int(length) > limit:
            await _too_large(scope, receive, send)
            return
        seen = 0
        over = False

        async def counted() -> Message:
            nonlocal seen, over
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > limit:
                over = True
                raise _TooLarge
            return message

        async def guarded(message: Message) -> None:
            if not over:  # a cut-off body may still yield a parse error; 413 replaces it
                await send(message)

        with contextlib.suppress(_TooLarge):
            await self.app(scope, counted, guarded)
        if over:
            await _too_large(scope, receive, send)


async def _too_large(scope: Scope, receive: Receive, send: Send) -> None:
    msg = f"request larger than {MAX_UPLOAD_MB} MB"
    await JSONResponse({"error": msg}, status_code=HTTP_TOO_LARGE)(scope, receive, send)


async def _trace(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Take X-Request-ID or make one, expose it in trace_id, and echo it back."""
    sent = request.headers.get(TRACE_HEADER, "")
    tid = sent if TRACE_ID_RE.fullmatch(sent) else uuid.uuid4().hex
    token, names = trace_id.set(tid), uploads.set({})
    try:
        response = await call_next(request)
    finally:
        trace_id.reset(token)
        uploads.reset(names)
    response.headers[TRACE_HEADER] = tid
    return response


def _open_store(db_file: Path | None) -> tuple[SqliteJobStore | None, sqlite3.Connection | None]:
    """The job store, claimed for this app with another boot's unfinished jobs failed, and the document store.

    On any failure the claim is given up, so a retry is not refused.
    """
    if db_file is None:
        return None, None
    jobs = SqliteJobStore(db_file)
    try:
        jobs.claim()
        jobs.sweep_stale()  # only the API, once at startup: a pipeline run opening the store fails nothing
        return jobs, db.connect(db_file, threads=True)
    except BaseException:
        jobs.close()
        raise


def create_app(
    config_dir: str | Path | None = None,
    *,
    root: Path | None = None,
    upload_dir: Path | None = None,
    workers: int = DEFAULT_WORKERS,
) -> FastAPI:
    """Load config and models once, open the store, and build the app.

    Args:
        config_dir: Config directory; None for the default.
        root: Directory the model paths and a relative db.path are relative to; None for the working directory.
        upload_dir: Where uploads are written; None for the system temp directory.
        workers: Cascade jobs run at once.

    Returns:
        The app. A missing VLM model is not an error here.

    Raises:
        ConfigError: Another API instance is serving the same store (one API instance per store).
    """
    cfg = load_config(config_dir)
    ccfg = load_cascade_config(config_dir)
    if upload_dir is not None:
        upload_dir.mkdir(parents=True, exist_ok=True)
    base = root or Path.cwd()
    models = Models.load(cfg, base)  # before the store is claimed, so a failure here leaves no claim
    # db_path resolves a relative db.path beside a results file; here that file would sit in root.
    jobs, conn = _open_store(cfg.db_path(base / DEFAULT_DB_NAME))
    runner = JobRunner(jobs or InMemoryJobStore(), workers)
    api = ApiState(cfg, ccfg, models, vlm_settings(ccfg), upload_dir, runner, conn)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        runner.shutdown()
        if jobs is not None:
            jobs.close()
        if conn is not None:
            with api.db_lock:
                conn.close()

    app = FastAPI(title="DoCC", lifespan=lifespan)
    app.include_router(_routes(api))
    app.add_exception_handler(DoccError, _on_docc_error)
    app.middleware("http")(_trace)
    app.add_middleware(BodyLimit)
    return app
