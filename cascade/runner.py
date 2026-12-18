"""One document in, one record out, through the model and the grounding step.

Over 400 lines: the batch, resume repair and per-document flow share one file format; splitting would scatter it.

The baseline runs first and its record is the fallback. If the model cannot
be reached, or its answer is not the shape asked for, the document gets the
baseline's answer and an error saying so, never an empty record.

Batch output is appended one document at a time so a run can resume, so it
is not written to a temp file and renamed. Instead each document writes its
provenance line, then its results line; the results line is the commit
marker. On resume a trailing partial line is cut from both files and any
provenance line without a results line is dropped, so the pair never
diverges. A run with resume off truncates both files up front.

After its results line is flushed, each record and its provenance line are
upserted into the same SQLite store the baseline run uses (`db.path`). A
store failure is logged and never stops the run; `db-import` repairs it.
"""

# Over 400 lines: the per-document cascade and the resumable batch share the commit order; one module keeps it visible.

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import IO, Literal, TypedDict, TypeVar

from baseline import db, packmode
from baseline import pipeline as baseline_pipeline
from baseline.classify import rule_scores
from baseline.config import Config
from baseline.errors import DocumentInOtherCabinet, summarize_exception
from baseline.io import atomic_open, cut_partial_tail
from baseline.logging_setup import get_logger
from baseline.scan import scan_documents
from baseline.schema import (
    BBoxSidecar,
    Classification,
    Diagnostics,
    DocumentRecord,
    MetadataField,
    Tag,
    build_canonical_text,
)
from baseline.tagging import apply_tags

from .config import CascadeConfig
from .merge import ClassProvenance, Decision, FieldProvenance, decide, mark_not_sent
from .prompt import (
    TextPlan,
    VLMAnswer,
    build_messages,
    check_descriptions,
    parse_answer,
    plan_text,
    response_schema,
    sent_text,
)
from .render import render_pages
from .vlm import Backend, VLMBadRequest, VLMReply

log = get_logger(__name__)

# Errors that mean a bug here, not a bad document, so the traceback is worth logging.
_BUGS = (TypeError, AttributeError, NameError, AssertionError)
# Exception messages can quote the document, so logs keep only this many characters.
ERROR_MESSAGE_CHARS = 200

T = TypeVar("T")

_ProvenanceBase = TypedDict(
    "_ProvenanceBase",
    {
        "doc_id": str,
        "filename": str,
        "model": "str | None",
        "finish_reason": "str | None",
        "pages_sent": int,
        "images_sent": int,
        "fallback": bool,
        "errors": "list[str]",
        "raw": "str | None",
        "class": "ClassProvenance | None",
        "fields": "list[FieldProvenance]",
        "timings_ms": "dict[str, float]",
    },
)


class Provenance(_ProvenanceBase, total=False):
    """One line of the provenance sidecar: how the model's answer became the record."""

    # Set only when a context overflow forced a retry with fewer pages.
    reduced_pages: int
    # Text mode: pages whose text was sent (1-based), whether any text was cut, and characters sent.
    pages_included: list[int]
    text_truncated: bool
    text_chars_sent: int
    # Text mode: set only when a context overflow forced a retry with this total text budget.
    reduced_text_chars: int
    # Pack mode only: the class names and aliases the keyword prior found.
    prior: dict[str, list[str]]


class BatchStats(TypedDict):
    """Counts run_batch logs and returns."""

    found: int
    skipped: int
    written: int
    failed: int
    fallback: int
    excluded: dict[str, int]


def _error_extra(exc: Exception) -> dict[str, str]:
    """Exception type and a short message; the full text can quote the document."""
    return {"error_type": type(exc).__name__, "error": str(exc)[:ERROR_MESSAGE_CHARS]}


@dataclass
class Result:
    """One document's record, word boxes and provenance."""

    record: DocumentRecord
    sidecar: BBoxSidecar
    provenance: Provenance


class _Timer:
    """Times steps into `timings` as cascade_<name> in ms; zero when deterministic."""

    def __init__(self, deterministic: bool) -> None:
        self.deterministic = deterministic
        self.timings: dict[str, float] = {}

    def __call__(self, name: str, fn: Callable[[], T]) -> T:
        t0 = time.perf_counter()
        try:
            return fn()
        finally:
            elapsed = 0.0 if self.deterministic else round((time.perf_counter() - t0) * 1000.0, 3)
            self.timings[f"cascade_{name}"] = elapsed


def _diagnostics(
    base: DocumentRecord, timings: dict[str, float], errors: list[str], notes: list[str] | None = None
) -> Diagnostics:
    """The baseline's diagnostics plus the cascade's timings, errors and notes."""
    d = base.diagnostics
    return Diagnostics(
        page_count=d.page_count,
        is_scanned=d.is_scanned,
        has_native_text=d.has_native_text,
        timings_ms={**d.timings_ms, **timings},
        errors=[*d.errors, *errors],
        notes=[*d.notes, *(notes or [])],
    )


def _record(
    base: DocumentRecord,
    classification: Classification,
    metadata: list[MetadataField],
    tags: list[Tag],
    diagnostics: Diagnostics,
) -> DocumentRecord:
    return DocumentRecord(
        doc_id=base.doc_id,
        cabinet_id=base.cabinet_id,
        source_path=base.source_path,
        filename=base.filename,
        text=base.text,
        classification=classification,
        metadata=metadata,
        tags=tags,
        diagnostics=diagnostics,
    )


def _drop_bad_offsets(meta: list[MetadataField], full: str) -> tuple[list[MetadataField], list[str]]:
    """Belt and braces. Grounding guarantees this, and the write checks again."""
    keep, problems = [], []
    for m in meta:
        if m.char_end <= len(full) and full[m.char_start : m.char_end] == m.value:
            keep.append(m)
        else:
            problems.append(f"{m.field}: text[{m.char_start}:{m.char_end}] != {m.value!r}, dropped")
    return keep, problems


def _new_provenance(base: DocumentRecord, timings: dict[str, float]) -> Provenance:
    return {
        "doc_id": base.doc_id,
        "filename": base.filename,
        "model": None,
        "finish_reason": None,
        "pages_sent": 0,
        "images_sent": 0,
        "fallback": False,
        "errors": [],
        "raw": None,
        "class": None,
        "fields": [],
        "timings_ms": timings,
    }


def _record_plan(prov: Provenance, plan: TextPlan) -> None:
    prov["pages_sent"], prov["images_sent"] = len(plan.included), 0
    prov["pages_included"] = [i + 1 for i in plan.included]
    prov["text_truncated"], prov["text_chars_sent"] = plan.truncated, plan.chars


def _first_pages(pages: list[str], n: int, images: int, max_text_chars: int) -> TextPlan:
    """The plan of an image-mode request of the first n pages, with the first `images` page images.

    A page whose image was sent counts in full. Any other page counts as far as its text was sent:
    build_messages sends the head of each page while max_text_chars lasts, and this walks it the same way.
    """
    budget, kept = max_text_chars, []
    for i, p in enumerate(pages):
        head = min(len(p), budget) if i < n else 0
        budget -= head
        kept.append(len(p) if i < images else head)
    return TextPlan(kept, list(range(min(n, len(pages)))), sum(kept) < sum(map(len, pages)), sum(kept))


def _ask_text(
    base: DocumentRecord, cfg: Config, ccfg: CascadeConfig, backend: Backend, prov: Provenance, timed: _Timer
) -> tuple[VLMReply, TextPlan]:
    """Ask a text-only model with the planned page text; once more with half the total on a 400."""
    pages, v = base.text.pages, ccfg.vlm
    if not base.text.full.strip():
        raise ValueError("nothing to send: no page text")

    def ask(plan: TextPlan) -> VLMReply:
        _record_plan(prov, plan)
        chunks = [pages[i][: plan.kept[i]] for i in plan.included]
        messages = build_messages(cfg, chunks, [], plan.chars, [i + 1 for i in plan.included])
        return timed("vlm", lambda: backend.complete(messages, response_schema(cfg)))

    plan = plan_text(pages, v.text_page_chars, v.text_total_chars)
    try:
        return ask(plan), plan
    except VLMBadRequest:
        # A context-length failure: one retry with half the total text budget.
        prov["reduced_text_chars"] = v.text_total_chars // 2
        plan = plan_text(pages, v.text_page_chars, prov["reduced_text_chars"])
        return ask(plan), plan


def _ask_model(
    path: Path,
    base: DocumentRecord,
    cfg: Config,
    ccfg: CascadeConfig,
    backend: Backend,
    prov: Provenance,
    timed: _Timer,
) -> tuple[VLMReply, TextPlan]:
    """Render the pages and ask the model, once more with half the pages on a 400.

    Returns the reply and the plan of the pages actually sent.
    """
    if ccfg.vlm.input == "text":  # a text-only model gets the page text alone
        return _ask_text(base, cfg, ccfg, backend, prov, timed)
    r = ccfg.render
    multi = bool(cfg.extract_opts().get("multi_frame_images", False))
    images = timed("render", lambda: render_pages(path, r.max_pages, r.dpi, r.max_long_edge, multi))
    sent = base.text.pages[: r.max_pages]
    prov["pages_sent"], prov["images_sent"] = len(sent), len(images)
    if not images and not base.text.full.strip():
        raise ValueError("nothing to send: no page image and no text")
    messages = build_messages(cfg, sent, images, r.max_text_chars)
    try:
        reply = timed("vlm", lambda: backend.complete(messages, response_schema(cfg)))
    except VLMBadRequest:
        # ponytail: one retry with half the page budget for a context overflow;
        # a one page document is resent as is, downscale images if that keeps failing.
        n = max(1, r.max_pages // 2)
        sent, images = sent[:n], images[:n]
        prov["reduced_pages"], prov["pages_sent"], prov["images_sent"] = n, len(sent), len(images)
        retry = build_messages(cfg, sent, images, r.max_text_chars)
        reply = timed("vlm", lambda: backend.complete(retry, response_schema(cfg)))
    return reply, _first_pages(base.text.pages, len(sent), len(images), r.max_text_chars)


def _decide(
    base: DocumentRecord,
    sidecar: BBoxSidecar,
    cfg: Config,
    ccfg: CascadeConfig,
    answer: VLMAnswer,
    plan: TextPlan | None = None,
) -> tuple[Decision, list[str]]:
    """Merge the answer; with a text plan, model values ground only in the text that was sent.

    Returns the decision and the fields whose value was printed only in text not sent.
    """
    full, pages = base.text.full, base.text.pages
    rules = packmode.prior_scores(full, pages, cfg) if packmode.is_active(cfg) else rule_scores(full, pages, cfg)
    if plan is not None:
        pages = sent_text(pages, plan)
        full = build_canonical_text(pages)
    d = decide(
        full,
        pages,
        cfg,
        ccfg.confidence,
        rules,
        answer,
        base.metadata,
        sidecar.words,
        sidecar.page_sizes,
        base.classification,
    )
    unseen = mark_not_sent(d.field_provenance, base.text.full, base.text.pages, cfg) if plan and plan.truncated else []
    return d, unseen


def _page_notes(base: DocumentRecord, plan: TextPlan | None, prov: Provenance) -> list[str]:
    """Diagnostics notes for page text or images the model was not sent."""
    total = len(base.text.pages)
    if plan is None:
        sent = prov["pages_sent"]
        return [f"cascade: image mode sent {sent} of {total} pages (render.max_pages)"] if sent < total else []
    notes = []
    if len(plan.included) < total:
        notes.append(f"cascade: text mode sent {len(plan.included)} of {total} pages (vlm.text_total_chars)")
    cut = [i + 1 for i in plan.included if plan.kept[i] < len(base.text.pages[i])]
    if cut:
        notes.append(f"cascade: text mode cut the text of pages {cut} (vlm.text_page_chars, vlm.text_total_chars)")
    return notes


def _fallback(
    base: DocumentRecord, sidecar: BBoxSidecar, prov: Provenance, timings: dict[str, float], exc: Exception
) -> Result:
    """The baseline's record, with the cascade error in its diagnostics."""
    msg = f"cascade: {type(exc).__name__}: {exc}"
    log.error(
        "cascade fell back to the baseline",
        extra={"doc_id": base.doc_id, **_error_extra(exc)},
        exc_info=isinstance(exc, _BUGS),
    )
    prov["fallback"] = True
    prov["errors"].append(msg)
    meta, problems = _drop_bad_offsets(base.metadata, base.text.full)
    prov["errors"].extend(problems)
    record = _record(base, base.classification, meta, base.tags, _diagnostics(base, timings, [msg, *problems]))
    return Result(record, sidecar, prov)


def process_document(
    path: str | Path,
    cfg: Config,
    ccfg: CascadeConfig,
    backend: Backend,
    models: baseline_pipeline.Models | None = None,
    cabinet_id: str | None = None,
    doc_id: str | None = None,
) -> Result:
    """Run the baseline, then the model, and merge them into one record.

    Any failure after the baseline gives the baseline's record and an error.

    Args:
        path: The document.
        cfg: The loaded config.
        ccfg: The cascade config.
        backend: The model client.
        models: Baseline models; None runs rules only.
        cabinet_id: Cabinet to stamp; None uses the config's cabinet_id.
        doc_id: The file's content hash when the caller already has it; None hashes the file.

    Returns:
        The record, word boxes and provenance.

    Raises:
        Exception: Only if the baseline cannot read the file at all.
    """
    p = Path(path)
    base, sidecar = baseline_pipeline.process_document(p, cfg, models, cabinet_id, doc_id)
    timed = _Timer(bool(cfg.pipeline.get("runtime", {}).get("deterministic_timings", False)))
    prov = _new_provenance(base, timed.timings)
    if packmode.is_active(cfg):
        prov["prior"] = packmode.evidence(base.text.full, base.text.pages, cfg)
    try:
        reply, plan = _ask_model(p, base, cfg, ccfg, backend, prov, timed)
        prov["model"], prov["finish_reason"], prov["raw"] = reply.model, reply.finish_reason, reply.content
        answer = parse_answer(reply.content, cfg, reply.finish_reason)
        decision, unseen = timed("decide", lambda: _decide(base, sidecar, cfg, ccfg, answer, plan))
        meta, problems = _drop_bad_offsets(decision.metadata, base.text.full)
        notes = _page_notes(base, plan if ccfg.vlm.input == "text" else None, prov)
        notes += [f"cascade: {f} value is only in text not sent" for f in unseen]
        facts = baseline_pipeline.tag_facts(base.text, base.diagnostics.page_count, base.diagnostics.is_scanned)
        tags = apply_tags(base.text.full, base.text.pages, cfg, meta, facts, models.tagger if models else None)
    except Exception as exc:  # noqa: BLE001 - any cascade failure falls back to the baseline; _fallback logs it
        return _fallback(base, sidecar, prov, timed.timings, exc)

    prov["class"], prov["fields"] = decision.class_provenance, decision.field_provenance
    prov["errors"].extend(problems)
    diagnostics = _diagnostics(base, timed.timings, problems, notes)
    record = _record(base, decision.classification, meta, tags, diagnostics)
    return Result(record, sidecar, prov)


def _prepare_resume(out_path: Path, prov_path: Path) -> set[str]:
    """Repair the output pair after a crash and return the doc_ids already done.

    A provenance line stays only while a result line has its doc_id and filename: byte-identical
    pack twins share a doc_id, so a dropped twin's line would otherwise survive its retry.
    """
    cut_partial_tail(out_path)
    cut_partial_tail(prov_path)
    done = baseline_pipeline.existing_doc_ids(out_path)
    if prov_path.exists():
        results = set(map(_doc_key, _jsonl_lines(out_path))) - {None}
        lines = _jsonl_lines(prov_path)
        kept = [line for line in lines if _doc_key(line) in results]
        if len(kept) != len(lines):
            log.warning("dropping provenance lines with no result", extra={"count": len(lines) - len(kept)})
            with atomic_open(prov_path, newline="\n") as prov_fh:
                prov_fh.writelines(kept)
    return done


def _jsonl_lines(path: Path) -> list[str]:
    """The lines of a JSONL file split on newlines only; str.splitlines also cuts at a raw U+2028 in a JSON string."""
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="\n") as fh:
        return list(fh)


def _doc_key(line: str) -> tuple[str, str] | None:
    try:
        row = json.loads(line)
        return row["doc_id"], row["filename"]
    except (ValueError, KeyError, TypeError):
        return None


def _process_one(
    path: Path,
    skip: set[str],
    cfg: Config,
    ccfg: CascadeConfig,
    backend: Backend,
    models: baseline_pipeline.Models | None,
    cabinet_id: str,
) -> Result | Literal["skipped", "failed"]:
    """Process one document, or say why it has no record. May run in a worker thread; the caller counts."""
    try:
        key = packmode.resume_key(path, cfg)
        if key in skip:
            return "skipped"
        # Outside pack mode the resume key is the content hash, so the baseline need not hash the file again.
        doc_id = None if packmode.is_active(cfg) else key
        return process_document(path, cfg, ccfg, backend, models, cabinet_id, doc_id)
    except Exception as exc:  # noqa: BLE001 - per-document loop: one bad document must not stop the batch
        log.error("document failed", extra={"path": str(path), **_error_extra(exc)}, exc_info=isinstance(exc, _BUGS))
        return "failed"


def _write_outcome(outcome: Result, bbox_dir: Path, results_fh: IO[str], prov_fh: IO[str]) -> None:
    """Write word boxes, then provenance, then the results line that marks the document done."""
    baseline_pipeline.write_sidecar(outcome.sidecar, bbox_dir)
    prov_fh.write(json.dumps(outcome.provenance, ensure_ascii=False) + "\n")
    prov_fh.flush()
    results_fh.write(baseline_pipeline.dumps(outcome.record) + "\n")
    results_fh.flush()


def _mirror(store: baseline_pipeline._Store | None, outcome: Result) -> None:
    """Upsert a committed record and its provenance. A store failure is logged, never raised."""
    if store is None:
        return
    try:
        bbox = store.bbox_dir / f"{outcome.record.doc_id}.json.gz"
        db.upsert_document(store.conn, outcome.record, store.run_id, bbox, case_id=store.case_id(outcome.record))
        db.upsert_provenance(store.conn, dict(outcome.provenance))
    except DocumentInOtherCabinet as exc:
        extra = {"doc_id": exc.doc_id, "cabinet_id": exc.cabinet_id, "stored_cabinet_id": exc.stored_cabinet_id}
        log.warning("document is stored under another cabinet, results line kept, store unchanged", extra=extra)
    except sqlite3.Error as exc:
        log.error(
            "db write failed, results line kept; run db-import to repair",
            extra={"doc_id": outcome.record.doc_id, "error": summarize_exception(exc)},
        )


def _output_paths(output: str | Path, bbox_dir: str | Path | None) -> tuple[Path, Path, Path]:
    """Results, provenance and word box paths; creates the results directory."""
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prov_path = out_path.with_name(out_path.name + ".provenance")
    return out_path, prov_path, Path(bbox_dir) if bbox_dir else out_path.with_name(out_path.name + ".bboxes")


def model_root(cfg: Config, root: str | Path | None) -> Path:
    """Directory the model paths and models/MANIFEST.sha256 are relative to.

    Args:
        cfg: The loaded config.
        root: An explicit root; None for the parent of the config directory.

    Returns:
        The root, independent of the working directory when root is None.
    """
    return Path(root) if root is not None else cfg.config_dir.resolve().parent


def _start_batch(
    input_dir: str | Path, out_path: Path, prov_path: Path, resume: bool, cfg: Config
) -> tuple[list[Path], set[str], BatchStats]:
    """Scan the input (a pack run reads its manifest), repair the outputs for resume, and start the counts.

    A pack run resumes by file stem, so byte-identical manifest documents each get a record,
    refuses an output file written for another cabinet, and drops records with errors (and so
    their provenance) so they run again with one line each.
    """
    pack = packmode.is_active(cfg)
    paths, excluded = (packmode.inputs(cfg, input_dir), {}) if pack else scan_documents(input_dir)
    skip: set[str] = set()
    if resume:
        if pack:
            cut_partial_tail(out_path)
            skip = packmode.done_keys(out_path, cfg)
            skip |= packmode.drop_errored(out_path, {p.stem for p in paths})  # kept when the file is locked
        done = _prepare_resume(out_path, prov_path)
        skip = skip if pack else done
    excluded_counts = {reason: len(items) for reason, items in sorted(excluded.items())}
    stats = BatchStats(found=len(paths), skipped=0, written=0, failed=0, fallback=0, excluded=excluded_counts)
    return paths, skip, stats


def _commit(
    outcome: Result,
    bdir: Path,
    results_fh: IO[str],
    prov_fh: IO[str],
    store: baseline_pipeline._Store | None,
    stats: BatchStats,
) -> None:
    """Write one document's lines, mirror it into the store, and count it."""
    _write_outcome(outcome, bdir, results_fh, prov_fh)
    _mirror(store, outcome)
    stats["written"] += 1
    stats["fallback"] += int(outcome.provenance["fallback"])


def run_batch(
    input_dir: str | Path,
    output: str | Path,
    cfg: Config,
    ccfg: CascadeConfig,
    backend: Backend,
    models: baseline_pipeline.Models | None = None,
    bbox_dir: str | Path | None = None,
    resume: bool = True,
    root: str | Path | None = None,
    cabinet_id: str | None = None,
    workers: int = 1,
) -> BatchStats:
    """Process a directory into JSONL plus a provenance sidecar. Resumable.

    With workers above 1, documents are processed in threads; lines and store writes stay on this
    thread, in input order, so the output matches a run with one worker. PyMuPDF calls take turns
    on baseline.extract.PYMUPDF_LOCK; the model calls overlap.

    Args:
        input_dir: Directory of documents.
        output: Results JSONL path.
        cfg: The loaded config.
        ccfg: The cascade config.
        backend: The model client.
        models: Baseline models; None runs rules only.
        bbox_dir: Word box sidecar directory; defaults to <output>.bboxes.
        resume: Skip documents already written, after repairing a crash.
        root: Root for the model manifest; None for the parent of the config directory.
        cabinet_id: Cabinet stamped on every record; None uses the config's. Ignored in pack mode.
        workers: Documents processed at once; 1 processes each in turn on this thread.

    Returns:
        Counts of documents found, skipped, written, failed and fallen back.

    Raises:
        ValueError: A class or field has no description in config, or workers is below 1.
    """
    check_descriptions(cfg)
    out_path, prov_path, bdir = _output_paths(output, bbox_dir)
    paths, skip, stats = _start_batch(input_dir, out_path, prov_path, resume, cfg)
    mode = "a" if resume else "w"
    cabinet = cfg.cabinet_id if packmode.is_active(cfg) else cabinet_id or cfg.cabinet_id
    work = partial(_process_one, skip=skip, cfg=cfg, ccfg=ccfg, backend=backend, models=models, cabinet_id=cabinet)
    with (
        ThreadPoolExecutor(workers) as pool,  # first, so a bad worker count fails before any output is opened
        baseline_pipeline._open_store(cfg, out_path, bdir, cabinet, model_root(cfg, root)) as store,
        open(out_path, mode, encoding="utf-8", newline="\n") as results_fh,
        open(prov_path, mode, encoding="utf-8", newline="\n") as prov_fh,
    ):
        # pool.map yields in input order; it queues every document up front and cancels the rest on an error.
        for outcome in pool.map(work, paths) if workers > 1 else map(work, paths):
            if isinstance(outcome, Result):
                _commit(outcome, bdir, results_fh, prov_fh, store, stats)
            else:
                stats[outcome] += 1

    log.info("cascade batch done", extra=stats)
    return stats
