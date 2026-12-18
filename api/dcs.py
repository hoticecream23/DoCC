"""The DCS MES API contract: classification modes, the response view and the schema registry.

The view is built from a DocumentRecord; the full record stays behind `?view=full`.
Field boxes are [x0, y0, x1, y1] on a 0-1000 grid of the page, the union of the
sidecar words that overlap the field's char range on its page. MetadataField.page
and WordBox.page are both zero-based (page_for_offset and the extractor's page
index), and word offsets are canonical, like field offsets. No box is guessed: no
sidecar, no page size or no overlapping word gives null.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel

from baseline.config import Config
from baseline.db_registry import ROUTE_AUTO, ROUTE_REVIEW, routing_status
from baseline.errors import BadInput
from baseline.schema import BBoxSidecar, DocumentRecord, MetadataField

GRID = 1000
BoxKey = tuple[int, int, int]  # (page, char_start, char_end) of a field
Boxes = Mapping[BoxKey, list[int] | None]
Lifecycle = Literal["AUTO_FILED", "HITL_REVIEW", "FAILED"]
JobStatus = Literal["IN_PROGRESS", "COMPLETED", "FAILED"]


class Mode(str, Enum):
    """classification_mode values of the spec."""

    CURRENT_DESIGNED = "CURRENT_DESIGNED"
    DECISION_2B = "DECISION_2B"
    DECISION_5B = "DECISION_5B"
    HYBRID_2B = "HYBRID_2B"
    HYBRID_5B = "HYBRID_5B"


# One spec document spells the hybrids this way.
MODE_ALIASES = {"HYBRID_DESIGN_DECISION_2B": Mode.HYBRID_2B, "HYBRID_DESIGN_DECISION_5B": Mode.HYBRID_5B}
UNSUPPORTED_MODES = (Mode.DECISION_2B, Mode.DECISION_5B)
HYBRID_MODES = (Mode.HYBRID_2B, Mode.HYBRID_5B)


def parse_mode(value: str | None, default: Mode) -> Mode:
    """The requested mode.

    Args:
        value: The form field; None or empty for the default.
        default: The route's default mode.

    Returns:
        The mode, with the long hybrid spelling folded.

    Raises:
        BadInput: An unknown mode, or a DECISION_* mode (VLM only, not supported).
    """
    if not value:
        return default
    key = value.strip().upper()
    mode = MODE_ALIASES.get(key) or Mode.__members__.get(key)
    if mode is None:
        raise BadInput(f"unknown classification_mode; use one of {[m.value for m in Mode]}")
    if mode in UNSUPPORTED_MODES:
        raise BadInput(f"classification_mode {mode.value} is not supported")
    return mode


class DcsField(BaseModel):
    """One extracted field in the spec's shape."""

    name: str
    value: str
    normalized_value: str | None
    confidence: float
    validated: bool
    page: int  # zero-based, as in the record
    bbox: list[int] | None


class DcsView(BaseModel):
    """DocumentProcessResponse of the spec, plus the lifecycle status."""

    doc_id: str
    doctype: str
    confidence: float
    status: Lifecycle
    fields: list[DcsField]
    tags: list[str]
    dms_path: str | None = None  # null until filing exists (phase 3)


class DcsStatus(BaseModel):
    """GET /documents/status/{id}."""

    doc_id: str | None
    job_id: str | None
    status: JobStatus
    progress: int
    current_stage: str
    result: DcsView | DocumentRecord | None = None
    error: str | None = None


_LIFECYCLE: dict[str, Lifecycle] = {ROUTE_AUTO: "AUTO_FILED", ROUTE_REVIEW: "HITL_REVIEW"}
PROGRESS_QUEUED = 10
PROGRESS_RUNNING = 50
PROGRESS_DONE = 100
STAGE_DONE = "completed and saved"
# Coarse progress and stage per job state; the runner reports no finer stages yet.
JOB_PROGRESS: dict[str, tuple[int, str]] = {
    "queued": (PROGRESS_QUEUED, "ingestion and validation"),
    "running": (PROGRESS_RUNNING, "classification"),
    "done": (PROGRESS_DONE, STAGE_DONE),
    "failed": (PROGRESS_DONE, "failed"),
}
JOB_STATUS: dict[str, JobStatus] = {"done": "COMPLETED", "failed": "FAILED"}


def _key(m: MetadataField) -> BoxKey:
    return (m.page, m.char_start, m.char_end)


def _grid(v: float, size: float) -> int:
    return min(GRID, max(0, int(v / size * GRID)))


def _box(m: MetadataField, sidecar: BBoxSidecar) -> list[int] | None:
    if m.page >= len(sidecar.page_sizes):
        return None
    width, height = sidecar.page_sizes[m.page]
    hits = [
        w
        for w in sidecar.words
        if w.page == m.page
        and w.char_start is not None
        and w.char_end is not None
        and w.char_start < m.char_end
        and m.char_start < w.char_end
    ]
    if width <= 0 or height <= 0 or not hits:
        return None
    x0, y0 = min(w.x0 for w in hits), min(w.y0 for w in hits)
    x1, y1 = max(w.x1 for w in hits), max(w.y1 for w in hits)
    return [_grid(x0, width), _grid(y0, height), _grid(x1, width), _grid(y1, height)]


def field_boxes(record: DocumentRecord, sidecar: BBoxSidecar | None) -> dict[BoxKey, list[int] | None]:
    """Each field's 0-1000 box, keyed by (page, char_start, char_end).

    Args:
        record: The record whose fields are boxed.
        sidecar: Its word boxes; None for none.

    Returns:
        Field key -> box, or None where no word overlaps the field.
    """
    return {_key(m): None if sidecar is None else _box(m, sidecar) for m in record.metadata}


def view(record: DocumentRecord, boxes: Boxes | None = None) -> DcsView:
    """The spec's response view of a record.

    Args:
        record: The full record.
        boxes: From field_boxes; None when the sidecar is gone (all boxes null).

    Returns:
        The view.
    """
    boxes = boxes or {}
    fields = [
        DcsField(
            name=m.field,
            value=m.value,
            normalized_value=m.normalized_value,
            confidence=m.confidence,
            validated=m.validated,
            page=m.page,
            bbox=boxes.get(_key(m)),
        )
        for m in record.metadata
    ]
    return DcsView(
        doc_id=record.doc_id,
        doctype=record.classification.label,
        confidence=record.classification.confidence,
        status=_LIFECYCLE.get(routing_status(record), "FAILED"),
        fields=fields,
        tags=[t.tag for t in record.tags],
    )


def _field_schema(fdef: dict[str, Any]) -> dict[str, Any]:
    pattern, anchor = fdef.get("pattern") or {}, fdef.get("anchor") or {}
    return {
        "name": fdef["name"],
        "type": fdef.get("type"),
        "description": fdef.get("description"),
        "normalizer": fdef.get("normalizer"),
        "multi": bool(fdef.get("multi", False)),
        "regex": pattern.get("regex") or anchor.get("value_regex"),
        "validator": pattern.get("validator"),
    }


def schemas(cfg: Config) -> list[dict[str, Any]]:
    """The schema registry: each document type with the fields extracted for it.

    Args:
        cfg: The loaded config (fields.yaml, classes.yaml).

    Returns:
        One entry per class: doc_type and its fields (name, type, normalizer, regex, validator).
    """
    defs = cfg.field_defs
    return [
        {"doc_type": c, "fields": [_field_schema(f) for f in defs if not f.get("classes") or c in f["classes"]]}
        for c in cfg.class_names
    ]
