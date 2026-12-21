# Integration plan: DoCC cascade + the DCS MES design

Date: 2026-12-02. Inputs: the 15-document DCS MES spec set (read in full,
client folder excluded) and DoCC on `small-fixes` at f1bd2fe. Builds on
docs/parts/assimilation.md (database and API shell already decided and
built). Client names, hosts and IPs are left out on purpose.

## 1. Principle

DoCC is the engine; the DCS MES spec is the product shell and its
vocabulary. One data authority: DoCC's `DocumentRecord`. The spec's
`DocumentProcessResponse` becomes a view built from it. No spec code exists
on our side, so integration happens at the API contract: any UI or service
from the spec calls DoCC's API.

## 2. How the two designs map

| Spec concept | DoCC today | Integration |
|--|--|--|
| S1 CURRENT_DESIGNED (TF-IDF + MLP + regex) | baseline (TF-IDF + calibrated SVM + rules) | `classification_mode=CURRENT_DESIGNED` runs the baseline |
| S5 HYBRID_5B (S1 + 5B VLM, default) / S4 HYBRID_2B | cascade (baseline prior + VLM + grounding + merge) | HYBRID_* run the cascade; the model tag comes from config |
| S2/S3 DECISION_* (VLM only) | none | 400 "not supported" until measured; YAGNI |
| Fusion `P = 0.4 P_neural + 0.6 P_vlm`, auto-file at 0.85 | rule agreement, grounding, abstention | one routing confidence per document (section 4); 0.85 is the floor |
| HITL queue and corrections | `routing_status=review`, `review_events`, workbook | HITL endpoints over the store |
| 2D label-value search on a 0-1000 grid | char-offset anchors; word-box sidecar in points | keep offsets inside; emit 0-1000 boxes in the response view |
| PII masked before storage | none | mask at the output boundary only (section 5, decision D3) |
| Fixed 15-class banking taxonomy | per-cabinet class sets from client packs | the spec taxonomy becomes one pack ("banking default") |
| Router into Cabinet/Drawer/Folder | `cabinet_id`, `case_id` | new filer step after auto-routing (copy, never move) |
| Tier-2 ERP hydration | none | CSV lookup first, separate `erp` section |
| In-memory job map | SQLite job store (survives restart) | keep ours; meets the spec's own stateless NFR |
| Postgres + outbox | SQLite, portable DDL | keep SQLite (assimilation.md, decision 1) |
| Online MLP retrain per correction | offline retrain, hash-checked model + manifest | `train --from-db` plus model reload on manifest change |
| VLM timeout 5 s -> fall back to S1 | any cascade failure -> baseline fallback | add a circuit breaker; keep fallback |

## 3. Decisions to settle with the DCS MES team first (one meeting)

- D1 Latency. The spec targets 1.5 s sync. The measured cascade is 11-40 s
  per document. Proposal: the sync route runs the baseline only; HYBRID
  modes are async only.
- D2 Confidence. Fusion needs a VLM probability vector. Our VLM returns one
  label. Proposal: section 4 now; logprobs later.
- D3 PII. "Masked before storage" breaks grounding (offsets point into raw
  text). Proposal: raw text stays in the store on an encrypted disk with OS
  access control; every API response, log line and export is masked.
- D4 Taxonomy. One fixed list or per-cabinet packs. Proposal: packs, with
  the spec list as the default pack.
- D5 Filing. Copy or move (the spec contradicts itself). Proposal: copy;
  the original share stays untouched.
- D6 Endpoint names where the spec disagrees with itself
  (`/hitl/submit_correction` vs `/hitl/feedback`). Proposal: serve both.
- D7 Does any spec code exist (UI, router, ERP views)? If yes, it plugs into
  the API from phase 1. If no, phase 2 includes a minimal review page.

## 4. Routing confidence (one number per document)

- Baseline mode: the calibrated SVM probability of the chosen class
  (already in the record), or 0 when the rules or model abstain.
- Cascade mode: start from the baseline probability, then:
  - model class agrees with a strong rule or the SVM: raise it to at least
    the agreement level;
  - model disagrees and no rule backs it: cap it below the gate;
  - any grounded key field missing or failing its validator: cap it below
    the gate (this matches the spec's own HITL trigger).
- Gate: auto-file only at or above max(0.85, the threshold calibrated on
  labelled client data for zero false auto-files). Below 0.50: "Unknown".
- Later (P4): VLM logprobs over class tokens give a real P_vlm, so the
  spec's 0.4/0.6 fusion can be measured against the rule above.

## 5. Phases

Each phase ends with tests, an independent review and a measured number.

### P1 Contract (M)
- `classification_mode` on `/documents/process` and `process_async`,
  mapped per section 2; the sync route refuses HYBRID_* with a pointer to
  the async route (D1).
- Response view: `doc_id, doctype, confidence, fields, tags, dms_path`
  built from `DocumentRecord`; fields carry 0-1000 boxes computed from the
  word-box sidecar. The full record stays available behind `?view=full`.
- Routing confidence and gate (section 4) set `routing_status`.
- Spec endpoint aliases: `status/{id}` -> jobs, `/schemas` -> field_defs,
  `ocr_text`, `preview_image` (page render).
- Async status adds `current_stage` and coarse progress from the existing
  stage timers.
- Done: a contract test per endpoint against the spec's schemas; a
  baseline sync call stays under 1.5 s after model load (measured).

### P2 Review loop and audit (M)
- `/hitl/queue` (routing_status=review), `/hitl/submit_correction` and
  `/hitl/feedback`, `PUT /documents/{id}/metadata`: all write
  `review_events`; `effective_fields` serves the corrected view.
- Audit (spec Tenet 2): store mode, full class probability vector, grounded
  boxes and override history per document. Most of this is already in
  provenance and review_events; fill the gaps.
- PII masking at the output boundary (D3): Aadhaar, PAN, phone, account
  numbers in responses, logs and exports; a test that greps all outputs.
- Done: a correction round-trips to `effective_fields` and an audit row; the
  PII grep test passes on the synthetic corpus.

### P3 Filing and ERP (M-L)
- Filer: after `auto`, copy the file into Cabinet/Drawer/Folder per a
  mapping in config; write `dms_path`; review files stay in the queue.
- ERP tier 2: a CSV lookup keyed by the extracted key field, merged into a
  separate `erp` section; never overwrites extracted values; async after
  filing.
- Done: the filer is idempotent on re-run; the ERP merge test with a sample
  CSV passes.

### P4 Model operations (M)
- Calibrate the gate on labelled client data (needs 30-50 docs per cabinet).
- `train --from-db`: retrain from gold `review_events` with the existing
  CV protocol; write the model and manifest; the API reloads on a manifest
  change (spec FR-9, no restart).
- Circuit breaker: after N consecutive VLM failures, skip the VLM for M
  seconds and use the baseline.
- Optional: VLM logprobs (Ollama >= 0.12.11 or vLLM) for a real P_vlm.

### P5 Measure and report (S)
- On the client box: per mode, accuracy, coverage, false auto-files and
  latency per document, on labelled client data.
- Report only measured numbers with the sample size. None of the spec's
  targets (98.5 % precision, 0.4 s VLM) are claimed until measured.

## 6. Out of scope for now

Celery, Redis, MinIO, Postgres and the outbox, the AI judge (a one-time
review in the spec, not a runtime part), JWT/OIDC, online retrain per
correction, physical file moves.

## 7. Risks

- The spec's latency and precision targets will be read as commitments.
  Settle D1 before any demo.
- Arabic and bilingual documents: the spec is Indian banking; the client is
  Middle East. Test the Arabic OCR path before P5 (sweep research: PaddleOCR
  PP-OCRv5 Arabic as a trial).
- The gate needs labelled client data; without it, every document routes to
  review or the threshold is a guess.

## 8. Phase 1 status (2026-12-21)

Built on `small-fixes` (46e0bd0 onward), reviewed by three independent
audits; full suite 1,282 passed, 1 skipped; ruff, mypy, black, isort and
bandit clean.

- `classification_mode` on `POST /api/v1/documents/process` (sync,
  `CURRENT_DESIGNED` only; hybrid modes answer 400 and point to the async
  route; `DECISION_*` not offered) and `/process_async` (hybrid modes run the
  cascade; `CURRENT_DESIGNED` runs the baseline as a job without a VLM).
  Both hybrid spellings are accepted.
- Default response view: `doc_id, doctype, confidence, status
  (AUTO_FILED | HITL_REVIEW | FAILED), fields[{name, value,
  normalized_value, confidence, validated, page (0-based), bbox}], tags,
  dms_path`. `bbox` is `[x0, y0, x1, y1]` on a 0-1000 grid of the displayed
  page. `?view=full` returns the full DocumentRecord.
- `GET /documents/status/{job_id or doc_id}`, `GET
  /documents/{doc_id}/ocr_text`, `GET /schemas`; all cabinet-scoped.
- Auto-filing needs all of: class confidence at least 0.85; a class with
  declared key fields (today invoice, receipt, purchase_order,
  bank_statement; every other class goes to review); those key fields
  present and validated; no field marked high review
  priority; in the cascade, the model agreeing with the rule (a disagreement
  or "unknown" caps confidence at 0.84). A model label counts as 0.9 only
  when the baseline chose the same label at 0.85 or more.
- Baseline sync call: median 0.075 s on a native PDF (models loaded).

Known limits:
- Nothing auto-files yet in practice: classes without declared key fields
  always go to review, and invoices, receipts and bank statements go to
  review because the review-priority rule marks every unvalidated anchor
  field high. Safe (no false auto-files); per-class key fields and the gate
  are tuned on labelled client data in P4.
- The API does not load client packs yet, so client-pack documents route to
  review.
- Field boxes are kept in memory; after an API restart `bbox` is null.
- `preview_image` is not served (uploads are not kept; P3 filing).
- Async progress is coarse (queued 10, running 50, done 100).
