# PLAN-phase1: DCS MES API contract (integration phase 1)

Source: docs/parts/integration.md, phase P1. Spec facts used: DCS MES docs
04 (endpoint table), 05 (async stages), 07 (mode names), 08 (response keys).
Branch small-fixes, base f1bd2fe.

Decisions taken here, pending agreement with the DCS MES team (integration.md D1, D2):
- Sync route runs the baseline only; HYBRID modes are async only.
- Auto-file gate 0.85 (constant now; tuned per client in P4).
- Cascade class confidence: VLM label equal to the baseline classifier's
  label counts as agreement (tier `agree`, 0.9); otherwise `vlm_class` (0.8),
  which now routes to review.
- `fields` shape is ours (the spec does not define it); served by /schemas.

## Tasks

- W1 Routing gate and agreement. Files: baseline/db_registry.py,
  cascade/merge.py, cascade/runner.py (pass the baseline classification),
  tests. Done: routing_status sends confidence < 0.85 to review; a stub
  cascade run where the VLM agrees with the classifier gets 0.9 and auto;
  disagreement gets 0.8 and review; labels unchanged on the corpus; count of
  routing changes on the corpus reported.
- W2 API contract. Files: api/app.py, api/jobs.py, a new api/dcs.py for the
  view and mode mapping, tests. Done: contract tests for every new or changed
  route; baseline sync call under 1.5 s after model load (measured).

## Status log

- 2026-12-18 in progress: W1 and W2 started.
- W2 done 46e0bd0: modes, DCS view with 0-1000 boxes, status/ocr_text/schemas; sync baseline median 0.075 s. Open: preview_image (P3); boxes null after restart (sidecar not persisted by the API).
- W1 done 0334ba2: AUTO_FILE_MIN 0.85; agreement tier when VLM label == baseline label. Corpus labels and routing counts unchanged (2 auto, 7 review, 1 failed).
- Full suite after W1+W2: 10 failed (older API tests expect the full record by default), 1245 passed.
- Review of 46e0bd0+0334ba2: stored auto rows not rerouted by a migration; weak baseline agreement auto-files (SVM 0.46 -> 0.9); status route 404 for unreadable record. P1-FIX worker started for all four.
- The DCS MES team asked for the code in their repository, beside their pipeline. Waiting for access and user go-ahead.
- P1-FIX done 013d1a9: 10 tests on view=full plus default-view leak checks; migration v4 reroutes stored auto rows; agreement only when baseline >= 0.85; status 422 for unreadable records. Full suite 1259 passed, 1 skipped; all linters clean.
- Fable audit of f1bd2fe..HEAD started.
- Fable audit: NOT ready. HIGH: rule short-circuit auto-files when VLM disagrees; key fields missing still auto-files (section 4 cap absent); bbox wrong on rotated native pages. MEDIUM: failed job hides stored doc in status; status route lacks cabinet scope. LOW: README old shape; boxes null after restart; preview_image (P3). P1-AUDIT-FIX worker started.
- P1-AUDIT-FIX done 33e8587: DISAGREE_CAP 0.84; REQUIRED_FIELDS per class in routing_status; native word boxes in displayed page space; status route scoped and prefers stored record; README updated. 1269 passed, 1 skipped; linters clean. Corpus routing unchanged (7 review, 2 auto, 1 failed). Left: boxes null after API restart.
- Second Fable audit started. Push target agreed: the partner repository, folder cascadev2/, models included, author Advay only.
- Second Fable audit: first-audit fixes all confirmed; rotation change safe. BLOCKER: classes without REQUIRED_FIELDS auto-file with zero fields; VLM unknown not treated as disagreement. Also: unvalidatable required fields block all invoice auto-filing; running job readable cross-cabinet. Known limits for handover: API does not apply client packs (pack docs all review); boxes null after restart; preview_image P3; progress state-based. P1-AUDIT2-FIX started.
- P1-AUDIT2-FIX done ddef1dc: no-field records review for every class; VLM label != rule label (incl. unknown) caps 0.84; required field passes if validated or its strategy has no validator; status scopes running jobs by cabinet (fails closed after restart). 1278 passed, 1 skipped; linters clean. Corpus routing 8 review, 1 failed, 1 auto (was 7/1/2). Known limit: workbook review_priority marks unvalidated anchor fields HIGH, so invoice/receipt/bank_statement always review (P4 tuning).
- Focused Fable check of ddef1dc started.
- Fable check of ddef1dc: blocker fixed; one more path: one stray field auto-filed a class without key fields (baseline path). Fixed here: classes without REQUIRED_FIELDS never auto-file; 4 older tests moved to a passing record. Full suite 1282 passed, 1 skipped; all linters clean.
