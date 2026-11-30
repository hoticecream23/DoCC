# PLAN-sweep: system understanding, fixes and research

Task: understand DoCC in two exploration rounds, then fix, optimise and
improve it, and research new techniques worth adopting.

Branch: small-fixes (base 9af612d). Scratch scripts that reproduce every
finding: scratchpad v1-pipeline .. v6-tables (session temp folder).

## Before numbers

- Test suite at 9af612d: exit 0, coverage 91.76 %, wall 181 s.
- Pipeline, 10 corpus docs, 1 worker: 0.71 docs/s; model load 10 s of 14 s.
- Classifier model: 70 MB, 3.8 s to unpickle (4 calibrated LinearSVC, each a
  dense 8 x 253,669 float64 matrix).
- text_grid on one text band: 50 lines 0.83 s, 100 lines 5.9 s, 200 lines 69 s.
- db list by cabinet, 20k rows: 5.4 ms (full scan) vs 0.025 ms with index.
- export_jsonl, 20k rows: 63 MB peak memory (fetchall).

## Causes and evidence (round 2, reproduced by script)

High (wrong output):
1. Client scorer: ASCII-only norm (clientpack_rules.py:96) turns Arabic field
   names into "", so every Arabic-named field matches the key field; a wrong
   key scored exact/loose/contained True. Arabic-Indic vs ASCII digits never
   match in loose_key (client_eval.py:136).
2. Client scorer: "contained" looks in every field, not the key field
   (client_eval.py:176). Key text in a Notes field scores a hit.
3. Field offsets: full.lower() changes length on U+0130 (fields.py:209, 220).
   Five such chars gave "INV-2024-0042" -> "2024-0042", "1,250.00" -> "50.00",
   due_date lost. The offset check does not catch it.
4. Field window: value regex runs on a sliced window (fields.py:152); a date
   on the edge gave "15/03/20" -> 2020-03-15.
5. Cascade image mode and the 400 retry pass plan=None (runner.py:266, 276,
   297): grounding uses the full text, not the pages sent, and baseline values
   on unsent pages are not protected. 3 of 3 page-2 values accepted unseen.
6. text_grid keeps the sub-run with most columns (text_grid.py:144-146): a
   10-row table with one wide row splits into 4 + 5 rows and drops the row.

Medium (robustness, speed):
7. Regex backtracking: fields.yaml:340, 350, 361 cubic (3,200 spaces 17 s);
   :297 2.1 s; :219 0.6 s on 5,000 chars.
8. text_grid sub-run search is about cubic (69 s for a 200-line band).
9. SQLite mirror: model_validate_json sits outside the try (pipeline.py:410);
   a RuntimeError aborted the run after 1 of 10 lines.
10. extract.py ~398: a raise in page rescue leaves page_sizes longer than pages.
11. Every file hashed twice, even with resume off (pipeline.py:365, 211).
12. ocr.available() spawns `tesseract --version` per OCR page (ocr.py:127).
13. Truncated VLM answer (finish_reason "length") reports only "answer is not
    JSON" (vlm.py:221, prompt.py:270).
14. Pack resume counts records with diagnostics.errors as done
    (packmode.py:418), so failed docs are never retried.
15. Workbook importer drops byte-identical copies silently (importer.py:147).
16. db.py:618 `? IS NULL OR cabinet_id = ?` defeats the index (220x);
    db.py:585 fetchall (63 MB vs 0.27 MB).
17. API sync /documents/process has no cap: 32 parallel calls 1.8 GB
    (app.py:368).
18. Demo: bad Content-Length gives 500 (server.py:307); no ":" / reserved
    Windows name check (server.py:119); no socket read timeout.

Low: graph edge names hard-coded vs graph.yaml (graph.py:547); DOT labels
unescaped (graph_report.py:41); graph edges re-sorted per access; jobs.py:439
_lost never cleared; dead `present:` key (tags.yaml:100, 105); dead
_STATE["bbox_dir"]; docs/parts/rounds.md:9 has cascade and baseline swapped
(PLAN-cascade.md:8-12: baseline .811, cascade .953); no pytest timeout.

Refuted: double page append; offset misalignment after sent_text blanking;
API connection used outside db_lock; upload path traversal; stem collision in
the pack flow; SVM uncalibrated (it is sigmoid-calibrated).

Needs a decision (not a plain bug):
- D1. Cascade merge: when the model returns nothing for a field, 10 of 13
  baseline fields are dropped; only checksummed fields survive (merge.py:285,
  314). Documented as intended (docs/How_It_Works.md:200). Changing it moves
  the measured cascade numbers; only a real-model run can judge it.

## Research (web, unverified where noted)

- Arabic normalisation (alef forms, yaa/alef maqsura, taa marbuta, tatweel,
  diacritics, Arabic-Indic digits) + NFKC for key matching: stdlib only.
  Folded into fix task T3.
- Cascade: send a JSON schema (`response_format` json_schema, supported by
  Ollama and vLLM OpenAI endpoints) to cut parse fallbacks; one report says an
  Ollama 0.17.x build ignored it with thinking off.
- Cascade: concurrent documents. Stub test 3.5x with 4 threads; real gain
  needs OLLAMA_NUM_PARALLEL=2 (8 GB card).
- Models to try at the client: Qwen3-VL-8B-Instruct (Apache-2.0, box
  grounding), Ministral 3 8B / 14B (Apache-2.0, accepts images).
- Logprob confidence (Ollama >= 0.12.11) to trust model vs rules: needs
  labelled calibration data. Deferred.
- Class thresholds from data (split-conformal / quantile): needs labelled
  data. Deferred.
- OCR trial: PaddleOCR PP-OCRv5 Arabic via RapidOCR (ONNX, Apache-2.0); A/B
  by CER on 20 hand-checked pages. Needs install on the client box. Deferred.
- model2vec static embeddings as extra SVM features: needs a model download.
  Deferred.
- Licence note: PyMuPDF (already a dependency) is AGPL or commercial.

## Fix tasks (each: files, done check). Waiting for approval.

Shared done check for every task: targeted tests pass; full suite passes at
the end of each wave; corpus output byte-identical apart from timings unless
the task says otherwise.

- T1 Field offsets and window (causes 3, 4). Files: baseline/metadata/fields.py,
  tests. Done: U+0130 regression gives the right invoice_number and total;
  edge-of-window date comes out whole.
- T2 Regex backtracking (cause 7). Files: config/fields.yaml, one test. Done:
  every config regex under 50 ms on 5,000-char adversarial strings; corpus
  fields unchanged.
- T3 Client scorer Unicode (causes 1, 2, H3 stem). Files:
  baseline/clientpack_rules.py, baseline/evaluate/client_eval.py,
  baseline/evaluate/client_report.py, tests. One shared Unicode-aware,
  Arabic-folding normaliser. Done: tests for Arabic field names, Arabic-Indic
  digits, key text in another field, Windows path stem.
- T4 Pack resume and importer (causes 14, 15). Files: baseline/packmode.py,
  baseline/workbook/importer.py, tests. Done: failed records retried on
  resume; copies kept or reported, not silently dropped.
- T5 Cascade grounding and truncation (causes 5, 13). Files: cascade/runner.py,
  cascade/vlm.py or cascade/prompt.py, tests. Done: stub test shows unsent-page
  values protected in image mode and on the 400 retry; truncation error says so.
- T6 Pipeline robustness and speed (causes 9-12, dead bbox_dir). Files:
  baseline/pipeline.py, baseline/extract.py, baseline/ocr.py, tests. Done:
  1 hash per file; 1 tesseract version call per run; page_sizes == pages after
  a rescue raise; mirror error never aborts the run.
- T7 Tables (causes 6, 8). Files: baseline/tables/text_grid.py,
  config/tables.yaml, tests. Done: 200-line band under 1 s (was 69 s); wide-row
  table stays one 10-row table.
- T8 Store, API, demo (causes 16-18, _lost). Files: baseline/db.py, api/app.py,
  api/jobs.py, demo/server.py, tests. Done: index used for cabinet filter;
  export streams; sync route returns 503 past a small cap; bad Content-Length
  gives 400; reserved names rejected; read timeout set.
- T9 Small fixes (low list). Files: baseline/graph.py, baseline/graph_report.py,
  config/tags.yaml, docs/parts/rounds.md, pyproject.toml, tests. Done: DOT
  escapes quotes; edge names from config; rounds.md row fixed; pytest timeout.

Optional (research-driven, need approval separately):
- T10 Cascade JSON schema output, off by default (config flag; the server
  type at the client is unknown). Files: cascade/vlm.py, cascade/prompt.py,
  config/cascade.yaml, tests.
- T11 Cascade concurrent documents (`--workers`), output order kept. Files:
  cascade/runner.py, cascade/cli.py, tests. Runs after T5.
- T12 Shrink classifier model (min_df pruning, retrain, re-measure CV). Needs
  a retrain and a new models/ shipment.

Waves (max 3 workers, disjoint files): W1 T1, T3, T5. W2 T6, T7, T8. W3 T2,
T4, T9. W4 approved optional tasks. Then independent review of all diffs,
fixes, re-review once.

## Status log

- 2026-11-29 done: round 1 (7 explorers), round 2 (6 verifiers, scripts),
  research (3 agents).
- 2026-11-29 approved by user: T1-T12 all; D1 merge rule stays as is.
- In progress: W1 (T1, T3, T5).
- T1 done 0857f76 (corpus output unchanged). Review note: value search now
  runs to end of text after each label; T2 adds a bounded margin and fixes
  the same edge bug at layouts.py:121.
- T5 done 89fc232. Found D2 (decision for user): baseline values that sit
  only on pages the model never saw are still dropped, in text and image
  mode; mark_not_sent relabels model values only.
- Started T7 (tables) and T8 (store/API/demo) early in free slots.
- T3 done b479e93 (Arabic folding in norm, loose_key via norm, Windows
  stems; ASCII output unchanged on 200k random strings). Bug C dropped: "Key
  contained" is defined as any field on purpose (docs/parts/client-eval.md:70).
- Started T6 (pipeline).
- T8 done f4737e6 (export peak 63 MB -> 0.2 MB; cabinet filter uses index;
  sync API cap 8 -> 503; demo 400 on bad length, device names refused, 30 s
  socket timeout). Same index-defeating filter found in db_registry.py:249,
  341 and db_review.py:197: added to T9.
- Started T9 (small fixes).
- T7 done a4cb73f (200-line band 69 s -> 0.01 s, 400 lines 0.04 s; wide-row
  table one 10x4 table; corpus tables identical). Risk to review: a misfit
  line between two aligned tables can now join them.
- Started T4 (pack resume, importer).
- T6 done 003efe9 (hashes 20 -> 10 per 10 files; tesseract checks 2 -> 1;
  corpus byte-identical; docs/sec noise-level change). Behaviour change: with
  resume off an unreadable file now counts failed, not skipped. Left:
  cascade/runner.py still hashes twice -> T11.
- Started T2 (regex, bounded search, layouts edge).
- T4 done cdc81de (records with errors retried on resume, last line wins in
  scorer and store; importer logs byte-identical copies). Review item: the
  new importer warning logs full paths; project hides paths in logs.
  Risk: always-failing docs add one line per resume.
- Started T12 (classifier size/load).
- T9 done 155a756, 0e7513e, c69562c (edge names from config, DOT escaping,
  org_exposure 2.2 s -> 0.03 s at 4k docs, dead tag keys, rounds.md rows
  relabelled "Baseline vs cascade" and checked against PLAN-cascade.md K1,
  pytest timeout 300 s, registry/review filters use indexes).
  Left: docs/parts/schemas-config.md:187 still lists `present`.
- T10 dropped: cascade/vlm.py:169 already sends response_format json_schema
  (strict). The research claim was a gap in its reading, not in the code.
- Started T11 (concurrent cascade).
- T12 done ddebc04 (plain pickle + float32 weights: 70.8 MB -> 38.3 MB,
  unpickle 0.7 s -> 0.08 s; labels identical, max prob change 2.3e-8; most of
  the old 3.8 s was imports). CLIENT: ship the new models/classifier/
  model.joblib together with the new MANIFEST.sha256. Old model backed up in
  scratchpad t12. Review item: compressed joblib files are not detected.
- Review started (independent, read-only, repro by script): scorer+pack,
  text_grid, pipeline+model load, store/API/demo/graph. Fields (T1+T2) and
  cascade (T5+T11) reviews start when T2 and T11 land.

## Review findings to fix (fix-up pass)

- F1 (regression from f4737e6) api/jobs.py:451: lost-job cap evicts ids and
  the store's stale "running" state shows again; poller never ends. Fix:
  keep lost ids uncapped (a set), build the failed Job on lookup.
- F2 (pre-existing) demo/server.py:128: names with trailing space or dot
  accepted (" " -> 500, "x.pdf." -> 200). Fix: refuse name != rstrip(" .").
- F3 (from cdc81de) importer warning logs full paths; project hides paths.
- F4 (from ddebc04) compressed joblib files not detected by load_verified.
- F5 (from fb290e6) cascade timing test takes about 15 s and asserts a
  speed-up; shorten it and keep the assertion loose enough for shared CI.

- F6 (from 003efe9) pipeline.py:380/216: resume hashes at batch start and
  hands the hash on; a file changed before its turn gets a stale doc_id and a
  second record on the next resume. Fix: drop the hand-off (re-hash in
  process_document; cost about 5 ms per file, resume only). Check cascade
  fb290e6 for the same window.
- F7 (from 003efe9) pipeline.py:377: unreadable file is skipped with resume
  on, failed with resume off. Fix: queue it as (p, None) in the except.
- F8 (pre-existing) extract.py:376: if OCR word capture raises, the except
  appends the page again (1 page -> 2). Fix: build words, then append.

- F9 (from cdc81de) retried pack docs append a line per resume, without
  bound for always-failing docs (4 resumes, 4 lines; cascade repeats the
  model call). Workbook exporter (exporter.py:320) and graph (graph.py:512)
  do not keep the last line: one doc exported twice. Fix at the root: on
  resume, rewrite the output without the errored lines (atomic), then run
  them again; lines stay one per doc. Same for the cascade resume path.
- F10 (from b479e93) bilingual names "Purchase Invoice / فاتورة شراء" no
  longer match "Purchase Invoice"; "Year / السنة" origin manual -> document.
  exact-implies-loose broken for rare Unicode. Fix: names keep the ASCII form
  when non-empty, Unicode form only for Arabic-only names; values fully
  folded; loose_key on canon_key.
- F11 (pre-existing) importer.py:313: pack twin rows share one doc_id and the
  second overwrites the first (gold class wrong, class_ok counted twice);
  cdc81de docstring claims copies share one row, false in pack mode.

- F12 (from 89fc232) runner.py:226/290: image mode with no image (.txt,
  .docx) sends only max_text_chars of text but _first_pages marks whole
  pages sent; an unsent value came out vlm_rule_agree. Fix: full pages only
  where an image was sent, else the text budget build_messages applies.
- F13 (pre-existing gap) PyMuPDF is not thread-safe; the cascade lock does
  not cover api/app.py:377 or demo/server.py:195 (two threads inside
  fitz.open seen). Fix: one shared lock in baseline/extract.py, used by
  extract, cascade/render.py and the cascade runner.
- F14 (from 89fc232) prompt.py:270: valid JSON with finish_reason "length"
  is rejected. Fix: report truncation only when json.loads fails.
- Accepted, not fixed: runner.py:579 pool.map holds finished results while
  the first document is slow (a few MB at client scale; ponytail note).

Fix-up workers: FX-A2 (F10) and FX-B (F1, F2, F4, F5, F8) started.
FX-A1 (F3, F6, F7, F9, F11: packmode.py, pipeline.py, importer.py) next.
FX-C (F12, F13, F14, F6/F9 cascade side: cascade/runner.py, prompt.py,
render.py, extract.py lock) after FX-A1 and FX-B.

- T2 done 994736a (worst regex >30 s -> 9.8 ms; max over config 5.9 ms;
  WINDOW_MARGIN 256; corpus unchanged). Author risks: long pack free-text
  value (>80 chars) now empty instead of a 60-char cut; _label_rejected
  scans the whole line per hit (1 MB one-line text: 38 s).
- FX-A2 done b66cb61 (names: ASCII form, Unicode only for Arabic-only names;
  values: full fold; loose built on canon_key). Repros fixed.
- Started FX-A1 and the fields review (0857f76, 994736a).
- FX-B done 39f2410 (F1 lost ids uncapped set; F2 trailing space/dot 400;
  F4 compressed joblib loads; F8 one page after capture raise; F5 cascade
  timing test 23.9 s -> 2.9 s).
- text_grid review (a4cb73f): exact without spanning; with spanning 1,166 of
  5,000 pages differ. Confirmed: prose line as spanning row merges tables
  and drops headers; shifted values in one cell; header + one row gives []
  (47 non-spanning diffs); tab/NBSP piece gives char_end < char_start;
  staircase input 400 lines 422 s. Started FX-D (turn spanning off if it
  cannot be made safe).
- FX-A1 done 4c4a226 (packmode.drop_errored rewrites the output before pack
  retries: one line per doc, scorer duplicates 0; no stale doc_id; unreadable
  file failed in both modes; importer logs root-relative names; twin rows
  kept apart). Limit: Metadata/Tags tabs carry only DOC_ID, so twins share
  those rows.
- Started FX-C (cascade fixes).
- Fields review (0857f76, 994736a): lowercase fix correct; regex rewrites
  differ only on very long inputs. Confirmed: window check uses the match
  start, not the value start (value 160 chars out accepted: regression);
  whole-line scan per label (200 KB one line 33 s, pre-existing); long pack
  free-text value now empty; case_number cut mid-word over 80 chars; email
  captures a leading dot. Started FX-E.
- FX-C done c731ed4 (truncation only when JSON fails; _first_pages counts
  full pages only with an image; PYMUPDF_LOCK in extract.py used by extract,
  cascade render, demo render; cascade pack resume calls drop_errored; F6 not
  needed in cascade: hash taken just before processing).
- Re-review started: 4c4a226 + b66cb61, c731ed4 + 39f2410. FX-D and FX-E
  re-review after they land.
- Re-review c731ed4 + 39f2410: lock held across OCR waits (native PDF 0.02 s
  -> 1.83 s beside an OCR thread; API slots held); twin provenance lines
  dropped by doc_id only (5 results, 6 lines). All PyMuPDF sites locked;
  _first_pages matched build_messages in 3,000 cases; timing test 6/6 stable.
  Started FX-F (plus: runner.py:411 splitlines -> split on "\n" only).
- Re-review 4c4a226 + b66cb61 (all confirmed): child_roles/is_marked_copy
  run norm on stems ("100 مرفق" -> "100", roles lost); names holding an ASCII
  token collide ("رقم VAT" = "مبلغ VAT", "فواتير LPO" -> LPO); evaluate/
  scoring.py:57 joins twins by doc_id first (pre-existing); drop_errored
  raises PermissionError on Windows when a reader has the file open (resume
  crashes); done_keys uses splitlines, so U+2028 in text duplicates a good
  record each resume. FX-G next (after FX-E frees packmode.py): names rule =
  ASCII form only for a clean "English / Arabic" pair, fold otherwise; stems
  use fold; scorer joins by (doc_id, filename) first; drop_errored failure
  logged and those docs not retried this run; done_keys splits on "\n".
- FX-E done 6895e82 (value-start window check; label scans capped: 200 KB
  one-line text 33 s -> 0.69 s; long pack free text cut at a word end within
  80 chars; full case type; email without leading dot; receipt marker 58 ms
  -> 0.3 ms; worst config regex 17.6 ms). Started FX-G.
- FX-F done 230ca2a (lock narrowed: native PDF beside OCR 1.83 s -> 0.00 s,
  max 1 thread in PyMuPDF; twin provenance kept by (doc_id, filename);
  provenance read split on "\n"). Final re-review of 6895e82 + 230ca2a
  started; FX-D and FX-G get theirs when they land. This is the last review
  round: residual findings after it go to the report, not another loop.
- FX-D done 571d5c5 (strict spanning rows; plain runs first; whitespace
  pieces skipped; staircase 400 lines 422 s -> 0.05 s; 2M-unit budget per
  band; spanning off: 0/20,000 pages differ from old; on: 25/40,000, 19/20
  checked correct). Left: schema.py:405 verify_offsets accepts
  char_end < char_start. Final re-review of 571d5c5 started.
- FX-G done a1b52d3 (stems use fold; names: ASCII form only for a clean
  English/Arabic pair, else fold; scorer pairs twins on (doc_id, file name);
  drop_errored survives a locked file; done_keys splits on "\n"). Left:
  callers still re-run errored docs after a failed drop; renamed files no
  longer pair in the scorer. Started FX-H (those two + verify_offsets).
- FX-H done e9009db (callers skip kept stems after a failed drop; scorer
  pairs exact keys first, then leftovers on doc_id; schema rejects reversed
  or negative spans). Final review of a1b52d3 + e9009db started; full suite
  running.
- Final review 6895e82 + 230ca2a: lock and provenance clean; offsets exact on
  3,004 docs. Confirmed regressions from 6895e82 with verified fixes:
  case_number anchor "case no" matches inside "case nonetheless" and hides
  the right value (fix: reject_after '^[a-z]'); layouts.py:205 pack header
  pairing lost for a label at col 259 of a 295-char header and a 547-char
  docx row (fix: look back 2 x WINDOW_MARGIN for the line start, cap only
  the header line). Not fixed: value 64 chars after a stacked label
  (9af612d did not find it either). -> FX-I.
- Full suite at e9009db: exit 0, 1,217 tests (was 1,127), coverage 92.14 %
  (was 91.76 %), wall 206 s with reviewers running (was 181 s).
- Final review a1b52d3 + e9009db: locked-file resume and schema span check
  fine. 13 of 50 name decisions wrong under the separator rule ("نسبة
  الضريبة (%)" -> "", "Year السنة" from a line-break cell loses its match,
  "رقم (VAT)" = "مبلغ (VAT)"); scorer lets a bare file name beat doc_id
  (renamed file unpaired) and pairs same-name twins to one prediction.
  Decision: stop patching the heuristic. FX-I1: fold = identity key for all
  names/values/stems; latin (old ASCII form) only for keyword detection and
  a unique-candidate fallback in label lookups; scorer pairs one-to-one by
  (doc_id, path), (doc_id, name), doc_id, then name for rows without doc_id.
  FX-I2: the two verified field fixes.
- Final review 571d5c5: spanning off equals old on 6,100/6,100 pages; with
  spanning on (default) a wide amount merges into Unit Price and a toner row
  is dropped; budget hit loses a 31x5 table silently; adversarial band
  109.6 s inside the budget. Decision: FX-J sets spanning_rows off by
  default (old output exactly), applies the verified speed fix, makes a
  budget hit abstain with a logged reason.
- 2026-11-30: FX-I1 and FX-I2 were stopped by an API rate limit (FX-I2 edits
  uncommitted in layouts.py, fields.yaml, two tests; FX-I1 no edits). Both
  resumed by message. FX-J started.
- FX-I2 done 81fdcd0 (case_number anchor reject_after; pack header pairing
  restored; 200 KB one-line text 0.65 s; all regexes under 7 ms). Residual:
  a header packed with labels over one 200 KB row 2.8 s (was 0.01 s).
- FX-I1 done 240ea12 (norm deleted; fold = identity for names, values,
  stems, dedupe, scorer; latin for role/origin/wrapper detection and a
  unique-candidate fallback in match_label; scorer pairs one-to-one by
  priority; both scoring repros fixed; H5 stays fixed). 47 of 50 reviewer
  name pairs agree. Known limits: an Arabic-only label does not match a
  bilingual type (no Arabic fallback); "VAT" matches "رقم VAT" when that is
  the only candidate.
- Last review 240ea12 + 81fdcd0: nothing still uses norm; scorer equals
  a1b52d3 on 20,000 random sets with doc_ids; fields fixes clean. HIGH:
  match_label lost bilingual folder matches ("Delivery Note - إشعار تسليم"
  -> ''); e2e 9-doc pack: HEAD 4/9 labelled vs a1b52d3 6/9. Also: latin
  fallback maps "LPO" to "مرتجع LPO"; path-only gold rows pair by file name.
  FX-K started (fold steps, then old latin steps; latin matches listed in
  the pack report; path-only join step).
- FX-K done d7e1b56 (match_label: fold steps, latin fallback, then English
  form of one side; e2e labelled 9af612d 7, a1b52d3 6, 240ea12 4, now 7;
  50-pair table 47/50; report lists "Labels matched by their English part
  only (check these)"; path-only join step). Residual: "Tax Invoice فاتورة
  ضريبية" with no separator stays unlabelled (9af612d labelled it).
- FX-J done 501c40b (spanning_rows off by default: default output equals
  pre-a4cb73f on 7,900 + 20,000 fuzz pages; adversarial band 109.6 s ->
  0.1-0.3 s; budget 1M units, a hit abstains with a logged reason; findings
  1 and 3 fixed for opt-in spanning). Residual: 400-line tables of 120k+
  cells take 1-2.7 s, mostly output building.
- fe96c9d: bandit nosec (with reasons) on the hash-checked pickle load;
  test imports written so isort and ruff agree. black, isort, ruff, mypy,
  bandit all clean.
- docs/parts/sweep.md written (owner document); schemas-config.md no longer
  lists the removed `present` key.

Review coverage: every commit had an independent review; review fixes had a
re-review. FX-I1/FX-I2 had the last review; FX-K and FX-J were checked by
their own repros and differentials only (not independently re-reviewed).

T11 done fb290e6 (--workers N, input order kept; stub 7.6 s -> 3.6 s with 4
workers; one lock covers baseline+render+OCR, which caps scanned-doc gain).
- Final full suite at fe96c9d: exit 0, 1,227 passed, 1 skipped, coverage
  92.17 %, 188 s. DONE. Nothing pushed (user approves each push).
