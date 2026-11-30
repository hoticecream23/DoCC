# System sweep, 2026-11-29/30

Owner document. Plan, evidence and status log: PLAN-sweep.md. Branch
`small-fixes`, base 9af612d, 28 commits through fe96c9d. Every finding was reproduced by a
script before it was fixed. Every fix was reviewed by an independent agent,
and the fixes of those reviews were reviewed again.

## Before and after

| Measure | Before (9af612d) | After |
| --- | --- | --- |
| Tests / coverage / suite time | 1,127 / 91.76 % / 181 s | 1,228 (1,227 pass, 1 skip) / 92.17 % / 188 s |
| Classifier model file / unpickle | 70.8 MB / 0.7 s | 38.3 MB / 0.08 s (labels identical) |
| text_grid, one 200-line band | 69 s | 0.01 s |
| text_grid, adversarial band | up to 422 s | 0.1-0.3 s; budget hit abstains with a log line |
| Worst field regex, 5,000-char input | over 30 s | under 18 ms |
| Field extraction, 200 KB one-line text | 33 s | 0.65 s |
| db export, 20k rows, peak memory | 63 MB | 0.2 MB |
| db list by cabinet, 20k rows | 5.4 ms (scan) | index search |
| graph org_exposure, 4k docs | 2.2 s | 0.03 s |
| Cascade, 9 stub calls, 4 workers | 7.6 s (serial only) | 3.6 s (`--workers 4`) |

## Wrong output fixed

- Client scorer: Arabic field names normalised to "", so any Arabic-named
  field scored as the key field. Names and values now use a full Unicode
  fold (Arabic letter and digit folds); the old ASCII form is kept for
  keyword detection and as a labelled fallback in label matching.
- Field offsets shifted after U+0130; a date at the window edge was cut
  ("15/03/20").
- Cascade image mode grounded answers in pages never sent; valid JSON was
  rejected when finish_reason was "length".
- Pack resume never retried failed documents; now retried with one line
  per document (also when the file is locked on Windows).
- Scorer joins pair byte-identical twins and renamed files one-to-one.
- PyMuPDF was entered by two threads at once from the API and demo; one
  lock now covers it, held only around PyMuPDF calls.

## Not changed, on purpose

- Cascade merge rule (model empty -> baseline value dropped): user decision.
  Also drops baseline values on pages the model never saw (D2, open).
- text_grid spanning rows: built, then turned off by default after two
  reviews found wrong merges; opt-in via `spanning_rows` in tables.yaml.
- T10 JSON-schema output: already sent (cascade/vlm.py response_format).

## Open

- D2 above. "Tax Invoice فاتورة ضريبية" (no separator) stays unlabelled;
  an Arabic-only label does not match a bilingual type; "VAT" may match
  "رقم VAT" when it is the only candidate (listed in the pack report).
- Client box: ship the new models/classifier/model.joblib together with
  the new models/MANIFEST.sha256, or the run refuses to load the model.
- Research to trial on the client box: PaddleOCR PP-OCRv5 Arabic (RapidOCR,
  ONNX) by CER on 20 pages; Qwen3-VL-8B or Ministral 3 8B/14B for the
  cascade with OLLAMA_NUM_PARALLEL=2; logprob confidence and data-driven
  class thresholds once labelled client data exists.
