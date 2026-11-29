import json
from pathlib import Path

from vlm_stub import chat, serve

ROOT = Path(__file__).resolve().parents[2]


def test_run_against_a_local_server_writes_records_and_provenance(corpus, tmp_path):
    from baseline.config import load_config
    from cascade.cli import main

    out = tmp_path / "out.jsonl"
    names = [f["name"] for f in load_config(ROOT / "config").field_defs]
    answer = chat(json.dumps({"class": "unknown", "fields": {n: [] for n in names}}))
    with serve([(200, answer, 0, None)]) as (url, reqs):
        rc = main(
            [
                "--config",
                str(ROOT / "config"),
                "run",
                "--input",
                str(corpus),
                "--output",
                str(out),
                "--model",
                "m",
                "--base-url",
                url,
                "--cabinet",
                "cli-cab",
            ]
        )
    assert rc == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    assert {json.loads(line)["cabinet_id"] for line in lines} == {"cli-cab"}
    provs = (tmp_path / "out.jsonl.provenance").read_text(encoding="utf-8").splitlines()
    assert lines and len(lines) == len(provs)
    assert reqs and all(r["body"]["model"] == "m" for r in reqs)


def test_a_remote_server_is_refused_before_any_document_is_read(corpus, tmp_path):
    from cascade.cli import main

    out = tmp_path / "out.jsonl"
    rc = main(
        [
            "--config",
            str(ROOT / "config"),
            "run",
            "--input",
            str(corpus),
            "--output",
            str(out),
            "--model",
            "m",
            "--base-url",
            "http://192.0.2.1:8000/v1",
        ]
    )
    assert rc == 1
    assert not out.exists()


def test_no_model_configured_is_refused(corpus, tmp_path):
    from cascade.cli import main

    rc = main(
        ["--config", str(ROOT / "config"), "run", "--input", str(corpus), "--output", str(tmp_path / "out.jsonl")]
    )
    assert rc == 1


def _without_timings(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for r in rows:
        r.pop("timings_ms", None)  # provenance
        r.get("diagnostics", {}).pop("timings_ms", None)  # record
    return rows


def test_four_workers_write_what_one_writes_in_less_time(corpus, tmp_path):
    import shutil
    import time

    from baseline.config import load_config
    from cascade.cli import main

    docs = tmp_path / "in"
    docs.mkdir()
    for name in ("contract.txt", "id_card.txt", "receipt.txt", "purchase_order.pdf"):
        shutil.copy(corpus / name, docs / name)
    names = [f["name"] for f in load_config(ROOT / "config").field_defs]
    answer = chat(json.dumps({"class": "unknown", "fields": {n: [] for n in names}}))
    took = {}
    # Four first, so a cold first run counts against it. --root with no models skips the model load.
    with serve([(200, answer, 0.3, None)]) as (url, _):
        for n in (4, 1):
            out = tmp_path / f"w{n}" / "out.jsonl"
            args = ["--config", str(ROOT / "config"), "--root", str(tmp_path), "run", "--input", str(docs)]
            t0 = time.perf_counter()
            assert main([*args, "--output", str(out), "--model", "m", "--base-url", url, "--workers", str(n)]) == 0
            took[n] = time.perf_counter() - t0
    print(f"workers 1: {took[1]:.2f} s, workers 4: {took[4]:.2f} s")
    for name in ("out.jsonl", "out.jsonl.provenance"):
        assert _without_timings(tmp_path / "w4" / name) == _without_timings(tmp_path / "w1" / name)
    # Loose, for a busy shared CI runner: four overlapped answers against four in a row.
    assert took[4] < 0.75 * took[1]
