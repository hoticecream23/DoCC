"""Model files load only when their sha256 matches models/MANIFEST.sha256."""

from pathlib import Path

import pytest

from baseline import classify, tagging

TEXTS = ["invoice total due net 30"] * 3 + ["salary slip basic pay net pay"] * 3
LABELS = ["invoice"] * 3 + ["salary_slip"] * 3


def _train_models(tmp_path: Path) -> Path:
    """Train tiny classifier and tagger models; models/ is gitignored, so CI has none to copy."""
    dst = tmp_path / "models"
    classify.train(TEXTS, LABELS, dst / "classifier")
    tagging.train(TEXTS, [[label] for label in LABELS], dst / "tagger")
    return dst


def test_matching_manifest_loads(tmp_path):
    models = _train_models(tmp_path)
    assert classify.load_model(models / "classifier") is not None
    assert tagging.load_model(models / "tagger") is not None


def test_tampered_model_refused(tmp_path):
    models = _train_models(tmp_path)
    f = models / "classifier" / classify.MODEL_FILE
    with open(f, "ab") as fh:
        fh.write(b"\x00")
    with pytest.raises(classify.ModelIntegrityError, match="classifier.*does not match"):
        classify.load_model(models / "classifier")


def test_missing_manifest_entry_refused(tmp_path):
    models = _train_models(tmp_path)
    (models / classify.MANIFEST).write_text("", encoding="utf-8")
    with pytest.raises(classify.ModelIntegrityError, match="no entry"):
        tagging.load_model(models / "tagger")


def test_record_hash_updates_manifest(tmp_path):
    models = _train_models(tmp_path)
    (models / classify.MANIFEST).unlink()
    classify.record_hash(models / "tagger" / tagging.MODEL_FILE)
    text = (models / classify.MANIFEST).read_text(encoding="utf-8")
    assert text.endswith("  tagger/model.joblib\n") and "classifier" not in text
    assert tagging.load_model(models / "tagger") is not None


def test_train_writes_manifest_and_loads(tmp_path):
    classify.train(TEXTS, LABELS, tmp_path / "models" / "classifier")
    text = (tmp_path / "models" / classify.MANIFEST).read_text(encoding="utf-8")
    assert text.endswith("  classifier/model.joblib\n")
    m = classify.load_model(tmp_path / "models" / "classifier")
    assert m.labels == ["invoice", "salary_slip"]


def test_train_saves_plain_pickle_with_float32_weights(tmp_path):
    f = tmp_path / "models" / "classifier" / classify.MODEL_FILE
    classify.train(TEXTS, LABELS, f.parent)
    assert b"NumpyArrayWrapper" not in f.read_bytes()
    for cc in classify.load_verified(f).named_steps["clf"].calibrated_classifiers_:
        assert cc.estimator.coef_.dtype == "float32" and cc.estimator.intercept_.dtype == "float32"


def test_joblib_classifier_still_loads(tmp_path):
    import joblib

    f = tmp_path / "models" / "classifier" / classify.MODEL_FILE
    f.parent.mkdir(parents=True)
    joblib.dump(classify.build_estimator(3).fit(TEXTS, LABELS), f)
    classify.record_hash(f)
    assert classify.load_model(f.parent).labels == ["invoice", "salary_slip"]


def test_compressed_joblib_classifier_loads(tmp_path):
    import joblib

    f = tmp_path / "models" / "classifier" / classify.MODEL_FILE
    f.parent.mkdir(parents=True)
    joblib.dump(classify.build_estimator(3).fit(TEXTS, LABELS), f, compress=3)
    classify.record_hash(f)
    assert classify.load_model(f.parent).labels == ["invoice", "salary_slip"]
