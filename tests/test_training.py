"""End-to-end run on synthetic data. Skipped where scikit-learn or XGBoost cannot load."""

import pytest

pytest.importorskip("sklearn.ensemble", exc_type=ImportError)
pytest.importorskip("xgboost", exc_type=Exception)

import joblib  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from ml_pipeline import config  # noqa: E402
from ml_pipeline.config import TARGET  # noqa: E402
from ml_pipeline.data import clean  # noqa: E402
from ml_pipeline.train import train  # noqa: E402


@pytest.fixture(scope="module")
def trained(raw, tmp_path_factory):
    path = tmp_path_factory.mktemp("run")
    return path, train(clean(raw), path, path, n_iter=1)


def test_compares_models_and_learns(trained):
    _, report = trained
    assert set(report["cross_validation"]) == {"Logistic regression", "Random forest", "XGBoost"}
    assert report["test"]["roc_auc"] > 0.85
    assert next(iter(report["importance"])) == "PageValues"


def test_saved_model_scores_raw_sessions(trained, raw):
    saved = joblib.load(trained[0] / "model.joblib")
    unseen = clean(raw).drop(columns=TARGET).head(3).assign(Browser="999")
    assert saved["pipeline"].predict_proba(unseen).shape == (3, 2)


def test_app_makes_a_prediction(trained, monkeypatch):
    monkeypatch.setattr(config, "ARTIFACT_DIR", trained[0])
    monkeypatch.setattr(config, "REPORT_DIR", trained[0])
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].label == "Model score"
