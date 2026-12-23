"""Streamlit demo: score a shopping session and see how the model was chosen."""

import json

import joblib
import pandas as pd
import streamlit as st

from ml_pipeline.config import ARTIFACT_DIR, CATEGORICAL, NUMERIC, REPORT_DIR

st.set_page_config(page_title="Purchase Prediction", page_icon="🛒", layout="wide")
st.title("Will this shopping session end in a purchase?")

model_file = ARTIFACT_DIR / "model.joblib"
if not model_file.exists():
    st.error("No trained model found. Run `python -m ml_pipeline.train` first.")
    st.stop()


@st.cache_resource
def load_model(path, modified):  # `modified` refreshes the cache after retraining
    return joblib.load(path)


saved = load_model(model_file, model_file.stat().st_mtime)
report = json.loads((REPORT_DIR / "metrics.json").read_text(encoding="utf-8"))
predict_tab, results_tab = st.tabs(["Predict", "How good is it?"])

with predict_tab:
    with st.form("session"):
        columns = st.columns(3)
        session = {}
        for i, name in enumerate(NUMERIC):
            session[name] = columns[i % 3].number_input(
                name, min_value=0.0, max_value=float(saved["maximums"][name]),
                value=float(saved["defaults"][name]), format="%.3f",
            )
        for i, name in enumerate(CATEGORICAL):
            options = saved["options"][name]
            session[name] = columns[i % 3].selectbox(name, options, index=options.index(saved["common"][name]))
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        probability = float(saved["pipeline"].predict_proba(pd.DataFrame([session]))[0, 1])
        st.metric("Model score", f"{probability:.0%}")
        if probability >= saved["threshold"]:
            st.success("Likely to buy")
        else:
            st.info("Unlikely to buy")
        st.caption(f"Sessions scoring {saved['threshold']:.0%} or more are predicted to buy.")

with results_tab:
    st.subheader(f"Chosen model: {report['best_model']}")
    for column, (name, value) in zip(st.columns(4), report["test"].items()):
        column.metric(f"Test {name.replace('_', ' ')}", f"{value:.3f}")
    st.dataframe(pd.DataFrame(report["cross_validation"]).T.drop(columns="params").astype(float).round(3))
    left, right = st.columns(2)
    left.image(str(REPORT_DIR / "roc_curves.png"))
    right.image(str(REPORT_DIR / "feature_importance.png"))
