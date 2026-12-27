"""Breast cancer predictor: move the sliders and see how the model responds."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from predictor import evaluate, load_data, make_model  # noqa: E402

GROUPS = {"mean": "Mean", "se": "Standard error", "worst": "Worst"}


@st.cache_resource
def get_model():
    features, labels = load_data()
    return features, make_model().fit(features, labels), evaluate(features, labels)


def radar(values: pd.Series, features: pd.DataFrame) -> go.Figure:
    """Each measurement as a share of its range in the dataset."""
    scaled = ((values - features.min()) / (features.max() - features.min())).clip(0, 1)
    figure = go.Figure()
    for suffix, label in GROUPS.items():
        part = scaled[[c for c in features.columns if c.endswith(f"_{suffix}")]]
        names = [c.removesuffix(f"_{suffix}").replace("_", " ").capitalize() for c in part.index]
        figure.add_trace(go.Scatterpolar(r=part.values, theta=names, fill="toself", name=label))
    return figure.update_layout(polar={"radialaxis": {"visible": True, "range": [0, 1]}})


st.set_page_config(page_title="Breast Cancer Predictor", page_icon="🔬", layout="wide")
features, model, scores = get_model()

st.title("Breast Cancer Predictor")
st.write(
    "A logistic regression model trained on the Breast Cancer Wisconsin (Diagnostic) dataset. "
    "Change the cell measurements in the sidebar to see how the prediction moves."
)
st.warning("A learning project. It is not a medical device and must not be used to diagnose anyone.")

st.sidebar.header("Cell measurements")
chosen = {}
for suffix, label in GROUPS.items():
    with st.sidebar.expander(label, expanded=suffix == "mean"):
        for column in [c for c in features.columns if c.endswith(f"_{suffix}")]:
            top = float(features[column].max())
            chosen[column] = st.slider(
                column.removesuffix(f"_{suffix}").replace("_", " ").capitalize(),
                0.0,
                top,
                float(features[column].mean()),
                step=top / 200,
                format="%.4f" if top < 1 else "%.1f",
                key=column,
            )
values = pd.Series(chosen)[features.columns]

chart, prediction = st.columns([3, 1])
chart.plotly_chart(radar(values, features))
with prediction:
    malignant = float(model.predict_proba(values.to_frame().T)[0, 1])
    st.subheader("Prediction")
    if malignant >= 0.5:
        st.error("Malignant")
    else:
        st.success("Benign")
    st.metric("Probability of malignant", f"{malignant:.1%}")
    st.divider()
    st.caption("5-fold cross-validation")
    st.metric("Accuracy", f"{scores['cv_accuracy']:.1%}")
    st.metric("Malignant cases found", f"{scores['cv_malignant_recall']:.1%}")
