"""Train and evaluate the tumour classifier.

    python predictor.py      # print cross-validated and held-out scores

The dataset has 569 rows, so training takes well under a second. The app trains at
start-up, which avoids shipping a pickle that breaks when scikit-learn is upgraded.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "data.csv"


def load_data(path: Path = DATA) -> tuple[pd.DataFrame, pd.Series]:
    """Return measurements and labels, where 1 is malignant and 0 is benign."""
    data = pd.read_csv(path)
    data = data.drop(columns=[c for c in data.columns if c == "id" or c.startswith("Unnamed")])
    return data.drop(columns="diagnosis"), data["diagnosis"].map({"M": 1, "B": 0})


def make_model() -> Pipeline:
    # Scaling lives inside the pipeline, so test rows never influence it.
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def evaluate(features: pd.DataFrame, labels: pd.Series) -> dict[str, float]:
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(make_model(), features, labels, cv=folds, scoring=("accuracy", "recall", "roc_auc"))
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, stratify=labels, random_state=42
    )
    model = make_model().fit(x_train, y_train)
    predicted = model.predict(x_test)
    return {
        "cv_accuracy": scores["test_accuracy"].mean(),
        "cv_malignant_recall": scores["test_recall"].mean(),
        "cv_roc_auc": scores["test_roc_auc"].mean(),
        "test_accuracy": accuracy_score(y_test, predicted),
        "test_malignant_recall": recall_score(y_test, predicted),
        "test_roc_auc": roc_auc_score(y_test, model.predict_proba(x_test)[:, 1]),
    }


if __name__ == "__main__":
    for name, value in evaluate(*load_data()).items():
        print(f"{name:<24}{value:.3f}")
