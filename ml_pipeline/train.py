"""Run the whole pipeline: clean, explore, compare, evaluate, save.

    python -m ml_pipeline.train

Model choice, tuning and the decision threshold use the training split only.
The test split is used once, for the final numbers.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from ml_pipeline import plots
from ml_pipeline.config import ARTIFACT_DIR, CATEGORICAL, NUMERIC, REPORT_DIR, SEED, TARGET
from ml_pipeline.data import load
from ml_pipeline.features import ENGINEERED, add_features


def build(model, engineered: bool = True, drop: tuple = ()) -> Pipeline:
    numeric = [c for c in NUMERIC + (ENGINEERED if engineered else []) if c not in drop]
    encoder = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False)
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("columns", ColumnTransformer([("num", StandardScaler(), numeric), ("cat", encoder, CATEGORICAL)])),
        ("model", model),
    ])


def candidates() -> dict:
    return {
        "Logistic regression": (
            LogisticRegression(max_iter=2000),
            {"model__C": [0.03, 0.1, 0.3, 1, 3], "model__class_weight": [None, "balanced"]},
        ),
        "Random forest": (
            RandomForestClassifier(n_estimators=300, random_state=SEED),
            {
                "model__max_depth": [8, 12, 16, None],
                "model__min_samples_leaf": [2, 5, 10, 20],
                "model__max_features": ["sqrt", 0.3],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "XGBoost": (
            XGBClassifier(random_state=SEED, n_jobs=1, eval_metric="logloss"),
            {
                "model__n_estimators": [150, 300, 500],
                "model__learning_rate": [0.02, 0.05, 0.1],
                "model__max_depth": [3, 4, 6],
                "model__min_child_weight": [1, 5, 10],
                "model__subsample": [0.7, 0.9],
                "model__colsample_bytree": [0.6, 0.9],
                "model__scale_pos_weight": [1, 3],
            },
        ),
    }


def best_f1_threshold(y, probabilities) -> float:
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[f1[:-1].argmax()])


def metrics(y, probabilities, threshold: float) -> dict:
    predicted = probabilities >= threshold
    values = {
        "roc_auc": roc_auc_score(y, probabilities),
        "f1": f1_score(y, predicted),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted),
    }
    return {name: round(float(v), 4) for name, v in values.items()}


def train(df: pd.DataFrame, artifact_dir: Path = ARTIFACT_DIR, report_dir: Path = REPORT_DIR, n_iter: int = 12):
    X, y = df.drop(columns=TARGET), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    def out_of_fold(pipeline):
        return cross_val_predict(
            pipeline, X_train, y_train, cv=folds, method="predict_proba", n_jobs=-1
        )[:, 1]

    # 1. Tune each model, then score it on predictions for rows it was not fitted on.
    tuned, comparison, curves = {}, {}, {}
    for name, (model, grid) in candidates().items():
        search = RandomizedSearchCV(
            build(model), grid, n_iter=min(n_iter, 10), scoring="roc_auc", cv=folds, random_state=SEED, n_jobs=-1
        ).fit(X_train, y_train)
        tuned[name] = search.best_estimator_
        probabilities = out_of_fold(tuned[name])
        threshold = best_f1_threshold(y_train, probabilities)
        comparison[name] = {
            **metrics(y_train, probabilities, threshold),
            "threshold": round(threshold, 4),
            "params": {k.removeprefix("model__"): v for k, v in search.best_params_.items()},
        }
        fpr, tpr, _ = roc_curve(y_train, probabilities)
        curves[name] = (fpr, tpr, comparison[name]["roc_auc"])

    # 2. Pick the best average of F1 and ROC-AUC, and evaluate it once on the test split.
    best = max(comparison, key=lambda n: comparison[n]["f1"] + comparison[n]["roc_auc"])
    pipeline, threshold = tuned[best], comparison[best]["threshold"]
    test_probabilities = pipeline.predict_proba(X_test)[:, 1]
    predicted = test_probabilities >= threshold
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_test, predicted).ravel())

    # 3. What actually helps? Repeat the cross-validation with parts removed.
    ablation = {}
    for label, options in {
        "All features": {},
        "Without engineered features": {"engineered": False},
        "Without PageValues": {"drop": ("PageValues",)},
    }.items():
        probabilities = out_of_fold(build(clone(pipeline.named_steps["model"]), **options))
        ablation[label] = metrics(y_train, probabilities, best_f1_threshold(y_train, probabilities))

    # 4. Error analysis by visitor type, and importance of each original column.
    segments = {}
    for visitor in sorted(X_test["VisitorType"].unique()):
        mask = (X_test["VisitorType"] == visitor).to_numpy()
        segments[visitor] = {
            "sessions": int(mask.sum()),
            "purchase_rate": round(float(y_test[mask].mean()), 4),
            "precision": round(float(precision_score(y_test[mask], predicted[mask], zero_division=0)), 4),
            "recall": round(float(recall_score(y_test[mask], predicted[mask], zero_division=0)), 4),
        }
    shuffled = permutation_importance(
        pipeline, X_test, y_test, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=-1
    )
    important = pd.Series(shuffled.importances_mean, index=X_test.columns)

    report = {
        "rows": len(df),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "purchase_rate": round(float(y.mean()), 4),
        "cross_validation": comparison,
        "best_model": best,
        "test": metrics(y_test, test_probabilities, threshold),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "always_buy_f1": round(float(f1_score(y_test, np.ones(len(y_test)))), 4),
        "ablation": ablation,
        "by_visitor_type": segments,
        "importance": important.sort_values(ascending=False).round(4).to_dict(),
    }

    plots.purchase_rate_by_month(X_train.assign(**{TARGET: y_train}), report_dir / "purchase_rate_by_month.png")
    plots.roc_curves(curves, report_dir / "roc_curves.png")
    plots.importance(important, report_dir / "feature_importance.png")
    (report_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": pipeline,
        "threshold": threshold,
        "name": best,
        "defaults": X_train[NUMERIC].median().to_dict(),
        "maximums": X_train[NUMERIC].max().to_dict(),
        "options": {c: sorted(X_train[c].unique()) for c in CATEGORICAL},
        "common": X_train[CATEGORICAL].mode().iloc[0].to_dict(),
    }, artifact_dir / "model.joblib")
    return report


if __name__ == "__main__":
    print(json.dumps(train(load()), indent=2))
