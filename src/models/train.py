"""
Step 4 - Train the logistic-regression baseline and the XGBoost model.

Run:  python -m src.models.train            (default settings)
      python -m src.models.train --tune 10  (also try 10 random XGBoost configs)

Outputs:
  models/xgb_model.json      the trained XGBoost model
  models/baseline_lr.joblib  the baseline pipeline
  reports/metrics.json       validation + test metrics for both models
  mlruns/                    MLflow experiment log  (view with `mlflow ui`)

LEARN:
- WHY A BASELINE: a fancy model only matters if it beats a simple one.
  Logistic regression is the standard credit-scoring baseline.
- sklearn `Pipeline` + `ColumnTransformer`: chain preprocessing and the model
  so `.fit()` learns imputation/scaling from TRAIN data only and `.predict()`
  reapplies the exact same steps. No manual bookkeeping, no leakage.
- One-hot encoding turns a category like naics_sector="72" into 0/1 columns.
- XGBoost builds hundreds of small decision trees, each one correcting the
  errors of the previous ones (gradient boosting). Key knobs:
    learning_rate   how big each correction is (smaller = slower but safer)
    max_depth       how complex each tree can be
    subsample / colsample_bytree   randomness that reduces overfitting
    early stopping  stop adding trees when validation AUC stops improving
"""
from __future__ import annotations

import argparse
import json
import random

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import MODEL_DIR, PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR
from src.features.build_features import ALL_FEATURES, BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.models.evaluate import classification_metrics
from src.utils import tracking
from src.utils.io import load_frame

TARGET = "default"

DEFAULT_XGB_PARAMS = dict(
    n_estimators=2000,
    learning_rate=0.05,
    max_depth=6,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
)


def load_splits():
    out = {}
    for name in ("train", "valid", "test"):
        df = load_frame(PROCESSED_DIR / name)
        out[name] = (df[ALL_FEATURES], df[TARGET].astype(int))
    return out


# ----------------------------------------------------------------- baseline
def build_baseline() -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), NUMERIC_FEATURES),
        ("bin", "passthrough", BINARY_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=2000, C=1.0))])


def _as_object(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in CATEGORICAL_FEATURES:
        X[c] = X[c].astype(str)
    return X


def train_baseline(splits) -> tuple[Pipeline, dict]:
    (Xtr, ytr), (Xva, yva), (Xte, yte) = splits["train"], splits["valid"], splits["test"]
    with tracking.run("logreg_baseline"):
        pipe = build_baseline().fit(_as_object(Xtr), ytr)
        metrics = {
            **classification_metrics(yva, pipe.predict_proba(_as_object(Xva))[:, 1], "valid_"),
            **classification_metrics(yte, pipe.predict_proba(_as_object(Xte))[:, 1], "test_"),
        }
        tracking.log_params({"model": "logistic_regression", "C": 1.0})
        tracking.log_metrics(metrics)
    joblib.dump(pipe, MODEL_DIR / "baseline_lr.joblib")
    return pipe, metrics


# ----------------------------------------------------------------- xgboost
def fit_xgb(params: dict, splits):
    from xgboost import XGBClassifier  # imported here so baseline-only runs don't need it

    (Xtr, ytr), (Xva, yva) = splits["train"], splits["valid"]
    model = XGBClassifier(
        **params,
        tree_method="hist",
        enable_categorical=True,
        eval_metric="auc",
        early_stopping_rounds=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=200)
    return model


def sample_params(rng: random.Random) -> dict:
    p = dict(DEFAULT_XGB_PARAMS)
    p.update(
        learning_rate=rng.choice([0.02, 0.03, 0.05, 0.08]),
        max_depth=rng.choice([4, 5, 6, 7, 8]),
        min_child_weight=rng.choice([1, 5, 10, 20]),
        subsample=rng.choice([0.7, 0.8, 0.9]),
        colsample_bytree=rng.choice([0.6, 0.8, 1.0]),
        reg_lambda=rng.choice([0.5, 1.0, 5.0]),
    )
    return p


def train_xgb(splits, n_tune: int = 0):
    (Xva, yva), (Xte, yte) = splits["valid"], splits["test"]
    candidates = [DEFAULT_XGB_PARAMS]
    rng = random.Random(RANDOM_STATE)
    candidates += [sample_params(rng) for _ in range(n_tune)]

    best = None
    for i, params in enumerate(candidates):
        with tracking.run(f"xgb_{i}"):
            model = fit_xgb(params, splits)
            m = classification_metrics(yva, model.predict_proba(Xva)[:, 1], "valid_")
            tracking.log_params({**params, "model": "xgboost", "best_iteration": model.best_iteration})
            tracking.log_metrics(m)
            print(f"  config {i}: valid AUC {m['valid_roc_auc']:.4f} (trees={model.best_iteration})")
            if best is None or m["valid_roc_auc"] > best[1]["valid_roc_auc"]:
                best = (model, m, params)

    model, valid_metrics, params = best
    # Touch the TEST set exactly once, with the model chosen on VALIDATION.
    test_metrics = classification_metrics(yte, model.predict_proba(Xte)[:, 1], "test_")
    with tracking.run("xgb_final"):
        tracking.log_params({**params, "model": "xgboost_final"})
        tracking.log_metrics({**valid_metrics, **test_metrics})
        model.save_model(MODEL_DIR / "xgb_model.json")
        tracking.log_artifact(MODEL_DIR / "xgb_model.json")
        tracking.log_artifact(MODEL_DIR / "feature_builder.json")
    return model, {**valid_metrics, **test_metrics}


def save_background_sample(splits, n: int = 2000) -> None:
    """A small sample of training rows, used by SHAP plots and the demo UI."""
    Xtr, _ = splits["train"]
    Xtr.sample(min(n, len(Xtr)), random_state=RANDOM_STATE).to_pickle(MODEL_DIR / "background.pkl")


def main(n_tune: int = 0) -> dict:
    splits = load_splits()
    for k, (X, y) in splits.items():
        print(f"{k:5s}: {len(X):,} rows, default rate {y.mean():.2%}")

    print("\n== Logistic regression baseline ==")
    _, lr_metrics = train_baseline(splits)
    print(json.dumps(lr_metrics, indent=2))

    print("\n== XGBoost ==")
    _, xgb_metrics = train_xgb(splits, n_tune=n_tune)
    print(json.dumps(xgb_metrics, indent=2))

    save_background_sample(splits)
    report = {"logistic_regression": lr_metrics, "xgboost": xgb_metrics}
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    print(f"\nTEST AUC  ->  LogReg {lr_metrics['test_roc_auc']:.3f}  |  XGBoost {xgb_metrics['test_roc_auc']:.3f}")
    print("These are YOUR real numbers - use them on your resume.")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", type=int, default=0, help="number of random XGBoost configs to try")
    main(ap.parse_args().tune)
