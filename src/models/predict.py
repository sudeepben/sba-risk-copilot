"""
Scoring + SHAP explanations for a single loan (used by the API and the UI).

LEARN - SHAP in one paragraph:
For one loan, SHAP splits the model's output into a contribution per feature:
    model output = average output + contribution(feature 1) + contribution(feature 2) + ...
A positive contribution pushes this loan toward DEFAULT, a negative one toward
PAYING OFF. XGBoost can compute exact SHAP values for its own trees
(`pred_contribs=True`), which is fast and needs no extra library.
Note: the values are in log-odds units, not percentages - they add up to the
logit of the probability, and only their sign and relative size matter for
the explanation.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import MODEL_DIR
from src.features.build_features import ALL_FEATURES, FEATURE_LABELS, FeatureBuilder
from src.models.evaluate import risk_band


def _describe_value(feature: str, row: pd.Series) -> str:
    v = row[feature]
    if pd.isna(v):
        return "not provided"
    if feature == "log_amount":
        return f"${math.expm1(v):,.0f}"
    if feature == "log_jobs":
        return f"{math.expm1(v):,.0f} jobs"
    if feature in ("guarantee_pct", "thirdparty_share"):
        return f"{v:.0%}"
    if feature == "term_months":
        return f"{v:.0f} months"
    if feature == "interest_rate":
        return f"{v:.2f}%"
    if feature.startswith("is_") or feature == "same_state_lender":
        return "yes" if int(v) == 1 else "no"
    return str(v)


@dataclass
class Driver:
    feature: str
    label: str
    value: str
    contribution: float
    direction: str  # "increases risk" | "decreases risk"


@dataclass
class ScoreResult:
    default_probability: float
    risk_band: str
    drivers: list[Driver] = field(default_factory=list)
    latency_ms: float = 0.0


class RiskScorer:
    def __init__(self, model_dir: Path = MODEL_DIR):
        import xgboost as xgb

        self._xgb = xgb
        self.features = FeatureBuilder.load(Path(model_dir) / "feature_builder.json")
        self.booster = xgb.Booster()
        self.booster.load_model(str(Path(model_dir) / "xgb_model.json"))

    def featurize(self, loan: dict) -> pd.DataFrame:
        return self.features.transform(pd.DataFrame([loan]))[ALL_FEATURES]

    def score(self, loan: dict, top_k: int = 5) -> ScoreResult:
        start = time.perf_counter()
        X = self.featurize(loan)
        dm = self._xgb.DMatrix(X, enable_categorical=True)
        prob = float(self.booster.predict(dm)[0])
        contribs = self.booster.predict(dm, pred_contribs=True)[0][:-1]  # last column = bias
        order = np.argsort(-np.abs(contribs))[:top_k]
        row = X.iloc[0]
        drivers = [
            Driver(
                feature=ALL_FEATURES[i],
                label=FEATURE_LABELS[ALL_FEATURES[i]],
                value=_describe_value(ALL_FEATURES[i], row),
                contribution=round(float(contribs[i]), 4),
                direction="increases risk" if contribs[i] > 0 else "decreases risk",
            )
            for i in order
        ]
        return ScoreResult(
            default_probability=round(prob, 4),
            risk_band=risk_band(prob),
            drivers=drivers,
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )
