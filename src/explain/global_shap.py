"""
Step 5 - Global explanations: which features drive risk across ALL loans?

Run:  python -m src.explain.global_shap

Outputs reports/shap_importance.png, reports/shap_beeswarm.png, reports/shap_importance.csv

LEARN:
- LOCAL explanation = why THIS loan got its score (see src/models/predict.py).
- GLOBAL explanation = average |SHAP| per feature over many loans, i.e. which
  features matter most overall.
- In the beeswarm plot each dot is one loan: x-position = how much that feature
  pushed the score, colour = the feature's value (red high, blue low).
  Example reading: "long terms (red) sit left of zero -> long, real-estate
  loans default LESS".
"""
import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import MODEL_DIR, PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR
from src.features.build_features import ALL_FEATURES, CATEGORICAL_FEATURES, FEATURE_LABELS
from src.utils.io import load_frame


def main(n: int = 20000) -> pd.DataFrame:
    test = load_frame(PROCESSED_DIR / "test")
    X = test[ALL_FEATURES].sample(min(n, len(test)), random_state=RANDOM_STATE)

    booster = xgb.Booster()
    booster.load_model(str(MODEL_DIR / "xgb_model.json"))
    contribs = booster.predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)[:, :-1]

    importance = (
        pd.DataFrame({"feature": ALL_FEATURES, "mean_abs_shap": np.abs(contribs).mean(axis=0)})
        .assign(label=lambda d: d["feature"].map(FEATURE_LABELS))
        .sort_values("mean_abs_shap", ascending=False)
    )
    importance.to_csv(REPORTS_DIR / "shap_importance.csv", index=False)
    print(importance.to_string(index=False))

    top = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["label"], top["mean_abs_shap"], color="#4b5563")
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    ax.set_title("What drives predicted default risk")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "shap_importance.png", dpi=150)

    try:
        import shap
        X_plot = X.copy()
        for c in CATEGORICAL_FEATURES:
            X_plot[c] = X_plot[c].cat.codes  # beeswarm colours need numbers
        X_plot.columns = [FEATURE_LABELS[c] for c in ALL_FEATURES]
        plt.figure()
        shap.summary_plot(contribs, X_plot, show=False, max_display=12)
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "shap_beeswarm.png", dpi=150)
    except ImportError:
        print("Install `shap` for the beeswarm plot.")

    print(f"Saved plots to {REPORTS_DIR}")
    return importance


if __name__ == "__main__":
    main()
