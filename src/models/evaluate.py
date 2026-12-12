"""
Model evaluation metrics.

LEARN - what each metric tells you:
- ROC AUC: probability that a random defaulted loan gets a HIGHER score than a
  random paid-off loan. 0.5 = coin flip, 1.0 = perfect ranking.
- PR AUC (average precision): focuses on the rare class (defaults). Compare it
  to the base default rate - a model with PR AUC 0.45 on a 17% default rate
  is far better than random (which would score ~0.17).
- Brier score: mean squared error of the probabilities. Lower = better
  calibrated. Matters because loan officers read the % literally.
- KS statistic: max gap between the score distributions of good vs bad loans.
  Credit-risk teams report this a lot.
"""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def classification_metrics(y_true, y_prob, prefix: str = "") -> dict:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return {
        f"{prefix}roc_auc": float(roc_auc_score(y_true, y_prob)),
        f"{prefix}pr_auc": float(average_precision_score(y_true, y_prob)),
        f"{prefix}brier": float(brier_score_loss(y_true, y_prob)),
        f"{prefix}ks": float(np.max(tpr - fpr)),
        f"{prefix}base_rate": float(y_true.mean()),
        f"{prefix}n": int(len(y_true)),
    }


def risk_band(prob: float) -> str:
    """Translate a probability into a band a loan officer can act on.
    Thresholds are a starting point - tune them on validation data."""
    if prob < 0.05:
        return "LOW"
    if prob < 0.15:
        return "MODERATE"
    if prob < 0.30:
        return "ELEVATED"
    return "HIGH"
