"""General AUROC calculation; study-specific metrics live in core/study_metrics.py."""

from __future__ import annotations

from sklearn.metrics import roc_auc_score


def auroc(y_true, y_score) -> float:
    """Area Under the ROC Curve.

    Args:
        y_true:  Binary labels (0/1 array-like). 1 = positive class.
        y_score: Continuous scores; higher means more likely positive.

    Returns:
        AUROC as a float.
    """
    return float(roc_auc_score(y_true, y_score))
