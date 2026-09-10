"""Weighted metrics and answer-distribution entropy preserving the original statistical definitions."""
from typing import Sequence, Dict
import numpy as np
import polars as pl
from core.clinical import extract_qa_output, normalize_clinical_text

def ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else float("nan")

def weighted_metrics(
    human: np.ndarray, predicted: np.ndarray, weight: np.ndarray
) -> dict[str, float]:
    human = np.asarray(human, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)
    weight = np.asarray(weight, dtype=float)
    if not (len(human) == len(predicted) == len(weight)):
        raise ValueError("Metric arrays must have equal lengths")
    if np.any(~np.isfinite(weight)) or np.any(weight <= 0):
        raise ValueError("All analysis weights must be finite and positive")

    tp = float(weight[human & predicted].sum())
    fp = float(weight[~human & predicted].sum())
    fn = float(weight[human & ~predicted].sum())
    tn = float(weight[~human & ~predicted].sum())
    total = tp + fp + fn + tn
    sensitivity = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    accuracy = ratio(tp + tn, total)
    precision = ratio(tp, tp + fp)
    npv = ratio(tn, tn + fn)
    f1 = ratio(2 * tp, 2 * tp + fp + fn)
    balanced_accuracy = (
        (sensitivity + specificity) / 2
        if np.isfinite(sensitivity) and np.isfinite(specificity)
        else float("nan")
    )
    p_human = ratio(tp + fn, total)
    p_predicted = ratio(tp + fp, total)
    expected = p_human * p_predicted + (1 - p_human) * (1 - p_predicted)
    kappa = ratio(accuracy - expected, 1 - expected)
    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "npv": npv,
        "f1": f1,
        "weighted_kappa": kappa,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }

def weighted_aurocs(
    uncertainty: Sequence[float],
    correct: np.ndarray,
    weight: np.ndarray,
) -> np.ndarray:
    """Return weighted error-detection AUROC for one or many replicates.

    ``correct`` and ``weight`` may each be one-dimensional or have a leading
    replicate dimension.  Tied scores receive half credit.  The implementation
    is the weighted Mann-Whitney statistic with incorrect responses positive.
    """
    scores = np.asarray(uncertainty, dtype=float)
    labels = np.asarray(correct, dtype=bool)
    weights = np.asarray(weight, dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Uncertainty scores must be a finite one-dimensional array")
    if labels.ndim == 1:
        labels = labels[None, :]
    if weights.ndim == 1:
        weights = weights[None, :]
    if labels.ndim != 2 or weights.ndim != 2:
        raise ValueError("Correctness and weights must have at most two dimensions")
    if labels.shape[1] != scores.size or weights.shape[1] != scores.size:
        raise ValueError("AUROC arrays must have the same row width")
    replicates = max(labels.shape[0], weights.shape[0])
    if labels.shape[0] not in {1, replicates} or weights.shape[0] not in {
        1,
        replicates,
    }:
        raise ValueError("Leading AUROC dimensions are not broadcast-compatible")
    labels = np.broadcast_to(labels, (replicates, scores.size))
    weights = np.broadcast_to(weights, (replicates, scores.size))
    if np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("AUROC weights must be finite and non-negative")

    order = np.argsort(scores, kind="mergesort")
    ordered_scores = scores[order]
    ordered_labels = labels[:, order]
    ordered_weights = weights[:, order]
    starts = np.r_[0, np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]) + 1]
    positive = np.add.reduceat(
        ordered_weights * (~ordered_labels), starts, axis=1
    )
    negative = np.add.reduceat(
        ordered_weights * ordered_labels, starts, axis=1
    )
    negative_before = np.cumsum(negative, axis=1) - negative
    numerator = np.sum(positive * (negative_before + 0.5 * negative), axis=1)
    denominator = positive.sum(axis=1) * negative.sum(axis=1)
    result = np.full(replicates, np.nan, dtype=float)
    valid = denominator > 0
    result[valid] = numerator[valid] / denominator[valid]
    return result

def _answer_distribution_entropy(result_df: pl.DataFrame, n_responses: int) -> np.ndarray:
    """Empirical Shannon entropy of normalised answer strings across responses."""
    output = np.full(result_df.height, np.nan, dtype=np.float64)
    answer_columns = [f"answer_{index}" for index in range(n_responses)]
    for row_index, row in enumerate(result_df.select(answer_columns).iter_rows(named=True)):
        answers = []
        for column in answer_columns:
            parsed = extract_qa_output(row[column])
            if parsed.answer_text:
                normalized = normalize_clinical_text(parsed.answer_text)
                if normalized:
                    answers.append(normalized)
        if not answers:
            continue
        counts: Dict[str, int] = {}
        for answer in answers:
            counts[answer] = counts.get(answer, 0) + 1
        probabilities = np.asarray(list(counts.values()), dtype=np.float64) / len(answers)
        output[row_index] = float(-np.sum(probabilities * np.log(probabilities + 1e-12)))
    return output
