# Preserve the experimental calculations; adapt module paths and default resource locations for this release.
"""ROUGE-L based QA correctness definitions.

ROUGE-L uses rouge_score (rougeL F1, no stemming).
"""

from __future__ import annotations

from typing import Any, Optional

from rouge_score import rouge_scorer as _rouge_scorer


def canon_answer(ans: Any) -> Optional[Any]:
    if ans is None:
        return None
    if isinstance(ans, (list, tuple)):
        return tuple(sorted([str(x) for x in ans if x is not None]))
    return str(ans)


def is_correct(label: Any, pred: Any) -> bool:
    label_norm = canon_answer(label)
    pred_norm = canon_answer(pred)
    if label_norm is None or pred_norm is None:
        return False
    return label_norm == pred_norm


_ROUGE_SCORER = _rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)


def _rouge_l_score(label_str: str, pred_str: str) -> float:
    """ROUGE-L F1 between label and prediction using the rouge_score package."""
    score = _ROUGE_SCORER.score(label_str.lower(), pred_str.lower())
    return float(score["rougeL"].fmeasure)
