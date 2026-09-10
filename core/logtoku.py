# Preserve the experimental calculations; adapt module paths and default resource locations for this release.
"""LogTokU uncertainty from stored top-20 generation logits.

"""

import polars as pl
import numpy as np
from scipy.special import psi as digamma
from typing import Dict, List, Optional

from core.parquet_io import _cell_to_list


def _token_uncertainty(
    topk: List[Dict],
    eps: float,
    K_norm: Optional[int],
) -> Optional[float]:
    """Compute U(a_t) = AU(a_t) * EU(a_t) for one token's top-K candidates (Eq. 9)."""
    # Normalise: some inference formats store [[{...}]] (nested), others [{...}] (flat)
    if topk and isinstance(topk[0], list):
        topk = topk[0]
    logits = [float(item["logit"]) for item in topk if item is not None]
    logits = [value for value in logits if np.isfinite(value)]
    if not logits:
        return None
    logits_np = np.array(logits, dtype=np.float64)
    alpha = logits_np - float(logits_np.min()) + eps
    alpha = np.maximum(alpha, eps)
    alpha0 = float(alpha.sum())
    K = float(K_norm if K_norm is not None else len(alpha))
    au_terms = (alpha / (alpha0 + 1e-12)) * (digamma(alpha + 1.0) - digamma(alpha0 + 1.0))
    au = -float(np.sum(au_terms))
    eu = float(K / np.sum(alpha + 1.0))
    return au * eu


def compute_logtoku_from_topk(
    result_df: pl.DataFrame,
    logits_df: Optional[pl.DataFrame] = None,
    response_idx: int = 0,
    topk_alpha_shift_eps: float = 1e-6,
    K_for_eu_normalization: Optional[int] = None,
    seq_aggregation_k: int = 5,
) -> List[Optional[float]]:
    """Return one LogTokU uncertainty per row, without correctness metrics.

    When logits_df is provided (contains gen_topk_logits_{response_idx} with
    List[List[Dict]] structure — all generated tokens), applies sequence-level
    aggregation (Eq. 8): average the K highest token-level uncertainties.

    When logits_df is None, falls back to single answer-token mode using
    answer_token_topk_logits_{response_idx} from result_df.
    """
    topk_col = f"answer_token_topk_logits_{response_idx}"
    gen_topk_col = f"gen_topk_logits_{response_idx}"

    # Extract only the needed column as a Polars Series.  Indexing series[i] later
    # materialises one sample's token list at a time instead of N full dicts upfront,
    # avoiding the massive Python object graph that to_dicts() would create.
    logits_series = (
        logits_df[gen_topk_col]
        if logits_df is not None and gen_topk_col in logits_df.columns
        else None
    )

    uncertainty: List[Optional[float]] = []

    for i, row in enumerate(result_df.iter_rows(named=True)):
        if logits_series is not None:
            # Sequence-level mode: iterate over all generated tokens (Eq. 8)
            seq_topk = _cell_to_list(logits_series[i])
            if seq_topk is None or not isinstance(seq_topk, list) or len(seq_topk) == 0:
                uncertainty.append(None)
                continue
            token_uncertainties = []
            for token_topk in seq_topk:
                if not isinstance(token_topk, list) or len(token_topk) == 0:
                    continue
                u = _token_uncertainty(token_topk, topk_alpha_shift_eps, K_for_eu_normalization)
                if u is not None:
                    token_uncertainties.append(u)
            if not token_uncertainties:
                uncertainty.append(None)
                continue
            token_uncertainties.sort(reverse=True)
            k = min(seq_aggregation_k, len(token_uncertainties))
            uncertainty.append(float(np.mean(token_uncertainties[:k])))
        else:
            # Fallback: single answer token
            topk = row.get(topk_col, None)
            if topk is None or not isinstance(topk, list) or len(topk) == 0:
                uncertainty.append(None)
                continue
            u = _token_uncertainty(topk, topk_alpha_shift_eps, K_for_eu_normalization)
            uncertainty.append(u)

    return uncertainty
