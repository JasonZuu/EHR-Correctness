# Preserve the experimental calculations; adapt module paths and default resource locations for this release.
"""Self-Certainty UQ baseline (Kang et al., 2025, arXiv 2502.18581).

"""

import polars as pl
import numpy as np
from typing import Any, Dict, List, Optional

from core.parquet_io import _cell_to_list


def _normalize_token_topk(token_topk: Any) -> Optional[List[Dict[str, Any]]]:
    """Normalise nested [[{...}]] or flat [{...}] top-k payload."""
    if not isinstance(token_topk, list) or len(token_topk) == 0:
        return None
    if isinstance(token_topk[0], list):
        token_topk = token_topk[0]
    normalized = [item for item in token_topk if item is not None and isinstance(item, dict)]
    return normalized if normalized else None


def compute_self_certainty(
    result_df: pl.DataFrame,
    logits_df: Optional[pl.DataFrame] = None,
    response_idx: int = 0,
) -> List[Optional[float]]:
    """Self-Certainty UQ baseline (Kang et al., 2025, arXiv 2502.18581), Eq. 9.

    At each generated token position i, computes the distributional score:
        C_i = -(1/V) * Σ_{j=1}^{V} log(V * p_j)
            = -log(V) - mean_j(log p_j)
    then averages C_i over all n positions. Higher C = more confident.

    We use the top-K logits as a truncated-vocabulary approximation (V = K).
    Log-probabilities are computed directly in log-space for numerical stability,
    mirroring the reference implementation's F.log_softmax(...).sum(dim=-1) step.

    Returns one uncertainty value per row, without correctness metrics.

    Uncertainty = -Self-Certainty (higher = less confident), consistent with the
    pipeline's convention that larger uncertainty scores indicate more errors.
    """
    gen_topk_col = f"gen_topk_logits_{response_idx}"

    logits_series = (
        logits_df[gen_topk_col]
        if logits_df is not None and gen_topk_col in logits_df.columns
        else None
    )

    uncertainty: List[Optional[float]] = []

    for i in range(result_df.height):
        seq_topk = _cell_to_list(logits_series[i]) if logits_series is not None else None

        if seq_topk is None or not isinstance(seq_topk, list) or len(seq_topk) == 0:
            uncertainty.append(None)
            continue

        token_scs = []
        for token_topk in seq_topk:
            normalized = _normalize_token_topk(token_topk)
            if normalized is None:
                continue
            logits_arr = np.array(
                [float(item.get("logit", 0.0)) for item in normalized], dtype=np.float64
            )
            logits_arr = logits_arr[np.isfinite(logits_arr)]
            if len(logits_arr) == 0:
                continue
            # Numerically stable log-softmax (mirrors F.log_softmax in reference code)
            logsumexp = logits_arr.max() + np.log(np.sum(np.exp(logits_arr - logits_arr.max())))
            log_probs = logits_arr - logsumexp
            V = len(log_probs)  # top-K approximation of true vocabulary size
            # Eq. 9: C_i = -log(V) - (1/V) * Σ_j log(p_j) = -log(V) - mean(log_probs)
            token_scs.append(-np.log(V) - float(np.mean(log_probs)))

        if not token_scs:
            uncertainty.append(None)
            continue

        # Higher self-certainty = more confident → negate for uncertainty convention
        uncertainty.append(-float(np.mean(token_scs)))

    return uncertainty
