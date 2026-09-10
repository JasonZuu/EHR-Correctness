# Preserve the experimental calculations; adapt module paths and default resource locations for this release.
import polars as pl
import numpy as np
import os
import torch
from typing import Dict, List, Optional, Tuple

from core._nli import (
    DEFAULT_NLI_MODEL_PATH,
    _answer_to_text,
    _get_nli_bundle,
    _label_indices,
)


def _format_nli_text(question: str, answer: str) -> str:
    # Use only the answer to avoid lexical-overlap bias from the shared question prefix.
    return answer


def _batch_entailment_preds(
    premises: List[str],
    hypotheses: List[str],
    tokenizer,
    model,
    device,
    ent_idx: int,
    batch_size: int,
) -> List[bool]:
    preds = []
    batch_size = int(os.environ.get("UQ_NLI_BATCH_SIZE", batch_size))
    with torch.inference_mode():
        for start in range(0, len(premises), batch_size):
            end = min(start + batch_size, len(premises))
            encoded = tokenizer(
                premises[start:end],
                hypotheses[start:end],
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=256,
            ).to(device)
            logits = model(**encoded).logits
            batch_preds = (torch.argmax(logits, dim=-1) == ent_idx).cpu().tolist()
            preds.extend(batch_preds)
    return preds


def _dedupe_answers(answers: List[str]) -> Tuple[List[str], List[int]]:
    unique: List[str] = []
    index: Dict[str, int] = {}
    sample_to_unique: List[int] = []
    for ans in answers:
        if ans not in index:
            index[ans] = len(unique)
            unique.append(ans)
        sample_to_unique.append(index[ans])
    return unique, sample_to_unique


def _cluster_from_entailment_matrix(unique_texts: List[str], entailment: np.ndarray) -> List[List[int]]:
    clusters: List[List[int]] = []
    for i, _ans in enumerate(unique_texts):
        if not clusters:
            clusters.append([i])
            continue
        placed = False
        for cluster in clusters:
            rep_idx = cluster[0]
            if bool(entailment[rep_idx, i]) and bool(entailment[i, rep_idx]):
                cluster.append(i)
                placed = True
                break
        if not placed:
            clusters.append([i])
    return clusters


def _semantic_entropy_from_clusters(sample_to_unique: List[int], clusters: List[List[int]]) -> float:
    unique_to_cluster: Dict[int, int] = {}
    for cluster_idx, cluster in enumerate(clusters):
        for unique_idx in cluster:
            unique_to_cluster[unique_idx] = cluster_idx

    n_total = len(sample_to_unique)
    cluster_counts = np.zeros(len(clusters), dtype=np.float64)
    for unique_idx in sample_to_unique:
        cluster_counts[unique_to_cluster[unique_idx]] += 1
    probs = cluster_counts / n_total
    return float(-np.sum(probs * np.log(probs + 1e-12)))


def _cluster_semantic_entropy_precomputed(
    answers: List[str],
    entailment: np.ndarray,
) -> float:
    if len(answers) == 0:
        return 0.0
    unique, sample_to_unique = _dedupe_answers(answers)
    if len(unique) <= 1:
        return 0.0
    clusters = _cluster_from_entailment_matrix(unique, entailment)
    return _semantic_entropy_from_clusters(sample_to_unique, clusters)


def _greedy_bidir_cluster(
    unique_texts: List[str],
    question: str,
    tokenizer,
    model,
    device,
    batch_size: int = 64,
) -> List[List[int]]:
    """Algorithm 1 from Semantic Entropy paper.
    For each answer, check bidirectional entailment only against the
    representative (first member) of each existing cluster.
    Entailment is determined by argmax over logits (matching jlko/semantic_uncertainty).
    """
    idx_map = _label_indices(model)
    ent_idx = idx_map["ENTAILMENT"]
    clusters: List[List[int]] = []

    for i, ans in enumerate(unique_texts):
        if not clusters:
            clusters.append([i])
            continue
        # Build premise/hypothesis pairs for this answer vs each cluster representative
        premises, hypotheses, cluster_idxs = [], [], []
        for c_i, cluster in enumerate(clusters):
            rep = unique_texts[cluster[0]]
            p_rep = _format_nli_text(question, rep)
            p_ans = _format_nli_text(question, ans)
            # forward: rep → ans
            premises.append(p_rep)
            hypotheses.append(p_ans)
            cluster_idxs.append(c_i)
            # reverse: ans → rep
            premises.append(p_ans)
            hypotheses.append(p_rep)
            cluster_idxs.append(c_i)

        ent_preds = _batch_entailment_preds(premises, hypotheses, tokenizer, model, device, ent_idx, batch_size)

        # Greedy: place in first cluster where both directions entail
        placed = False
        for k in range(0, len(ent_preds), 2):
            fwd_entails = ent_preds[k]
            rev_entails = ent_preds[k + 1]
            c_i = cluster_idxs[k]
            if fwd_entails and rev_entails:
                clusters[c_i].append(i)
                placed = True
                break
        if not placed:
            clusters.append([i])

    return clusters


def _cluster_semantic_entropy(
    answers: List[str],
    question: str,
    tokenizer,
    model,
    device,
) -> float:
    """Compute semantic entropy using empirical frequencies over NLI clusters.

    Uses Monte Carlo samples (the generated responses) directly — no logprob
    weighting. Cluster probabilities are the fraction of original samples that
    fall into each semantic cluster.
    """
    if len(answers) == 0:
        return 0.0

    unique, sample_to_unique = _dedupe_answers(answers)

    if len(unique) <= 1:
        return 0.0

    clusters = _greedy_bidir_cluster(unique, question, tokenizer, model, device)

    return _semantic_entropy_from_clusters(sample_to_unique, clusters)


def compute_semantic_entropy_from_answers(
    result_df: pl.DataFrame,
    n_responses: int = 10,
    nli_model_path: str = DEFAULT_NLI_MODEL_PATH,
) -> List[Optional[float]]:
    """Return one answer-frequency semantic uncertainty per row, without correctness metrics."""
    tokenizer, model, device = _get_nli_bundle(nli_model_path)
    uncertainty: List[Optional[float]] = [None] * result_df.height
    work_items: List[Tuple[int, List[str], List[int]]] = []
    premises: List[str] = []
    hypotheses: List[str] = []
    pair_refs: List[Tuple[int, int, int]] = []

    for i, row in enumerate(result_df.iter_rows(named=True)):
        question = str(row.get("prompt", "") or "").strip()

        answers = []
        for idx in range(n_responses):
            answer_text = _answer_to_text(row.get(f"answer_{idx}", None))
            if answer_text is not None:
                answers.append(answer_text)

        if len(answers) == 0:
            continue

        unique, sample_to_unique = _dedupe_answers(answers)
        if len(unique) <= 1:
            uncertainty[i] = 0.0
            continue

        work_idx = len(work_items)
        work_items.append((i, answers, sample_to_unique))
        for src_idx, src in enumerate(unique):
            for dst_idx, dst in enumerate(unique):
                if src_idx == dst_idx:
                    continue
                premises.append(_format_nli_text(question, src))
                hypotheses.append(_format_nli_text(question, dst))
                pair_refs.append((work_idx, src_idx, dst_idx))

    if premises:
        idx_map = _label_indices(model)
        ent_idx = idx_map["ENTAILMENT"]
        print(
            f"[SemanticEntropy] Running {len(premises)} NLI entailment pairs "
            f"with batch_size={int(os.environ.get('UQ_NLI_BATCH_SIZE', 128))}",
            flush=True,
        )
        ent_preds = _batch_entailment_preds(
            premises,
            hypotheses,
            tokenizer,
            model,
            device,
            ent_idx,
            batch_size=128,
        )

        matrices = []
        for _row_idx, answers, _sample_to_unique in work_items:
            unique, _ = _dedupe_answers(answers)
            mat = np.eye(len(unique), dtype=bool)
            matrices.append(mat)
        for (work_idx, src_idx, dst_idx), pred in zip(pair_refs, ent_preds):
            matrices[work_idx][src_idx, dst_idx] = bool(pred)

        for work_idx, (row_idx, answers, _sample_to_unique) in enumerate(work_items):
            uncertainty[row_idx] = float(_cluster_semantic_entropy_precomputed(answers, matrices[work_idx]))

    return uncertainty
