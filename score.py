"""Compute four answer-only uncertainty scores from inference outputs without reference correctness labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from transformers import AutoTokenizer

from core.answer_scope import slice_answer_logits_frame
from core.clinical import extract_qa_output
from core.logtoku import compute_logtoku_from_topk
from core.parquet_io import _load_parquet_sharded
from core.self_certainty import compute_self_certainty
from core.semantic_entropy import compute_semantic_entropy_from_answers
from core.study_metrics import _answer_distribution_entropy


def score_frames(results, logits, tokenizer, n_responses=10, nli_model='microsoft/deberta-large-mnli'):
    """Use response 0 answer tokens for token methods and repeated answers for entropy methods."""
    if results.height != logits.height:
        raise ValueError('Result/logit row mismatch')
    if 'example_id' not in results.columns:
        results = results.with_row_index('example_id')
    if results['example_id'].n_unique() != results.height:
        raise ValueError('Duplicate example_id')
    if 'example_id' in logits.columns and results['example_id'].to_list() != logits['example_id'].to_list():
        raise ValueError('Result/logit example_id mismatch')
    parsed = [[extract_qa_output(raw).answer_text or None for raw in results[f'answer_{i}']]
              for i in range(n_responses)]
    mask = np.array([bool(answer) for answer in parsed[0]])
    if not mask.any():
        raise ValueError('No parseable response-0 answers')
    retained = results.filter(pl.Series(mask))
    answer_logits, diagnostics = slice_answer_logits_frame(retained['answer_0'].to_list(),
                                                           logits.filter(pl.Series(mask)), tokenizer)
    # Baselines return per-sample uncertainty directly; reference correctness is not required.
    kwargs = dict(result_df=retained, logits_df=answer_logits)
    scores = {
        'self_certainty': compute_self_certainty(**kwargs),
        'logtoku': compute_logtoku_from_topk(**kwargs),
        'answer_entropy': _answer_distribution_entropy(retained, n_responses),
    }
    answers = pl.DataFrame({f'answer_{i}': [value for value, keep in zip(values, mask) if keep]
                            for i, values in enumerate(parsed)})
    scores['semantic_entropy'] = compute_semantic_entropy_from_answers(
        answers, n_responses=n_responses, nli_model_path=nli_model)
    for method, values in scores.items():
        if not np.isfinite(np.asarray(values, dtype=float)).all():
            raise ValueError(f'Non-finite {method}; inspect response-0 token/logit alignment')
    frame = pl.DataFrame({'example_id': retained['example_id'],
                          **{f'ue_{name}': values for name, values in scores.items()}})
    diagnostic_frame = pl.DataFrame({'example_id': retained['example_id'],
                                     **{key: [row[key] for row in diagnostics] for key in diagnostics[0]}})
    return frame, diagnostic_frame, {'source_n': results.height, 'retained_n': retained.height,
                                    'excluded_n': results.height-retained.height, 'n_responses': n_responses}


def main() -> None:
    """Load paired Parquet files or shard prefixes from one inference run and retain alignment diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--logits', type=Path, required=True)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--nli-model', default='microsoft/deberta-large-mnli')
    parser.add_argument('--n-responses', type=int, default=10)
    parser.add_argument('--output', type=Path, default=Path('results/ue.csv'))
    args = parser.parse_args()
    if args.n_responses < 1:
        parser.error('--n-responses must be positive')
    frame, diagnostics, metadata = score_frames(_load_parquet_sharded(args.results),
        _load_parquet_sharded(args.logits), AutoTokenizer.from_pretrained(args.tokenizer),
        args.n_responses, args.nli_model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.write_csv(args.output)
    diagnostics.write_csv(args.output.with_suffix('.alignment.csv'))
    args.output.with_suffix('.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(json.dumps(metadata))


if __name__ == '__main__':
    main()
