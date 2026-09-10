"""Compute two correctness-criterion axes from aligned, parseable human-reviewed samples."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from core.study_metrics import weighted_aurocs, weighted_metrics

METHODS = ('self_certainty', 'logtoku', 'answer_entropy', 'semantic_entropy')


def binary(value: str) -> bool:
    """Parse binary annotations strictly so that the string 'false' is not treated as True."""
    if value.lower() not in {'0', '1', 'false', 'true'}:
        raise ValueError(f'Expected a binary label, got {value!r}')
    return value.lower() in {'1', 'true'}


def compute_axes(rows: list[dict[str, str]]) -> list[dict]:
    """Use design weights within groups and equal group/method weights; take absolute differences before averaging."""
    if not rows:
        raise ValueError('Input is empty')
    criteria = sorted(key for key in rows[0] if key.startswith('correct_'))
    if not criteria:
        raise ValueError('At least one correct_<criterion> column is required')
    keys = [(row['group'], row['example_id']) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate (group, example_id)')
    output = []
    groups = sorted({row['group'] for row in rows})
    for criterion in criteria:
        group_results = []
        for group in groups:
            cell = [row for row in rows if row['group'] == group]
            human = np.array([binary(row['human_correct']) for row in cell])
            predicted = np.array([binary(row[criterion]) for row in cell])
            weights = np.array([float(row['weight']) for row in cell])
            validity = weighted_metrics(human, predicted, weights)['balanced_accuracy']
            distortions = []
            result = {'group': group, 'criterion': criterion.removeprefix('correct_'), 'n': len(cell)}
            for method in METHODS:
                scores = np.array([float(row[f'ue_{method}']) for row in cell])
                human_auc = float(weighted_aurocs(scores, human, weights)[0])
                criterion_auc = float(weighted_aurocs(scores, predicted, weights)[0])
                result[f'human_auroc_{method}'] = human_auc
                result[f'criterion_auroc_{method}'] = criterion_auc
                distortions.append(abs(criterion_auc - human_auc))
            # Single-class AUROC is undefined: raise rather than substitute 0.5 or silently omit groups.
            if not np.isfinite([validity, *distortions]).all():
                raise ValueError(f'Undefined axes for {group}/{criterion}: both label classes are required')
            result.update(axis1=validity, axis2=1.0-float(np.mean(distortions)))
            group_results.append(result)
        output.extend(group_results)
        output.append({'group': 'macro_equal_group', 'criterion': criterion.removeprefix('correct_'),
                       'n': len(rows), 'axis1': float(np.mean([r['axis1'] for r in group_results])),
                       'axis2': float(np.mean([r['axis2'] for r in group_results]))})
    return output


def main() -> None:
    """Export both axes and auditable AUROCs per group, plus equally weighted group averages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('results/axes.csv'))
    args = parser.parse_args()
    with args.input.open(newline='', encoding='utf-8-sig') as handle:
        rows = compute_axes(list(csv.DictReader(handle)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with args.output.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
