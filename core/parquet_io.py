# Preserve the experimental calculations; adapt module paths and default resource locations for this release.
"""Sharded Parquet I/O and cell normalisation for inference artefacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Tuple

import polars as pl


def _load_parquet_sharded(path: Path) -> pl.DataFrame:
    """Load an exact parquet path, an extensionless stem, or matching shards."""
    if path.exists():
        return pl.read_parquet(path)
    single = Path(f"{path}.parquet")
    if single.exists():
        return pl.read_parquet(single)
    shards = sorted(path.parent.glob(f"{path.name}-*-of-*.parquet"))
    if shards:
        return pl.concat([pl.read_parquet(shard) for shard in shards], how="diagonal_relaxed")
    raise FileNotFoundError(f"Parquet not found at {path} (no file or shards detected)")


def _read_parquet(path: Path, columns: Optional[List[str]] = None) -> pl.DataFrame:
    """Read selected columns from an exact parquet path or matching shards."""
    if path.exists():
        return pl.read_parquet(path, columns=columns)
    shards = sorted(path.parent.glob(f"{path.name}-*-of-*"))
    if shards:
        return pl.concat(
            [pl.read_parquet(shard, columns=columns) for shard in shards],
            how="diagonal_relaxed",
        )
    raise FileNotFoundError(f"Parquet not found: {path} (no shards detected)")


def _build_paths(
    inference_dir: str,
    dataset: str,
    model_tag: str,
    max_input_len: str,
    pe_method: str,
    n_responses: int,
    data_split: str,
) -> Tuple[Path, Path, Path]:
    base = Path(inference_dir)
    if not base.is_absolute():
        base = Path.cwd() / base
    base = base / dataset
    prefix = f"{dataset}_{max_input_len}_{model_tag}_{pe_method}_nres-{n_responses}"
    return (
        base / f"{prefix}_set-{data_split}",
        base / f"{prefix}_logits_set-{data_split}",
        base / f"{prefix}_prompt-data_set-{data_split}",
    )


def _cell_to_list(raw: Any) -> Optional[list]:
    """Normalise a Polars nested-list cell to a Python list."""
    if raw is None:
        return None
    if hasattr(raw, "to_list"):
        return raw.to_list()
    return raw
