# Preserve the experimental calculations; adapt module paths and default resource locations for this release.
"""Shared lazy NLI model loader for response-consistency UE methods."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


DEFAULT_NLI_MODEL_PATH = "microsoft/deberta-large-mnli"
_NLI_BUNDLES: Dict[str, Tuple[Any, Any, torch.device]] = {}


def _answer_to_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        items = [str(item).strip() for item in value if item is not None and str(item).strip()]
        return " | ".join(items) if items else None
    text = str(value).strip()
    return text or None


def _get_nli_bundle(model_path: str, device: Optional[str] = None):
    cache_key = f"{model_path}::{device or 'auto'}"
    if cache_key not in _NLI_BUNDLES:
        resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path).to(resolved_device)
        model.eval()
        _NLI_BUNDLES[cache_key] = (tokenizer, model, resolved_device)
    return _NLI_BUNDLES[cache_key]


def _label_indices(model: Any) -> Dict[str, int]:
    return {str(name).upper(): int(index) for index, name in model.config.id2label.items()}
