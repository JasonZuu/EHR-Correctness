# Preserve the experimental calculations; adapt module paths and default resource locations for this release.
"""Restrict token-logit uncertainty estimators to the JSON ``answer`` value.

The inference artefacts store top-k logits for the complete generated sequence,
whereas the clinical correctness criteria operate on the parsed ``answer``
field.  This module locates that field in the original response, aligns its
token offsets to the stored generation positions, and returns only the
corresponding top-k rows.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Any, Iterable, Mapping, Sequence

import polars as pl

from core.clinical import extract_qa_output
from core.parquet_io import _cell_to_list


@dataclass(frozen=True)
class AnswerLogitAlignment:
    shift: int
    answer_token_count: int
    answer_topk_hits: int
    answer_topk_hit_rate: float
    full_token_count: int
    full_topk_hits: int
    full_topk_hit_rate: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def _decoded_object_candidates(raw_output: str) -> list[tuple[int, int, Mapping[str, Any]]]:
    decoder = json.JSONDecoder()
    candidates: list[tuple[int, int, Mapping[str, Any]]] = []
    for start, character in enumerate(raw_output):
        if character != "{":
            continue
        try:
            value, consumed = decoder.raw_decode(raw_output[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, Mapping) and isinstance(value.get("answer"), str):
            candidates.append((start, start + consumed, value))
    return candidates


def _top_level_string_value_span(object_text: str, wanted_key: str) -> tuple[int, int] | None:
    """Return the encoded string-content span for a top-level JSON key."""
    decoder = json.JSONDecoder()
    index = 1
    while index < len(object_text):
        while index < len(object_text) and object_text[index] in " \t\r\n,":
            index += 1
        if index >= len(object_text) or object_text[index] == "}":
            return None
        try:
            key, key_end = decoder.raw_decode(object_text[index:])
        except json.JSONDecodeError:
            return None
        if not isinstance(key, str):
            return None
        index += key_end
        while index < len(object_text) and object_text[index].isspace():
            index += 1
        if index >= len(object_text) or object_text[index] != ":":
            return None
        index += 1
        while index < len(object_text) and object_text[index].isspace():
            index += 1
        value_start = index
        try:
            value, value_end = decoder.raw_decode(object_text[value_start:])
        except json.JSONDecodeError:
            return None
        if key == wanted_key:
            if not isinstance(value, str) or object_text[value_start] != '"':
                return None
            # JSONDecoder's consumed length includes both quotation marks.
            return value_start + 1, value_start + value_end - 1
        index = value_start + value_end
    return None


def answer_value_span(raw_output: Any) -> tuple[int, int]:
    """Locate the final decodable object's non-empty ``answer`` string value."""
    if not isinstance(raw_output, str):
        raise ValueError("Model output is not a string")
    parsed = extract_qa_output(raw_output)
    if not parsed.answer_text:
        raise ValueError(f"Model output has no parseable answer ({parsed.parse_status})")
    candidates = _decoded_object_candidates(raw_output)
    if not candidates:
        raise ValueError("Could not locate the decoded answer object")
    object_start, object_end, payload = candidates[-1]
    if str(payload["answer"]).strip() != parsed.answer_text:
        raise ValueError("Located answer does not match the frozen extractor")
    relative = _top_level_string_value_span(
        raw_output[object_start:object_end], "answer"
    )
    if relative is None:
        raise ValueError("Could not locate the top-level answer string span")
    start, end = object_start + relative[0], object_start + relative[1]
    if start >= end:
        raise ValueError("Parsed answer string is empty")
    return start, end


def _candidate_token_ids(token_topk: Any) -> set[int]:
    token_topk = _cell_to_list(token_topk)
    if not isinstance(token_topk, list):
        return set()
    if token_topk and isinstance(token_topk[0], list):
        token_topk = token_topk[0]
    output: set[int] = set()
    for candidate in token_topk:
        if not isinstance(candidate, Mapping):
            continue
        value = candidate.get("token_id", candidate.get("id"))
        if value is not None:
            output.add(int(value))
    return output


def _overlapping_token_indices(
    offsets: Iterable[Sequence[int]], start: int, end: int
) -> list[int]:
    return [
        index
        for index, (token_start, token_end) in enumerate(offsets)
        if int(token_end) > start and int(token_start) < end
    ]


def slice_answer_topk_logits(
    raw_output: str,
    generation_topk: Any,
    tokenizer: Any,
    *,
    maximum_shift: int = 32,
) -> tuple[list[Any], AnswerLogitAlignment]:
    """Return generation top-k rows aligned to tokens overlapping ``answer``."""
    span_start, span_end = answer_value_span(raw_output)
    encoded = tokenizer(
        raw_output,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    token_ids = [int(value) for value in encoded["input_ids"]]
    offsets = encoded["offset_mapping"]
    answer_indices = _overlapping_token_indices(offsets, span_start, span_end)
    if not answer_indices:
        raise ValueError("Tokenizer produced no token overlapping the answer span")

    sequence = _cell_to_list(generation_topk)
    if not isinstance(sequence, list) or not sequence:
        raise ValueError("Stored generation top-k sequence is empty")
    candidate_ids = [_candidate_token_ids(item) for item in sequence]

    shifts = range(-maximum_shift, maximum_shift + 1)
    scored: list[tuple[int, int, int, int, int]] = []
    for shift in shifts:
        valid_full = [
            index for index in range(len(token_ids))
            if 0 <= index + shift < len(sequence)
        ]
        valid_answer = [
            index for index in answer_indices
            if 0 <= index + shift < len(sequence)
        ]
        if len(valid_answer) != len(answer_indices):
            continue
        full_hits = sum(
            token_ids[index] in candidate_ids[index + shift] for index in valid_full
        )
        answer_hits = sum(
            token_ids[index] in candidate_ids[index + shift] for index in valid_answer
        )
        scored.append((answer_hits, full_hits, -abs(shift), -shift, shift))
    if not scored:
        raise ValueError("No constant token alignment keeps the complete answer in range")

    # Prefer an answer-anchored shift only when at least 80% of its tokens are
    # observed in top-k. With weaker coverage, a single coincidental answer-token
    # match can be misleading, so the complete response becomes the primary anchor.
    best_answer_hits = max(item[0] for item in scored)
    if best_answer_hits / len(answer_indices) >= 0.8:
        answer_hits, full_hits, _distance, _direction, shift = max(scored)
    else:
        answer_hits, full_hits, _distance, _direction, shift = max(
            scored,
            key=lambda item: (item[1], item[0], item[2], item[3]),
        )
    answer_positions = [index + shift for index in answer_indices]
    sliced = [sequence[position] for position in answer_positions]
    valid_full_count = sum(
        0 <= index + shift < len(sequence) for index in range(len(token_ids))
    )
    diagnostics = AnswerLogitAlignment(
        shift=shift,
        answer_token_count=len(answer_indices),
        answer_topk_hits=answer_hits,
        answer_topk_hit_rate=answer_hits / len(answer_indices),
        full_token_count=valid_full_count,
        full_topk_hits=full_hits,
        full_topk_hit_rate=(full_hits / valid_full_count if valid_full_count else 0.0),
    )
    return sliced, diagnostics


def slice_answer_logits_frame(
    raw_outputs: Sequence[str], logits_df: pl.DataFrame, tokenizer: Any
) -> tuple[pl.DataFrame, list[dict[str, int | float]]]:
    if logits_df.height != len(raw_outputs):
        raise ValueError("Result/logit row mismatch")
    column = logits_df.get_column("gen_topk_logits_0")
    sliced: list[list[Any]] = []
    diagnostics: list[dict[str, int | float]] = []
    for raw_output, generation_topk in zip(raw_outputs, column):
        answer_logits, alignment = slice_answer_topk_logits(
            raw_output, generation_topk, tokenizer
        )
        sliced.append(answer_logits)
        diagnostics.append(alignment.to_dict())
    return pl.DataFrame({"gen_topk_logits_0": sliced}), diagnostics
