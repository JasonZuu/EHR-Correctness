"""Dataset-independent QA extraction and text normalisation for answer-only scoring."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
import unicodedata
from typing import Any, Mapping, Tuple


@dataclass(frozen=True)
class ParsedAnswer:
    """Extracted response fields and parsing status, without task-specific labels."""

    answer_text: str
    reasoning_text: str
    parse_status: str


def normalize_clinical_text(value: Any) -> str:
    text = unicodedata.normalize("NFKD", "" if value is None else str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _strict_json_object(raw_output: Any) -> Tuple[dict | None, str]:
    if not isinstance(raw_output, str) or not raw_output.strip():
        return None, "empty_output"
    try:
        value = json.loads(raw_output.strip())
    except (json.JSONDecodeError, TypeError):
        return None, "json_failed"
    if not isinstance(value, dict):
        return None, "schema_invalid"
    return value, "ok"


def extract_qa_output(raw_output: Any) -> ParsedAnswer:
    """Extract answer and reasoning strings, recovering the final valid JSON object if needed."""
    payload, status = _strict_json_object(raw_output)
    if payload is None and isinstance(raw_output, str):
        # Some inference backends preserve a short preamble or Markdown code
        # fence around the requested JSON object. Recover the last decodable
        # object containing a string ``answer`` field. Choosing the last object
        # is deterministic and follows the prompt instruction that the final
        # content is the answer object.
        decoder = json.JSONDecoder()
        recovered: list[Mapping[str, Any]] = []
        for match in re.finditer(r"\{", raw_output):
            try:
                candidate, _ = decoder.raw_decode(raw_output[match.start():])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, Mapping) and isinstance(candidate.get("answer"), str):
                recovered.append(candidate)
        if recovered:
            payload = recovered[-1]
            status = "recovered_json"
    if payload is None:
        return ParsedAnswer("", "", status)
    answer = payload.get("answer")
    reasoning = payload.get("reasoning", "")
    if not isinstance(reasoning, str):
        reasoning = str(reasoning)
    if not isinstance(answer, str):
        return ParsedAnswer("", reasoning, "schema_invalid")
    answer = answer.strip()
    if not answer:
        return ParsedAnswer("", reasoning, "empty_answer")
    return ParsedAnswer(answer, reasoning, status)
