#!/usr/bin/env python
"""Run vLLM inference on EHR QA Parquet files and store inference artefacts.

The output schema follows the inference contract used by core/parquet_io.py:

    {dataset}_{max_input_len}_{model_tag}_{pe_method}_nres-{N}_set-{split}.parquet
    {dataset}_{max_input_len}_{model_tag}_{pe_method}_nres-{N}_logits_set-{split}.parquet

This script intentionally logs only counts and paths, never raw EHR row content.
"""

from __future__ import annotations

# Retain text/image inference and raw top-k logit export; paths are relative to the release directory.

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from PIL import Image

# Make the release root importable when invoked from another directory.
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams


DEFAULT_INSTRUCT_PROMPT = (
    '\n\nReturn only the JSON answer object in the exact format '
    '{"answer": ["A", "C"]}. Use option letters only. '
    'Do not include explanations, markdown, or extra text.'
)

DEFAULT_QA_JSON_INSTRUCT_PROMPT = (
    '\n\nReturn one valid JSON object only, with exactly these keys: '
    '{"reasoning": "...", "answer": "..."}. '
    'The reasoning value must be brief, at most two concise sentences, and should '
    'summarize only the strongest clinical evidence. '
    'The answer value must contain the final free-text answer, not option letters, '
    'unless the question explicitly asks for option letters. '
    'Do not include markdown fences, XML tags, or any text outside the JSON object.'
)

QWEN_QA_JSON_INSTRUCT_PROMPT = (
    '\n\nOutput one valid JSON object only: {"reasoning": "...", "answer": "..."}. '
    'Use non-thinking mode. Put a brief clinical rationale in reasoning, at most two '
    'sentences, and put the final free-text answer in answer. Do not use option '
    'letters unless the question explicitly asks for option letters. Do not include '
    'markdown fences or any text before or after the JSON object.'
)

GEMMA_QA_JSON_INSTRUCT_PROMPT = (
    '\n\nReturn a single JSON object with exactly two string fields: '
    '{"reasoning": "...", "answer": "..."}. '
    'Keep reasoning to at most two concise clinical-evidence sentences. '
    'Use answer for the final free-text answer. No markdown, no code fences, '
    'and no text outside the JSON object.'
)

MEDGEMMA_QA_JSON_INSTRUCT_PROMPT = (
    '\n\nYou must answer using only one JSON object matching this schema: '
    '{"reasoning": "short clinical rationale", "answer": "final answer"}. '
    'The reasoning string must be at most two concise sentences. '
    'The answer string must be the final free-text answer. '
    'Do not emit thought text, hidden reasoning markers, markdown fences, XML tags, '
    'or any text outside the JSON object.'
)

QA_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "maxLength": 1200},
        "answer": {"type": "string", "maxLength": 400},
    },
    "required": ["reasoning", "answer"],
    "additionalProperties": False,
}

FINAL_ANSWER_PREFIX = "Final answer: "


def extract_json_object(text: str) -> Dict[str, Any]:
    """Extract a JSON object, tolerating markdown fences and surrounding text."""
    raw = text.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    try:
        value = json.loads(raw)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for index, char in enumerate(raw):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(raw[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("No JSON object found in generated text")


def is_qa_json_object(value: Mapping[str, Any]) -> bool:
    return (
        set(value.keys()) == {"reasoning", "answer"}
        and isinstance(value.get("reasoning"), str)
        and isinstance(value.get("answer"), str)
    )


def normalise_qa_json_text(text: str) -> str:
    """Return canonical QA JSON text when possible; otherwise return original text."""
    try:
        obj = extract_json_object(text)
    except ValueError:
        return text
    if not is_qa_json_object(obj):
        return text
    return json.dumps(
        {"reasoning": obj["reasoning"], "answer": obj["answer"]},
        ensure_ascii=False,
    )


def _turn_data_dict_to_str(
    data_dict: Any,
    max_data_tokens_length: int,
    tokenizer: Any,
    data_prefix: str = "## Data\n",
) -> str:
    """Convert EHR event data into a truncated text block.

    Truncation is implemented entirely here without importing an external preprocessing project or datasets.
    """
    if isinstance(data_dict, dict):
        data_dict = dict(data_dict)
        static_sentences = data_dict.pop("Static", [])
        static_sentence = "".join(static_sentences) if static_sentences else ""
        static_tokens = (
            tokenizer.encode(static_sentence, add_special_tokens=False)
            if static_sentence
            else []
        )
        data_prefix_tokens = tokenizer.encode(data_prefix, add_special_tokens=False)
        max_data_tokens_length -= len(static_tokens) + len(data_prefix_tokens)

        sentences: List[str] = []
        tokens: List[int] = []
        for _, str_events in reversed(data_dict.items()):
            if not str_events:
                continue
            if isinstance(str_events, str):
                str_events = [str_events]
            time_sentence = "".join(str_events)
            time_tokens = tokenizer.encode(time_sentence, add_special_tokens=False)
            if len(tokens) + len(time_tokens) > max_data_tokens_length:
                break
            tokens = time_tokens + tokens
            sentences = list(str_events) + sentences
        return "".join([data_prefix, static_sentence] + sentences)

    if isinstance(data_dict, str):
        data_prefix_tokens = tokenizer.encode(data_prefix, add_special_tokens=False)
        max_data_tokens_length -= len(data_prefix_tokens)
        data_tokens = tokenizer.encode(data_dict, add_special_tokens=False)
        if len(data_tokens) > max_data_tokens_length:
            data_tokens = data_tokens[-max_data_tokens_length:]
            return data_prefix + tokenizer.decode(data_tokens)
        return data_prefix + data_dict

    return data_prefix + str(data_dict)



def _qa_json_family(model_tag: str) -> str:
    normalized = model_tag.lower()
    if "medgemma" in normalized:
        return "medgemma"
    if "gemma" in normalized:
        return "gemma"
    if normalized.startswith("qwen"):
        return "qwen"
    return "generic"


def _qa_json_instruct_prompt(model_tag: str) -> str:
    family = _qa_json_family(model_tag)
    if family == "qwen":
        return QWEN_QA_JSON_INSTRUCT_PROMPT
    if family == "gemma":
        return GEMMA_QA_JSON_INSTRUCT_PROMPT
    if family == "medgemma":
        return MEDGEMMA_QA_JSON_INSTRUCT_PROMPT
    return DEFAULT_QA_JSON_INSTRUCT_PROMPT


def _qa_json_uses_guided_schema(model_tag: str, strategy: str) -> bool:
    if strategy == "guided":
        return True
    if strategy == "prompt":
        return False
    if strategy == "auto":
        return True
    raise ValueError(f"Unknown QA JSON strategy: {strategy}")


def _parse_csv(raw: str) -> Tuple[str, ...]:
    values = tuple(item.strip() for item in raw.split(",") if item.strip())
    if not values:
        raise ValueError("Expected at least one comma-separated value")
    return values


def _parse_split_alias(raw: str) -> Dict[str, str]:
    aliases: Dict[str, str] = {}
    if not raw.strip():
        return aliases
    for item in _parse_csv(raw):
        if "=" not in item:
            raise ValueError(f"Invalid split alias {item!r}; expected source=target")
        source, target = item.split("=", 1)
        source = source.strip()
        target = target.strip()
        if not source or not target:
            raise ValueError(f"Invalid split alias {item!r}; expected source=target")
        aliases[source] = target
    return aliases


def _model_tag(model_path: str) -> str:
    return Path(model_path).name.split("--")[-1]


def _max_input_tokens(max_input_len: str) -> int:
    value = max_input_len.strip().lower()
    if value.endswith("k"):
        return int(float(value[:-1]) * 1024)
    return int(value)


def _chat_template_kwargs(model_tag: str, disable_thinking: bool) -> Dict[str, Any]:
    if not disable_thinking:
        return {}
    return {"enable_thinking": False}


def _assistant_prefill(model_tag: str, disable_thinking: bool) -> str:
    if not disable_thinking:
        return ""
    return FINAL_ANSWER_PREFIX


def _append_assistant_prefill(prompt_text: str, prefill: str) -> str:
    if not prefill:
        return prompt_text
    return prompt_text + prefill


def _sampling_stop_strings(model_tag: str, disable_thinking: bool) -> List[str]:
    stops: List[str] = []
    normalized = model_tag.lower()
    if disable_thinking and normalized.startswith("qwen"):
        stops.append("</think>")
    if normalized.startswith("qwen"):
        stops.append("<|im_end|>")
    elif "gemma" in normalized:
        stops.extend(["<turn|>", "<end_of_turn>"])
    return stops


def _apply_chat_template(
    tokenizer: Any,
    messages: List[Mapping[str, str]],
    *,
    tokenize: bool,
    add_generation_prompt: bool,
    template_kwargs: Mapping[str, Any],
) -> Any:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            **dict(template_kwargs),
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
        )


def _chat_tokens(
    tokenizer: Any,
    messages: List[Mapping[str, str]],
    template_kwargs: Mapping[str, Any],
) -> List[int]:
    return _apply_chat_template(
        tokenizer,
        messages,
        tokenize=True,
        add_generation_prompt=True,
        template_kwargs=template_kwargs,
    )


def _build_prompt(
    row: Mapping[str, Any],
    tokenizer: Any,
    max_input_tokens: int,
    instruct_prompt: str,
    sys_prompt: str | None,
    template_kwargs: Mapping[str, Any],
    assistant_prefill: str = "",
) -> List[Mapping[str, str]]:
    question = str(row["question"])
    nodata_messages: List[Mapping[str, str]] = [
        {"role": "user", "content": question + instruct_prompt}
    ]
    if sys_prompt:
        nodata_messages = [{"role": "system", "content": sys_prompt}] + nodata_messages
    nodata_prompt = _append_assistant_prefill(
        _prompt_text(tokenizer, nodata_messages, template_kwargs),
        assistant_prefill,
    )
    max_data_tokens = max_input_tokens - len(
        tokenizer(nodata_prompt, add_special_tokens=False)["input_ids"]
    )
    if max_data_tokens < 1:
        max_data_tokens = 1

    data_payload = row["data"]
    try:
        data_dict = json.loads(data_payload) if isinstance(data_payload, str) else data_payload
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid JSON in EHR data column") from exc

    # Per-event token counts are approximate after event strings are concatenated
    # and wrapped in a model-specific chat template. Re-render and count the final
    # prompt, reducing only the event-data budget until the actual model input
    # (including assistant prefill) is within the requested limit.
    data_token_budget = max_data_tokens
    for _ in range(64):
        data_str = _turn_data_dict_to_str(data_dict, data_token_budget, tokenizer)
        user_content = f"{data_str}\n\nQuestion: {question}{instruct_prompt}"
        messages: List[Mapping[str, str]] = [{"role": "user", "content": user_content}]
        if sys_prompt:
            messages = [{"role": "system", "content": sys_prompt}] + messages
        rendered = _append_assistant_prefill(
            _prompt_text(tokenizer, messages, template_kwargs),
            assistant_prefill,
        )
        actual_tokens = len(
            tokenizer(rendered, add_special_tokens=False)["input_ids"]
        )
        if actual_tokens <= max_input_tokens:
            return messages
        overage = actual_tokens - max_input_tokens
        next_budget = max(1, data_token_budget - max(1, overage))
        if next_budget == data_token_budget:
            break
        data_token_budget = next_budget
    raise ValueError(
        "Unable to fit text-only prompt within input budget while retaining the question: "
        f"budget={max_input_tokens}"
    )


def _prompt_text(
    tokenizer: Any,
    messages: List[Mapping[str, str]],
    template_kwargs: Mapping[str, Any],
) -> str:
    return _apply_chat_template(
        tokenizer,
        messages,
        tokenize=False,
        add_generation_prompt=True,
        template_kwargs=template_kwargs,
    )


def _logprob_value(item: Any) -> float | None:
    if item is None:
        return None
    if hasattr(item, "logprob"):
        value = item.logprob
    elif isinstance(item, Mapping):
        value = item.get("logprob", item.get("logit"))
    else:
        value = None
    if value is None:
        return None
    return float(value)


def _token_topn(logprob_dict: Mapping[int, Any] | None, topn: int) -> List[Dict[str, Any]]:
    if not logprob_dict:
        return []
    entries: List[Dict[str, Any]] = []
    for token_id, payload in logprob_dict.items():
        value = _logprob_value(payload)
        if value is None:
            continue
        entries.append({"token_id": int(token_id), "logit": value})
    entries.sort(key=lambda item: item["logit"], reverse=True)
    return entries[:topn]


def _completion_logits(output: Any, topn: int) -> List[List[Dict[str, Any]]]:
    if output.logprobs is None:
        return []
    return [_token_topn(token_logprobs, topn) for token_logprobs in output.logprobs]


def _normalise_label(value: Any) -> Any:
    if value is None:
        return []
    if hasattr(value, "to_list"):
        value = value.to_list()
    if isinstance(value, tuple):
        return list(value)
    return value


def _load_split(path: Path, *, multimodal: bool) -> pl.DataFrame:
    if multimodal:
        if not path.is_dir():
            raise FileNotFoundError(f"Missing multimodal split directory: {path}")
        part_paths = sorted(path.glob("*.parquet"))
        if not part_paths:
            raise FileNotFoundError(f"No parquet parts found in multimodal split: {path}")
        return pl.read_parquet(
            part_paths,
            columns=["question", "prompt", "label", "image_paths"],
        )
    if not path.exists():
        raise FileNotFoundError(f"Missing split parquet: {path}")
    return pl.read_parquet(path, columns=["task_id", "question", "data", "label"])


def _evenly_spaced_indices(total: int, limit: int) -> List[int]:
    if total < 1:
        return []
    if limit < 1:
        raise ValueError("--max_images_per_sample must be positive")
    if total <= limit:
        return list(range(total))
    if limit == 1:
        return [total - 1]
    return [round(index * (total - 1) / (limit - 1)) for index in range(limit)]


def _selected_image_paths(
    image_paths: Sequence[Any],
    image_root: Path,
    limit: int,
) -> List[Tuple[int, Path]]:
    paths = [Path(str(value)) for value in image_paths]
    start = max(0, len(paths) - limit)
    return [
        (index, image_root / paths[index])
        for index in range(start, len(paths))
    ]


def _resolve_images(
    image_paths: Sequence[Any],
    image_root: Path,
    limit: int,
) -> List[Tuple[int, Path]]:
    selected = _selected_image_paths(image_paths, image_root=image_root, limit=limit)
    missing_paths = [path for _, path in selected if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(f"Missing MCMED ECG image: {missing_paths[0]}")
    return selected


def _load_images(
    image_paths: Sequence[Any],
    image_root: Path,
    limit: int,
) -> Tuple[List[int], List[Image.Image]]:
    resolved = _resolve_images(image_paths, image_root=image_root, limit=limit)
    indices: List[int] = []
    images: List[Image.Image] = []
    for index, image_path in resolved:
        with Image.open(image_path) as image:
            indices.append(index)
            images.append(image.convert("RGB"))
    return indices, images


def _preflight_multimodal_rows(
    rows: Sequence[Mapping[str, Any]],
    image_root: Path,
    limit: int,
) -> Tuple[List[Mapping[str, Any]], int, int]:
    retained: List[Mapping[str, Any]] = []
    skipped_rows = 0
    missing_images = 0
    for row in rows:
        image_paths = row["image_paths"]
        selected = _selected_image_paths(
            image_paths,
            image_root=image_root,
            limit=limit,
        )
        missing_count = sum(1 for _, path in selected if not path.is_file())
        if missing_count:
            skipped_rows += 1
            missing_images += missing_count
        else:
            retained.append(row)
    return retained, skipped_rows, missing_images


def _multimodal_visual_tokens_per_image(model_tag: str) -> int:
    normalized = model_tag.lower()
    if normalized.startswith("qwen"):
        return 144
    if "medgemma" in normalized:
        return 256
    if "gemma" in normalized:
        return 280
    raise ValueError(f"Unsupported multimodal model family for token budgeting: {model_tag}")


def _multimodal_prompt_parts(prompt: str) -> Tuple[List[str], str]:
    suffix_start = prompt.find("\nQuestion:")
    if suffix_start < 0:
        raise ValueError("MCMED prompt has no Question suffix")
    return prompt[:suffix_start].splitlines(keepends=True), prompt[suffix_start:]


def _retain_last_image_markers(prompt: str, image_count: int) -> str:
    parts = prompt.split("<image>")
    total = len(parts) - 1
    if total < image_count:
        raise ValueError(
            "MCMED prompt has fewer image markers than selected images: "
            f"tokens={total} images={image_count}"
        )
    remove_count = total - image_count
    if remove_count == 0:
        return prompt
    output = parts[0]
    for index in range(total):
        if index >= remove_count:
            output += "<image>"
        output += parts[index + 1]
    return output


def _build_multimodal_messages(
    prompt: str,
    image_count: int,
    sys_prompt: str | None,
    instruct_prompt: str,
) -> List[Mapping[str, Any]]:
    prompt = prompt + instruct_prompt
    image_token_count = prompt.count("<image>")
    if image_token_count != image_count:
        raise ValueError(
            "MCMED truncated prompt/image mismatch: "
            f"tokens={image_token_count} images={image_count}"
        )
    content: List[Mapping[str, str]] = []
    text_parts = prompt.split("<image>")
    for part_index, text in enumerate(text_parts):
        if text:
            content.append({"type": "text", "text": text})
        if part_index < len(text_parts) - 1:
            content.append({"type": "image"})
    messages: List[Mapping[str, Any]] = [{"role": "user", "content": content}]
    if sys_prompt:
        messages = [{"role": "system", "content": sys_prompt}] + messages
    return messages


def _multimodal_input_tokens(
    tokenizer: Any,
    messages: List[Mapping[str, Any]],
    template_kwargs: Mapping[str, Any],
    assistant_prefill: str,
    visual_tokens_per_image: int,
    image_count: int,
) -> int:
    prompt_text = _append_assistant_prefill(
        _prompt_text(tokenizer, messages, template_kwargs),
        assistant_prefill,
    )
    text_tokens = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    return text_tokens + visual_tokens_per_image * image_count


def _truncate_multimodal_prompt(
    prompt: str,
    image_count: int,
    tokenizer: Any,
    sys_prompt: str | None,
    instruct_prompt: str,
    template_kwargs: Mapping[str, Any],
    assistant_prefill: str,
    visual_tokens_per_image: int,
    max_input_tokens: int,
) -> Tuple[str, int, int]:
    prompt = _retain_last_image_markers(prompt, image_count)
    event_lines, suffix = _multimodal_prompt_parts(prompt)
    protected_line_indices = {
        index for index, line in enumerate(event_lines) if "<image>" in line
    }
    if not protected_line_indices:
        raise ValueError("MCMED prompt has no retained image markers")
    unprotected_line_indices = [
        index for index in range(len(event_lines)) if index not in protected_line_indices
    ]

    def candidate(
        kept_unprotected_indices: set[int],
        partial_index: int | None = None,
        partial_text: str = "",
    ) -> Tuple[str, int]:
        selected_lines: List[str] = []
        for index, line in enumerate(event_lines):
            if index in protected_line_indices or index in kept_unprotected_indices:
                selected_lines.append(line)
            elif index == partial_index and partial_text:
                selected_lines.append(partial_text)
        value = "".join(selected_lines) + suffix
        messages = _build_multimodal_messages(
            value,
            image_count=image_count,
            sys_prompt=sys_prompt,
            instruct_prompt=instruct_prompt,
        )
        return value, _multimodal_input_tokens(
            tokenizer,
            messages,
            template_kwargs,
            assistant_prefill,
            visual_tokens_per_image,
            image_count,
        )

    _, fixed_tokens = candidate(set())
    if fixed_tokens > max_input_tokens:
        raise ValueError(
            "MCMED selected images plus question exceed multimodal input budget: "
            f"tokens={fixed_tokens} budget={max_input_tokens} images={image_count}"
        )
    full, full_tokens = candidate(set(unprotected_line_indices))
    if full_tokens <= max_input_tokens:
        return full, full_tokens, 0

    # Keep the latest complete non-image event lines. Image-bearing lines are
    # protected independently so that a large block of later text cannot force
    # the selected images out of the prompt.
    low, high = 0, len(unprotected_line_indices)
    while low < high:
        middle = (low + high + 1) // 2
        kept = set(unprotected_line_indices[-middle:]) if middle else set()
        _, tokens = candidate(kept)
        if tokens <= max_input_tokens:
            low = middle
        else:
            high = middle - 1

    kept_count = low
    kept_indices = (
        set(unprotected_line_indices[-kept_count:]) if kept_count else set()
    )
    partial_index: int | None = None
    partial_text = ""
    if kept_count < len(unprotected_line_indices):
        partial_index = unprotected_line_indices[-kept_count - 1]
        boundary_tokens = tokenizer.encode(
            event_lines[partial_index],
            add_special_tokens=False,
        )
        token_low, token_high = 0, len(boundary_tokens)
        while token_low < token_high:
            token_middle = (token_low + token_high + 1) // 2
            decoded_tail = tokenizer.decode(
                boundary_tokens[-token_middle:],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            _, tokens = candidate(
                kept_indices,
                partial_index=partial_index,
                partial_text=decoded_tail,
            )
            if tokens <= max_input_tokens:
                token_low = token_middle
            else:
                token_high = token_middle - 1
        if token_low:
            partial_text = tokenizer.decode(
                boundary_tokens[-token_low:],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        else:
            partial_index = None

    truncated, tokens = candidate(
        kept_indices,
        partial_index=partial_index,
        partial_text=partial_text,
    )
    kept_complete_lines = len(protected_line_indices) + len(kept_indices)
    kept_partial_lines = int(partial_index is not None)
    dropped_lines = len(event_lines) - kept_complete_lines - kept_partial_lines
    return truncated, tokens, dropped_lines


def _output_paths(
    out_dir: Path,
    dataset_name: str,
    model_tag: str,
    max_input_len: str,
    pe_method: str,
    n_responses: int,
    split_name: str,
    shard_index: int | None = None,
    num_shards: int | None = None,
) -> tuple[Path, Path]:
    prefix = f"{dataset_name}_{max_input_len}_{model_tag}_{pe_method}_nres-{n_responses}"
    shard_suffix = ""
    if shard_index is not None and num_shards is not None:
        shard_suffix = f"-{shard_index + 1:04d}-of-{num_shards:04d}"
    result_path = out_dir / f"{prefix}_set-{split_name}{shard_suffix}.parquet"
    logits_path = out_dir / f"{prefix}_logits_set-{split_name}{shard_suffix}.parquet"
    return result_path, logits_path


def _completed_output_shard(
    result_path: Path,
    logits_path: Path,
    expected_rows: int,
) -> bool:
    for path in (result_path, logits_path):
        if not path.is_file() or path.stat().st_size == 0:
            return False
        try:
            row_count = int(pl.scan_parquet(path).select(pl.len()).collect().item())
        except Exception as exc:
            print(f"[infer] Resume check rejected {path}: {exc}", flush=True)
            return False
        if row_count != expected_rows:
            print(
                f"[infer] Resume check rejected {path}: rows={row_count} "
                f"expected={expected_rows}",
                flush=True,
            )
            return False
    return True


def _write_outputs(
    out_dir: Path,
    dataset_name: str,
    model_tag: str,
    max_input_len: str,
    pe_method: str,
    n_responses: int,
    split_name: str,
    stored_prompts: Sequence[List[Mapping[str, str]]],
    labels: Sequence[Any],
    request_outputs: Sequence[Any],
    topn: int,
    shard_index: int | None = None,
    num_shards: int | None = None,
    qa_json_output: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path, logits_path = _output_paths(
        out_dir,
        dataset_name,
        model_tag,
        max_input_len,
        pe_method,
        n_responses,
        split_name,
        shard_index,
        num_shards,
    )

    result_cols: Dict[str, Any] = {
        "prompt": list(stored_prompts),
        "label": [_normalise_label(value) for value in labels],
    }
    logits_cols: Dict[str, Any] = {}
    for response_idx in range(n_responses):
        answers: List[str] = []
        logits: List[List[List[Dict[str, Any]]]] = []
        for request_output in request_outputs:
            completions = sorted(request_output.outputs, key=lambda item: item.index)
            if response_idx < len(completions):
                completion = completions[response_idx]
                answer_text = str(completion.text)
                if qa_json_output:
                    answer_text = normalise_qa_json_text(answer_text)
                answers.append(answer_text)
                logits.append(_completion_logits(completion, topn))
            else:
                answers.append("")
                logits.append([])
        result_cols[f"answer_{response_idx}"] = answers
        logits_cols[f"gen_topk_logits_{response_idx}"] = logits

    pl.DataFrame(result_cols).write_parquet(result_path)
    pl.DataFrame(logits_cols).write_parquet(logits_path)
    print(
        f"[infer] Wrote split={split_name} rows={len(stored_prompts)} "
        f"results={result_path} logits={logits_path}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate vLLM EHR inference artefacts.")
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--dataset_name", default="mimiciv_icu_phenotyping")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", default="inference")
    parser.add_argument("--splits", default="tuning,held_out")
    parser.add_argument("--split_alias", default="tuning=val,held_out=test")
    parser.add_argument("--max_input_len", default="32k")
    parser.add_argument("--pe_method", default="raw")
    parser.add_argument("--n_responses", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--topn", type=int, default=20)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=0)
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument(
        "--qa_json_output",
        action="store_true",
        help="Use the QA free-text JSON schema prompt and cap generation at 2048 tokens.",
    )
    parser.add_argument(
        "--qa_json_strategy",
        choices=("auto", "prompt", "guided"),
        default="auto",
        help=(
            "Structured-output strategy for --qa_json_output: auto and guided use "
            "vLLM JSON-schema decoding for every model family; prompt disables "
            "decoder-level constraints."
        ),
    )
    parser.add_argument(
        "--guided_json_schema",
        action="store_true",
        help="Deprecated alias for --qa_json_strategy guided.",
    )
    parser.add_argument("--disable_thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tensor_parallel_size", type=int, default=2)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.93)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--trust_remote_code", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--shard_size", type=int, default=128)
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Skip a shard only when both its result and logits Parquet files are "
            "readable and contain the expected number of rows."
        ),
    )
    parser.add_argument("--multimodal", action="store_true")
    parser.add_argument("--image_root", default=None)
    parser.add_argument("--max_images_per_sample", type=int, default=16)
    parser.add_argument("--multimodal_max_input_tokens", type=int, default=62000)
    parser.add_argument("--instruct_prompt", default=DEFAULT_INSTRUCT_PROMPT)
    parser.add_argument(
        "--assistant_prefill",
        default=None,
        help="Optional text appended after the assistant generation prompt. "
        "Defaults to the script's no-thinking final-answer prefix; pass an "
        "empty string to allow free-form non-thinking reasoning before the answer.",
    )
    parser.add_argument("--sys_prompt", default=None)
    args = parser.parse_args()
    if args.guided_json_schema:
        args.qa_json_strategy = "guided"
    if args.qa_json_output:
        args.max_tokens = min(args.max_tokens, 2048)
        if args.assistant_prefill is None:
            args.assistant_prefill = ""
    if args.multimodal:
        args.max_tokens = min(args.max_tokens, 2048)
    return args


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.is_absolute():
        dataset_dir = PROJECT_ROOT / dataset_dir
    output_root = Path(args.output_dir)
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    output_dir = output_root / args.dataset_name
    max_tokens_input = _max_input_tokens(args.max_input_len)
    if args.multimodal:
        if args.multimodal_max_input_tokens < 1:
            raise ValueError("--multimodal_max_input_tokens must be positive")
        if args.multimodal_max_input_tokens + args.max_tokens > 65536:
            raise ValueError(
                "--multimodal_max_input_tokens plus --max_tokens must not exceed 65536"
            )
        if args.max_images_per_sample < 1:
            raise ValueError("--max_images_per_sample must be positive")
        if not args.image_root:
            raise ValueError("--image_root is required with --multimodal")
        image_root = Path(args.image_root)
        if not image_root.is_absolute():
            image_root = PROJECT_ROOT / image_root
        if not image_root.is_dir():
            raise FileNotFoundError(f"Missing MCMED image root: {image_root}")
    else:
        image_root = None
    model_tag = _model_tag(args.model_path)
    if args.qa_json_output and args.instruct_prompt == DEFAULT_INSTRUCT_PROMPT:
        args.instruct_prompt = _qa_json_instruct_prompt(model_tag)
    qa_json_guided_schema = (
        _qa_json_uses_guided_schema(model_tag, args.qa_json_strategy)
        if args.qa_json_output
        else False
    )

    split_alias = _parse_split_alias(args.split_alias)
    splits = _parse_csv(args.splits)
    prepared_splits: Dict[str, List[Mapping[str, Any]]] = {}
    if args.multimodal:
        assert image_root is not None
        for source_split in splits:
            target_split = split_alias.get(source_split, source_split)
            split_path = dataset_dir / source_split
            df = _load_split(split_path, multimodal=True)
            if args.max_samples is not None:
                df = df.head(args.max_samples)
            source_rows = df.to_dicts()
            rows, skipped_rows, missing_images = _preflight_multimodal_rows(
                source_rows,
                image_root=image_root,
                limit=args.max_images_per_sample,
            )
            prepared_splits[source_split] = rows
            print(
                f"[infer] Preflight split={source_split}->{target_split} "
                f"source_rows={len(source_rows)} retained_rows={len(rows)} "
                f"skipped_rows={skipped_rows} missing_selected_images={missing_images}",
                flush=True,
            )

    print("[infer] Starting EHR vLLM inference", flush=True)
    print(f"[infer] model_tag={model_tag}", flush=True)
    if args.qa_json_output:
        print(
            f"[infer] qa_json_output=True family={_qa_json_family(model_tag)} "
            f"strategy={args.qa_json_strategy} guided_schema={qa_json_guided_schema}",
            flush=True,
        )
    print(f"[infer] dataset_name={args.dataset_name}", flush=True)
    print(f"[infer] splits={','.join(splits)} aliases={split_alias}", flush=True)
    print(f"[infer] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}", flush=True)
    print(
        f"[infer] multimodal={args.multimodal} "
        f"max_images_per_sample={args.max_images_per_sample if args.multimodal else '<unset>'} "
        f"multimodal_max_input_tokens={args.multimodal_max_input_tokens if args.multimodal else '<unset>'}",
        flush=True,
    )
    print(
        f"[infer] n_responses={args.n_responses} temperature={args.temperature} "
        f"topn={args.topn} max_tokens={args.max_tokens} "
        f"disable_thinking={args.disable_thinking} "
        f"gpu_memory_utilization={args.gpu_memory_utilization} "
        f"tensor_parallel_size={args.tensor_parallel_size}",
        flush=True,
    )

    if args.multimodal and not any(prepared_splits.values()):
        print("[infer] No multimodal rows with available images; complete", flush=True)
        return

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
    )
    template_kwargs = _chat_template_kwargs(model_tag, args.disable_thinking)
    assistant_prefill = (
        _assistant_prefill(model_tag, args.disable_thinking)
        if args.assistant_prefill is None
        else args.assistant_prefill
    )
    print(f"[infer] chat_template_kwargs={template_kwargs}", flush=True)
    print(
        f"[infer] assistant_prefill={'<enabled>' if assistant_prefill else '<unset>'}",
        flush=True,
    )
    llm_kwargs: Dict[str, Any] = {
        "model": args.model_path,
        "tensor_parallel_size": args.tensor_parallel_size,
        "dtype": args.dtype,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "trust_remote_code": args.trust_remote_code,
        "seed": args.seed,
        "logprobs_mode": "raw_logits",
        "limit_mm_per_prompt": {"image": args.max_images_per_sample}
        if args.multimodal
        else None,
    }
    if args.multimodal:
        llm_kwargs["max_model_len"] = 65536
    llm = LLM(**llm_kwargs)
    sampling_params_kwargs: Dict[str, Any] = {
        "n": args.n_responses,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "logprobs": args.topn,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
    }
    if qa_json_guided_schema:
        sampling_params_kwargs["structured_outputs"] = StructuredOutputsParams(
            json=QA_JSON_SCHEMA,
            disable_additional_properties=True,
        )
    stop_strings = _sampling_stop_strings(model_tag, args.disable_thinking)
    if stop_strings:
        sampling_params_kwargs["stop"] = stop_strings
    print(f"[infer] stop_strings={stop_strings if stop_strings else '<unset>'}", flush=True)
    sampling_params = SamplingParams(**sampling_params_kwargs)

    for source_split in splits:
        target_split = split_alias.get(source_split, source_split)
        if args.multimodal:
            rows = prepared_splits[source_split]
        else:
            split_path = dataset_dir / f"{source_split}.parquet"
            df = _load_split(split_path, multimodal=False)
            if args.max_samples is not None:
                df = df.head(args.max_samples)
            rows = df.to_dicts()
        print(
            f"[infer] Preparing split={source_split}->{target_split} rows={len(rows)}",
            flush=True,
        )
        if not rows:
            continue
        if args.shard_size < 1:
            raise ValueError("--shard_size must be positive")
        num_shards = (len(rows) + args.shard_size - 1) // args.shard_size
        for shard_index in range(num_shards):
            start = shard_index * args.shard_size
            end = min(start + args.shard_size, len(rows))
            shard_rows = rows[start:end]
            if args.resume:
                result_path, logits_path = _output_paths(
                    output_dir,
                    args.dataset_name,
                    model_tag,
                    args.max_input_len,
                    args.pe_method,
                    args.n_responses,
                    target_split,
                    shard_index,
                    num_shards,
                )
                if _completed_output_shard(
                    result_path,
                    logits_path,
                    expected_rows=len(shard_rows),
                ):
                    print(
                        f"[infer] Resume skipping complete split={target_split} "
                        f"shard={shard_index + 1}/{num_shards} rows={start}:{end}",
                        flush=True,
                    )
                    continue
            print(
                f"[infer] Generating split={target_split} shard={shard_index + 1}/{num_shards} "
                f"rows={start}:{end}",
                flush=True,
            )
            if args.multimodal:
                assert image_root is not None
                request_inputs: List[Dict[str, Any]] = []
                stored_prompts = []
                labels = []
                total_images = 0
                retained_images = 0
                total_input_tokens = 0
                truncated_rows = 0
                dropped_event_lines = 0
                for row in shard_rows:
                    image_paths = row["image_paths"]
                    total_images += len(image_paths)
                    image_indices, images = _load_images(
                        image_paths,
                        image_root=image_root,
                        limit=args.max_images_per_sample,
                    )
                    retained_images += len(images)
                    truncated_prompt, counted_tokens, dropped_lines = _truncate_multimodal_prompt(
                        str(row["prompt"]),
                        image_count=len(images),
                        tokenizer=tokenizer,
                        sys_prompt=args.sys_prompt,
                        instruct_prompt=args.instruct_prompt,
                        template_kwargs=template_kwargs,
                        assistant_prefill=assistant_prefill,
                        visual_tokens_per_image=_multimodal_visual_tokens_per_image(model_tag),
                        max_input_tokens=args.multimodal_max_input_tokens,
                    )
                    total_input_tokens += counted_tokens
                    dropped_event_lines += dropped_lines
                    truncated_rows += int(dropped_lines > 0)
                    messages = _build_multimodal_messages(
                        truncated_prompt,
                        image_count=len(images),
                        sys_prompt=args.sys_prompt,
                        instruct_prompt=args.instruct_prompt,
                    )
                    prompt_text = _append_assistant_prefill(
                        _prompt_text(tokenizer, messages, template_kwargs),
                        assistant_prefill,
                    )
                    request_inputs.append(
                        {"prompt": prompt_text, "multi_modal_data": {"image": images}}
                    )
                    stored_prompts.append(
                        [{"role": "user", "content": f"Question: {row['question']}"}]
                    )
                    labels.append(row["label"])
                print(
                    f"[infer] MCMED images total={total_images} retained={retained_images} "
                    f"truncated_rows={truncated_rows} "
                    f"dropped_event_lines={dropped_event_lines} "
                    f"counted_input_tokens_total={total_input_tokens}",
                    flush=True,
                )
                request_outputs = llm.generate(request_inputs, sampling_params, use_tqdm=True)
            else:
                prompts = [
                    _build_prompt(
                        row,
                        tokenizer=tokenizer,
                        max_input_tokens=max_tokens_input,
                        instruct_prompt=args.instruct_prompt,
                        sys_prompt=args.sys_prompt,
                        template_kwargs=template_kwargs,
                        assistant_prefill=assistant_prefill,
                    )
                    for row in shard_rows
                ]
                prompt_texts = [
                    _append_assistant_prefill(
                        _prompt_text(tokenizer, prompt, template_kwargs),
                        assistant_prefill,
                    )
                    for prompt in prompts
                ]
                stored_prompts = [
                    [{"role": "user", "content": f"Question: {row['question']}"}]
                    for row in shard_rows
                ]
                request_outputs = llm.generate(prompt_texts, sampling_params, use_tqdm=True)
            _write_outputs(
                output_dir,
                dataset_name=args.dataset_name,
                model_tag=model_tag,
                max_input_len=args.max_input_len,
                pe_method=args.pe_method,
                n_responses=args.n_responses,
                split_name=target_split,
                stored_prompts=stored_prompts,
                labels=labels if args.multimodal else [row["label"] for row in shard_rows],
                request_outputs=request_outputs,
                topn=args.topn,
                shard_index=shard_index,
                num_shards=num_shards,
                qa_json_output=args.qa_json_output,
            )

    print("[infer] Complete", flush=True)


if __name__ == "__main__":
    main()
