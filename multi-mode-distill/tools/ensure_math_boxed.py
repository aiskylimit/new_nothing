"""Ensure math responses end with ``The final answer is \\boxed{...}.`` via teacher prefill.

Uses Cách 2B (assistant prefill ending with ``\\n\\nThe final answer is \\boxed{``)
so existing reasoning text is preserved untouched, skips rows that already contain
a balanced ``\\boxed{...}``, deduplicates input/output strictly by content
fingerprint, and writes the reusable output JSONL atomically.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
from typing import Any, Callable

from data_utils.records import RESPONSE_FIELDS, get_raw_prompt, get_response

FINAL_ANSWER_PREFIX = "\n\nThe final answer is \\boxed{"


def _first_response_text(record: dict[str, Any]) -> str:
    response = get_response(record)
    if isinstance(response, list):
        response = response[0] if response else ""
    return response if isinstance(response, str) else ""


def extract_last_boxed(text: str) -> str | None:
    """Return the content of the last complete brace-balanced ``\\boxed{...}``."""
    if not text:
        return None
    marker = "\\boxed{"
    idx = text.rfind(marker)
    while idx != -1:
        start = idx + len(marker)
        depth = 1
        pos = start
        n = len(text)
        while pos < n and depth > 0:
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            content = text[start:pos - 1].strip()
            return content if content else None
        idx = text.rfind(marker, 0, idx)
    return None


def extract_boxed_continuation(generated_text: str) -> str | None:
    """Extract content generated immediately after an open ``\\boxed{`` prefill.

    Tracks brace nesting from depth 1 until the matching closing ``}``.
    Never relies on ``stop=["}"]`` because expressions like ``\\frac{1}{2}``
    contain inner closing braces.
    """
    if not generated_text:
        return None
    depth = 1
    end_idx = None
    for pos, ch in enumerate(generated_text):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_idx = pos
                break
    if end_idx is None:
        return None
    content = generated_text[:end_idx].strip()
    if not content:
        return None
    if content.startswith("\\boxed{") and content.endswith("}"):
        unwrapped = extract_last_boxed(content)
        if unwrapped is not None:
            content = unwrapped
    return content if content else None


def record_fingerprint(record: dict[str, Any]) -> str:
    """Stable SHA-256 fingerprint of a record's raw prompt and reference response."""
    try:
        raw_prompt = get_raw_prompt(record, None)
    except ValueError:
        raw_prompt = str(record.get("prompt", ""))
    response = _first_response_text(record)
    payload = (raw_prompt + "\0" + response).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def deduplicate_records(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Deduplicate records by ``(raw_prompt, response)`` while preserving order."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    dropped = 0
    for record in records:
        key = record_fingerprint(record)
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        unique.append(record)
    return unique, dropped


def update_record_response(record: dict[str, Any], new_response: str) -> dict[str, Any]:
    """Return a shallow copy of ``record`` with its primary response updated."""
    updated = dict(record)
    for field in RESPONSE_FIELDS:
        if field in updated:
            current = updated[field]
            if isinstance(current, list):
                new_list = list(current)
                if new_list:
                    new_list[0] = new_response
                else:
                    new_list.append(new_response)
                updated[field] = new_list
            else:
                updated[field] = new_response
            return updated
    updated["output"] = new_response
    return updated


def build_prefill_token_ids(
    record: dict[str, Any],
    response: str,
    tokenizer,
    max_input_tokens: int,
) -> list[int]:
    """Build tokenized assistant prefill ending with ``\\n\\nThe final answer is \\boxed{``."""
    raw_prompt = get_raw_prompt(record, tokenizer)
    messages = []
    if record.get("system_prompt"):
        messages.append({"role": "system", "content": record["system_prompt"]})
    messages.append({"role": "user", "content": raw_prompt})

    if getattr(tokenizer, "chat_template", None):
        prompt_prefix = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        prompt_prefix = "\n\n".join(m["content"] for m in messages) + "\n\n"

    trimmed_response = response.rstrip()
    full_text = prompt_prefix + trimmed_response + FINAL_ANSWER_PREFIX
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    if len(full_ids) <= max_input_tokens:
        return full_ids

    prefix_ids = tokenizer.encode(prompt_prefix, add_special_tokens=False)
    response_ids = tokenizer.encode(trimmed_response, add_special_tokens=False)
    suffix_ids = tokenizer.encode(FINAL_ANSWER_PREFIX, add_special_tokens=False)

    prefix_budget = min(len(prefix_ids), max(1, max_input_tokens // 2))
    prefix_keep = prefix_ids[-prefix_budget:]
    remaining = max(0, max_input_tokens - len(prefix_keep) - len(suffix_ids))
    # Preserve the tail of the solution right before the final answer line.
    response_tail = response_ids[-remaining:] if remaining > 0 else []
    combined = prefix_keep + response_tail + suffix_ids
    return combined[-max_input_tokens:]


def write_jsonl_atomic(records: list[dict[str, Any]], output_path: str) -> None:
    """Atomically write records as JSONL via temp file + ``os.replace``."""
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{output_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, output_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_number}: Expected JSON object")
            records.append(obj)
    return records


def _load_cache(cache_path: str) -> dict[str, str | None]:
    cache: dict[str, str | None] = {}
    if not os.path.exists(cache_path):
        return cache
    with open(cache_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = entry.get("key")
            if isinstance(key, str):
                cache[key] = entry.get("answer")
    return cache


def _release_vllm(llm) -> None:
    del llm
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def prepare_math_boxed_records(
    math_records: list[dict[str, Any]],
    output_jsonl: str,
    teacher_model_path: str | None,
    *,
    force: bool = False,
    tp_size: int = 1,
    gpu_memory_utilization: float = 0.85,
    max_model_len: int = 4096,
    max_new_tokens: int = 64,
    chunk_size: int = 2048,
    on_fail: str = "keep",
    audit_samples: int = 20,
    generator_fn: Callable[[list[tuple[str, dict[str, Any], str]]], list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Return deduplicated math records ending in ``The final answer is \\boxed{...}.``.

    If ``output_jsonl`` already exists and ``force`` is False, it is loaded,
    defensively deduplicated, and reused directly without invoking the teacher.
    """
    if on_fail not in ("keep", "drop"):
        raise ValueError(f"on_fail must be 'keep' or 'drop', got {on_fail!r}")

    if os.path.exists(output_jsonl) and not force:
        reused_raw = _read_jsonl(output_jsonl)
        reused, dropped = deduplicate_records(reused_raw)
        already_boxed = sum(1 for r in reused if extract_last_boxed(_first_response_text(r)) is not None)
        print(
            f"[math-boxed] Reusing existing {output_jsonl} "
            f"({len(reused)} unique rows, {already_boxed} boxed, {dropped} dup dropped)"
        )
        return reused

    if generator_fn is None and not teacher_model_path:
        raise ValueError("--teacher-model-path is required when building --boxed-output-jsonl")

    unique_records, input_dups = deduplicate_records(math_records)
    already_boxed_flags: list[bool] = []
    fingerprints: list[str] = []
    responses: list[str] = []
    need_teacher: list[tuple[str, dict[str, Any], str]] = []

    for record in unique_records:
        key = record_fingerprint(record)
        resp = _first_response_text(record)
        has_boxed = extract_last_boxed(resp) is not None
        fingerprints.append(key)
        responses.append(resp)
        already_boxed_flags.append(has_boxed)
        if not has_boxed:
            need_teacher.append((key, record, resp))

    already_boxed_count = sum(already_boxed_flags)
    cache_path = f"{output_jsonl}.cache.jsonl"
    cache = _load_cache(cache_path)
    uncached = [item for item in need_teacher if item[0] not in cache]

    if uncached:
        print(
            f"[math-boxed] Input={len(math_records)}, unique={len(unique_records)} "
            f"(dup_dropped={input_dups}), already_boxed={already_boxed_count}, "
            f"need_teacher={len(need_teacher)}, uncached={len(uncached)}"
        )
        parent = os.path.dirname(os.path.abspath(cache_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

        if generator_fn is not None:
            with open(cache_path, "a", encoding="utf-8") as cache_handle:
                for start in range(0, len(uncached), max(1, chunk_size)):
                    chunk = uncached[start:start + max(1, chunk_size)]
                    continuations = generator_fn(chunk)
                    if len(continuations) != len(chunk):
                        raise ValueError(
                            f"generator_fn returned {len(continuations)} items for {len(chunk)} inputs"
                        )
                    for (key, _, _), cont in zip(chunk, continuations):
                        ans = extract_boxed_continuation(cont)
                        cache[key] = ans
                        cache_handle.write(json.dumps({"key": key, "answer": ans}, ensure_ascii=False) + "\n")
                    cache_handle.flush()
        else:
            from transformers import AutoTokenizer
            from vllm import LLM, SamplingParams

            tokenizer = AutoTokenizer.from_pretrained(teacher_model_path)
            max_input_tokens = max(64, int(max_model_len) - int(max_new_tokens))
            llm = LLM(
                model=teacher_model_path,
                dtype="bfloat16",
                tensor_parallel_size=int(tp_size),
                gpu_memory_utilization=float(gpu_memory_utilization),
                max_model_len=int(max_model_len),
                enable_prefix_caching=False,
            )
            stop_token_ids: list[int] = []
            eos = getattr(tokenizer, "eos_token_id", None)
            if isinstance(eos, int):
                stop_token_ids.append(int(eos))
            elif isinstance(eos, (list, tuple)):
                for tok_id in eos:
                    if isinstance(tok_id, int) and int(tok_id) not in stop_token_ids:
                        stop_token_ids.append(int(tok_id))
            vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
            if "<end_of_turn>" in vocab:
                eot_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
                unk_id = getattr(tokenizer, "unk_token_id", None)
                if isinstance(eot_id, int) and eot_id != unk_id and int(eot_id) not in stop_token_ids:
                    stop_token_ids.append(int(eot_id))
            sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=int(max_new_tokens),
                stop=["\n"],
                stop_token_ids=stop_token_ids or None,
                skip_special_tokens=False,
            )
            try:
                with open(cache_path, "a", encoding="utf-8") as cache_handle:
                    step = max(1, int(chunk_size))
                    for start in range(0, len(uncached), step):
                        chunk = uncached[start:start + step]
                        prompt_inputs = [
                            {
                                "prompt_token_ids": build_prefill_token_ids(
                                    rec, resp, tokenizer, max_input_tokens
                                )
                            }
                            for _, rec, resp in chunk
                        ]
                        outputs = llm.generate(prompt_inputs, sampling_params, use_tqdm=True)
                        for (key, _, _), out in zip(chunk, outputs):
                            cont = out.outputs[0].text
                            ans = extract_boxed_continuation(cont)
                            cache[key] = ans
                            cache_handle.write(
                                json.dumps({"key": key, "answer": ans}, ensure_ascii=False) + "\n"
                            )
                        cache_handle.flush()
                        print(
                            f"[math-boxed] Processed {min(start + step, len(uncached))}/{len(uncached)} "
                            "uncached math rows",
                            file=sys.stderr,
                        )
            finally:
                _release_vllm(llm)

    final_records: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    teacher_added = 0
    failed_count = 0

    for record, key, resp, has_boxed in zip(unique_records, fingerprints, responses, already_boxed_flags):
        if has_boxed:
            final_records.append(record)
            continue
        ans = cache.get(key)
        if ans is not None:
            new_resp = resp.rstrip() + f"{FINAL_ANSWER_PREFIX}{ans}}}."
            updated = update_record_response(record, new_resp)
            final_records.append(updated)
            teacher_added += 1
            if len(audit_rows) < audit_samples:
                audit_rows.append(
                    {
                        "key": key,
                        "status": "added",
                        "extracted_answer": ans,
                        "before_tail": resp[-300:],
                        "after_tail": new_resp[-300:],
                    }
                )
        else:
            failed_count += 1
            if len(audit_rows) < audit_samples:
                audit_rows.append(
                    {
                        "key": key,
                        "status": f"failed_{on_fail}",
                        "extracted_answer": None,
                        "before_tail": resp[-300:],
                        "after_tail": resp[-300:],
                    }
                )
            if on_fail == "keep":
                final_records.append(record)

    final_records, final_dups = deduplicate_records(final_records)
    write_jsonl_atomic(final_records, output_jsonl)
    if os.path.exists(cache_path):
        os.remove(cache_path)

    audit_path = f"{output_jsonl}.audit.jsonl"
    if audit_rows:
        write_jsonl_atomic(audit_rows, audit_path)

    print(
        f"[math-boxed] Done -> {output_jsonl} | "
        f"input={len(math_records)} | input_dups={input_dups} | "
        f"already_boxed={already_boxed_count} | teacher_added={teacher_added} | "
        f"failed={failed_count} ({on_fail}) | final_dups={final_dups} | "
        f"final_rows={len(final_records)}"
    )
    return final_records


def _cli_main() -> None:
    parser = argparse.ArgumentParser(
        description="Append 'The final answer is \\boxed{...}.' to math JSONL rows lacking \\boxed{}"
    )
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--teacher-model-path", required=True)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--on-fail", choices=["keep", "drop"], default="keep")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    from tools.process_data_ultraInteract import read_raw_data

    records, skipped, filtered = read_raw_data(args.input_jsonl, data_subset="math")
    print(f"Loaded {len(records)} math rows (skipped_empty={len(skipped)}, filtered_non_math={filtered})")
    prepare_math_boxed_records(
        records,
        args.output_jsonl,
        args.teacher_model_path,
        force=args.force,
        tp_size=args.tp_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_new_tokens=args.max_new_tokens,
        chunk_size=args.chunk_size,
        on_fail=args.on_fail,
    )


if __name__ == "__main__":
    _cli_main()
