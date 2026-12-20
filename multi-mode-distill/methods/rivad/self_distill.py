"""Build contextual trajectories for a frozen earlier student."""

import copy
import math

import torch

from common.batching import pack_trajectories
from data_utils.lm_datasets import complete_visible_steps
from data_utils.records import get_raw_prompt


def make_reference_model(student_module):
    reference = copy.deepcopy(student_module)
    reference.requires_grad_(False)
    reference.eval()
    return reference


def refresh_reference_model(reference, student_module):
    """Copy weights into the reference, which was frozen when created."""
    reference.load_state_dict(student_module.state_dict())


def select_context_step_indices(steps, drop_ratio, rng, fixed_drop_ratio=None):
    if fixed_drop_ratio is not None:
        # Drop a fixed fraction from the tail.  Since the unit is a complete
        # step, round the number removed up to satisfy the requested ratio.
        drop_count = math.ceil(len(steps) * fixed_drop_ratio)
        keep_count = len(steps) - drop_count
        return list(range(keep_count)) if keep_count > 0 else []
    if not steps or drop_ratio >= 1.0:
        return []
    if drop_ratio <= 0.0:
        return list(range(len(steps)))
    if len(steps) < 2:
        return []
    kept = [index for index in range(len(steps)) if rng.random() >= drop_ratio]
    if not kept:
        kept = [rng.randrange(len(steps))]
    elif len(kept) == len(steps):
        kept.pop(rng.randrange(len(kept)))
    return kept


def select_context_steps(steps, drop_ratio, rng, fixed_drop_ratio=None):
    indices = select_context_step_indices(steps, drop_ratio, rng, fixed_drop_ratio=fixed_drop_ratio)
    return [steps[index] for index in indices]


def sample_context(steps, separator, drop_ratio, rng, fixed_drop_ratio=None):
    kept = select_context_steps(steps, drop_ratio, rng, fixed_drop_ratio=fixed_drop_ratio)
    return separator.join(kept) if kept else ""


def render_context_prompt(record, tokenizer, context, template):
    if not context and record.get("prompt"):
        return record["prompt"]
    addition = template.format(context=context) if context else ""
    privileged_prompt = record.get("privileged_prompt")
    if isinstance(privileged_prompt, str) and "{privileged_context}" in privileged_prompt:
        return privileged_prompt.replace("{privileged_context}", addition, 1)
    if record.get("prompt"):
        prompt = record["prompt"]
        special = any(marker and marker in prompt for marker in
                      getattr(tokenizer, "all_special_tokens", []))
        if not special:
            return prompt + addition
        marker = "__SELF_DISTILL_CONTEXT_MARKER__"
        exemplar = tokenizer.apply_chat_template(
            [{"role": "user", "content": marker}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        suffix = exemplar.split(marker, 1)[1]
        if not suffix or not prompt.endswith(suffix):
            raise ValueError("Cannot insert self-distillation context into rendered prompt")
        return prompt[:-len(suffix)] + addition + suffix
    raw = get_raw_prompt(record, tokenizer)
    messages = []
    if record.get("system_prompt"):
        messages.append({"role": "system", "content": record["system_prompt"]})
    messages.append({"role": "user", "content": raw + addition})
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return "\n\n".join(message["content"] for message in messages)


def _fit_reference_prompt_with_count(record, tokenizer, context, template, separator, budget,
                                     context_budget):
    if isinstance(context, (list, tuple)):
        steps = list(context)
        context_text = separator.join(steps) if steps else ""
    else:
        context_text = context
        steps = context.split(separator) if context else []

    def encode(candidate):
        context_tokens = len(tokenizer.encode(candidate, add_special_tokens=False)) if candidate else 0
        if context_tokens > context_budget:
            return None, context_tokens
        text = render_context_prompt(record, tokenizer, candidate, template)
        return tokenizer.encode(text, add_special_tokens=False), context_tokens

    ref_ids, context_tokens = encode(context_text)
    if ref_ids is not None and len(ref_ids) <= budget:
        return ref_ids, context_text, context_tokens, len(steps)
    if not context_text:
        return ref_ids[-budget:], "", 0, 0

    # Keep whole steps while respecting both the context cap and the prompt cap.
    # Preserve the question before dropping its prefix to make room for context.
    base_ids, _ = encode("")
    if len(base_ids) >= budget:
        return base_ids[-budget:], "", 0, 0

    best_ids, best_count, best_tokens = base_ids, 0, 0
    low, high = 1, len(steps) - 1
    while low <= high:
        count = (low + high) // 2
        candidate = separator.join(steps[:count])
        candidate_ids, candidate_tokens = encode(candidate)
        if candidate_ids is not None and len(candidate_ids) <= budget:
            best_ids, best_count, best_tokens = candidate_ids, count, candidate_tokens
            low = count + 1
        else:
            high = count - 1
    return best_ids, separator.join(steps[:best_count]), best_tokens, best_count


def _fit_reference_prompt(record, tokenizer, context, template, separator, budget,
                          context_budget):
    ref_ids, context_text, context_tokens, _ = _fit_reference_prompt_with_count(
        record, tokenizer, context, template, separator, budget, context_budget
    )
    return ref_ids, context_text, context_tokens


def prepare_self_distill_batches(args, tokenizer, student_batch, metadata, rng):
    """Use the canonical response with plain and contextual student prompts."""
    batch_size = student_batch["input_ids"].shape[0]
    if any(len(metadata[key]) != batch_size for key in
           ("self_distill_steps", "self_distill_records")):
        raise ValueError("Self-distillation metadata must match the batch size")
    step_spans_batch = metadata.get("self_distill_step_token_spans")
    mask_kept = bool(getattr(args, "self_distill_mask_kept_steps", True))
    if mask_kept and step_spans_batch is not None and len(step_spans_batch) != batch_size:
        raise ValueError("Self-distillation step spans must match the batch size")
    labels = metadata["label"]
    # Dataset labels have one contiguous supervised response per row. Copy the
    # start and length for the whole batch in a single device transfer.
    supervised = labels != -100
    response_ranges = torch.stack(
        (supervised.long().argmax(-1), supervised.sum(-1)), dim=-1
    ).tolist()
    prompts, ref_prompts, responses, counts, kd_masks = [], [], [], [], []
    for index, (ids, row_labels, steps, record, (start, length)) in enumerate(zip(
            student_batch["input_ids"], labels, metadata["self_distill_steps"],
            metadata["self_distill_records"], response_ranges)):
        prompt = ids[:start + 1][-args.max_prompt_length:]
        response = row_labels[start:start + length]
        response = response[:min(args.max_length - len(prompt), args.t_max_length - 1)]
        row_rng = rng[index] if isinstance(rng, list) else rng
        selected_indices = select_context_step_indices(
            steps, args.self_distill_context_drop_ratio, row_rng,
            getattr(args, "self_distill_context_fixed_drop_ratio", None))
        context_steps = [steps[step_idx] for step_idx in selected_indices]
        budget = min(args.t_max_prompt_length, args.t_max_length - len(response))
        ref_ids, context, context_tokens, fitted_count = _fit_reference_prompt_with_count(
            record, tokenizer, context_steps, args.self_distill_context_template,
            args.step_separator, budget, args.self_distill_context_max_tokens)
        if mask_kept and step_spans_batch is not None:
            row_spans = step_spans_batch[index]
            leaked_indices = set(selected_indices[:fitted_count])
            resp_len = len(response)
            row_mask = [True] * resp_len
            if 0 < len(leaked_indices) < len(steps):
                for leaked_idx in leaked_indices:
                    if leaked_idx < len(row_spans):
                        tok_start, tok_end = row_spans[leaked_idx]
                        tok_start = max(0, min(tok_start, resp_len))
                        tok_end = max(tok_start, min(tok_end, resp_len))
                        for pos in range(tok_start, tok_end):
                            row_mask[pos] = False
                if not any(row_mask):
                    row_mask = [True] * resp_len
            kd_masks.append(row_mask)
        prompts.append(prompt)
        ref_prompts.append(ref_ids)
        responses.append(response)
        counts.append(context_tokens)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    device = student_batch["input_ids"].device
    student, student_meta = pack_trajectories(
        prompts, responses, pad_id, args.model_type, args.max_length, device)
    reference, ref_meta = pack_trajectories(
        ref_prompts, responses, pad_id, args.model_type, args.t_max_length, device)
    student_meta["self_distill_context_tokens"] = student_meta["label"].new_tensor(counts)
    if mask_kept and step_spans_batch is not None:
        kd_mask_tensor = torch.zeros_like(student_meta["label"], dtype=torch.bool)
        for index, (prompt, row_mask) in enumerate(zip(prompts, kd_masks)):
            prompt_len = (
                len(prompt[-(args.max_length - 1):])
                if args.max_length is not None
                else len(prompt)
            )
            valid_len = int((student_meta["label"][index] != -100).sum().item())
            start_pos = prompt_len - 1
            if valid_len > 0:
                kd_mask_tensor[index, start_pos:start_pos + valid_len] = torch.tensor(
                    row_mask[:valid_len], dtype=torch.bool, device=device
                )
        kd_mask_tensor &= student_meta["label"] != -100
        student_meta["self_distill_kd_mask"] = kd_mask_tensor
    return student, student_meta, reference, ref_meta
