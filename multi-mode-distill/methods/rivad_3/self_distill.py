"""Privileged-context self-distillation with random step dropping and EMA reference (RIVAD-3)."""

import copy
import math

import torch

from common.batching import pack_trajectories
from methods.rivad.self_distill import render_context_prompt


def make_reference_model(student_module):
    reference = copy.deepcopy(student_module)
    reference.requires_grad_(False)
    reference.eval()
    return reference


def refresh_reference_model(reference, student_module):
    """Hard-copy student weights into the frozen reference teacher."""
    reference.load_state_dict(student_module.state_dict())
    reference.requires_grad_(False)
    reference.eval()


def ema_update_reference_model(reference, student_module, tau: float):
    """Update frozen reference teacher in-place via EMA over trainable parameters."""
    if not math.isfinite(tau) or not (0.0 <= tau <= 1.0):
        raise ValueError(f"EMA tau must be finite and in [0, 1], got {tau}")
    if tau <= 0.0:
        reference.requires_grad_(False)
        reference.eval()
        return
    if tau >= 1.0:
        refresh_reference_model(reference, student_module)
        return

    ref_params = dict(reference.named_parameters())
    ref_buffers = dict(reference.named_buffers())
    with torch.no_grad():
        for name, stu_p in student_module.named_parameters():
            if not stu_p.requires_grad:
                continue
            ref_p = ref_params.get(name)
            if ref_p is not None and ref_p.is_floating_point():
                ref_p.data.mul_(1.0 - tau).add_(
                    stu_p.data.to(device=ref_p.device, dtype=ref_p.dtype), alpha=tau
                )
        for name, stu_b in student_module.named_buffers():
            ref_b = ref_buffers.get(name)
            if ref_b is not None:
                ref_b.data.copy_(stu_b.data.to(device=ref_b.device, dtype=ref_b.dtype))
    reference.requires_grad_(False)
    reference.eval()


def select_context_step_indices(steps, drop_ratio, rng, keep_final_step: bool = False):
    """Randomly drop `drop_ratio` of context steps across all steps by default.

    When `keep_final_step=True`, preserves the legacy behavior of always keeping the
    final step and only dropping from non-final steps.
    """
    count = len(steps)
    if count == 0:
        return []
    if drop_ratio <= 0.0:
        return list(range(count))

    if keep_final_step:
        if count == 1:
            return [0]
        last_idx = count - 1
        if drop_ratio >= 1.0:
            return [last_idx]
        prefix = list(range(last_idx))
        prefix_len = len(prefix)
        drop_count = min(prefix_len, max(1, int(round(prefix_len * drop_ratio))))
        keep_prefix = prefix_len - drop_count
        kept = sorted(rng.sample(prefix, keep_prefix)) if keep_prefix > 0 else []
        return kept + [last_idx]

    if drop_ratio >= 1.0:
        return []
    if count == 1:
        return [0]
    drop_count = min(count - 1, max(1, int(round(count * drop_ratio))))
    keep_count = count - drop_count
    return sorted(rng.sample(range(count), keep_count))


def _fit_reference_prompt(
    record,
    tokenizer,
    context_steps,
    template,
    separator,
    budget,
    context_budget,
    keep_final_step: bool = False,
):
    """Fit context into token budgets without forcing retention of the final step by default."""
    steps = list(context_steps) if isinstance(context_steps, (list, tuple)) else (
        context_steps.split(separator) if context_steps else []
    )
    context_text = separator.join(steps) if steps else ""

    def encode(candidate):
        context_tokens = len(tokenizer.encode(candidate, add_special_tokens=False)) if candidate else 0
        if context_tokens > context_budget:
            return None, context_tokens
        text = render_context_prompt(record, tokenizer, candidate, template)
        return tokenizer.encode(text, add_special_tokens=False), context_tokens

    def fits(candidate):
        ids, tokens = encode(candidate)
        if ids is not None and len(ids) <= budget:
            return ids, tokens
        return None, tokens

    ref_ids, context_tokens = fits(context_text)
    if ref_ids is not None:
        return ref_ids, context_text, context_tokens

    base_ids, _ = encode("")
    if not steps or len(base_ids) >= budget:
        return base_ids[-budget:], "", 0

    if keep_final_step:
        last_step = steps[-1]
        last_ids, last_tokens = fits(last_step)
        if last_ids is None:
            return base_ids[-budget:], "", 0

        prefix = steps[:-1]
        best_ids, best_text, best_tokens = last_ids, last_step, last_tokens
        low, high = 1, len(prefix)
        while low <= high:
            count = (low + high) // 2
            candidate = separator.join(prefix[:count] + [last_step])
            candidate_ids, candidate_tokens = fits(candidate)
            if candidate_ids is not None:
                best_ids, best_text, best_tokens = candidate_ids, candidate, candidate_tokens
                low = count + 1
            else:
                high = count - 1
        return best_ids, best_text, best_tokens

    # Default: binary-search the longest chronological prefix that fits token budgets.
    first_ids, first_tokens = fits(steps[0])
    if first_ids is None:
        return base_ids[-budget:], "", 0

    best_ids, best_text, best_tokens = first_ids, steps[0], first_tokens
    low, high = 2, len(steps)
    while low <= high:
        count = (low + high) // 2
        candidate = separator.join(steps[:count])
        candidate_ids, candidate_tokens = fits(candidate)
        if candidate_ids is not None:
            best_ids, best_text, best_tokens = candidate_ids, candidate, candidate_tokens
            low = count + 1
        else:
            high = count - 1
    return best_ids, best_text, best_tokens


def prepare_self_distill_batches(args, tokenizer, student_batch, metadata, rng):
    """Build student (plain prompt) and frozen reference (privileged context) batches."""
    batch_size = student_batch["input_ids"].shape[0]
    if any(len(metadata[key]) != batch_size for key in ("self_distill_steps", "self_distill_records")):
        raise ValueError("Self-distillation metadata must match the batch size")

    keep_final_step = bool(getattr(args, "self_distill_keep_final_step", False))
    labels = metadata["label"]
    supervised = labels != -100
    response_ranges = torch.stack((supervised.long().argmax(-1), supervised.sum(-1)), dim=-1).tolist()

    prompts, ref_prompts, responses, counts = [], [], [], []
    for index, (ids, row_labels, steps, record, (start, length)) in enumerate(
        zip(
            student_batch["input_ids"],
            labels,
            metadata["self_distill_steps"],
            metadata["self_distill_records"],
            response_ranges,
        )
    ):
        prompt = ids[: start + 1][-args.max_prompt_length :]
        response = row_labels[start : start + length]
        response = response[: min(args.max_length - len(prompt), args.t_max_length - 1)]
        row_rng = rng[index] if isinstance(rng, list) else rng
        selected_indices = select_context_step_indices(
            steps,
            args.self_distill_context_drop_ratio,
            row_rng,
            keep_final_step=keep_final_step,
        )
        context_steps = [steps[i] for i in selected_indices]
        budget = min(args.t_max_prompt_length, args.t_max_length - len(response))
        ref_ids, _, context_tokens = _fit_reference_prompt(
            record,
            tokenizer,
            context_steps,
            args.self_distill_context_template,
            args.step_separator,
            budget,
            args.self_distill_context_max_tokens,
            keep_final_step=keep_final_step,
        )
        prompts.append(prompt)
        ref_prompts.append(ref_ids)
        responses.append(response)
        counts.append(context_tokens)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    device = student_batch["input_ids"].device
    student, student_meta = pack_trajectories(
        prompts, responses, pad_id, args.model_type, args.max_length, device
    )
    reference, ref_meta = pack_trajectories(
        ref_prompts, responses, pad_id, args.model_type, args.t_max_length, device
    )
    student_meta["self_distill_context_tokens"] = student_meta["label"].new_tensor(counts)
    return student, student_meta, reference, ref_meta
