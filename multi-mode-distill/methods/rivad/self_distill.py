"""Privileged-context self-distillation using a frozen checkpoint teacher."""

import copy

import torch

from common.batching import pack_trajectories
from data_utils.records import get_raw_prompt


def make_reference_model(student_module):
    reference = copy.deepcopy(student_module)
    reference.requires_grad_(False)
    reference.eval()
    return reference


def refresh_reference_model(reference, student_module):
    """Copy student weights into the frozen reference teacher."""
    reference.load_state_dict(student_module.state_dict())
    reference.requires_grad_(False)
    reference.eval()


def select_context_step_indices(steps, drop_ratio, rng):
    """Keep the final step always; randomly drop `drop_ratio` of non-final steps."""
    count = len(steps)
    if count == 0:
        return []
    if count == 1:
        return [0]

    last_idx = count - 1
    if drop_ratio <= 0.0:
        return list(range(count))
    if drop_ratio >= 1.0:
        return [last_idx]

    prefix = list(range(last_idx))
    prefix_len = len(prefix)
    drop_count = min(prefix_len, max(1, int(round(prefix_len * drop_ratio))))
    keep_prefix = prefix_len - drop_count
    kept = sorted(rng.sample(prefix, keep_prefix)) if keep_prefix > 0 else []
    return kept + [last_idx]


def render_context_prompt(record, tokenizer, context, template):
    if not context and record.get("prompt"):
        return record["prompt"]
    addition = template.format(context=context) if context else ""
    privileged_prompt = record.get("privileged_prompt")
    if isinstance(privileged_prompt, str) and "{privileged_context}" in privileged_prompt:
        return privileged_prompt.replace("{privileged_context}", addition, 1)
    if record.get("prompt"):
        prompt = record["prompt"]
        special = any(
            marker and marker in prompt for marker in getattr(tokenizer, "all_special_tokens", [])
        )
        if not special:
            return prompt + addition
        marker = "__SELF_DISTILL_CONTEXT_MARKER__"
        exemplar = tokenizer.apply_chat_template(
            [{"role": "user", "content": marker}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        suffix = exemplar.split(marker, 1)[1]
        if not suffix or not prompt.endswith(suffix):
            raise ValueError("Cannot insert self-distillation context into rendered prompt")
        return prompt[: -len(suffix)] + addition + suffix
    raw = get_raw_prompt(record, tokenizer)
    messages = []
    if record.get("system_prompt"):
        messages.append({"role": "system", "content": record["system_prompt"]})
    messages.append({"role": "user", "content": raw + addition})
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    return "\n\n".join(message["content"] for message in messages)


def _fit_reference_prompt(record, tokenizer, context_steps, template, separator, budget, context_budget):
    """Fit context into token budgets while always protecting the final step."""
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


def prepare_self_distill_batches(args, tokenizer, student_batch, metadata, rng):
    """Build student (plain prompt) and frozen reference (privileged context) batches."""
    batch_size = student_batch["input_ids"].shape[0]
    if any(len(metadata[key]) != batch_size for key in ("self_distill_steps", "self_distill_records")):
        raise ValueError("Self-distillation metadata must match the batch size")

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
            steps, args.self_distill_context_drop_ratio, row_rng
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
