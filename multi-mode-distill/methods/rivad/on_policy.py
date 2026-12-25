"""Unverified student-generated block datasets for on_policy and self_distill training."""

from __future__ import annotations

import os
import random
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.data import Dataset

from common.checkpoints import append_json
from data_utils.lm_datasets import _pack_example


def _clip_text(text: str, head: int = 400, tail: int = 400) -> str:
    if len(text) <= head + tail + 5:
        return text
    return f"{text[:head]}\n...\n{text[-tail:]}"


class PromptCursor:
    """Deterministic shuffled cursor over dataset indices shared identically across ranks."""

    def __init__(self, size: int, seed: int = 42):
        if size < 1:
            raise ValueError("Dataset size must be >= 1")
        self.size = int(size)
        self._rng = random.Random(int(seed))
        self._order: list[int] = []
        self._pos = 0

    def take(self, count: int) -> list[int]:
        if count < 0:
            raise ValueError("count must be >= 0")
        picked: list[int] = []
        while len(picked) < count:
            if self._pos >= len(self._order):
                self._order = list(range(self.size))
                self._rng.shuffle(self._order)
                self._pos = 0
            remaining = count - len(picked)
            take_n = min(remaining, len(self._order) - self._pos)
            picked.extend(self._order[self._pos : self._pos + take_n])
            self._pos += take_n
        return picked


class StudentGenBlockDataset(Dataset):
    """Rank-local dataset holding unverified student-generated trajectories for one block."""

    def __init__(
        self,
        samples: list[dict[str, Any]],
        pad_id: int,
        model_type: str,
        include_self_distill_meta: bool = False,
    ):
        self.samples = list(samples)
        self.pad_id = pad_id
        self.model_type = model_type
        self.include_self_distill_meta = bool(include_self_distill_meta)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]

    def collate(self, items: list[dict[str, Any]]):
        width = max(len(item["input_ids"]) for item in items)
        model_data = {
            "input_ids": torch.full((len(items), width), self.pad_id, dtype=torch.long),
            "attention_mask": torch.zeros((len(items), width), dtype=torch.long),
        }
        no_model_data: dict[str, Any] = {
            "label": torch.full((len(items), width), -100, dtype=torch.long),
        }
        if self.model_type == "gpt2":
            model_data["position_ids"] = torch.zeros((len(items), width), dtype=torch.long)
        for row, item in enumerate(items):
            size = len(item["input_ids"])
            model_data["input_ids"][row, :size] = torch.tensor(item["input_ids"], dtype=torch.long)
            model_data["attention_mask"][row, :size] = 1
            no_model_data["label"][row, :size] = torch.tensor(item["label"], dtype=torch.long)
            if "position_ids" in model_data:
                model_data["position_ids"][row, :size] = torch.arange(size, dtype=torch.long)
        no_model_data["loss_mask"] = (no_model_data["label"] != -100).float()
        if self.include_self_distill_meta:
            no_model_data["self_distill_steps"] = [item["self_distill_steps"] for item in items]
            no_model_data["self_distill_records"] = [item["self_distill_record"] for item in items]
        return model_data, no_model_data

    @staticmethod
    def move_to_device(model_data, no_model_data, device):
        for batch in (model_data, no_model_data):
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    batch[key] = value.to(device)
        return model_data, no_model_data


OnPolicyBlockDataset = StudentGenBlockDataset


def _extract_base_sample(base_dataset, idx: int) -> dict[str, Any]:
    samples = getattr(base_dataset, "samples", None)
    return samples[idx][0] if samples is not None else base_dataset[idx][0]


def generate_student_block_dataset(
    args,
    model,
    student_generator,
    tokenizer,
    base_dataset,
    device,
    mode: str,
    block_idx: int,
    block_steps: int,
    prompt_cursor: PromptCursor,
    dp_rank: int = 0,
    dp_world_size: int = 1,
) -> tuple[StudentGenBlockDataset, dict[str, Any]]:
    """Generate unverified student trajectories for one block (on_policy or self_distill)."""
    if mode not in ("on_policy", "self_distill"):
        raise ValueError(f"Student generation is only valid for on_policy/self_distill, got {mode!r}")

    include_self_distill_meta = mode == "self_distill"
    samples_per_step = args.batch_size * args.gradient_accumulation_steps * dp_world_size
    needed = block_steps * samples_per_step
    if needed < 1:
        raise ValueError("Block must require at least one generated sample")

    all_indices = prompt_cursor.take(needed)
    local_indices = all_indices[dp_rank::dp_world_size]

    prompt_id_lists: list[list[int]] = []
    self_distill_metas: list[tuple[Any, Any]] = []
    for idx in local_indices:
        base_sample = _extract_base_sample(base_dataset, idx)
        prompt_id_lists.append(list(base_sample["prompt_ids"]))
        if include_self_distill_meta:
            if "self_distill_steps" not in base_sample or "self_distill_record" not in base_sample:
                raise ValueError(
                    "self_distill student generation requires canonical self_distill_steps and self_distill_record"
                )
            self_distill_metas.append(
                (base_sample["self_distill_steps"], base_sample["self_distill_record"])
            )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    pairs = student_generator.run_sample_prompts(
        model, prompt_id_lists, device, do_sample=True
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    max_new_tokens = int(args.max_length - args.max_prompt_length)

    packed_samples: list[dict[str, Any]] = []
    local_generated = 0
    local_truncated = 0
    local_response_tokens = 0
    for row_idx, (p_ids, r_ids) in enumerate(pairs):
        if not r_ids and eos_id is not None:
            r_ids = [eos_id]
        is_truncated = (
            eos_id is not None
            and (not r_ids or r_ids[-1] != eos_id)
            and len(r_ids) >= max_new_tokens
        )
        local_generated += 1
        local_truncated += int(is_truncated)
        local_response_tokens += len(r_ids)

        packed = _pack_example(
            p_ids,
            r_ids,
            base_dataset.max_length,
            base_dataset.max_prompt_length,
            response="",
            marker_count=0,
        )
        if include_self_distill_meta:
            steps, record = self_distill_metas[row_idx]
            packed["self_distill_steps"] = steps
            packed["self_distill_record"] = record
        packed_samples.append(packed)

    totals = torch.tensor(
        [local_generated, local_truncated, local_response_tokens],
        dtype=torch.long,
        device=device,
    )
    if dist.is_available() and dist.is_initialized() and dp_world_size > 1:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)

    total_generated = int(totals[0].item())
    total_truncated = int(totals[1].item())
    total_tokens = int(totals[2].item())
    denom = max(1, total_generated)

    stats = {
        "mode": mode,
        "block_idx": int(block_idx),
        "block_steps": int(block_steps),
        "needed": int(needed),
        "generated": total_generated,
        "truncated": total_truncated,
        "truncation_rate": total_truncated / denom,
        "avg_response_tokens": total_tokens / denom,
    }

    if args.save and dp_rank == 0:
        os.makedirs(args.save, exist_ok=True)
        append_json(os.path.join(args.save, "student_gen_block_stats.jsonl"), stats)
        preview_count = min(8, len(pairs))
        if preview_count > 0:
            decoded_previews = tokenizer.batch_decode(
                [r_ids if r_ids else ([eos_id] if eos_id is not None else []) for _, r_ids in pairs[:preview_count]],
                skip_special_tokens=True,
            )
            samples_path = os.path.join(args.save, "student_gen_block_samples.jsonl")
            for row_idx in range(preview_count):
                _, r_ids = pairs[row_idx]
                is_truncated = (
                    eos_id is not None
                    and (not r_ids or r_ids[-1] != eos_id)
                    and len(r_ids) >= max_new_tokens
                )
                append_json(
                    samples_path,
                    {
                        "mode": mode,
                        "block_idx": int(block_idx),
                        "dataset_idx": int(local_indices[row_idx]),
                        "is_truncated": is_truncated,
                        "response_tokens": len(r_ids),
                        "student_response": _clip_text(decoded_previews[row_idx], head=400, tail=400),
                    },
                )

    block_dataset = StudentGenBlockDataset(
        packed_samples,
        pad_id,
        args.model_type,
        include_self_distill_meta=include_self_distill_meta,
    )
    return block_dataset, stats
