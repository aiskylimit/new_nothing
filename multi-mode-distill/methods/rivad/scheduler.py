"""Offline CE-loss evaluation and ratio-based block scheduler for RIVAD."""

import json
import math
import os
import random

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader, DistributedSampler

from common.checkpoints import append_json
from common.utils import print_rank, save_rank
from methods.rivad.arguments import MODES
from methods.rivad.self_distill import prepare_self_distill_batches


def teacher_batch_for_response(args, student_batch):
    teacher_batch = {key: value for key, value in student_batch.items() if key != "position_ids"}
    if (args.teacher_model_type or args.model_type) == "gpt2":
        mask = teacher_batch["attention_mask"]
        teacher_batch["position_ids"] = (mask.cumsum(-1) - 1).clamp_min(0) * mask
    return teacher_batch


def evaluate_ce_losses(args, tokenizer, model, dataset, device) -> dict[str, float]:
    """Compute offline token-weighted CE losses on dev for self_distill and on_policy.

    - ``on_policy``: CE of the student on plain ``prompt | teacher_response``.
    - ``self_distill``: CE of the student on ``prompt + teacher_context_steps | teacher_response``.
    """
    if not getattr(dataset, "needs_self_distill_context", False):
        raise ValueError("Offline self_distill CE evaluation requires canonical step metadata")

    distributed = dist.is_available() and dist.is_initialized()
    world_size = dist.get_world_size() if distributed else 1
    rank = dist.get_rank() if distributed else 0

    sampler = DistributedSampler(
        dataset, shuffle=False, drop_last=False, rank=rank, num_replicas=world_size
    )
    dataloader = DataLoader(
        dataset,
        sampler=sampler,
        batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        collate_fn=dataset.collate,
    )

    loss_func = nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
    # [self_loss_sum, self_token_count, on_loss_sum, on_token_count]
    stats = torch.zeros(4, dtype=torch.float64, device=device)
    offset = 0
    was_training = model.training
    model.eval()

    try:
        with torch.no_grad():
            for model_batch, metadata, gen_data, _, _ in dataloader:
                dataset.move_to_device(model_batch, metadata, gen_data, device)
                batch_size = model_batch["input_ids"].shape[0]
                rows = torch.arange(batch_size, device=device) + offset
                valid_rows = rows * world_size + rank < len(dataset)
                offset += batch_size

                # 1. on_policy CE loss: plain prompt | teacher response
                on_logits = model(**model_batch, use_cache=False, return_dict=True).logits
                on_labels = metadata["label"].masked_fill((~valid_rows)[:, None], -100)
                on_token_losses = loss_func(
                    on_logits.float().reshape(-1, on_logits.shape[-1]),
                    on_labels.reshape(-1),
                )
                stats[2] += on_token_losses.double().sum()
                stats[3] += (on_labels != -100).sum()
                del on_logits, on_token_losses

                # 2. self_distill CE loss: prompt + context steps | teacher response
                sample_ids = (rows * world_size + rank).tolist()
                rngs = [
                    random.Random(args.self_distill_eval_seed + sample_id)
                    for sample_id in sample_ids
                ]
                _, _, self_batch, self_meta = prepare_self_distill_batches(
                    args, tokenizer, model_batch, metadata, rngs
                )
                self_logits = model(**self_batch, use_cache=False, return_dict=True).logits
                self_labels = self_meta["label"].masked_fill((~valid_rows)[:, None], -100)
                self_token_losses = loss_func(
                    self_logits.float().reshape(-1, self_logits.shape[-1]),
                    self_labels.reshape(-1),
                )
                stats[0] += self_token_losses.double().sum()
                stats[1] += (self_labels != -100).sum()
                del self_logits, self_token_losses
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model.train(was_training)

    if distributed:
        dist.all_reduce(stats, dist.ReduceOp.SUM)

    losses = {}
    for mode, start in (("self_distill", 0), ("on_policy", 2)):
        loss_sum, token_count = stats[start : start + 2]
        if (token_count == 0).item():
            raise ValueError(f"Offline CE evaluation for {mode} has no valid response tokens")
        loss = loss_sum / token_count
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Non-finite offline CE loss for {mode}")
        losses[mode] = loss.item()
    return losses


class BlockScheduler:
    """Ratio-based block scheduler driven by offline CE loss ratios r = L_cur / L_prev."""

    MODES = MODES

    def __init__(self, ratio_threshold: float = 1.0, eps: float = 1e-8):
        if not math.isfinite(ratio_threshold) or ratio_threshold <= 0.0:
            raise ValueError("ratio_threshold must be finite and > 0")
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError("eps must be finite and > 0")

        self.ratio_threshold = float(ratio_threshold)
        self.eps = float(eps)

        self.prev_self_loss: float | None = None
        self.prev_on_loss: float | None = None
        self.last_mode: str | None = None
        self.block_counts = dict.fromkeys(MODES, 0)
        self.step_counts = dict.fromkeys(MODES, 0)

    def decide_next_mode(self, self_loss: float, on_loss: float) -> tuple[str, dict]:
        if self_loss is None or on_loss is None:
            raise ValueError("Both self_loss and on_loss are required")
        if not math.isfinite(self_loss) or not math.isfinite(on_loss):
            raise FloatingPointError("Non-finite offline CE loss")

        cur_self = float(self_loss)
        cur_on = float(on_loss)

        if self.prev_self_loss is None or self.prev_on_loss is None:
            used_prev_self = None
            used_prev_on = None
            r_self = None
            r_on = None
            selected_mode = "off_policy"
            reason = "post_warmup_init"
        else:
            used_prev_self = self.prev_self_loss
            used_prev_on = self.prev_on_loss
            r_self = cur_self / (self.prev_self_loss + self.eps)
            r_on = cur_on / (self.prev_on_loss + self.eps)
            self_over = r_self > self.ratio_threshold
            on_over = r_on > self.ratio_threshold

            if self_over and on_over:
                if r_self >= r_on:
                    selected_mode = "self_distill"
                    reason = "both_above_threshold_higher_self"
                else:
                    selected_mode = "on_policy"
                    reason = "both_above_threshold_higher_on"
            elif self_over:
                selected_mode = "self_distill"
                reason = "self_above_threshold"
            elif on_over:
                selected_mode = "on_policy"
                reason = "on_above_threshold"
            else:
                selected_mode = "off_policy"
                reason = "below_threshold_off_policy"

        self.prev_self_loss = cur_self
        self.prev_on_loss = cur_on
        self.block_counts[selected_mode] += 1
        self.last_mode = selected_mode

        info = {
            "selected_mode": selected_mode,
            "reason": reason,
            "eval_self_loss": cur_self,
            "eval_on_loss": cur_on,
            "prev_self_loss": used_prev_self,
            "prev_on_loss": used_prev_on,
            "r_self": r_self,
            "r_on": r_on,
            "ratio_threshold": self.ratio_threshold,
            "block_counts": self.block_counts.copy(),
            "step_counts": self.step_counts.copy(),
        }
        return selected_mode, info

    def record_warmup_block(self):
        self.block_counts["off_policy"] += 1
        self.last_mode = "off_policy"

    def record_step(self, mode: str):
        if mode not in self.step_counts:
            raise ValueError(f"Unknown distillation mode: {mode}")
        self.step_counts[mode] += 1


def _broadcast_mode(mode: str, device) -> str:
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return mode
    routing_device = device if dist.get_backend() == "nccl" else "cpu"
    mode_id = MODES.index(mode) if dist.get_rank() == 0 else 0
    decision = torch.tensor(mode_id, dtype=torch.long, device=routing_device)
    dist.broadcast(decision, src=0)
    return MODES[int(decision.item())]


def run_block_decision(
    args,
    tokenizer,
    model,
    dev_dataset,
    device,
    scheduler: BlockScheduler,
    global_step: int,
    block_idx: int,
):
    """Evaluate offline CE losses (self_distill, on_policy) and broadcast next block mode."""
    losses = evaluate_ce_losses(args, tokenizer, model, dev_dataset, device)
    self_loss = losses["self_distill"]
    on_loss = losses["on_policy"]

    selected_mode, decision_log = scheduler.decide_next_mode(
        self_loss=self_loss,
        on_loss=on_loss,
    )
    selected_mode = _broadcast_mode(selected_mode, device)
    decision_log["selected_mode"] = selected_mode
    decision_log["global_step"] = int(global_step)
    decision_log["block_idx"] = int(block_idx)
    decision_log["evaluated_modes"] = ["self_distill", "on_policy"]

    dev_log = (
        f"dev | avg_loss: {on_loss} | self_ce_loss: {self_loss} | global_step: {global_step}"
    )
    sched_log = "scheduler | " + json.dumps(decision_log, sort_keys=True, allow_nan=False)
    print_rank(dev_log)
    print_rank(sched_log)
    if args.save and (not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0):
        save_rank(dev_log, os.path.join(args.save, "log.txt"))
        save_rank(sched_log, os.path.join(args.save, "log.txt"))
        append_json(os.path.join(args.save, "scheduler.jsonl"), decision_log)
    return selected_mode, decision_log
