"""2-stage deterministic block-level scheduler for RIVAD."""

import json
import math
import os
import random

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from common.batching import pack_trajectories
from common.checkpoints import append_json
from common.sampler import SampleGenerator
from common.utils import print_rank, save_rank
from methods.rivad.arguments import MODES
from methods.rivad.losses import align_response_logits, get_adaptive_discrepancy
from methods.rivad.self_distill import prepare_self_distill_batches


def teacher_batch_for_response(args, student_batch):
    teacher_batch = {key: value for key, value in student_batch.items() if key != "position_ids"}
    if (args.teacher_model_type or args.model_type) == "gpt2":
        mask = teacher_batch["attention_mask"]
        teacher_batch["position_ids"] = (mask.cumsum(-1) - 1).clamp_min(0) * mask
    return teacher_batch


def evaluate_mode_discrepancies(
    args,
    tokenizer,
    model,
    teacher_model,
    reference_model,
    dataset,
    device,
    modes,
    student_generator=None,
):
    """Return token-weighted dev discrepancies for the requested modes."""
    evaluation_modes = tuple(modes)
    if not evaluation_modes:
        raise ValueError("At least one mode must be evaluated")
    if "self_distill" in evaluation_modes and not getattr(dataset, "needs_self_distill_context", False):
        raise ValueError("Self-distill dev evaluation requires canonical step metadata")
    if ("off_policy" in evaluation_modes or "on_policy" in evaluation_modes) and teacher_model is None:
        raise ValueError("Teacher model is required to evaluate off_policy / on_policy discrepancy")
    if "self_distill" in evaluation_modes and reference_model is None:
        raise ValueError("Reference model is required to evaluate self_distill discrepancy")

    world_size, rank = dist.get_world_size(), dist.get_rank()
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

    owns_generator = False
    generator = None
    if "on_policy" in evaluation_modes:
        if student_generator is not None:
            generator = student_generator
        else:
            generator = SampleGenerator(args, tokenizer, do_sample=False)
            owns_generator = True

    stats = torch.zeros(2 * len(evaluation_modes), dtype=torch.float64, device=device)
    offset = 0
    was_training = model.training
    model.eval()
    if teacher_model is not None:
        teacher_model.eval()
    if reference_model is not None:
        reference_model.eval()

    try:
        with torch.no_grad():
            dev_on_policy_pairs = None
            if "on_policy" in evaluation_modes and generator is not None and generator.use_vllm:
                sampler_indices = list(sampler)
                samples = getattr(dataset, "samples", None)
                dev_prompts = [
                    list(samples[idx][0]["prompt_ids"])
                    if samples is not None
                    else list(dataset[idx][0]["prompt_ids"])
                    for idx in sampler_indices
                ]
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                dev_on_policy_pairs = generator.run_sample_prompts(
                    model, dev_prompts, device, do_sample=False
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            for model_batch, metadata, gen_data, _, _ in dataloader:
                dataset.move_to_device(model_batch, metadata, gen_data, device)
                batch_offset = offset
                rows = torch.arange(model_batch["input_ids"].shape[0], device=device) + offset
                valid_rows = rows * world_size + rank < len(dataset)
                offset += rows.numel()

                for mode_index, mode in enumerate(evaluation_modes):
                    start = 2 * mode_index
                    if mode == "self_distill":
                        sample_ids = (rows * world_size + rank).tolist()
                        rngs = [
                            random.Random(args.self_distill_eval_seed + sample_id)
                            for sample_id in sample_ids
                        ]
                        student_batch, student_meta, teacher_batch, teacher_meta = (
                            prepare_self_distill_batches(args, tokenizer, model_batch, metadata, rngs)
                        )
                        source_model = reference_model
                    elif mode == "on_policy":
                        if dev_on_policy_pairs is not None:
                            batch_pairs = dev_on_policy_pairs[batch_offset : batch_offset + rows.numel()]
                            student_batch, student_meta = pack_trajectories(
                                [p for p, _ in batch_pairs],
                                [r for _, r in batch_pairs],
                                pad_id,
                                args.model_type,
                                args.max_length,
                                device,
                            )
                        else:
                            student_batch = generator.run_sample(model, gen_data, do_sample=False)
                            labels = student_batch.pop("no_model_batch")
                            student_meta = {"label": labels}
                        teacher_batch = teacher_batch_for_response(args, student_batch)
                        teacher_meta = student_meta
                        source_model = teacher_model
                    else:
                        student_batch, student_meta = model_batch, metadata
                        teacher_batch = teacher_batch_for_response(args, student_batch)
                        teacher_meta = student_meta
                        source_model = teacher_model

                    student_logits = model(**student_batch, use_cache=False, return_dict=True).logits
                    teacher_logits = source_model(**teacher_batch, use_cache=False, return_dict=True).logits
                    aligned_student, aligned_teacher, response_labels = align_response_logits(
                        student_logits,
                        student_meta["label"],
                        teacher_logits,
                        teacher_meta["label"],
                    )
                    keep = valid_rows[:, None].expand_as(student_meta["label"])[student_meta["label"] != -100]
                    count = keep.sum()
                    if count:
                        kd = get_adaptive_discrepancy(
                            args,
                            aligned_teacher[keep],
                            response_labels[keep],
                            aligned_student[keep],
                            mode=mode,
                        )
                        stats[start] += kd.double() * count
                        stats[start + 1] += count
                    del student_logits, teacher_logits, aligned_student, aligned_teacher
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if owns_generator and generator is not None:
            generator.close()
        model.train(was_training)

    dist.all_reduce(stats, dist.ReduceOp.SUM)
    losses = {}
    for mode_index, mode in enumerate(evaluation_modes):
        loss_sum, token_count = stats[2 * mode_index : 2 * mode_index + 2]
        if (token_count == 0).item():
            raise ValueError(f"Dev evaluation for {mode} has no valid response tokens")
        loss = loss_sum / token_count
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Non-finite dev discrepancy for {mode}")
        losses[mode] = loss.item()
    return losses


class BlockScheduler:
    """2-stage deterministic block scheduler anchored on off_policy discrepancy."""

    MODES = MODES

    def __init__(self, improvement_threshold: float = 0.05, max_consecutive_blocks: int = 2, eps: float = 1e-8):
        if not math.isfinite(improvement_threshold) or improvement_threshold < 0:
            raise ValueError("improvement_threshold must be finite and >= 0")
        if max_consecutive_blocks < 1:
            raise ValueError("max_consecutive_blocks must be >= 1")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and > 0")

        self.improvement_threshold = float(improvement_threshold)
        self.max_consecutive_blocks = int(max_consecutive_blocks)
        self.eps = float(eps)

        self.prev_off_loss: float | None = None
        self.best_off_loss: float | None = None
        self.base_self_loss: float | None = None
        self.base_on_loss: float | None = None
        self.prev_self_loss: float | None = None
        self.prev_on_loss: float | None = None

        self.last_mode: str | None = None
        self.consecutive_count: int = 0
        self.block_counts = dict.fromkeys(MODES, 0)
        self.step_counts = dict.fromkeys(MODES, 0)

    def classify_off_regime(self, off_loss: float) -> str:
        if off_loss is None:
            raise ValueError("Missing dev discrepancy for off_policy")
        if not math.isfinite(off_loss):
            raise FloatingPointError("Non-finite dev discrepancy for off_policy")
        if self.prev_off_loss is None:
            return "init"
        off_improvement = (self.prev_off_loss - off_loss) / (abs(self.prev_off_loss) + self.eps)
        off_drift = (off_loss - self.best_off_loss) / (abs(self.best_off_loss) + self.eps)
        if off_improvement >= self.improvement_threshold:
            return "absorbing"
        if off_improvement < -self.improvement_threshold or off_drift > self.improvement_threshold:
            return "drift_pullback"
        return "saturated"

    def decide_next_mode(
        self,
        off_loss: float,
        self_loss: float | None = None,
        on_loss: float | None = None,
    ) -> tuple[str, dict]:
        regime = self.classify_off_regime(off_loss)
        off_improvement = None
        off_drift = None
        if self.prev_off_loss is not None:
            off_improvement = (self.prev_off_loss - off_loss) / (abs(self.prev_off_loss) + self.eps)
            off_drift = (off_loss - self.best_off_loss) / (abs(self.best_off_loss) + self.eps)
        self.prev_off_loss = float(off_loss)
        self.best_off_loss = (
            float(off_loss) if self.best_off_loss is None else min(self.best_off_loss, float(off_loss))
        )

        self_improvement = None
        on_improvement = None
        r_self = None
        r_on = None

        if regime in ("init", "absorbing", "drift_pullback"):
            selected_mode = "off_policy"
            reason = regime
        else:
            if self_loss is None or on_loss is None:
                raise ValueError("Stage 2 saturated decision requires both self_loss and on_loss")
            if not math.isfinite(self_loss) or not math.isfinite(on_loss):
                raise FloatingPointError("Non-finite Stage 2 dev discrepancy")
            self_loss = float(self_loss)
            on_loss = float(on_loss)

            if self.base_self_loss is None or self.base_on_loss is None:
                self.base_self_loss = self_loss
                self.base_on_loss = on_loss
                self.prev_self_loss = self_loss
                self.prev_on_loss = on_loss
                r_self = self_loss / (abs(self.base_self_loss) + self.eps)
                r_on = on_loss / (abs(self.base_on_loss) + self.eps)
                selected_mode = "self_distill"
                reason = "saturated_init"
            else:
                self_improvement = (self.prev_self_loss - self_loss) / (abs(self.prev_self_loss) + self.eps)
                on_improvement = (self.prev_on_loss - on_loss) / (abs(self.prev_on_loss) + self.eps)
                self.prev_self_loss = self_loss
                self.prev_on_loss = on_loss
                r_self = self_loss / (abs(self.base_self_loss) + self.eps)
                r_on = on_loss / (abs(self.base_on_loss) + self.eps)

                if self.last_mode in ("self_distill", "on_policy"):
                    other_mode = "on_policy" if self.last_mode == "self_distill" else "self_distill"
                    last_imp = self_improvement if self.last_mode == "self_distill" else on_improvement
                    if self.consecutive_count >= self.max_consecutive_blocks:
                        selected_mode = other_mode
                        reason = "anti_stuck_max_consecutive"
                    elif last_imp < 0.0:
                        selected_mode = other_mode
                        reason = "anti_stuck_negative_progress"
                    else:
                        selected_mode = "self_distill" if r_self >= r_on else "on_policy"
                        reason = "higher_residual_ratio"
                else:
                    selected_mode = "self_distill" if r_self >= r_on else "on_policy"
                    reason = "higher_residual_ratio"

        self.block_counts[selected_mode] += 1
        if self.last_mode == selected_mode:
            self.consecutive_count += 1
        else:
            self.consecutive_count = 1
        self.last_mode = selected_mode

        info = {
            "off_regime": regime,
            "selected_mode": selected_mode,
            "reason": reason,
            "eval_off_loss": float(off_loss),
            "eval_self_loss": float(self_loss) if self_loss is not None else None,
            "eval_on_loss": float(on_loss) if on_loss is not None else None,
            "best_off_loss": self.best_off_loss,
            "off_improvement": off_improvement,
            "off_drift": off_drift,
            "base_self_loss": self.base_self_loss,
            "base_on_loss": self.base_on_loss,
            "self_improvement": self_improvement,
            "on_improvement": on_improvement,
            "r_self": r_self,
            "r_on": r_on,
            "consecutive_count": self.consecutive_count,
            "block_counts": self.block_counts.copy(),
            "step_counts": self.step_counts.copy(),
        }
        return selected_mode, info

    def record_step(self, mode: str):
        if mode not in self.step_counts:
            raise ValueError(f"Unknown distillation mode: {mode}")
        self.step_counts[mode] += 1

    def record_fallback(self, from_mode: str, to_mode: str):
        if from_mode not in self.block_counts or to_mode not in self.block_counts:
            raise ValueError(f"Unknown fallback mode pair: {from_mode!r} -> {to_mode!r}")
        if self.block_counts[from_mode] > 0:
            self.block_counts[from_mode] -= 1
        self.block_counts[to_mode] += 1
        self.last_mode = to_mode
        self.consecutive_count = 1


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
    teacher_model,
    reference_model,
    dev_dataset,
    device,
    scheduler: BlockScheduler,
    global_step: int,
    block_idx: int,
    student_generator=None,
):
    """Run Stage 1 (and lazily Stage 2 when saturated) and broadcast the next block mode."""
    off_losses = evaluate_mode_discrepancies(
        args,
        tokenizer,
        model,
        teacher_model,
        reference_model,
        dev_dataset,
        device,
        modes=("off_policy",),
        student_generator=None,
    )
    off_loss = off_losses["off_policy"]
    off_regime = scheduler.classify_off_regime(off_loss)

    if off_regime == "saturated":
        stage2_losses = evaluate_mode_discrepancies(
            args,
            tokenizer,
            model,
            teacher_model,
            reference_model,
            dev_dataset,
            device,
            modes=("self_distill", "on_policy"),
            student_generator=student_generator,
        )
        self_loss = stage2_losses["self_distill"]
        on_loss = stage2_losses["on_policy"]
        evaluated_modes = ["off_policy", "self_distill", "on_policy"]
    else:
        self_loss = None
        on_loss = None
        evaluated_modes = ["off_policy"]

    selected_mode, decision_log = scheduler.decide_next_mode(
        off_loss=off_loss,
        self_loss=self_loss,
        on_loss=on_loss,
    )
    selected_mode = _broadcast_mode(selected_mode, device)
    decision_log["selected_mode"] = selected_mode
    decision_log["global_step"] = int(global_step)
    decision_log["block_idx"] = int(block_idx)
    decision_log["evaluated_modes"] = evaluated_modes

    log_str = "scheduler | " + json.dumps(decision_log, sort_keys=True, allow_nan=False)
    print_rank(log_str)
    if args.save and dist.get_rank() == 0:
        save_rank(log_str, os.path.join(args.save, "log.txt"))
        append_json(os.path.join(args.save, "scheduler.jsonl"), decision_log)
    return selected_mode, decision_log
