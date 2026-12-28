"""RIVAD-2: Canonical-CE Online Influence Short-Block Distillation."""

import copy
import json
import os
import random
import time

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer

from common.checkpoints import append_json, checkpoint_milestones, save_checkpoint, write_json
from common.distillm_trainer import evaluate_dev_loss
from common.modeling import (
    get_teacher_model,
    load_ds_config,
    require_shared_vocabulary,
    resolve_training_schedule,
    setup_model_and_optimizer,
)
from common.sampler import SampleGenerator
from common.utils import get_tokenizer, initialize, print_args, print_rank, save_rank
from data_utils.lm_datasets import LMTrainDataset
from methods.rivad.losses import align_response_logits, get_distil_loss
from methods.rivad.on_policy import (
    PromptCursor,
    StudentGenBlockDataset,
    generate_student_block_dataset,
)
from methods.rivad.scheduler import teacher_batch_for_response
from methods.rivad.self_distill import (
    make_reference_model,
    prepare_self_distill_batches,
    refresh_reference_model,
)
from methods.rivad_2.arguments import MODES, get_rivad2_args
from methods.rivad_2.influence_scheduler import (
    InfluenceBlockScheduler,
    SecondMomentTracker,
    SymmetricDevProbe,
    _broadcast_mode,
    run_influence_block_decision,
)

torch.set_num_threads(4)


class CanonicalBatchStream:
    """Continuous shuffled iterator over canonical training data across epochs."""

    def __init__(self, dataset, batch_size, num_workers, dp_rank, dp_world_size):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.dp_rank = dp_rank
        self.dp_world_size = dp_world_size
        self.epoch = 0
        self._iterator = None
        self._reset()

    def _reset(self):
        sampler = DistributedSampler(
            self.dataset,
            shuffle=True,
            drop_last=True,
            rank=self.dp_rank,
            num_replicas=self.dp_world_size,
        )
        sampler.set_epoch(self.epoch)
        loader = DataLoader(
            self.dataset,
            sampler=sampler,
            batch_size=self.batch_size,
            drop_last=True,
            num_workers=self.num_workers,
            collate_fn=self.dataset.collate,
        )
        self._iterator = iter(loader)

    def next_batch(self):
        try:
            return next(self._iterator)
        except StopIteration:
            self.epoch += 1
            self._reset()
            return next(self._iterator)


def _build_stage_plan(
    total_iters: int, mode_schedule: tuple[str, ...]
) -> list[tuple[int, str, int, int]]:
    """Split total_iters evenly across stages -> [(stage_idx, mode, start_step, end_step), ...]."""
    if total_iters < 1:
        raise ValueError("total_iters must be >= 1")
    if not mode_schedule:
        raise ValueError("mode_schedule must be non-empty")
    base, rem = divmod(int(total_iters), len(mode_schedule))
    plan: list[tuple[int, str, int, int]] = []
    cursor = 0
    for stage_idx, mode in enumerate(mode_schedule):
        stage_steps = base + (1 if stage_idx < rem else 0)
        if stage_steps <= 0:
            continue
        plan.append((stage_idx, mode, cursor, cursor + stage_steps))
        cursor += stage_steps
    return plan


def _resolve_scheduled_block(
    completed_steps: int,
    block_size: int,
    stage_plan: list[tuple[int, str, int, int]],
) -> tuple[int, str, int]:
    """Return (stage_idx, mode, block_steps) clamped strictly within the current stage."""
    for stage_idx, mode, start_step, end_step in stage_plan:
        if start_step <= completed_steps < end_step:
            return stage_idx, mode, min(int(block_size), end_step - completed_steps)
    raise ValueError(
        f"completed_steps={completed_steps} out of range for stage_plan ending at {stage_plan[-1][3]}"
    )


def prepare_dataset(args, tokenizer, teacher_tokenizer=None):
    data = {}
    is_adaptive = args.fixed_mode is None and args.mode_schedule is None and not args.random_mode
    needs_self = (
        is_adaptive
        or args.random_mode
        or args.fixed_mode == "self_distill"
        or (args.mode_schedule is not None and "self_distill" in args.mode_schedule)
    )
    ds_mode = "self_distill" if needs_self else "off_policy"
    with_teacher = args.teacher_model_path is not None

    if args.do_train:
        data["train"] = LMTrainDataset(
            args,
            tokenizer,
            args.data_dir,
            "train",
            args.train_num,
            args.train_ratio,
            teacher_tokenizer=teacher_tokenizer,
            with_teacher=with_teacher,
            distill_mode=ds_mode,
        )
        print_rank("train num", len(data["train"]))
        if args.do_valid or is_adaptive:
            dev_args = copy.copy(args)
            data["dev"] = LMTrainDataset(
                dev_args,
                tokenizer,
                args.data_dir,
                "valid",
                args.dev_num,
                args.dev_ratio,
                teacher_tokenizer=teacher_tokenizer,
                with_teacher=with_teacher,
                distill_mode=ds_mode,
            )
    if args.do_eval:
        data["test"] = LMTrainDataset(
            args,
            tokenizer,
            args.data_dir,
            "test",
            args.dev_num,
            args.dev_ratio,
            with_teacher=False,
        )
    return data


def _make_ref_saver(reference_model, reference_eval_step_fn):
    if reference_model is None:
        return None

    def _save_ref(save_dir_path):
        reference_dir = os.path.join(save_dir_path, "self_distill_ref")
        reference_model.save_pretrained(reference_dir, safe_serialization=False)
        with open(os.path.join(save_dir_path, "self_distill_reference.json"), "w") as handle:
            json.dump(
                {
                    "reference_eval_step": reference_eval_step_fn(),
                    "reference_dir": "self_distill_ref",
                },
                handle,
            )

    return _save_ref


def _resolve_warmup_steps(args, is_adaptive: bool) -> int:
    if not is_adaptive:
        return 0
    if args.off_policy_warmup_ratio is not None:
        return min(args.total_iters, max(0, int(round(args.off_policy_warmup_ratio * args.total_iters))))
    return min(args.total_iters, max(0, int(args.warmup_blocks) * int(args.block_size)))


def finetune(args, tokenizer, model, optimizer, lr_scheduler, dataset, device, teacher_model=None):
    del optimizer
    if args.model_parallel:
        raise NotImplementedError

    dp_world_size = dist.get_world_size()
    dp_rank = dist.get_rank()
    is_adaptive = args.fixed_mode is None and args.mode_schedule is None and not args.random_mode
    stage_plan = (
        _build_stage_plan(args.total_iters, args.mode_schedule)
        if args.mode_schedule is not None
        else None
    )
    scheduled_modes = set(args.mode_schedule or ())
    random_mode_rng = random.Random(int(args.seed) + 104729) if args.random_mode else None

    if is_adaptive and (teacher_model is None or "dev" not in dataset):
        raise ValueError("RIVAD-2 adaptive block training requires a teacher model and dev dataset")

    use_on_policy = (
        is_adaptive
        or args.random_mode
        or args.fixed_mode == "on_policy"
        or "on_policy" in scheduled_modes
    )
    use_self_distill = (
        is_adaptive
        or args.random_mode
        or args.fixed_mode == "self_distill"
        or "self_distill" in scheduled_modes
    )
    use_generator = use_on_policy or use_self_distill

    scheduler = InfluenceBlockScheduler() if is_adaptive else None
    moment_tracker = (
        SecondMomentTracker(
            model=model,
            beta2=args.influence_adam_beta2,
            eps=args.influence_adam_eps,
            clip_grad=args.clip_grad,
        )
        if is_adaptive
        else None
    )
    dev_probe = (
        SymmetricDevProbe(
            args=args,
            dev_dataset=dataset["dev"],
            tokenizer=tokenizer,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
        )
        if is_adaptive
        else None
    )

    warmup_steps = _resolve_warmup_steps(args, is_adaptive)

    if stage_plan is not None:
        stage_desc = " -> ".join(
            f"{mode}[{start}:{end}]" for _, mode, start, end in stage_plan
        )
        print_rank(
            f"Start Fine-tuning (RIVAD-2 mode-schedule baseline, total_iters={args.total_iters}, "
            f"block_size={args.block_size}, schedule={stage_desc}, "
            f"train_loss={args.distill_loss_type}, self_train_loss={args.self_distill_loss_type})"
        )
    elif args.random_mode:
        print_rank(
            f"Start Fine-tuning (RIVAD-2 random-mode baseline (1/3,1/3,1/3), "
            f"total_iters={args.total_iters}, block_size={args.block_size}, seed={args.seed}, "
            f"train_loss={args.distill_loss_type}, self_train_loss={args.self_distill_loss_type})"
        )
    else:
        print_rank(
            f"Start Fine-tuning (RIVAD-2 online-influence short-block, total_iters={args.total_iters}, "
            f"warmup_steps={warmup_steps}, block_size={args.block_size}, "
            f"probe_size={args.influence_probe_size}, val_loss=ce, val_canon={args.influence_val_canon_size}, "
            f"probe_loss=fkl, "
            f"train_loss={args.distill_loss_type}, self_train_loss={args.self_distill_loss_type})"
        )

    student_generator = SampleGenerator(args, tokenizer) if use_generator else None
    prompt_cursor = PromptCursor(len(dataset["train"]), seed=args.seed) if use_generator else None
    probe_cursor = (
        PromptCursor(len(dataset["train"]), seed=args.seed + 7919) if is_adaptive else None
    )

    if teacher_model is not None:
        teacher_model.requires_grad_(False)
        teacher_model.eval()

    reference_model = make_reference_model(model.module) if use_self_distill else None
    reference_eval_step = 0
    save_ref_fn = _make_ref_saver(reference_model, lambda: reference_eval_step)
    context_rng = random.Random(args.seed + dp_rank)

    canonical_stream = CanonicalBatchStream(
        dataset["train"], args.batch_size, args.num_workers, dp_rank, dp_world_size
    )
    milestones = checkpoint_milestones(args.total_iters, args.save_fractions)
    milestone_steps = {step for _, step in milestones}
    if milestones and dp_rank == 0:
        write_json(
            os.path.join(args.save, "checkpoint_manifest.json"),
            {
                "total_steps": args.total_iters,
                "checkpoints": [
                    {
                        "fraction": frac,
                        "global_step": step,
                        "path": os.path.abspath(os.path.join(args.save, str(step))),
                    }
                    for frac, step in milestones
                ],
            },
        )

    wall_start = time.perf_counter()
    seconds = {
        "optimization": 0.0,
        "influence_probe": 0.0,
        "student_gen": 0.0,
        "checkpoint": 0.0,
    }
    mode_step_counts = dict.fromkeys(MODES, 0)
    block_counts = dict.fromkeys(MODES, 0)

    completed_steps = 0
    block_idx = 0

    log_loss_sum = torch.zeros(2, dtype=torch.float64, device=device)  # [loss, context_tokens]
    log_micro_count = 0
    log_time = 0.0

    def _run_block(block_mode: str, block_steps: int, decision_log: dict):
        nonlocal completed_steps, block_idx, reference_eval_step, log_loss_sum, log_micro_count, log_time

        # Refresh frozen reference teacher at current checkpoint right before self_distill.
        if block_mode == "self_distill" and reference_model is not None and completed_steps > 0:
            refresh_reference_model(reference_model, model.module)
            reference_eval_step = completed_steps

        # Generate unverified student trajectories for on_policy or self_distill training.
        block_iter = None
        gen_stats = None
        if block_mode in ("on_policy", "self_distill"):
            gen_started = time.perf_counter()
            block_ds, gen_stats = generate_student_block_dataset(
                args=args,
                model=model,
                student_generator=student_generator,
                tokenizer=tokenizer,
                base_dataset=dataset["train"],
                device=device,
                mode=block_mode,
                block_idx=block_idx,
                block_steps=block_steps,
                prompt_cursor=prompt_cursor,
                dp_rank=dp_rank,
                dp_world_size=dp_world_size,
            )
            seconds["student_gen"] += time.perf_counter() - gen_started

            msg = (
                f"student_gen_block | mode: {block_mode} | block: {block_idx} | step: {completed_steps}"
                f" | generated: {gen_stats['generated']}"
                f" | truncated: {gen_stats['truncated']} ({100.0 * gen_stats['truncation_rate']:.1f}%)"
                f" | avg_resp_tok: {gen_stats['avg_response_tokens']:.1f}"
            )
            print_rank(msg)
            save_rank(msg, os.path.join(args.save, "log.txt"))

            block_loader = DataLoader(
                block_ds,
                batch_size=args.batch_size,
                shuffle=False,
                drop_last=False,
                num_workers=0,
                collate_fn=block_ds.collate,
            )
            block_iter = iter(block_loader)

        block_counts[block_mode] += 1
        source_model = reference_model if block_mode == "self_distill" else teacher_model
        block_micro_target = block_steps * args.gradient_accumulation_steps
        block_loss_sum = torch.zeros(2, dtype=torch.float64, device=device)
        block_started = time.perf_counter()

        model.train()
        for _ in range(block_micro_target):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            micro_start = time.time()

            if block_mode in ("on_policy", "self_distill"):
                model_batch, no_model_batch = next(block_iter)
                StudentGenBlockDataset.move_to_device(model_batch, no_model_batch, device)
            else:
                model_batch, no_model_batch, gen_data, t_model_batch, t_no_model_batch = (
                    canonical_stream.next_batch()
                )
                del t_model_batch, t_no_model_batch
                dataset["train"].move_to_device(model_batch, no_model_batch, gen_data, device)

            if block_mode == "self_distill":
                model_batch, no_model_batch, t_model_batch, t_no_model_batch = (
                    prepare_self_distill_batches(
                        args, tokenizer, model_batch, no_model_batch, context_rng
                    )
                )
            else:
                t_model_batch = teacher_batch_for_response(args, model_batch)
                t_no_model_batch = no_model_batch

            outputs = model(**model_batch, use_cache=False, return_dict=True)
            with torch.no_grad():
                teacher_outputs = source_model(**t_model_batch, use_cache=False, return_dict=True)

            student_logits, teacher_logits, response_labels = align_response_logits(
                outputs.logits,
                no_model_batch["label"],
                teacher_outputs.logits,
                t_no_model_batch["label"],
            )
            loss = get_distil_loss(
                args,
                teacher_logits,
                {"label": response_labels},
                student_logits,
                mode=block_mode,
                epoch=canonical_stream.epoch,
            )

            finite = torch.isfinite(loss).long()
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not bool(finite):
                raise FloatingPointError(
                    f"Non-finite loss in mode {block_mode} at step {completed_steps + 1}"
                )

            if moment_tracker is not None:
                with moment_tracker.capture_training_backward():
                    model.backward(loss)
            else:
                model.backward(loss)
            boundary = model.is_gradient_accumulation_boundary()
            if boundary and moment_tracker is not None:
                loss_scale = float(getattr(getattr(model, "optimizer", None), "cur_scale", 1.0) or 1.0)
                moment_tracker.finalize_step(device=device, loss_scale=loss_scale)
            model.step()

            context_tokens = (
                no_model_batch.get("self_distill_context_tokens")
                if block_mode == "self_distill"
                else None
            )
            context_sum = (
                context_tokens.sum() if context_tokens is not None else loss.new_zeros(())
            )
            reduced = torch.stack((loss.detach().double(), context_sum.detach().double()))
            dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
            reduced[0] /= dp_world_size

            log_loss_sum += reduced
            block_loss_sum += reduced
            log_micro_count += 1

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.time() - micro_start
            log_time += elapsed
            seconds["optimization"] += elapsed

            if boundary:
                completed_steps += 1
                global_step = completed_steps
                mode_step_counts[block_mode] += 1
                if student_generator is not None:
                    student_generator.mark_weights_dirty()
                if scheduler is not None:
                    scheduler.record_step(block_mode)

                if global_step % args.log_interval == 0 or global_step == args.total_iters:
                    avg_loss = (log_loss_sum[0] / max(1, log_micro_count)).item()
                    avg_ctx = (log_loss_sum[1] / max(1, log_micro_count)).item()
                    log_str = (
                        f"train | epoch {canonical_stream.epoch:3d} | block {block_idx:3d}"
                        f" | global iter: {global_step:6d}/{args.total_iters:6d}"
                        f" | mode: {block_mode} | loss: {avg_loss:.6f}"
                        f" | lr: {lr_scheduler.get_last_lr()[0]:.4e}"
                        f" | ctx_tok: {avg_ctx:.1f} | step time: {log_time:.2f}s"
                    )
                    print_rank("*" * 100)
                    print_rank(log_str)
                    print_rank("*" * 100)
                    save_rank(log_str, os.path.join(args.save, "log.txt"))
                    log_loss_sum.zero_()
                    log_micro_count = 0
                    log_time = 0.0

                if args.save and (
                    (args.save_interval and global_step % args.save_interval == 0)
                    or global_step in milestone_steps
                    or global_step == args.total_iters
                ):
                    ckpt_started = time.perf_counter()
                    save_checkpoint(args, tokenizer, model, global_step, extra_save_fn=save_ref_fn)
                    seconds["checkpoint"] += time.perf_counter() - ckpt_started

        block_summary = {
            "block_idx": int(block_idx),
            "mode": block_mode,
            "reason": decision_log.get("reason"),
            "block_steps": int(block_steps),
            "end_global_step": int(completed_steps),
            "epoch": int(canonical_stream.epoch),
            "mean_loss": (block_loss_sum[0] / max(1, block_micro_target)).item(),
            "mean_context_tokens": (block_loss_sum[1] / max(1, block_micro_target)).item(),
            "seconds": time.perf_counter() - block_started,
            "student_gen_stats": gen_stats,
        }
        if decision_log.get("stage_idx") is not None:
            block_summary["stage_idx"] = int(decision_log["stage_idx"])
        if args.save and dp_rank == 0:
            append_json(os.path.join(args.save, "block_history.jsonl"), block_summary)
        block_idx += 1

    try:
        # Phase 1: Initial short off_policy warmup (default 1 block) to initialize Adam v_hat.
        if warmup_steps > 0:
            scheduler.record_warmup_block()
            _run_block(
                block_mode="off_policy",
                block_steps=warmup_steps,
                decision_log={"selected_mode": "off_policy", "reason": "off_policy_warmup"},
            )

        # Phase 2: Short-block scheduling loop (adaptive, predetermined stage schedule, or fixed mode).
        while completed_steps < args.total_iters:
            if is_adaptive:
                block_steps = min(args.block_size, args.total_iters - completed_steps)
                probe_started = time.perf_counter()
                block_mode, decision_log = run_influence_block_decision(
                    args=args,
                    tokenizer=tokenizer,
                    model=model,
                    teacher_model=teacher_model,
                    student_generator=student_generator,
                    train_dataset=dataset["train"],
                    dev_probe=dev_probe,
                    probe_cursor=probe_cursor,
                    moment_tracker=moment_tracker,
                    scheduler=scheduler,
                    device=device,
                    global_step=completed_steps,
                    block_idx=block_idx,
                    dp_rank=dp_rank,
                    dp_world_size=dp_world_size,
                )
                if args.do_eval and "test" in dataset:
                    evaluate_dev_loss(
                        args,
                        model,
                        dataset["test"],
                        "test",
                        canonical_stream.epoch,
                        device,
                        global_step=completed_steps,
                    )
                seconds["influence_probe"] += time.perf_counter() - probe_started
            elif stage_plan is not None:
                stage_idx, block_mode, block_steps = _resolve_scheduled_block(
                    completed_steps, args.block_size, stage_plan
                )
                if completed_steps > 0:
                    probe_started = time.perf_counter()
                    if "dev" in dataset:
                        evaluate_dev_loss(
                            args,
                            model,
                            dataset["dev"],
                            "dev",
                            canonical_stream.epoch,
                            device,
                            global_step=completed_steps,
                        )
                    if args.do_eval and "test" in dataset:
                        evaluate_dev_loss(
                            args,
                            model,
                            dataset["test"],
                            "test",
                            canonical_stream.epoch,
                            device,
                            global_step=completed_steps,
                        )
                    seconds["influence_probe"] += time.perf_counter() - probe_started
                decision_log = {
                    "selected_mode": block_mode,
                    "reason": "mode_schedule",
                    "stage_idx": int(stage_idx),
                }
            elif args.random_mode:
                block_steps = min(args.block_size, args.total_iters - completed_steps)
                if completed_steps > 0:
                    probe_started = time.perf_counter()
                    if "dev" in dataset:
                        evaluate_dev_loss(
                            args,
                            model,
                            dataset["dev"],
                            "dev",
                            canonical_stream.epoch,
                            device,
                            global_step=completed_steps,
                        )
                    if args.do_eval and "test" in dataset:
                        evaluate_dev_loss(
                            args,
                            model,
                            dataset["test"],
                            "test",
                            canonical_stream.epoch,
                            device,
                            global_step=completed_steps,
                        )
                    seconds["influence_probe"] += time.perf_counter() - probe_started
                picked = random_mode_rng.choice(MODES)
                block_mode = _broadcast_mode(picked, device)
                decision_log = {
                    "selected_mode": block_mode,
                    "reason": "random_uniform",
                    "global_step": int(completed_steps),
                    "block_idx": int(block_idx),
                    "probs": {m: 1.0 / len(MODES) for m in MODES},
                    "block_counts": block_counts.copy(),
                }
                summary_line = (
                    f"random_mode | block: {block_idx} | step: {completed_steps} | "
                    f"mode: {block_mode} (random_uniform)"
                )
                sched_log = "scheduler | " + json.dumps(decision_log, sort_keys=True, allow_nan=False)
                print_rank(summary_line)
                print_rank(sched_log)
                if args.save and dp_rank == 0:
                    save_rank(summary_line, os.path.join(args.save, "log.txt"))
                    save_rank(sched_log, os.path.join(args.save, "log.txt"))
                    append_json(os.path.join(args.save, "scheduler.jsonl"), decision_log)
            else:
                block_steps = min(args.block_size, args.total_iters - completed_steps)
                if completed_steps > 0:
                    probe_started = time.perf_counter()
                    if "dev" in dataset:
                        evaluate_dev_loss(
                            args,
                            model,
                            dataset["dev"],
                            "dev",
                            canonical_stream.epoch,
                            device,
                            global_step=completed_steps,
                        )
                    if args.do_eval and "test" in dataset:
                        evaluate_dev_loss(
                            args,
                            model,
                            dataset["test"],
                            "test",
                            canonical_stream.epoch,
                            device,
                            global_step=completed_steps,
                        )
                    seconds["influence_probe"] += time.perf_counter() - probe_started
                block_mode = args.fixed_mode
                decision_log = {"selected_mode": block_mode, "reason": "fixed_mode"}

            _run_block(block_mode=block_mode, block_steps=block_steps, decision_log=decision_log)

        summary = {
            "method": "rivad-2",
            "total_steps": int(completed_steps),
            "warmup_steps": int(warmup_steps),
            "warmup_blocks": int(args.warmup_blocks),
            "off_policy_warmup_ratio": args.off_policy_warmup_ratio,
            "block_size": int(args.block_size),
            "influence_probe_size": int(args.influence_probe_size),
            "influence_val_canon_size": int(args.influence_val_canon_size),
            "val_loss_type": "ce",
            "probe_loss_type": "fkl",
            "probe_skew_alpha": float(args.probe_skew_alpha),
            "fixed_mode": args.fixed_mode,
            "random_mode": bool(args.random_mode),
            "mode_schedule": list(args.mode_schedule) if args.mode_schedule is not None else None,
            "stage_plan": (
                [
                    {
                        "stage_idx": int(i),
                        "mode": m,
                        "start_step": int(s),
                        "end_step": int(e),
                    }
                    for i, m, s, e in stage_plan
                ]
                if stage_plan is not None
                else None
            ),
            "distill_loss_type": args.distill_loss_type,
            "self_distill_loss_type": args.self_distill_loss_type,
            "self_distill_context_drop_ratio": args.self_distill_context_drop_ratio,
            "self_distill_context_source": args.self_distill_context_source,
            "moment_tracker_steps": int(moment_tracker.step) if moment_tracker is not None else 0,
            "mode_step_counts": mode_step_counts,
            "block_counts": block_counts,
            "seconds": {**seconds, "training_loop_wall": time.perf_counter() - wall_start},
        }
        if args.save and dp_rank == 0:
            write_json(os.path.join(args.save, "training_summary.json"), summary)
        return model
    finally:
        if moment_tracker is not None:
            moment_tracker.close()
        if student_generator is not None:
            student_generator.close()


def main():
    torch.backends.cudnn.enabled = False
    args = get_rivad2_args(default_type="kd")
    if getattr(args, "use_vllm", False):
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    initialize(args)
    try:
        if dist.get_rank() == 0:
            print_args(args)
            write_json(os.path.join(args.save, "args.json"), vars(args))

        device = torch.cuda.current_device()
        cur_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        save_rank(
            "\n\n" + "=" * 30 + f" RIVAD-2 EXP at {cur_time} " + "=" * 30,
            os.path.join(args.save, "log.txt"),
        )

        ds_config = load_ds_config(args)
        tokenizer = get_tokenizer(args)
        teacher_tokenizer = None
        if args.do_train and args.teacher_model_path:
            teacher_tokenizer = AutoTokenizer.from_pretrained(args.teacher_model_path)
            require_shared_vocabulary(tokenizer, teacher_tokenizer)

        dataset = prepare_dataset(args, tokenizer, teacher_tokenizer)
        if args.do_train:
            resolve_training_schedule(args, len(dataset["train"]), dist.get_world_size())

        model, optimizer, lr_scheduler = setup_model_and_optimizer(
            args, ds_config, device, set_optim=args.do_train
        )

        if not args.do_train:
            if args.do_eval and "test" in dataset:
                evaluate_dev_loss(args, model, dataset["test"], "test", 0, device)
            return

        if args.teacher_model_type is None:
            args.teacher_model_type = args.model_type

        teacher_model = get_teacher_model(args, device) if args.teacher_model_path else None
        finetune(args, tokenizer, model, optimizer, lr_scheduler, dataset, device, teacher_model=teacher_model)
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
