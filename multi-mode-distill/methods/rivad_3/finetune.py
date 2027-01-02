"""RIVAD-3: Information-Theoretic Bridge Decomposition & Soft Mode Mixing."""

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
from methods.rivad.losses import align_response_logits, get_distil_loss, resolve_loss_type
from methods.rivad.on_policy import (
    PromptCursor,
    StudentGenBlockDataset,
    generate_student_block_dataset,
)
from methods.rivad.scheduler import teacher_batch_for_response
from methods.rivad_3.arguments import MODES, get_rivad3_args
from methods.rivad_3.bridge_scheduler import (
    BridgeDevEvaluator,
    BridgeSoftScheduler,
    allocate_block_steps,
    broadcast_mode,
    interleave_step_modes,
    run_bridge_block_decision,
)
from methods.rivad_3.contrastive_router import (
    ContrastivePairBlockDataset,
    build_contrastive_block_dataset,
    compute_contrastive_kd_loss,
)
from methods.rivad_3.instance_router import (
    Instance3RegimeBlockDataset,
    build_instance_3regime_block_dataset,
    calibrate_teacher_trust_region,
    compute_mixed_regime_loss,
    filter_train_dataset_longest_k,
    verify_dataset_teacher_correctness,
)
from methods.rivad_3.pad_loss import pad_opd_loss
from methods.rivad_3.self_distill import (
    ema_update_reference_model,
    make_reference_model,
    prepare_self_distill_batches,
    refresh_reference_model,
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


def _is_adaptive(args) -> bool:
    return (
        args.fixed_mode is None
        and args.mode_schedule is None
        and not args.random_mode
        and not args.uniform_mix
    )


def prepare_dataset(args, tokenizer, teacher_tokenizer=None):
    data = {}
    is_adaptive = _is_adaptive(args)
    needs_self = (
        is_adaptive
        or args.routing_strategy == "contrastive"
        or args.random_mode
        or args.uniform_mix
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
        longest_k = int(getattr(args, "train_longest_k", 0) or 0)
        if longest_k > 0:
            data["train"], filter_stats = filter_train_dataset_longest_k(data["train"], longest_k)
            if filter_stats.get("enabled"):
                print_rank(
                    f"train_filter_longest_k | kept={filter_stats['kept']}/{filter_stats['original_total']}"
                    f" | dropped={filter_stats['dropped']}"
                    f" | min_kept_chars={filter_stats['min_kept_chars']}"
                    f" | max_dropped_chars={filter_stats['max_dropped_chars']}"
                    f" | mean_kept_chars={filter_stats['mean_kept_chars']:.1f}"
                )
        print_rank("train num", len(data["train"]))
        needs_dev = args.do_valid or (
            is_adaptive
            and (
                args.routing_strategy == "bridge"
                or (
                    args.routing_strategy == "instance_3regime"
                    and args.instance_student_criterion == "teacher_nll"
                    and not args.instance_keep_student_rollout
                )
            )
        )
        if needs_dev:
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
    is_adaptive = _is_adaptive(args)
    is_contrastive = is_adaptive and args.routing_strategy == "contrastive"
    is_instance_3regime = is_adaptive and args.routing_strategy == "instance_3regime"
    is_bridge_adaptive = is_adaptive and args.routing_strategy == "bridge"
    stage_plan = (
        _build_stage_plan(args.total_iters, args.mode_schedule)
        if args.mode_schedule is not None
        else None
    )
    scheduled_modes = set(args.mode_schedule or ())
    random_mode_rng = random.Random(int(args.seed) + 104729) if args.random_mode else None

    if is_adaptive and teacher_model is None:
        raise ValueError("RIVAD-3 adaptive training requires a teacher model")
    if is_bridge_adaptive and "dev" not in dataset:
        raise ValueError("RIVAD-3 adaptive bridge training requires a dev dataset")
    needs_trust_calibration = (
        is_instance_3regime
        and args.instance_student_criterion == "teacher_nll"
        and not args.instance_keep_student_rollout
    )
    if needs_trust_calibration and "dev" not in dataset:
        raise ValueError("instance_3regime with teacher_nll criterion requires a dev dataset for trust-region calibration")

    use_on_policy = (
        is_adaptive
        or args.random_mode
        or args.uniform_mix
        or args.fixed_mode == "on_policy"
        or "on_policy" in scheduled_modes
    )
    use_self_distill = (
        is_adaptive
        or args.random_mode
        or args.uniform_mix
        or args.fixed_mode == "self_distill"
        or "self_distill" in scheduled_modes
    )
    use_generator = use_on_policy or use_self_distill

    scheduler = (
        BridgeSoftScheduler(
            ema_lambda=args.bridge_ema,
            gamma=args.bridge_gamma,
            eps=args.bridge_eps,
            hard_switch=args.hard_switch,
            disable_bridge_gate=args.disable_bridge_gate,
            privileged_source=args.privileged_source,
        )
        if is_bridge_adaptive
        else None
    )
    dev_evaluator = (
        BridgeDevEvaluator(
            args=args,
            dev_dataset=dataset["dev"],
            tokenizer=tokenizer,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
        )
        if is_bridge_adaptive
        else None
    )

    warmup_steps = _resolve_warmup_steps(args, is_adaptive)

    if stage_plan is not None:
        stage_desc = " -> ".join(
            f"{mode}[{start}:{end}]" for _, mode, start, end in stage_plan
        )
        print_rank(
            f"Start Fine-tuning (RIVAD-3 mode-schedule baseline, total_iters={args.total_iters}, "
            f"block_size={args.block_size}, schedule={stage_desc}, "
            f"privileged_source={args.privileged_source}, "
            f"train_loss={args.distill_loss_type}, self_train_loss={args.self_distill_loss_type}, "
            f"self_ema_tau={args.self_distill_ema_tau}, self_keep_final={args.self_distill_keep_final_step})"
        )
    elif args.uniform_mix:
        print_rank(
            f"Start Fine-tuning (RIVAD-3 uniform-mix baseline (1/3,1/3,1/3 interleaved), "
            f"total_iters={args.total_iters}, block_size={args.block_size}, "
            f"privileged_source={args.privileged_source}, "
            f"train_loss={args.distill_loss_type}, self_train_loss={args.self_distill_loss_type}, "
            f"self_ema_tau={args.self_distill_ema_tau}, self_keep_final={args.self_distill_keep_final_step})"
        )
    elif args.random_mode:
        print_rank(
            f"Start Fine-tuning (RIVAD-3 random-mode baseline (1/3,1/3,1/3), "
            f"total_iters={args.total_iters}, block_size={args.block_size}, seed={args.seed}, "
            f"privileged_source={args.privileged_source}, "
            f"train_loss={args.distill_loss_type}, self_train_loss={args.self_distill_loss_type}, "
            f"self_ema_tau={args.self_distill_ema_tau}, self_keep_final={args.self_distill_keep_final_step})"
        )
    elif args.fixed_mode is not None:
        print_rank(
            f"Start Fine-tuning (RIVAD-3 fixed-mode={args.fixed_mode}, "
            f"total_iters={args.total_iters}, block_size={args.block_size}, "
            f"privileged_source={args.privileged_source}, "
            f"train_loss={args.distill_loss_type}, self_train_loss={args.self_distill_loss_type}, "
            f"self_ema_tau={args.self_distill_ema_tau}, self_keep_final={args.self_distill_keep_final_step})"
        )
    elif is_contrastive:
        print_rank(
            f"Start Fine-tuning (RIVAD-3 contrastive routing, mode={args.contrastive_mode}, "
            f"total_iters={args.total_iters}, block_size={args.block_size}, "
            f"train_num={len(dataset['train'])}, train_longest_k={args.train_longest_k}, "
            f"num_rollouts={1 if args.contrastive_mode == 'distillm2' else args.contrastive_num_rollouts}, "
            f"pos_w={args.contrastive_pos_weight}, gradual_beta={args.contrastive_gradual_beta}, "
            f"base_a1={args.contrastive_base_alpha_1}, base_a2={args.contrastive_base_alpha_2}, "
            f"adaptive_alpha={args.contrastive_adaptive_alpha}, "
            f"margin_w={args.contrastive_margin_weight}, "
            f"margin_beta={args.contrastive_margin_beta}, margin_gamma={args.contrastive_margin_gamma}, "
            f"skew_alpha={args.skew_alpha}, batch_size={args.batch_size} ({args.batch_size // 2} pairs/micro))"
        )
    elif is_instance_3regime:
        print_rank(
            f"Start Fine-tuning (RIVAD-3 instance_3regime routing, total_iters={args.total_iters}, "
            f"warmup_steps={warmup_steps}, block_size={args.block_size}, "
            f"train_num={len(dataset['train'])}, train_longest_k={args.train_longest_k}, "
            f"student_criterion={args.instance_student_criterion}, "
            f"trust_kappa={args.instance_trust_kappa}, "
            f"keep_student_rollout={args.instance_keep_student_rollout}, "
            f"allow_priv_sft_fallback={args.instance_allow_priv_sft_fallback}, "
            f"require_boxed={not args.instance_no_require_boxed}, "
            f"priv_context_mode={args.instance_priv_context_mode}, "
            f"disable_privileged={args.instance_disable_privileged}, "
            f"privileged_source={args.privileged_source}, "
            f"train_loss={args.distill_loss_type}, self_train_loss={args.self_distill_loss_type}, "
            f"self_ema_tau={args.self_distill_ema_tau}, self_keep_final={args.self_distill_keep_final_step})"
        )
    else:
        print_rank(
            f"Start Fine-tuning (RIVAD-3 bridge decomposition + soft mix, total_iters={args.total_iters}, "
            f"warmup_steps={warmup_steps}, block_size={args.block_size}, "
            f"bridge_dev_size={args.bridge_dev_size}, ema={args.bridge_ema}, gamma={args.bridge_gamma}, "
            f"privileged_source={args.privileged_source}, "
            f"hard_switch={args.hard_switch}, disable_bridge_gate={args.disable_bridge_gate}, "
            f"train_loss={args.distill_loss_type}, self_train_loss={args.self_distill_loss_type}, "
            f"self_ema_tau={args.self_distill_ema_tau}, self_keep_final={args.self_distill_keep_final_step})"
        )

    student_generator = SampleGenerator(args, tokenizer) if use_generator else None
    prompt_cursor = PromptCursor(len(dataset["train"]), seed=args.seed) if use_generator else None

    if teacher_model is not None:
        teacher_model.requires_grad_(False)
        teacher_model.eval()

    reference_model = (
        make_reference_model(model.module)
        if (use_self_distill and args.privileged_source == "student")
        else None
    )
    reference_eval_step = 0
    save_ref_fn = _make_ref_saver(reference_model, lambda: reference_eval_step)
    context_rng = random.Random(args.seed + dp_rank)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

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
        "bridge_eval": 0.0,
        "student_gen": 0.0,
        "checkpoint": 0.0,
    }
    mode_step_counts = dict.fromkeys(MODES, 0)
    block_counts = dict.fromkeys(MODES, 0)
    active_block_counts = dict.fromkeys(MODES, 0)
    regime_sample_counts = {
        "on_policy": 0,
        "off_policy": 0,
        "self_distill": 0,
        "priv_on_student": 0,
        "priv_on_sft": 0,
    }
    regime_cell_counts = (
        {
            "tc_sc": 0,
            "tc_sw_on": 0,
            "tc_sw_off": 0,
            "tw_sc_priv": 0,
            "tw_sw_priv": 0,
        }
        if (is_instance_3regime and args.instance_student_criterion in ("verifier_2x2", "pure_on_gated"))
        else None
    )
    contrastive_case_counts = {
        "case1_mixed": 0,
        "case2_all_correct": 0,
        "case3_all_wrong": 0,
        "case1_priv": 0,
        "case2_priv": 0,
        "case3_priv": 0,
    }
    contrastive_total_pairs = 0
    contrastive_alpha_state: dict[str, float | None] = {
        "logp_logq": None,
        "logq_logp": None,
    }
    total_skipped_samples = 0
    teacher_correct_flags = None
    teacher_verify_stats = None
    trust_threshold = None
    trust_calibration_stats = None
    train_filter_stats = getattr(dataset["train"], "filter_stats", None)

    if is_contrastive and args.contrastive_mode == "outcome_priv":
        train_raw = getattr(dataset["train"], "raw", None)
        if not train_raw or len(train_raw) != len(dataset["train"]):
            raise ValueError(
                "contrastive outcome_priv routing requires JSONL metadata (`dataset['train'].raw`) "
                "aligned with training examples"
            )
        teacher_correct_flags, teacher_verify_stats = verify_dataset_teacher_correctness(
            raw_records=train_raw,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            device=device,
            num_workers=args.instance_teacher_verify_workers,
            timeout=args.instance_verify_timeout,
            allow_string_fallback=True,
        )
        verify_line = (
            f"teacher_verify | total={teacher_verify_stats['total']}"
            f" | correct={teacher_verify_stats['teacher_correct']} ({100.0 * teacher_verify_stats['teacher_accuracy']:.2f}%)"
            f" | wrong_regime3={teacher_verify_stats['teacher_wrong']} ({100.0 * teacher_verify_stats['regime3_ratio']:.2f}%)"
            f" | fast={teacher_verify_stats['fast_matched']}"
            f" | sym={teacher_verify_stats['symbolic_matched']}/{teacher_verify_stats['symbolic_checked']}"
            f" | backend={teacher_verify_stats['verifier_backend']}"
            f" | time={teacher_verify_stats['seconds']:.2f}s"
        )
        print_rank(verify_line)
        if args.save and dp_rank == 0:
            save_rank(verify_line, os.path.join(args.save, "log.txt"))
            write_json(os.path.join(args.save, "teacher_verification.json"), teacher_verify_stats)

    if is_instance_3regime:
        train_raw = getattr(dataset["train"], "raw", None)
        if args.instance_disable_privileged:
            teacher_correct_flags = [True] * len(dataset["train"])
            teacher_verify_stats = {
                "disabled": True,
                "total": int(len(dataset["train"])),
                "teacher_correct": int(len(dataset["train"])),
                "teacher_wrong": 0,
                "regime3_ratio": 0.0,
            }
            verify_line = (
                f"teacher_verify | disabled=True (2-regime On<->Off) | total={len(dataset['train'])}"
            )
        else:
            if not train_raw or len(train_raw) != len(dataset["train"]):
                raise ValueError(
                    "instance_3regime routing requires JSONL metadata (`dataset['train'].raw`) "
                    "aligned with training examples"
                )
            teacher_correct_flags, teacher_verify_stats = verify_dataset_teacher_correctness(
                raw_records=train_raw,
                dp_rank=dp_rank,
                dp_world_size=dp_world_size,
                device=device,
                num_workers=args.instance_teacher_verify_workers,
                timeout=args.instance_verify_timeout,
                allow_string_fallback=True,
            )
            verify_line = (
                f"teacher_verify | total={teacher_verify_stats['total']}"
                f" | correct={teacher_verify_stats['teacher_correct']} ({100.0 * teacher_verify_stats['teacher_accuracy']:.2f}%)"
                f" | wrong_regime3={teacher_verify_stats['teacher_wrong']} ({100.0 * teacher_verify_stats['regime3_ratio']:.2f}%)"
                f" | no_boxed_t={teacher_verify_stats['teacher_no_boxed']}"
                f" | no_boxed_g={teacher_verify_stats['gold_no_boxed']}"
                f" | fast={teacher_verify_stats['fast_matched']}"
                f" | sym={teacher_verify_stats['symbolic_matched']}/{teacher_verify_stats['symbolic_checked']}"
                f" | backend={teacher_verify_stats['verifier_backend']}"
                f" | time={teacher_verify_stats['seconds']:.2f}s"
            )
        print_rank(verify_line)
        if args.save and dp_rank == 0:
            save_rank(verify_line, os.path.join(args.save, "log.txt"))
            write_json(os.path.join(args.save, "teacher_verification.json"), teacher_verify_stats)

        if needs_trust_calibration:
            trust_threshold, trust_calibration_stats = calibrate_teacher_trust_region(
                teacher_model=teacher_model,
                args=args,
                dev_dataset=dataset["dev"],
                pad_id=pad_id,
                device=device,
                dp_rank=dp_rank,
                dp_world_size=dp_world_size,
            )
            calib_line = (
                f"trust_region_calib | dev_size={trust_calibration_stats['dev_size']}"
                f" | mu_T={trust_calibration_stats['mu_t']:.4f}"
                f" | sigma_T={trust_calibration_stats['sigma_t']:.4f}"
                f" | kappa={trust_calibration_stats['kappa']:.2f}"
                f" | tau_trust={trust_calibration_stats['trust_threshold']:.4f}"
                f" | time={trust_calibration_stats['seconds']:.2f}s"
            )
            print_rank(calib_line)
            if args.save and dp_rank == 0:
                save_rank(calib_line, os.path.join(args.save, "log.txt"))
                write_json(
                    os.path.join(args.save, "trust_region_calibration.json"),
                    trust_calibration_stats,
                )

    completed_steps = 0
    block_idx = 0

    log_loss_sum = torch.zeros(2, dtype=torch.float64, device=device)  # [loss, context_tokens]
    log_micro_count = 0
    log_pad_sum = {"mean_prefix_w": 0.0, "decayed_frac": 0.0, "mean_lam": 0.0, "mean_H": 0.0}
    log_pad_count = 0
    log_time = 0.0

    def _run_mixed_block(step_plan: list[str], decision_log: dict):
        nonlocal completed_steps, block_idx, reference_eval_step, log_loss_sum, log_micro_count, log_pad_count, log_time

        step_alloc = {m: step_plan.count(m) for m in MODES}
        block_steps = len(step_plan)
        if block_steps == 0:
            return
        dominant_mode = decision_log.get("selected_mode") or max(
            MODES, key=lambda m: (step_alloc[m], -MODES.index(m))
        )

        # 1 single batched student generation call for all rollout steps (self_distill + on_policy).
        rollout_steps = step_alloc["self_distill"] + step_alloc["on_policy"]
        self_iter = None
        on_iter = None
        gen_stats = None
        if rollout_steps > 0:
            gen_mode = "self_distill" if step_alloc["self_distill"] > 0 else "on_policy"
            gen_started = time.perf_counter()
            block_ds, gen_stats = generate_student_block_dataset(
                args=args,
                model=model,
                student_generator=student_generator,
                tokenizer=tokenizer,
                base_dataset=dataset["train"],
                device=device,
                mode=gen_mode,
                block_idx=block_idx,
                block_steps=rollout_steps,
                prompt_cursor=prompt_cursor,
                dp_rank=dp_rank,
                dp_world_size=dp_world_size,
            )
            seconds["student_gen"] += time.perf_counter() - gen_started

            if step_alloc["self_distill"] > 0 and step_alloc["on_policy"] > 0:
                gen_stats["mode"] = "mixed_rollout"
            gen_stats["self_distill_steps"] = int(step_alloc["self_distill"])
            gen_stats["on_policy_steps"] = int(step_alloc["on_policy"])

            msg = (
                f"student_gen_block | mode: {gen_stats['mode']} | block: {block_idx} | step: {completed_steps}"
                f" | self_steps: {step_alloc['self_distill']} | on_steps: {step_alloc['on_policy']}"
                f" | generated: {gen_stats['generated']}"
                f" | truncated: {gen_stats['truncated']} ({100.0 * gen_stats['truncation_rate']:.1f}%)"
                f" | avg_resp_tok: {gen_stats['avg_response_tokens']:.1f}"
            )
            if (
                args.block_size >= args.log_interval
                or block_idx == 0
                or (completed_steps + block_steps) % args.log_interval == 0
                or (completed_steps + block_steps) >= args.total_iters
            ):
                print_rank(msg)
            save_rank(msg, os.path.join(args.save, "log.txt"))

            micro_samples_per_step = args.batch_size * args.gradient_accumulation_steps
            self_n = step_alloc["self_distill"] * micro_samples_per_step
            if self_n > 0:
                self_ds = StudentGenBlockDataset(
                    block_ds.samples[:self_n],
                    pad_id,
                    args.model_type,
                    include_self_distill_meta=True,
                )
                self_loader = DataLoader(
                    self_ds,
                    batch_size=args.batch_size,
                    shuffle=False,
                    drop_last=False,
                    num_workers=0,
                    collate_fn=self_ds.collate,
                )
                self_iter = iter(self_loader)

            if step_alloc["on_policy"] > 0:
                on_ds = StudentGenBlockDataset(
                    block_ds.samples[self_n:],
                    pad_id,
                    args.model_type,
                    include_self_distill_meta=False,
                )
                on_loader = DataLoader(
                    on_ds,
                    batch_size=args.batch_size,
                    shuffle=False,
                    drop_last=False,
                    num_workers=0,
                    collate_fn=on_ds.collate,
                )
                on_iter = iter(on_loader)

        block_counts[dominant_mode] += 1
        for mode in MODES:
            if step_alloc[mode] > 0:
                active_block_counts[mode] += 1

        block_micro_target = block_steps * args.gradient_accumulation_steps
        block_loss_sum = torch.zeros(2, dtype=torch.float64, device=device)
        block_mode_loss_sum = {m: torch.zeros(1, dtype=torch.float64, device=device) for m in MODES}
        block_mode_micro = dict.fromkeys(MODES, 0)
        block_started = time.perf_counter()

        model.train()
        for step_mode in step_plan:
            source_model = (
                reference_model
                if (step_mode == "self_distill" and args.privileged_source == "student")
                else teacher_model
            )
            for _ in range(args.gradient_accumulation_steps):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                micro_start = time.time()

                if step_mode == "self_distill":
                    model_batch, no_model_batch = next(self_iter)
                    StudentGenBlockDataset.move_to_device(model_batch, no_model_batch, device)
                elif step_mode == "on_policy":
                    model_batch, no_model_batch = next(on_iter)
                    StudentGenBlockDataset.move_to_device(model_batch, no_model_batch, device)
                else:
                    model_batch, no_model_batch, gen_data, t_model_batch, t_no_model_batch = (
                        canonical_stream.next_batch()
                    )
                    del t_model_batch, t_no_model_batch
                    dataset["train"].move_to_device(model_batch, no_model_batch, gen_data, device)

                if step_mode == "self_distill":
                    model_batch, no_model_batch, t_model_batch, t_no_model_batch = (
                        prepare_self_distill_batches(
                            args, tokenizer, model_batch, no_model_batch, context_rng
                        )
                    )
                    if args.privileged_source == "teacher":
                        t_model_batch = teacher_batch_for_response(args, t_model_batch)
                else:
                    t_model_batch = teacher_batch_for_response(args, model_batch)
                    t_no_model_batch = no_model_batch

                outputs = model(**model_batch, use_cache=False, return_dict=True)
                with torch.no_grad():
                    teacher_outputs = source_model(
                        **t_model_batch, use_cache=False, return_dict=True
                    )

                student_logits, teacher_logits, response_labels = align_response_logits(
                    outputs.logits,
                    no_model_batch["label"],
                    teacher_outputs.logits,
                    t_no_model_batch["label"],
                )
                step_pad_m = None
                if resolve_loss_type(args, mode=step_mode) == "pad_opd":
                    seq_lens = [int(x) for x in (no_model_batch["label"] != -100).sum(dim=-1).tolist()]
                    loss, step_pad_m = pad_opd_loss(
                        student_logits,
                        teacher_logits,
                        response_labels,
                        seq_lens,
                        args,
                        return_metrics=True,
                    )
                else:
                    loss = get_distil_loss(
                        args,
                        teacher_logits,
                        {"label": response_labels},
                        student_logits,
                        mode=step_mode,
                        epoch=canonical_stream.epoch,
                    )

                finite = torch.isfinite(loss).long()
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not bool(finite):
                    raise FloatingPointError(
                        f"Non-finite loss in mode {step_mode} at step {completed_steps + 1}"
                    )

                model.backward(loss)
                boundary = model.is_gradient_accumulation_boundary()
                model.step()

                context_tokens = (
                    no_model_batch.get("self_distill_context_tokens")
                    if step_mode == "self_distill"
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
                block_mode_loss_sum[step_mode] += reduced[0]
                block_mode_micro[step_mode] += 1
                log_micro_count += 1
                if step_pad_m is not None:
                    for pk in log_pad_sum:
                        log_pad_sum[pk] += float(step_pad_m[pk])
                    log_pad_count += 1

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed = time.time() - micro_start
                log_time += elapsed
                seconds["optimization"] += elapsed

                if boundary:
                    completed_steps += 1
                    global_step = completed_steps
                    mode_step_counts[step_mode] += 1
                    if student_generator is not None:
                        student_generator.mark_weights_dirty()
                    if scheduler is not None:
                        scheduler.record_step(step_mode)

                    if global_step % args.log_interval == 0 or global_step == args.total_iters:
                        avg_loss = (log_loss_sum[0] / max(1, log_micro_count)).item()
                        avg_ctx = (log_loss_sum[1] / max(1, log_micro_count)).item()
                        pad_part = ""
                        if log_pad_count > 0:
                            pad_part = (
                                f" | pad_pw: {log_pad_sum['mean_prefix_w'] / log_pad_count:.3f}"
                                f" | pad_dec: {100.0 * log_pad_sum['decayed_frac'] / log_pad_count:.1f}%"
                                f" | pad_lam: {log_pad_sum['mean_lam'] / log_pad_count:.3f}"
                            )
                            for pk in log_pad_sum:
                                log_pad_sum[pk] = 0.0
                            log_pad_count = 0
                        log_str = (
                            f"train | epoch {canonical_stream.epoch:3d} | block {block_idx:3d}"
                            f" | global iter: {global_step:6d}/{args.total_iters:6d}"
                            f" | mode: {step_mode} | loss: {avg_loss:.6f}"
                            f" | lr: {lr_scheduler.get_last_lr()[0]:.4e}"
                            f" | ctx_tok: {avg_ctx:.1f}{pad_part} | step time: {log_time:.2f}s"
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

        per_mode_mean_loss = {
            m: (
                (block_mode_loss_sum[m] / block_mode_micro[m]).item()
                if block_mode_micro[m] > 0
                else None
            )
            for m in MODES
        }
        block_summary = {
            "block_idx": int(block_idx),
            "mode": dominant_mode,
            "reason": decision_log.get("reason"),
            "block_steps": int(block_steps),
            "step_allocation": {m: int(step_alloc[m]) for m in MODES},
            "weights": decision_log.get("weights"),
            "end_global_step": int(completed_steps),
            "epoch": int(canonical_stream.epoch),
            "mean_loss": (block_loss_sum[0] / max(1, block_micro_target)).item(),
            "per_mode_mean_loss": per_mode_mean_loss,
            "mean_context_tokens": (block_loss_sum[1] / max(1, block_micro_target)).item(),
            "seconds": time.perf_counter() - block_started,
            "student_gen_stats": gen_stats,
        }
        if decision_log.get("stage_idx") is not None:
            block_summary["stage_idx"] = int(decision_log["stage_idx"])
        if args.save and dp_rank == 0:
            append_json(os.path.join(args.save, "block_history.jsonl"), block_summary)
        block_idx += 1

    def _run_instance_3regime_block(block_steps: int):
        nonlocal completed_steps, block_idx, log_loss_sum, log_micro_count, log_pad_count, log_time, total_skipped_samples

        if block_steps <= 0:
            return
        block_started = time.perf_counter()

        gen_started = time.perf_counter()
        block_ds, gen_stats = build_instance_3regime_block_dataset(
            args=args,
            model=model,
            student_generator=student_generator,
            tokenizer=tokenizer,
            base_dataset=dataset["train"],
            teacher_correct_flags=teacher_correct_flags,
            device=device,
            block_idx=block_idx,
            block_steps=block_steps,
            prompt_cursor=prompt_cursor,
            context_rng=context_rng,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            teacher_model=teacher_model,
            trust_threshold=trust_threshold,
        )
        seconds["student_gen"] += time.perf_counter() - gen_started

        rc = gen_stats["regime_counts"]
        rw = gen_stats["regime_weights"]
        for m in MODES:
            regime_sample_counts[m] += int(rc[m])
        regime_sample_counts["priv_on_student"] += int(gen_stats["priv_on_student"])
        regime_sample_counts["priv_on_sft"] += int(gen_stats["priv_on_sft"])
        cell_counts = gen_stats.get("cell_counts")
        if regime_cell_counts is not None and isinstance(cell_counts, dict):
            for ck in regime_cell_counts:
                regime_cell_counts[ck] += int(cell_counts.get(ck, 0))
        tw_sw_skipped = int(gen_stats.get("tw_sw_skipped") or 0)
        dropped_teacher_wrong = int(gen_stats.get("dropped_teacher_wrong") or 0)
        resampled_pad = int(gen_stats.get("resampled_pad") or 0)
        total_skipped_samples += tw_sw_skipped + dropped_teacher_wrong

        dominant_mode = max(MODES, key=lambda m: (rc[m], -MODES.index(m)))
        block_counts[dominant_mode] += 1
        for m in MODES:
            if rc[m] > 0:
                active_block_counts[m] += 1

        decision_log = {
            "selected_mode": dominant_mode,
            "reason": gen_stats["mode"],
            "block_idx": int(block_idx),
            "block_steps": int(block_steps),
            "global_step": int(completed_steps),
            "weights": rw,
            "regime_counts": rc,
            "priv_on_student": int(gen_stats["priv_on_student"]),
            "priv_on_sft": int(gen_stats["priv_on_sft"]),
            "student_valid_rate": float(gen_stats["student_valid_rate"]),
            "student_correct_rate": gen_stats.get("student_correct_rate"),
            "cell_counts": cell_counts,
            "tw_sw_skipped": tw_sw_skipped,
            "dropped_teacher_wrong": dropped_teacher_wrong,
            "resampled_pad": resampled_pad,
            "truncation_rate": float(gen_stats["truncation_rate"]),
            "avg_response_tokens": float(gen_stats["avg_response_tokens"]),
            "avg_context_tokens": float(gen_stats["avg_context_tokens"]),
            "teacher_correct": int(gen_stats["teacher_correct"]),
            "teacher_wrong": int(gen_stats["teacher_wrong"]),
            "avg_rollout_nll": gen_stats.get("avg_rollout_nll"),
            "trust_threshold": gen_stats.get("trust_threshold"),
            "out_of_trust_rate": gen_stats.get("out_of_trust_rate"),
            "gen_seconds": time.perf_counter() - gen_started,
        }
        nll_part = ""
        if gen_stats.get("avg_rollout_nll") is not None and gen_stats.get("trust_threshold") is not None:
            nll_part = (
                f" | nll={gen_stats['avg_rollout_nll']:.3f}/{gen_stats['trust_threshold']:.3f}"
                f" (oot={100.0 * (gen_stats.get('out_of_trust_rate') or 0.0):.1f}%)"
            )
        v2x2_part = ""
        if cell_counts is not None and gen_stats.get("student_correct_rate") is not None:
            v2x2_part = (
                f" | stu_acc={100.0 * gen_stats['student_correct_rate']:.1f}%"
                f" | cells=(tc_sc={cell_counts['tc_sc']},tc_sw_on={cell_counts['tc_sw_on']},"
                f"tc_sw_off={cell_counts['tc_sw_off']},tw_sc={cell_counts['tw_sc_priv']},tw_sw={cell_counts['tw_sw_priv']})"
            )
        skip_part = ""
        if tw_sw_skipped > 0:
            skip_part += f" | skip_tw_sw={tw_sw_skipped}"
        if dropped_teacher_wrong > 0:
            skip_part += f" | drop_tw={dropped_teacher_wrong}"
        if resampled_pad > 0:
            skip_part += f" | pad={resampled_pad}"
        summary_line = (
            f"{gen_stats['mode']} | block: {block_idx} | step: {completed_steps}"
            f" | w=(off={rw['off_policy']:.3f}, priv={rw['self_distill']:.3f}, on={rw['on_policy']:.3f})"
            f" | n=(off={rc['off_policy']}, priv={rc['self_distill']}[stu={gen_stats['priv_on_student']},sft={gen_stats['priv_on_sft']}], on={rc['on_policy']})"
            f" | valid={100.0 * gen_stats['student_valid_rate']:.1f}%"
            f" | trunc={100.0 * gen_stats['truncation_rate']:.1f}%"
            f"{nll_part}"
            f"{v2x2_part}"
            f"{skip_part}"
            f" | avg_tok={gen_stats['avg_response_tokens']:.1f}"
            f" | ctx_tok={gen_stats['avg_context_tokens']:.1f}"
        )
        sched_log = "scheduler | " + json.dumps(decision_log, sort_keys=True, allow_nan=False)
        if (
            args.block_size >= args.log_interval
            or block_idx == 0
            or (completed_steps + block_steps) % args.log_interval == 0
            or (completed_steps + block_steps) >= args.total_iters
        ):
            print_rank(summary_line)
            print_rank(sched_log)
        if args.save and dp_rank == 0:
            save_rank(summary_line, os.path.join(args.save, "log.txt"))
            save_rank(sched_log, os.path.join(args.save, "log.txt"))
            append_json(os.path.join(args.save, "scheduler.jsonl"), decision_log)

        block_micro_target = block_steps * args.gradient_accumulation_steps
        block_loss_sum = torch.zeros(2, dtype=torch.float64, device=device)
        block_mode_loss_sum = {m: torch.zeros(1, dtype=torch.float64, device=device) for m in MODES}
        block_mode_micro = dict.fromkeys(MODES, 0)
        cursor = 0
        micro_step_modes: list[str] = []

        model.train()
        for _ in range(block_steps):
            micro_step_modes.clear()
            for _ in range(args.gradient_accumulation_steps):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                micro_start = time.time()

                batch_items = block_ds.items[cursor : cursor + args.batch_size]
                cursor += args.batch_size
                (
                    model_batch,
                    no_model_batch,
                    t_model_batch,
                    t_no_model_batch,
                    row_modes,
                    context_tokens,
                ) = Instance3RegimeBlockDataset.collate(
                    batch_items,
                    pad_id=pad_id,
                    model_type=args.model_type,
                    max_length=args.max_length,
                    t_max_length=args.t_max_length,
                    device=device,
                )
                micro_step_modes.extend(row_modes)
                t_model_batch = teacher_batch_for_response(args, t_model_batch)

                outputs = model(**model_batch, use_cache=False, return_dict=True)
                with torch.no_grad():
                    if args.privileged_source == "student" and reference_model is not None:
                        priv_idx = [i for i, m in enumerate(row_modes) if m == "self_distill"]
                        base_idx = [i for i, m in enumerate(row_modes) if m != "self_distill"]
                        if not priv_idx:
                            teacher_logits_full = teacher_model(
                                **t_model_batch, use_cache=False, return_dict=True
                            ).logits
                        elif not base_idx:
                            teacher_logits_full = reference_model(
                                **t_model_batch, use_cache=False, return_dict=True
                            ).logits
                        else:
                            t_sub_priv = {k: v[priv_idx] for k, v in t_model_batch.items()}
                            t_sub_base = {k: v[base_idx] for k, v in t_model_batch.items()}
                            ref_out = reference_model(
                                **t_sub_priv, use_cache=False, return_dict=True
                            ).logits
                            tea_out = teacher_model(
                                **t_sub_base, use_cache=False, return_dict=True
                            ).logits
                            vocab_size = min(ref_out.shape[-1], tea_out.shape[-1])
                            teacher_logits_full = tea_out.new_empty(
                                (len(row_modes), ref_out.shape[1], vocab_size)
                            )
                            teacher_logits_full[priv_idx] = ref_out[..., :vocab_size].to(
                                dtype=teacher_logits_full.dtype
                            )
                            teacher_logits_full[base_idx] = tea_out[..., :vocab_size]
                    else:
                        teacher_logits_full = teacher_model(
                            **t_model_batch, use_cache=False, return_dict=True
                        ).logits

                student_logits, teacher_logits, response_labels = align_response_logits(
                    outputs.logits,
                    no_model_batch["label"],
                    teacher_logits_full,
                    t_no_model_batch["label"],
                )
                pad_active = (
                    resolve_loss_type(args, mode="on_policy") == "pad_opd"
                    or resolve_loss_type(args, mode="self_distill") == "pad_opd"
                )
                step_pad_m = None
                if pad_active:
                    loss, step_pad_m = compute_mixed_regime_loss(
                        args,
                        student_logits,
                        teacher_logits,
                        response_labels,
                        no_model_batch["label"],
                        row_modes,
                        epoch=canonical_stream.epoch,
                        return_metrics=True,
                        row_student_correct=no_model_batch.get("student_correct"),
                    )
                else:
                    loss = compute_mixed_regime_loss(
                        args,
                        student_logits,
                        teacher_logits,
                        response_labels,
                        no_model_batch["label"],
                        row_modes,
                        epoch=canonical_stream.epoch,
                        row_student_correct=no_model_batch.get("student_correct"),
                    )

                finite = torch.isfinite(loss).long()
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not bool(finite):
                    raise FloatingPointError(
                        f"Non-finite loss in instance_3regime at step {completed_steps + 1}"
                    )

                model.backward(loss)
                boundary = model.is_gradient_accumulation_boundary()
                model.step()

                context_sum = context_tokens.sum()
                reduced = torch.stack((loss.detach().double(), context_sum.detach().double()))
                dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
                reduced[0] /= dp_world_size

                log_loss_sum += reduced
                block_loss_sum += reduced
                step_micro_dom = max(
                    MODES, key=lambda m: (row_modes.count(m), -MODES.index(m))
                )
                block_mode_loss_sum[step_micro_dom] += reduced[0]
                block_mode_micro[step_micro_dom] += 1
                log_micro_count += 1
                if step_pad_m is not None:
                    for pk in log_pad_sum:
                        log_pad_sum[pk] += float(step_pad_m[pk])
                    log_pad_count += 1

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed = time.time() - micro_start
                log_time += elapsed
                seconds["optimization"] += elapsed

                if boundary:
                    completed_steps += 1
                    global_step = completed_steps
                    step_dom_mode = max(
                        MODES, key=lambda m: (micro_step_modes.count(m), -MODES.index(m))
                    )
                    mode_step_counts[step_dom_mode] += 1
                    if student_generator is not None:
                        student_generator.mark_weights_dirty()

                    if global_step % args.log_interval == 0 or global_step == args.total_iters:
                        avg_loss = (log_loss_sum[0] / max(1, log_micro_count)).item()
                        avg_ctx = (log_loss_sum[1] / max(1, log_micro_count)).item()
                        pad_part = ""
                        if log_pad_count > 0:
                            pad_part = (
                                f" | pad_pw: {log_pad_sum['mean_prefix_w'] / log_pad_count:.3f}"
                                f" | pad_dec: {100.0 * log_pad_sum['decayed_frac'] / log_pad_count:.1f}%"
                                f" | pad_lam: {log_pad_sum['mean_lam'] / log_pad_count:.3f}"
                            )
                            for pk in log_pad_sum:
                                log_pad_sum[pk] = 0.0
                            log_pad_count = 0
                        log_str = (
                            f"train | epoch {canonical_stream.epoch:3d} | block {block_idx:3d}"
                            f" | global iter: {global_step:6d}/{args.total_iters:6d}"
                            f" | mode: {gen_stats['mode']} | loss: {avg_loss:.6f}"
                            f" | lr: {lr_scheduler.get_last_lr()[0]:.4e}"
                            f" | ctx_tok: {avg_ctx:.1f}{pad_part} | step time: {log_time:.2f}s"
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

        per_mode_mean_loss = {
            m: (
                (block_mode_loss_sum[m] / block_mode_micro[m]).item()
                if block_mode_micro[m] > 0
                else None
            )
            for m in MODES
        }
        block_summary = {
            "block_idx": int(block_idx),
            "mode": dominant_mode,
            "reason": gen_stats["mode"],
            "block_steps": int(block_steps),
            "regime_counts": rc,
            "weights": rw,
            "priv_on_student": int(gen_stats["priv_on_student"]),
            "priv_on_sft": int(gen_stats["priv_on_sft"]),
            "student_valid_rate": float(gen_stats["student_valid_rate"]),
            "student_correct_rate": gen_stats.get("student_correct_rate"),
            "cell_counts": cell_counts,
            "tw_sw_skipped": tw_sw_skipped,
            "dropped_teacher_wrong": dropped_teacher_wrong,
            "resampled_pad": resampled_pad,
            "truncation_rate": float(gen_stats["truncation_rate"]),
            "end_global_step": int(completed_steps),
            "epoch": int(canonical_stream.epoch),
            "mean_loss": (block_loss_sum[0] / max(1, block_micro_target)).item(),
            "per_mode_mean_loss": per_mode_mean_loss,
            "mean_context_tokens": (block_loss_sum[1] / max(1, block_micro_target)).item(),
            "seconds": time.perf_counter() - block_started,
            "student_gen_stats": gen_stats,
        }
        if args.save and dp_rank == 0:
            append_json(os.path.join(args.save, "block_history.jsonl"), block_summary)
        block_idx += 1

    def _run_contrastive_block(block_steps: int):
        nonlocal completed_steps, block_idx, contrastive_total_pairs, log_loss_sum, log_micro_count, log_time

        if block_steps <= 0:
            return
        block_started = time.perf_counter()
        gen_started = time.perf_counter()
        pair_ds, gen_stats = build_contrastive_block_dataset(
            args=args,
            model=model,
            student_generator=student_generator,
            tokenizer=tokenizer,
            base_dataset=dataset["train"],
            teacher_correct_flags=teacher_correct_flags,
            device=device,
            block_idx=block_idx,
            block_steps=block_steps,
            prompt_cursor=prompt_cursor,
            context_rng=context_rng,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
        )
        seconds["student_gen"] += time.perf_counter() - gen_started

        cc = gen_stats["case_counts"]
        for ck in contrastive_case_counts:
            contrastive_case_counts[ck] += int(cc[ck])
        contrastive_total_pairs += int(gen_stats["pairs"])

        if args.contrastive_mode == "outcome_priv":
            gen_line = (
                f"contrastive_block | mode=outcome_priv | block: {block_idx} | step: {completed_steps}"
                f" | K={gen_stats['num_rollouts_per_prompt']} | pairs={gen_stats['pairs']}"
                f" | pass@K={100.0 * (gen_stats['prompt_pass_at_k'] or 0.0):.1f}%"
                f" | roll_acc={100.0 * (gen_stats['rollout_correct_rate'] or 0.0):.1f}%"
                f" | c1={cc['case1_mixed']}(priv={cc['case1_priv']})"
                f" c2={cc['case2_all_correct']}(priv={cc['case2_priv']})"
                f" c3={cc['case3_all_wrong']}(priv={cc['case3_priv']})"
                f" | trunc={100.0 * gen_stats['truncation_rate']:.1f}%"
                f" | avg_tok={gen_stats['avg_response_tokens']:.1f}"
                f" | ctx_tok={gen_stats['avg_context_tokens']:.1f}"
            )
        else:
            gen_line = (
                f"contrastive_block | mode=distillm2 | block: {block_idx} | step: {completed_steps}"
                f" | pairs={gen_stats['pairs']}"
                f" | trunc={100.0 * gen_stats['truncation_rate']:.1f}%"
                f" | avg_tok={gen_stats['avg_response_tokens']:.1f}"
            )
        if block_steps >= 5 or block_idx == 0 or (block_idx + 1) % max(1, args.log_interval) == 0:
            print_rank(gen_line)
        if args.save and dp_rank == 0:
            save_rank(gen_line, os.path.join(args.save, "log.txt"))

        pairs_per_micro = args.batch_size // 2
        pair_loader = DataLoader(
            pair_ds,
            batch_size=pairs_per_micro,
            shuffle=False,
            drop_last=True,
            collate_fn=lambda batch_pairs: ContrastivePairBlockDataset.collate(
                batch_pairs,
                pad_id,
                args.model_type,
                args.max_length,
                args.t_max_length,
                device,
            ),
        )
        block_loss_sum = torch.zeros(2, dtype=torch.float64, device=device)
        cm_sum = {
            "kd_loss": 0.0,
            "kd_pos": 0.0,
            "kd_neg": 0.0,
            "margin_loss": 0.0,
            "margin_acc": 0.0,
            "beta": 0.0,
            "mean_alpha_1": 0.0,
            "mean_alpha_2": 0.0,
        }
        cm_count = 0
        m_acc_sum = 0.0
        m_acc_count = 0
        anchor_pos_sum = 0.0
        anchor_pos_cnt = 0.0
        anchor_neg_sum = 0.0
        anchor_neg_cnt = 0.0
        block_micro_target = block_steps * args.gradient_accumulation_steps
        pair_iter = iter(pair_loader)

        for _step_in_block in range(block_steps):
            for _micro_idx in range(args.gradient_accumulation_steps):
                micro_start = time.time()
                model_batch, no_model_batch, t_model_batch, t_no_model_batch, pair_meta = next(
                    pair_iter
                )
                t_model_batch = teacher_batch_for_response(args, t_model_batch)
                outputs = model(**model_batch, use_cache=False, return_dict=True)
                with torch.no_grad():
                    teacher_outputs = teacher_model(
                        **t_model_batch, use_cache=False, return_dict=True
                    )
                student_logits, teacher_logits, response_labels = align_response_logits(
                    outputs.logits,
                    no_model_batch["label"],
                    teacher_outputs.logits,
                    t_no_model_batch["label"],
                )
                loss, c_metrics = compute_contrastive_kd_loss(
                    args,
                    student_logits,
                    teacher_logits,
                    response_labels,
                    no_model_batch["label"],
                    pair_meta,
                    progress=completed_steps / max(1, args.total_iters),
                    alpha_state=contrastive_alpha_state,
                )
                if args.contrastive_adaptive_alpha and (
                    contrastive_alpha_state["logp_logq"] is None
                    or contrastive_alpha_state["logq_logp"] is None
                ):
                    if c_metrics.get("logps_logqs_pos") is not None:
                        anchor_pos_sum += float(c_metrics["logps_logqs_pos"])
                        anchor_pos_cnt += 1.0
                    if c_metrics.get("logqs_logps_neg") is not None:
                        anchor_neg_sum += float(c_metrics["logqs_logps_neg"])
                        anchor_neg_cnt += 1.0
                finite = torch.isfinite(loss).long()
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not bool(finite):
                    raise FloatingPointError(
                        f"Non-finite loss in contrastive {args.contrastive_mode} at step {completed_steps + 1}"
                    )

                model.backward(loss)
                boundary = model.is_gradient_accumulation_boundary()
                model.step()

                context_sum = pair_meta["context_tokens"].sum()
                reduced = torch.stack((loss.detach().double(), context_sum.detach().double()))
                dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
                reduced[0] /= dp_world_size
                log_loss_sum += reduced
                block_loss_sum += reduced
                log_micro_count += 1

                for mk in ("kd_loss", "kd_pos", "kd_neg", "margin_loss", "beta", "mean_alpha_1", "mean_alpha_2"):
                    cm_sum[mk] += float(c_metrics[mk])
                cm_count += 1
                if c_metrics["case1_pairs"] > 0:
                    m_acc_sum += float(c_metrics["margin_acc"])
                    m_acc_count += 1

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed = time.time() - micro_start
                log_time += elapsed
                seconds["optimization"] += elapsed

                if boundary:
                    completed_steps += 1
                    global_step = completed_steps
                    if (
                        completed_steps == 1
                        and args.contrastive_adaptive_alpha
                        and (
                            contrastive_alpha_state["logp_logq"] is None
                            or contrastive_alpha_state["logq_logp"] is None
                        )
                    ):
                        anc = torch.tensor(
                            [anchor_pos_sum, anchor_pos_cnt, anchor_neg_sum, anchor_neg_cnt],
                            dtype=torch.float64,
                            device=device,
                        )
                        if dist.is_available() and dist.is_initialized() and dp_world_size > 1:
                            dist.all_reduce(anc, op=dist.ReduceOp.SUM)
                        if contrastive_alpha_state["logp_logq"] is None and anc[1].item() > 0.0:
                            contrastive_alpha_state["logp_logq"] = float((anc[0] / anc[1]).item())
                        if contrastive_alpha_state["logq_logp"] is None and anc[3].item() > 0.0:
                            contrastive_alpha_state["logq_logp"] = float((anc[2] / anc[3]).item())
                        anc_log = (
                            f"contrastive_alpha_anchors | step=1"
                            f" | logp_logq={contrastive_alpha_state['logp_logq']}"
                            f" | logq_logp={contrastive_alpha_state['logq_logp']}"
                        )
                        print_rank(anc_log)
                        if args.save and dp_rank == 0:
                            save_rank(anc_log, os.path.join(args.save, "log.txt"))
                    mode_step_counts["self_distill" if args.contrastive_mode == "outcome_priv" else "on_policy"] += 1
                    if student_generator is not None:
                        student_generator.mark_weights_dirty()

                    if global_step % args.log_interval == 0 or global_step == args.total_iters:
                        avg_loss = (log_loss_sum[0] / max(1, log_micro_count)).item()
                        avg_ctx = (log_loss_sum[1] / max(1, log_micro_count)).item()
                        avg_pos = cm_sum["kd_pos"] / max(1, cm_count)
                        avg_neg = cm_sum["kd_neg"] / max(1, cm_count)
                        avg_beta = cm_sum["beta"] / max(1, cm_count)
                        avg_a1 = cm_sum["mean_alpha_1"] / max(1, cm_count)
                        avg_a2 = cm_sum["mean_alpha_2"] / max(1, cm_count)
                        avg_m = cm_sum["margin_loss"] / max(1, cm_count)
                        avg_macc = (m_acc_sum / m_acc_count) if m_acc_count > 0 else 0.0
                        m_part = (
                            f" | marg: {avg_m:.4f} (acc={100.0 * avg_macc:.1f}%)"
                            if args.contrastive_margin_weight > 0
                            else ""
                        )
                        log_str = (
                            f"train | epoch {canonical_stream.epoch:3d} | block {block_idx:3d}"
                            f" | global iter: {global_step:6d}/{args.total_iters:6d}"
                            f" | mode: {args.contrastive_mode} | loss: {avg_loss:.6f}"
                            f" | pos: {avg_pos:.4f} | neg: {avg_neg:.4f}"
                            f" | beta: {avg_beta:.3f} | a1/a2: {avg_a1:.3f}/{avg_a2:.3f}{m_part}"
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
            "mode": args.contrastive_mode,
            "block_steps": int(block_steps),
            "case_counts": cc,
            "truncation_rate": float(gen_stats["truncation_rate"]),
            "prompt_pass_at_k": gen_stats.get("prompt_pass_at_k"),
            "rollout_correct_rate": gen_stats.get("rollout_correct_rate"),
            "end_global_step": int(completed_steps),
            "mean_loss": (block_loss_sum[0] / max(1, block_micro_target)).item(),
            "mean_kd_pos": cm_sum["kd_pos"] / max(1, cm_count),
            "mean_kd_neg": cm_sum["kd_neg"] / max(1, cm_count),
            "mean_margin_loss": cm_sum["margin_loss"] / max(1, cm_count),
            "seconds": time.perf_counter() - block_started,
            "student_gen_stats": gen_stats,
        }
        if args.save and dp_rank == 0:
            append_json(os.path.join(args.save, "block_history.jsonl"), block_summary)
        block_idx += 1

    try:
        # Phase 1: Initial off_policy warmup for adaptive RIVAD-3.
        if warmup_steps > 0:
            if scheduler is not None:
                scheduler.record_warmup_block()
            _run_mixed_block(
                step_plan=["off_policy"] * warmup_steps,
                decision_log={
                    "selected_mode": "off_policy",
                    "reason": "off_policy_warmup",
                    "weights": {"off_policy": 1.0, "self_distill": 0.0, "on_policy": 0.0},
                },
            )
            if reference_model is not None:
                refresh_reference_model(reference_model, model.module)
                reference_eval_step = completed_steps

        # Phase 2: Block scheduling loop (instance_3regime, adaptive bridge, uniform mix, stage schedule, random, or fixed).
        while completed_steps < args.total_iters:
            if reference_model is not None and completed_steps > reference_eval_step:
                ema_update_reference_model(
                    reference_model, model.module, tau=args.self_distill_ema_tau
                )
                reference_eval_step = completed_steps

            if is_contrastive:
                block_steps = min(args.block_size, args.total_iters - completed_steps)
                if completed_steps > 0 and completed_steps % max(1, args.eval_interval) == 0:
                    eval_started = time.perf_counter()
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
                    seconds["bridge_eval"] += time.perf_counter() - eval_started
                _run_contrastive_block(block_steps=block_steps)
                continue

            if is_instance_3regime:
                block_steps = min(args.block_size, args.total_iters - completed_steps)
                if completed_steps > 0 and completed_steps % max(1, args.eval_interval) == 0:
                    eval_started = time.perf_counter()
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
                    seconds["bridge_eval"] += time.perf_counter() - eval_started
                _run_instance_3regime_block(block_steps=block_steps)
                continue

            if is_bridge_adaptive:
                block_steps = min(args.block_size, args.total_iters - completed_steps)
                eval_started = time.perf_counter()
                step_plan, decision_log = run_bridge_block_decision(
                    args=args,
                    model=model,
                    teacher_model=teacher_model,
                    student_generator=student_generator,
                    dev_evaluator=dev_evaluator,
                    scheduler=scheduler,
                    device=device,
                    global_step=completed_steps,
                    block_idx=block_idx,
                    block_steps=block_steps,
                    dp_rank=dp_rank,
                    reference_model=reference_model,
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
                seconds["bridge_eval"] += time.perf_counter() - eval_started
            elif args.uniform_mix:
                block_steps = min(args.block_size, args.total_iters - completed_steps)
                if completed_steps > 0 and completed_steps % max(1, args.eval_interval) == 0:
                    eval_started = time.perf_counter()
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
                    seconds["bridge_eval"] += time.perf_counter() - eval_started
                uniform_weights = {m: 1.0 / len(MODES) for m in MODES}
                step_allocation = allocate_block_steps(uniform_weights, block_steps)
                step_plan = interleave_step_modes(step_allocation)
                dominant = max(MODES, key=lambda m: (step_allocation[m], -MODES.index(m)))
                decision_log = {
                    "selected_mode": dominant,
                    "reason": "uniform_soft_mix",
                    "weights": uniform_weights,
                    "step_allocation": step_allocation,
                    "global_step": int(completed_steps),
                    "block_idx": int(block_idx),
                    "block_steps": int(block_steps),
                }
                summary_line = (
                    f"uniform_mix | block: {block_idx} | step: {completed_steps}"
                    f" | alloc=(off={step_allocation['off_policy']}, self={step_allocation['self_distill']}, on={step_allocation['on_policy']})"
                )
                sched_log = "scheduler | " + json.dumps(decision_log, sort_keys=True, allow_nan=False)
                print_rank(summary_line)
                print_rank(sched_log)
                if args.save and dp_rank == 0:
                    save_rank(summary_line, os.path.join(args.save, "log.txt"))
                    save_rank(sched_log, os.path.join(args.save, "log.txt"))
                    append_json(os.path.join(args.save, "scheduler.jsonl"), decision_log)
            elif stage_plan is not None:
                stage_idx, block_mode, block_steps = _resolve_scheduled_block(
                    completed_steps, args.block_size, stage_plan
                )
                if completed_steps > 0 and completed_steps % max(1, args.eval_interval) == 0:
                    eval_started = time.perf_counter()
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
                    seconds["bridge_eval"] += time.perf_counter() - eval_started
                step_plan = [block_mode] * block_steps
                decision_log = {
                    "selected_mode": block_mode,
                    "reason": "mode_schedule",
                    "stage_idx": int(stage_idx),
                    "weights": {m: (1.0 if m == block_mode else 0.0) for m in MODES},
                }
            elif args.random_mode:
                block_steps = min(args.block_size, args.total_iters - completed_steps)
                if completed_steps > 0 and completed_steps % max(1, args.eval_interval) == 0:
                    eval_started = time.perf_counter()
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
                    seconds["bridge_eval"] += time.perf_counter() - eval_started
                picked = random_mode_rng.choice(MODES)
                block_mode = broadcast_mode(picked, device)
                step_plan = [block_mode] * block_steps
                decision_log = {
                    "selected_mode": block_mode,
                    "reason": "random_uniform",
                    "global_step": int(completed_steps),
                    "block_idx": int(block_idx),
                    "probs": {m: 1.0 / len(MODES) for m in MODES},
                    "weights": {m: (1.0 if m == block_mode else 0.0) for m in MODES},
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
                if completed_steps > 0 and completed_steps % max(1, args.eval_interval) == 0:
                    eval_started = time.perf_counter()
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
                    seconds["bridge_eval"] += time.perf_counter() - eval_started
                block_mode = args.fixed_mode
                step_plan = [block_mode] * block_steps
                decision_log = {
                    "selected_mode": block_mode,
                    "reason": "fixed_mode",
                    "weights": {m: (1.0 if m == block_mode else 0.0) for m in MODES},
                }

            _run_mixed_block(step_plan=step_plan, decision_log=decision_log)

        summary = {
            "method": "rivad-3",
            "routing_strategy": args.routing_strategy,
            "total_steps": int(completed_steps),
            "warmup_steps": int(warmup_steps),
            "warmup_blocks": int(args.warmup_blocks),
            "off_policy_warmup_ratio": args.off_policy_warmup_ratio,
            "block_size": int(args.block_size),
            "bridge_dev_size": int(args.bridge_dev_size),
            "bridge_eval_batch_size": int(args.bridge_eval_batch_size),
            "bridge_eval_chunk_tokens": int(args.bridge_eval_chunk_tokens),
            "bridge_ema": float(args.bridge_ema),
            "bridge_gamma": float(args.bridge_gamma),
            "bridge_eps": float(args.bridge_eps),
            "instance_student_criterion": args.instance_student_criterion,
            "instance_teacher_wrong_policy": args.instance_teacher_wrong_policy,
            "instance_trust_kappa": float(args.instance_trust_kappa),
            "instance_keep_student_rollout": bool(args.instance_keep_student_rollout),
            "instance_allow_priv_sft_fallback": bool(args.instance_allow_priv_sft_fallback),
            "instance_no_require_boxed": bool(args.instance_no_require_boxed),
            "instance_priv_context_mode": args.instance_priv_context_mode,
            "instance_disable_privileged": bool(args.instance_disable_privileged),
            "instance_teacher_verify_workers": int(args.instance_teacher_verify_workers),
            "instance_verify_timeout": int(args.instance_verify_timeout),
            "train_longest_k": int(args.train_longest_k),
            "train_filter_stats": train_filter_stats,
            "teacher_verification": teacher_verify_stats,
            "trust_region_calibration": trust_calibration_stats,
            "regime_sample_counts": regime_sample_counts if is_instance_3regime else None,
            "regime_cell_counts": regime_cell_counts,
            "total_skipped_samples": int(total_skipped_samples) if is_instance_3regime else None,
            "hard_switch": bool(args.hard_switch),
            "disable_bridge_gate": bool(args.disable_bridge_gate),
            "uniform_mix": bool(args.uniform_mix),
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
            "pad_opd": {
                "prefix_margin": float(args.pad_prefix_margin),
                "prefix_beta": float(args.pad_prefix_beta),
                "prefix_min_weight": float(args.pad_prefix_min_weight),
                "pivotal_eta": float(args.pad_pivotal_eta),
                "entropy_quantile": float(args.pad_entropy_quantile),
                "entropy_temp": float(args.pad_entropy_temp),
                "entropy_gate": str(args.pad_entropy_gate),
                "chunk_tokens": int(args.pad_loss_chunk_tokens),
                "disable_prefix_trust": bool(args.pad_disable_prefix_trust),
                "prefix_wrong_only": bool(args.pad_prefix_wrong_only),
                "disable_pivotal": bool(args.pad_disable_pivotal),
                "disable_seq_norm": bool(args.pad_disable_seq_norm),
                "disable_adaptive_div": bool(args.pad_disable_adaptive_div),
            },
            "eval_interval": int(args.eval_interval),
            "contrastive": (
                {
                    "mode": str(args.contrastive_mode),
                    "num_rollouts": int(
                        1 if args.contrastive_mode == "distillm2" else args.contrastive_num_rollouts
                    ),
                    "pos_weight": float(args.contrastive_pos_weight),
                    "base_alpha_1": float(args.contrastive_base_alpha_1),
                    "base_alpha_2": float(args.contrastive_base_alpha_2),
                    "adaptive_alpha": bool(args.contrastive_adaptive_alpha),
                    "alpha_anchors": contrastive_alpha_state,
                    "gradual_beta": bool(args.contrastive_gradual_beta),
                    "margin_weight": float(args.contrastive_margin_weight),
                    "margin_beta": float(args.contrastive_margin_beta),
                    "margin_gamma": float(args.contrastive_margin_gamma),
                    "total_pairs": int(contrastive_total_pairs),
                    "case_counts": contrastive_case_counts,
                }
                if is_contrastive
                else None
            ),
            "privileged_source": args.privileged_source,
            "self_distill_context_drop_ratio": args.self_distill_context_drop_ratio,
            "self_distill_context_source": args.self_distill_context_source,
            "self_distill_ema_tau": float(args.self_distill_ema_tau),
            "self_distill_keep_final_step": bool(args.self_distill_keep_final_step),
            "mode_step_counts": mode_step_counts,
            "block_counts": block_counts,
            "active_block_counts": active_block_counts,
            "seconds": {**seconds, "training_loop_wall": time.perf_counter() - wall_start},
        }
        if args.save and dp_rank == 0:
            write_json(os.path.join(args.save, "training_summary.json"), summary)
        return model
    finally:
        if student_generator is not None:
            student_generator.close()


def main():
    torch.backends.cudnn.enabled = False
    args = get_rivad3_args(default_type="kd")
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
            "\n\n" + "=" * 30 + f" RIVAD-3 EXP at {cur_time} " + "=" * 30,
            os.path.join(args.save, "log.txt"),
        )

        ds_config = load_ds_config(args)
        tokenizer = get_tokenizer(args)
        teacher_tokenizer = None
        if args.do_train and args.teacher_model_path:
            teacher_tokenizer = AutoTokenizer.from_pretrained(args.teacher_model_path)
            require_shared_vocabulary(tokenizer, teacher_tokenizer)
            if not getattr(tokenizer, "chat_template", None) and getattr(
                teacher_tokenizer, "chat_template", None
            ):
                tokenizer.chat_template = teacher_tokenizer.chat_template
                print_rank(
                    f"[rivad-3] Student tokenizer has no chat_template; "
                    f"adopted teacher chat_template from {args.teacher_model_path}"
                )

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
