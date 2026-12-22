import json
import math
import os
import random
import time

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer

from common.sampler import SampleGenerator
from common.utils import get_tokenizer, initialize, print_args, print_rank, save_rank
from methods.rivad.adaptive import AdaptiveConfig, AdaptiveScheduler, OptimizerStepModeRouter
from methods.rivad.epoch_buffer import (
    EpochBufferVerifier,
    MergedEpochDataset,
    generate_verified_epoch_buffer,
)
from methods.rivad.experiment import ExperimentTracker, checkpoint_milestones, write_json
from methods.rivad.finetune import (
    _run_adaptive_routing_eval,
    evaluate,
    get_teacher_model,
    prepare_dataset,
    setup_model_and_optimizer,
    teacher_batch_for_response,
)
from methods.rivad.losses import get_distil_loss
from methods.rivad.modes import align_response_logits, require_shared_vocabulary, validate_mode_args
from methods.rivad.predetermined import PredeterminedConfig, PredeterminedScheduler
from methods.rivad.self_distill import (
    make_reference_model,
    prepare_self_distill_batches,
    refresh_reference_model,
)

torch.set_num_threads(4)


def _save_checkpoint(args, tokenizer, model, reference_model, reference_eval_step, global_step,
                     is_final, tracker):
    checkpoint_started = time.perf_counter()
    save_dir_path = os.path.join(args.save, str(global_step))
    if dist.get_rank() == 0:
        os.makedirs(save_dir_path, exist_ok=True)
        print_rank(f"Model save to {save_dir_path}")
        tokenizer.save_pretrained(save_dir_path)
        model.module.save_pretrained(save_dir_path, safe_serialization=False)
        if reference_model is not None:
            reference_dir = os.path.join(save_dir_path, "self_distill_ref")
            reference_model.save_pretrained(reference_dir, safe_serialization=False)
            with open(os.path.join(save_dir_path, "self_distill_reference.json"), "w") as handle:
                json.dump(
                    {
                        "reference_eval_step": reference_eval_step,
                        "reference_dir": "self_distill_ref",
                    },
                    handle,
                )
        checkpoint_file = os.environ.get("FINAL_CHECKPOINT_FILE")
        if is_final and checkpoint_file:
            with open(checkpoint_file, "w") as handle:
                handle.write(os.path.abspath(save_dir_path) + "\n")
    dist.barrier()
    if tracker is not None:
        tracker.seconds["checkpoint"] += time.perf_counter() - checkpoint_started


def finetune_v2(args, tokenizer, model, optimizer, lr_scheduler, dataset, device,
                teacher_model=None, explicit_total_iters=False):
    del optimizer
    print_rank("Start Fine-tuning (RIVAD v2: epoch-start verified buffer)")
    if args.load:
        raise ValueError(
            "--load is unavailable without training-state checkpoints; "
            "start a new run with --model-path or --peft-path"
        )
    if args.model_parallel:
        raise NotImplementedError
    if args.distill_mode == "on_policy":
        raise ValueError("finetune_v2.py supplies on-policy data via the epoch-start buffer")

    dp_world_size = dist.get_world_size()
    dp_rank = dist.get_rank()
    dp_group = None
    loss_func = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")

    adaptive = getattr(args, "adaptive_on_policy", False)
    predetermined = getattr(args, "predetermined_schedule", False)
    scheduler = (
        AdaptiveScheduler(
            AdaptiveConfig.from_args(args),
            seed=getattr(args, "seed", 42),
            mode_set=getattr(args, "adaptive_mode_set", "all"),
            scheduler_type=getattr(args, "adaptive_scheduler_type", "legacy"),
        )
        if adaptive
        else None
    )
    if predetermined:
        scheduler = PredeterminedScheduler(PredeterminedConfig.from_args(args), seed=args.seed)
    if adaptive and (teacher_model is None or "dev" not in dataset or args.eval_interval < 1):
        raise ValueError("Adaptive training requires a teacher, dev data, and positive eval_interval")

    if scheduler is not None:
        # On-policy data is supplied via the verified epoch-start buffer merged
        # into each epoch's dataloader rather than mid-epoch online generation.
        scheduler.set_on_policy_active(False)

    start_epoch = int(getattr(args, "epoch_buffer_start_epoch", 1))
    buffer_ratio = float(getattr(args, "epoch_buffer_ratio", 0.25))
    buffer_lm_loss = bool(getattr(args, "epoch_buffer_lm_loss", True))

    use_epoch_buffer = buffer_ratio > 0.0 and start_epoch < args.epochs
    student_generator = SampleGenerator(args, tokenizer) if use_epoch_buffer else None
    verifier = (
        EpochBufferVerifier(
            tokenizer=tokenizer,
            max_new_tokens=args.max_length - args.max_prompt_length,
            timeout=int(getattr(args, "epoch_buffer_verify_timeout", 2)),
        )
        if use_epoch_buffer
        else None
    )

    if teacher_model is not None:
        teacher_model.requires_grad_(False)
        teacher_model.eval()
    reference_model = None
    reference_eval_step = 0
    if scheduler is not None or args.distill_mode == "self_distill":
        reference_model = make_reference_model(model.module)
    context_rng = random.Random(args.seed + dp_rank)

    step, global_step = 1, 1
    last_completed_step = 0
    last_saved_step = None
    mode_router = OptimizerStepModeRouter(scheduler, args.distill_mode)
    milestones = checkpoint_milestones(args.total_iters, args.save_fractions)
    milestone_steps = {s for _, s in milestones}
    if milestones and dist.get_rank() == 0:
        write_json(
            os.path.join(args.save, "checkpoint_manifest.json"),
            {
                "total_steps": args.total_iters,
                "checkpoints": [
                    {
                        "fraction": f,
                        "global_step": s,
                        "path": os.path.abspath(os.path.join(args.save, str(s))),
                    }
                    for f, s in milestones
                ],
            },
        )
    tracker = (
        ExperimentTracker(
            args.save,
            device,
            args.seed,
            "adaptive" if adaptive else "predetermined" if predetermined else "fixed",
        )
        if args.track_experiment
        else None
    )
    total_time, log_steps = 0.0, 0
    # loss, distil, lm, kl, context tokens, epoch-buffer samples
    total_losses = torch.zeros(6, dtype=torch.float64, device=device)
    log_modes = AdaptiveScheduler.MODES
    mode_kl_totals = dict.fromkeys(log_modes, 0.0)
    mode_log_counts = dict.fromkeys(log_modes, 0)

    try:
        if adaptive:
            dev_started = time.perf_counter()
            _run_adaptive_routing_eval(
                args,
                tokenizer,
                model,
                teacher_model,
                reference_model,
                dataset["dev"],
                device,
                scheduler,
                tracker,
                global_step=0,
                student_generator=None,
            )
            if tracker is not None:
                tracker.seconds["dev_evaluation"] += time.perf_counter() - dev_started

        for epoch in range(args.epochs):
            if use_epoch_buffer and epoch >= start_epoch:
                buf_started = time.perf_counter()
                extra_samples, buf_stats = generate_verified_epoch_buffer(
                    args=args,
                    model=model,
                    student_generator=student_generator,
                    tokenizer=tokenizer,
                    base_dataset=dataset["train"],
                    device=device,
                    epoch=epoch,
                    verifier=verifier,
                    dp_rank=dp_rank,
                    dp_world_size=dp_world_size,
                )
                buf_elapsed = time.perf_counter() - buf_started
                epoch_dataset = (
                    MergedEpochDataset(dataset["train"], extra_samples)
                    if extra_samples
                    else dataset["train"]
                )
                msg = (
                    f"epoch_buffer | epoch: {epoch} | time: {buf_elapsed:.2f}s"
                    f" | generated: {buf_stats['generated']}"
                    f" | verified: {buf_stats['verified']} ({100.0 * buf_stats['pass_rate']:.1f}%)"
                    f" | accepted: {buf_stats['accepted']}"
                    f" | boxed: {100.0 * buf_stats['boxed_rate']:.1f}%"
                    f" | truncated: {100.0 * buf_stats['truncation_rate']:.1f}%"
                    f" | avg_tok: {buf_stats['avg_response_tokens']:.1f}"
                    f" | merged_train_size: {len(epoch_dataset)}"
                    f" | backend: {buf_stats['backend']}"
                )
                print_rank(msg)
                save_rank(msg, os.path.join(args.save, "log.txt"))
            else:
                epoch_dataset = dataset["train"]

            epoch_micro_batches = len(epoch_dataset) // (args.batch_size * dp_world_size)
            epoch_opt_steps = epoch_micro_batches // args.gradient_accumulation_steps
            if epoch_opt_steps < 1:
                raise ValueError("Epoch dataset must contain at least one full optimizer step")
            if not explicit_total_iters:
                pending_micro = (step - 1) % args.gradient_accumulation_steps
                current_epoch_opt_steps = (pending_micro + epoch_micro_batches) // args.gradient_accumulation_steps
                est_total = (global_step - 1) + current_epoch_opt_steps + epoch_opt_steps * (args.epochs - 1 - epoch)
                if est_total > args.total_iters:
                    args.total_iters = est_total
                    if hasattr(lr_scheduler, "T_max"):
                        lr_scheduler.T_max = args.total_iters
                    if dist.get_rank() == 0:
                        write_json(os.path.join(args.save, "args.json"), vars(args))
                    print_rank(f"Updated total_iters={args.total_iters} for merged epoch {epoch}")

            sampler = DistributedSampler(
                epoch_dataset,
                shuffle=True,
                drop_last=True,
                rank=dp_rank,
                num_replicas=dp_world_size,
            )
            sampler.set_epoch(epoch)
            train_dataloader = DataLoader(
                epoch_dataset,
                sampler=sampler,
                batch_size=args.batch_size,
                drop_last=True,
                num_workers=args.num_workers,
                collate_fn=epoch_dataset.collate,
            )

            model.train()
            for model_batch, no_model_batch, gen_data, t_model_batch, t_no_model_batch in train_dataloader:
                del t_model_batch, t_no_model_batch
                epoch_dataset.move_to_device(model_batch, no_model_batch, gen_data, device)

                if model_batch["input_ids"].is_cuda:
                    torch.cuda.synchronize()
                st_time = time.time()

                selected_mode = mode_router.for_microbatch(device)
                step_probabilities = (
                    scheduler.mode_probabilities.copy()
                    if scheduler is not None
                    else {selected_mode: 1.0}
                )
                source_model = reference_model if selected_mode == "self_distill" else teacher_model
                is_buf_tensor = no_model_batch.get("is_epoch_buffer")
                buf_count_val = int(is_buf_tensor.sum().item()) if is_buf_tensor is not None else 0
                data_source = (
                    "canonical_context_subset"
                    if selected_mode == "self_distill"
                    else ("merged_epoch" if buf_count_val > 0 else "canonical")
                )

                if selected_mode == "self_distill":
                    model_batch, no_model_batch, t_model_batch, t_no_model_batch = prepare_self_distill_batches(
                        args, tokenizer, model_batch, no_model_batch, context_rng
                    )
                else:
                    t_model_batch = teacher_batch_for_response(args, model_batch)
                    t_no_model_batch = no_model_batch

                if tracker is not None:
                    tracker.add_microbatch(
                        selected_mode,
                        model_batch,
                        t_model_batch if source_model is not None else None,
                        no_model_batch["label"],
                        no_model_batch.get("self_distill_context_tokens")
                        if selected_mode == "self_distill"
                        else None,
                    )

                outputs = model(**model_batch, use_cache=False, return_dict=True)
                logits = outputs.logits

                use_lm_loss = not args.disable_lm_loss
                lm_loss = logits.reshape(-1)[:0].sum()
                if use_lm_loss:
                    lm_labels = no_model_batch["label"]
                    if not buffer_lm_loss and is_buf_tensor is not None and bool(is_buf_tensor.any()):
                        lm_labels = lm_labels.masked_fill(is_buf_tensor[:, None], -100)
                    denom = (lm_labels != -100).sum()
                    if bool(denom > 0):
                        lm_loss = (
                            loss_func(
                                logits.float().reshape(-1, logits.shape[-1]),
                                lm_labels.reshape(-1),
                            )
                            / denom
                        )

                kl_loss = distil_loss = logits.reshape(-1)[:0].sum()
                if source_model is not None:
                    with torch.no_grad():
                        teacher_outputs = source_model(
                            **t_model_batch, use_cache=False, return_dict=True
                        )

                    logits, teacher_logits, response_labels = align_response_logits(
                        logits,
                        no_model_batch["label"],
                        teacher_outputs.logits,
                        t_no_model_batch["label"],
                    )
                    if selected_mode == "self_distill" and "self_distill_kd_mask" in no_model_batch:
                        kd_mask = no_model_batch["self_distill_kd_mask"][no_model_batch["label"] != -100]
                        response_labels = response_labels.masked_fill(~kd_mask, -100)
                    new_no_model_batch = {"label": response_labels}

                    kl_loss = get_distil_loss(
                        args, teacher_logits, new_no_model_batch, logits,
                        mode=selected_mode, epoch=epoch,
                    )
                    distil_loss = kl_loss
                    if use_lm_loss:
                        loss = (1 - args.kd_ratio) * lm_loss + args.kd_ratio * distil_loss
                    else:
                        loss = distil_loss
                else:
                    loss = lm_loss

                finite = torch.isfinite(loss).long()
                dist.all_reduce(finite, op=dist.ReduceOp.MIN, group=dp_group)
                if not bool(finite):
                    raise FloatingPointError("Non-finite loss on at least one rank")

                model.backward(loss)
                boundary = model.is_gradient_accumulation_boundary()
                model.step()
                if boundary:
                    last_completed_step = global_step
                    if student_generator is not None:
                        student_generator.mark_weights_dirty()
                    mode_router.on_optimizer_step()
                    if tracker is not None:
                        tracker.record_step(selected_mode, step_probabilities)

                context_tokens = (
                    no_model_batch.get("self_distill_context_tokens")
                    if selected_mode == "self_distill"
                    else None
                )
                context_count = context_tokens.sum() if context_tokens is not None else loss.new_zeros(())
                buf_count = loss.new_tensor(buf_count_val)
                global_losses = torch.stack(
                    (loss, distil_loss, lm_loss, kl_loss, context_count, buf_count)
                ).detach().double()
                dist.all_reduce(global_losses, dist.ReduceOp.SUM, group=dp_group)
                global_losses[:4] /= dp_world_size
                mode_kl_totals[selected_mode] += global_losses[3].item()
                mode_log_counts[selected_mode] += 1
                total_losses += global_losses
                log_steps += 1

                if model_batch["input_ids"].is_cuda:
                    torch.cuda.synchronize()
                elapsed_time = time.time() - st_time
                total_time += elapsed_time
                if tracker is not None:
                    tracker.seconds["optimization"] += elapsed_time

                optimizer_scale = 0.0

                def get_log(log_losses, log_time, aggregate=False):
                    log_loss, log_distil_loss, log_lm, log_kl, context, buf_cnt = log_losses.tolist()
                    log_str = (
                        "train | epoch {:3d} | Iter: {:6d}/{:6d} | global iter: {:6d}/{:6d} | "
                        "loss: {:.4f} | ds_loss: {:.4f} | lr: {:.4e} | scale: {:.4f} | "
                        "micro time: {:.3f} | step time: {:.3f}"
                    ).format(
                        epoch,
                        step,
                        args.total_iters * args.gradient_accumulation_steps,
                        global_step,
                        args.total_iters,
                        log_loss,
                        log_distil_loss,
                        lr_scheduler.get_last_lr()[0],
                        optimizer_scale,
                        elapsed_time,
                        log_time,
                    )
                    log_str += (
                        f" | mode: {('adaptive' if adaptive else 'predetermined') if scheduler is not None and aggregate else selected_mode}"
                        f" | loss/lm: {log_lm:.6f} | loss/total: {log_loss:.6f}"
                        f" | data/source: {'mixed' if scheduler is not None and aggregate else data_source}"
                        f" | data/epoch_buffer_count: {buf_cnt:.0f}"
                        f" | data/self_distill_context_tokens: {context:.0f}"
                    )
                    for mode in log_modes:
                        mode_kl = (
                            mode_kl_totals[mode] / max(1, mode_log_counts[mode])
                            if aggregate
                            else log_kl if mode == selected_mode else 0.0
                        )
                        log_str += f" | loss/{mode}_kl: {mode_kl:.6f}"
                    return log_str

                if args.mid_log_num > 0:
                    mid_log_step = max(1, args.gradient_accumulation_steps // args.mid_log_num)
                    if step % mid_log_step == 0:
                        print_rank(get_log(global_losses, 0))

                if boundary and (global_step % args.log_interval == 0 or global_step == args.total_iters):
                    log_losses = total_losses.clone()
                    log_losses[:5] /= log_steps
                    log_str = get_log(log_losses, total_time, aggregate=True)
                    print_rank("*" * 100)
                    print_rank(log_str)
                    print_rank("*" * 100)
                    save_rank(log_str, os.path.join(args.save, "log.txt"))
                    total_losses.zero_()
                    total_time, log_steps = 0.0, 0
                    mode_kl_totals = dict.fromkeys(log_modes, 0.0)
                    mode_log_counts = dict.fromkeys(log_modes, 0)

                if boundary and args.eval_interval and global_step % args.eval_interval == 0:
                    dev_started = time.perf_counter()
                    evaluate(
                        args, tokenizer, model, dataset["dev"], "dev", epoch, device,
                        global_step=global_step,
                    )
                    if adaptive:
                        _run_adaptive_routing_eval(
                            args, tokenizer, model, teacher_model, reference_model,
                            dataset["dev"], device, scheduler, tracker,
                            global_step=global_step, student_generator=None,
                        )
                    if args.do_eval:
                        evaluate(
                            args, tokenizer, model, dataset["test"], "test", epoch, device,
                            global_step=global_step,
                        )
                    model.train()
                    if reference_model is not None:
                        refresh_reference_model(reference_model, model.module)
                        reference_eval_step = global_step
                    if tracker is not None:
                        tracker.seconds["dev_evaluation"] += time.perf_counter() - dev_started

                if boundary and args.save and (
                    (args.save_interval and global_step % args.save_interval == 0)
                    or global_step in milestone_steps
                    or global_step == args.total_iters
                ):
                    _save_checkpoint(
                        args, tokenizer, model, reference_model, reference_eval_step,
                        global_step, is_final=(global_step == args.total_iters), tracker=tracker,
                    )
                    last_saved_step = global_step

                if tracker is not None and boundary and (
                    global_step % args.experiment_log_interval == 0
                    or global_step == args.total_iters
                ):
                    tracker.snapshot(
                        global_step,
                        scheduler.mode_probabilities.copy() if scheduler is not None else step_probabilities,
                        final=global_step == args.total_iters,
                    )

                step += 1
                if boundary:
                    if explicit_total_iters and global_step >= args.total_iters:
                        return model
                    global_step += 1

        if args.save and last_completed_step > 0 and last_saved_step != last_completed_step:
            if not explicit_total_iters and args.total_iters != last_completed_step:
                args.total_iters = last_completed_step
                if dist.get_rank() == 0:
                    write_json(os.path.join(args.save, "args.json"), vars(args))
            _save_checkpoint(
                args, tokenizer, model, reference_model, reference_eval_step,
                last_completed_step, is_final=True, tracker=tracker,
            )
            if tracker is not None:
                tracker.snapshot(
                    last_completed_step,
                    scheduler.mode_probabilities.copy() if scheduler is not None else {args.distill_mode: 1.0},
                    final=True,
                )
        return model
    finally:
        if student_generator is not None:
            student_generator.close()


def main():
    from methods.rivad.arguments import get_rivad_args

    torch.backends.cudnn.enabled = False

    args = get_rivad_args(default_type="kd")
    if args.load:
        raise ValueError(
            "--load is unavailable without training-state checkpoints; "
            "start a new run with --model-path or --peft-path"
        )
    validate_mode_args(args)
    if getattr(args, "use_vllm", False):
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    initialize(args)
    try:
        if dist.get_rank() == 0:
            print_args(args)
            with open(os.path.join(args.save, "args.json"), "w") as handle:
                json.dump(vars(args), handle)

        device = torch.cuda.current_device()
        cur_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        save_rank(
            "\n\n" + "=" * 30 + f" RIVAD V2 EXP at {cur_time} " + "=" * 30,
            os.path.join(args.save, "log.txt"),
        )

        with open(args.deepspeed_config, "r") as handle:
            ds_config = json.load(handle)

        ds_config["gradient_accumulation_steps"] = args.gradient_accumulation_steps
        ds_config["train_micro_batch_size_per_gpu"] = args.batch_size
        ds_config["gradient_clipping"] = args.clip_grad
        ds_config["steps_per_print"] = 10000000

        if not args.do_train:
            ds_config["zero_optimization"]["stage"] = 0

        args.bf16 = ds_config.get("bf16", {}).get("enabled", False)
        args.fp32 = not ds_config.get("fp16", {}).get("enabled", False) and not args.bf16
        if ds_config.get("zero_optimization", {}).get("stage", 0) > 2:
            raise ValueError("finetune_v2 checkpoint saving supports ZeRO stages 0, 1, 2")
        args.deepspeed_config = None

        tokenizer = get_tokenizer(args)
        teacher_tokenizer = None
        if args.do_train and args.teacher_model_path:
            teacher_tokenizer = AutoTokenizer.from_pretrained(args.teacher_model_path)
            require_shared_vocabulary(tokenizer, teacher_tokenizer)

        dataset = prepare_dataset(args, tokenizer, teacher_tokenizer)
        dp_world_size = dist.get_world_size()
        explicit_total_iters = args.total_iters is not None

        if args.do_train:
            micro_batches = len(dataset["train"]) // (args.batch_size * dp_world_size)
            args.train_iters_per_epoch = micro_batches // args.gradient_accumulation_steps
            if args.train_iters_per_epoch < 1:
                raise ValueError("Training data must contain at least one full optimizer step")
            if args.total_iters is None:
                if args.epochs is None or args.epochs < 1:
                    raise ValueError("Provide positive --epochs or --total-iters")
                args.total_iters = args.train_iters_per_epoch * args.epochs
            if args.total_iters < 1:
                raise ValueError("--total-iters must be positive")
            required_epochs = math.ceil(args.total_iters * args.gradient_accumulation_steps / micro_batches)
            args.epochs = max(args.epochs or 0, required_epochs)
            print_rank("total_iters", args.total_iters)
            if dist.get_rank() == 0:
                write_json(os.path.join(args.save, "args.json"), vars(args))
            if args.save_interval == -1:
                args.save_interval = args.train_iters_per_epoch
            if args.eval_interval == -1:
                args.eval_interval = args.train_iters_per_epoch

        model, optimizer, lr_scheduler = setup_model_and_optimizer(
            args, ds_config, device, set_optim=args.do_train
        )

        if not args.do_train:
            if args.do_eval:
                evaluate(args, tokenizer, model, dataset["test"], "test", 0, device)
            return

        if args.teacher_model_type is None:
            args.teacher_model_type = args.model_type

        teacher_model = get_teacher_model(args, device) if args.teacher_model_path is not None else None

        finetune_v2(
            args,
            tokenizer,
            model,
            optimizer,
            lr_scheduler,
            dataset,
            device,
            teacher_model=teacher_model,
            explicit_total_iters=explicit_total_iters,
        )
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
