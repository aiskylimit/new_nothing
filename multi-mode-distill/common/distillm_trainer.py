"""Shared DistiLLM-style baseline trainer (faithful to AMiD-nnm/base_finetune.py).

Used independently by `methods/amid`, `methods/csd`, and `methods/distillm`, while reusing
`data_utils.lm_datasets.LMTrainDataset` and the checkpoint layout expected by
`scripts/eval/eval.sh`.
"""

import copy
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm
from transformers import AutoTokenizer

from data_utils.lm_datasets import LMTrainDataset
from .buffer import ReplayBuffer
from .checkpoints import checkpoint_milestones, save_checkpoint, write_json
from .modeling import (
    get_teacher_model,
    load_ds_config,
    require_shared_vocabulary,
    resolve_training_schedule,
    setup_model_and_optimizer,
)
from .sampler import SampleGenerator
from .utils import get_rank, get_tokenizer, initialize, print_args, print_rank, save_rank

torch.set_num_threads(4)


def prepare_baseline_dataset(args, tokenizer, teacher_tokenizer=None):
    data = {}
    if args.do_train:
        data["train"] = LMTrainDataset(
            args,
            tokenizer,
            args.data_dir,
            "train",
            args.train_num,
            args.train_ratio,
            teacher_tokenizer=teacher_tokenizer,
            with_teacher=args.teacher_model_path is not None,
            distill_mode="off_policy",
            geometry=False,
        )
        print_rank("train num", len(data["train"]))
        if args.do_valid and args.eval_interval:
            dev_args = copy.copy(args)
            data["dev"] = LMTrainDataset(
                dev_args,
                tokenizer,
                args.data_dir,
                "valid",
                args.dev_num,
                args.dev_ratio,
                teacher_tokenizer=teacher_tokenizer,
                with_teacher=False,
                distill_mode="off_policy",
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


def _broadcast_uniform(device):
    """Sample U(0, 1) on rank 0 and broadcast so all ranks execute identical generation/replay branches."""
    distributed = dist.is_available() and dist.is_initialized()
    val = float(np.random.uniform(0, 1)) if (not distributed or dist.get_rank() == 0) else 0.0
    if distributed:
        tensor_device = device if dist.get_backend() == "nccl" else "cpu"
        t = torch.tensor(val, dtype=torch.float64, device=tensor_device)
        dist.broadcast(t, src=0)
        val = float(t.item())
    return val


def evaluate_dev_loss(
    args,
    model,
    dataset: LMTrainDataset,
    split,
    epoch,
    device,
    replay_threshold=None,
    global_step=None,
):
    if args.model_parallel:
        raise NotImplementedError

    dp_world_size = dist.get_world_size()
    dp_rank = dist.get_rank()
    loss_func = nn.CrossEntropyLoss(ignore_index=-100, reduction="none")

    sampler = DistributedSampler(
        dataset, shuffle=False, drop_last=False, rank=dp_rank, num_replicas=dp_world_size
    )
    dataloader = DataLoader(
        dataset,
        sampler=sampler,
        batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        collate_fn=dataset.collate,
    )

    model.eval()
    loss_stats = torch.zeros(2, dtype=torch.float64, device=device)
    local_offset = 0

    with torch.no_grad():
        for model_batch, no_model_batch, gen_data, _, _ in tqdm(
            dataloader, desc="Evaluating", disable=(dp_rank != 0)
        ):
            dataset.move_to_device(model_batch, no_model_batch, gen_data, device)
            logits = model(**model_batch).logits
            labels = no_model_batch["label"]
            positions = (
                torch.arange(labels.shape[0], device=labels.device) + local_offset
            ) * dp_world_size + dp_rank
            labels = labels.masked_fill((positions >= len(dataset))[:, None], -100)
            token_losses = loss_func(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1))
            loss_stats[0] += token_losses.double().sum()
            loss_stats[1] += (labels != -100).sum()
            local_offset += labels.shape[0]

    dist.all_reduce(loss_stats, dist.ReduceOp.SUM)
    if loss_stats[1].item() == 0:
        raise ValueError("Evaluation dataset has no valid response tokens")
    avg_loss = (loss_stats[0] / loss_stats[1]).item()

    if get_rank() == 0:
        if replay_threshold is not None:
            log_str = (
                f"{split} | avg_loss: {avg_loss} | threshold: {replay_threshold} "
                f"| epoch: {epoch} | global_step: {global_step}"
            )
        else:
            log_str = f"{split} | avg_loss: {avg_loss} | epoch: {epoch} | global_step: {global_step}"
        print_rank(log_str)
        save_rank(log_str, os.path.join(args.save, "log.txt"))

    return avg_loss


def finetune_baseline(
    args,
    tokenizer,
    model,
    optimizer,
    lr_scheduler,
    dataset,
    device,
    teacher_model,
    distil_loss_fn,
    method_name: str,
):
    print_rank(f"Start Fine-tuning ({method_name})")

    if args.model_parallel:
        raise NotImplementedError

    dp_world_size = dist.get_world_size()
    dp_rank = dist.get_rank()
    loss_func = nn.CrossEntropyLoss(ignore_index=-100)

    sampler = DistributedSampler(
        dataset["train"], shuffle=True, drop_last=True, rank=dp_rank, num_replicas=dp_world_size
    )
    train_dataloader = DataLoader(
        dataset["train"],
        sampler=sampler,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=dataset["train"].collate,
    )

    use_student_gen = bool(getattr(args, "student_gen", False))
    student_generator = SampleGenerator(args, tokenizer) if use_student_gen else None
    args.pad_token_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )
    replay_buffer = ReplayBuffer(args) if use_student_gen else None

    step, global_step = 1, 1
    total_loss, total_distil_loss, total_time = 0.0, 0.0, 0.0
    milestone_steps = {
        milestone
        for _, milestone in checkpoint_milestones(
            args.total_iters, getattr(args, "save_fractions", None)
        )
    }

    replay_threshold = getattr(args, "init_threshold", 0.0) if use_student_gen else None
    prev_avg_loss = None
    try:
        if use_student_gen and args.do_valid and "dev" in dataset:
            prev_avg_loss = evaluate_dev_loss(
                args, model, dataset["dev"], "dev", 0, device, replay_threshold, global_step=0
            )

        for epoch in range(args.epochs):
            sampler.set_epoch(epoch)
            model.train()

            for model_batch, no_model_batch, gen_data, _, _ in train_dataloader:
                dataset["train"].move_to_device(model_batch, no_model_batch, gen_data, device)

                torch.cuda.synchronize()
                st_time = time.time()

                is_generated_batch = False
                # DistiLLM student generation + replay buffer (matches AMiD-nnm/base_finetune.py).
                if teacher_model is not None and use_student_gen:
                    if args.replay_ratio == "constant":
                        samp_threshold = replay_threshold * 0.5
                    elif args.replay_ratio == "increasing":
                        samp_threshold = replay_threshold * global_step / args.total_iters
                    else:
                        samp_threshold = replay_threshold * (1.0 - global_step / args.total_iters)

                    r = _broadcast_uniform(device)
                    if r < samp_threshold or (
                        r < replay_threshold and len(replay_buffer) < args.capacity
                    ):
                        model_batch = student_generator.run_sample(model, gen_data)
                        label = model_batch.pop("no_model_batch")
                        no_model_batch = {
                            "label": label,
                            "loss_mask": (label != -100).float(),
                        }
                        replay_buffer.move_to_memory(model_batch, no_model_batch)
                        is_generated_batch = True
                    elif r < replay_threshold and len(replay_buffer) >= args.batch_size:
                        model_batch, no_model_batch, _ = replay_buffer.sample()
                        model_batch, no_model_batch, _ = replay_buffer.move_to_device(
                            model_batch, no_model_batch, {}, device
                        )
                        is_generated_batch = True
                    model.train()

                outputs = model(**model_batch, use_cache=False)
                logits = outputs.logits

                if teacher_model is not None:
                    with torch.no_grad():
                        teacher_model.eval()
                        teacher_logits = teacher_model(**model_batch, use_cache=False).logits
                    distil_loss = distil_loss_fn(
                        logits, teacher_logits, no_model_batch, args, epoch=epoch
                    )
                    if args.kd_ratio >= 1.0 or is_generated_batch:
                        loss = distil_loss
                    else:
                        lm_loss = loss_func(
                            logits.float().view(-1, logits.shape[-1]),
                            no_model_batch["label"].view(-1),
                        )
                        loss = (1.0 - args.kd_ratio) * lm_loss + args.kd_ratio * distil_loss
                else:
                    distil_loss = None
                    loss = loss_func(
                        logits.float().view(-1, logits.shape[-1]), no_model_batch["label"].view(-1)
                    )

                finite = torch.isfinite(loss).long()
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not bool(finite):
                    raise FloatingPointError(f"Non-finite {method_name} loss on at least one rank")

                model.backward(loss)
                boundary = step % args.gradient_accumulation_steps == 0
                model.step()
                if boundary and student_generator is not None:
                    student_generator.mark_weights_dirty()

                dist.all_reduce(loss, dist.ReduceOp.SUM)
                global_loss = loss.item() / dp_world_size
                global_distil_loss = 0.0
                if distil_loss is not None:
                    dist.all_reduce(distil_loss, dist.ReduceOp.SUM)
                    global_distil_loss = distil_loss.item() / dp_world_size
                    total_distil_loss += global_distil_loss

                torch.cuda.synchronize()
                elapsed_time = time.time() - st_time

                total_loss += global_loss
                total_time += elapsed_time

                def get_log(log_loss, log_distil_loss, log_time):
                    return (
                        "train | epoch {:3d} | Iter: {:6d}/{:6d} | global iter: {:6d}/{:6d} | "
                        "loss: {:.4f} | ds_loss: {:.4f} | lr: {:.4e} | scale: {:10.4f} | "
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
                        optimizer.cur_scale if hasattr(optimizer, "cur_scale") else 0,
                        elapsed_time,
                        log_time,
                    )

                if args.mid_log_num > 0:
                    mid_log_step = max(1, args.gradient_accumulation_steps // args.mid_log_num)
                    if step % mid_log_step == 0:
                        print_rank(get_log(global_loss, global_distil_loss, 0.0))

                if boundary and global_step % args.log_interval == 0:
                    denom = args.log_interval * args.gradient_accumulation_steps
                    log_str = get_log(
                        total_loss / denom, total_distil_loss / denom, total_time / args.log_interval
                    )
                    print_rank("*" * 100)
                    print_rank(log_str)
                    print_rank(args.save)
                    print_rank("*" * 100)
                    save_rank(log_str, os.path.join(args.save, "log.txt"))
                    total_loss, total_distil_loss, total_time = 0.0, 0.0, 0.0

                if (
                    boundary
                    and args.do_valid
                    and "dev" in dataset
                    and args.eval_interval
                    and global_step % args.eval_interval == 0
                ):
                    curr_avg_loss = evaluate_dev_loss(
                        args,
                        model,
                        dataset["dev"],
                        "dev",
                        epoch,
                        device,
                        replay_threshold,
                        global_step=global_step,
                    )
                    if replay_threshold is not None and prev_avg_loss is not None:
                        if curr_avg_loss >= prev_avg_loss + args.loss_eps:
                            replay_threshold = min(replay_threshold + 0.1, 1.0)
                            prev_avg_loss = curr_avg_loss
                    model.train()

                if (
                    boundary
                    and args.save
                    and (
                        (args.save_interval and global_step % args.save_interval == 0)
                        or global_step in milestone_steps
                        or global_step == args.total_iters
                    )
                ):
                    save_checkpoint(args, tokenizer, model, global_step)

                step += 1
                if boundary:
                    if global_step >= args.total_iters:
                        return model
                    global_step += 1

        return model
    finally:
        if student_generator is not None:
            student_generator.close()


def run_baseline_main(args, distil_loss_fn, method_name: str):
    torch.backends.cudnn.enabled = False
    if args.load:
        raise ValueError(
            "--load is unavailable without training-state checkpoints; "
            "start a new run with --model-path or --peft-path"
        )
    if getattr(args, "use_vllm", False):
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    initialize(args)

    if dist.get_rank() == 0:
        print_args(args)
        write_json(os.path.join(args.save, "args.json"), vars(args))

    device = torch.cuda.current_device()
    cur_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    save_rank(
        "\n\n" + "=" * 30 + f" {method_name} EXP at {cur_time} " + "=" * 30,
        os.path.join(args.save, "log.txt"),
    )

    ds_config = load_ds_config(args)
    tokenizer = get_tokenizer(args)
    teacher_tokenizer = None
    if args.do_train and args.teacher_model_path:
        teacher_tokenizer = AutoTokenizer.from_pretrained(args.teacher_model_path)
        require_shared_vocabulary(tokenizer, teacher_tokenizer)

    dataset = prepare_baseline_dataset(args, tokenizer, teacher_tokenizer)
    dp_world_size = dist.get_world_size()

    if args.do_train:
        resolve_training_schedule(args, len(dataset["train"]), dp_world_size)

    model, optimizer, lr_scheduler = setup_model_and_optimizer(
        args, ds_config, device, set_optim=args.do_train
    )

    if not args.do_train:
        if args.do_eval:
            evaluate_dev_loss(args, model, dataset["test"], "test", 0, device)
        return

    if args.teacher_model_type is None:
        args.teacher_model_type = args.model_type

    teacher_model = (
        get_teacher_model(args, device) if args.teacher_model_path is not None else None
    )
    finetune_baseline(
        args,
        tokenizer,
        model,
        optimizer,
        lr_scheduler,
        dataset,
        device,
        teacher_model=teacher_model,
        distil_loss_fn=distil_loss_fn,
        method_name=method_name,
    )
