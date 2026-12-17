"""Shared model, teacher, optimizer, LR scheduler, DeepSpeed, and vocabulary helpers."""

import json
import math
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    get_constant_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
    get_polynomial_decay_schedule_with_warmup,
)

from .checkpoints import write_json
from .utils import get_model, get_optimizer_params, get_optimizer_params_peft, print_rank


def require_shared_vocabulary(student_tokenizer, teacher_tokenizer):
    if (
        student_tokenizer.get_vocab() != teacher_tokenizer.get_vocab()
        or student_tokenizer.eos_token_id != teacher_tokenizer.eos_token_id
    ):
        raise ValueError(
            "Token-level KD requires matching vocabulary/token IDs and EOS; "
            "different tokenizers need an explicit vocabulary mapping"
        )


def align_vocab_logits(logits, teacher_logits):
    """Align padded embedding/LM-head sizes (e.g. Qwen2.5-1.5B vs 14B) without resizing LoRA heads."""
    vocab_size = min(logits.shape[-1], teacher_logits.shape[-1])
    if logits.shape[-1] != vocab_size:
        logits = logits[..., :vocab_size]
    if teacher_logits.shape[-1] != vocab_size:
        teacher_logits = teacher_logits[..., :vocab_size]
    return logits, teacher_logits


def get_teacher_model(args, device):
    config = AutoConfig.from_pretrained(args.teacher_model_path)
    if args.model_parallel:
        raise NotImplementedError
    config.is_model_parallel = False
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.teacher_model_path,
            config=config,
            device_map={"": device},
            torch_dtype=torch.bfloat16,
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            args.teacher_model_path,
            config=config,
            device_map={"": device},
            torch_dtype=torch.float32,
        )
        model = model.half()

    if args.teacher_peft_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.teacher_peft_path)
        model = model.merge_and_unload()

    if dist.get_rank() == 0:
        print(
            " > number of parameters: {}".format(sum(p.nelement() for p in model.parameters())),
            flush=True,
        )

    model.requires_grad_(False)
    model.eval()
    return model


def get_optimizer(args, model):
    while isinstance(model, DDP):
        model = model.module
    if args.peft is not None:
        param_groups = get_optimizer_params_peft(args, model)
    else:
        param_groups = get_optimizer_params(args, model)
    optimizer = AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    print_rank(f"Optimizer = {optimizer.__class__.__name__}")
    return optimizer


def get_learning_rate_scheduler(args, optimizer):
    if args.total_iters is None:
        args.total_iters = args.train_iters_per_epoch * args.epochs
    if args.lr_decay_style == "constant":
        return get_constant_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup_iters)
    if args.lr_decay_style == "cosine":
        return CosineAnnealingLR(optimizer, T_max=args.total_iters, eta_min=args.lr_min)
    if args.lr_decay_style == "noam":
        return get_polynomial_decay_schedule_with_warmup(
            optimizer,
            num_warmup_steps=args.warmup_iters,
            num_training_steps=args.total_iters,
            power=0.5,
        )
    if args.lr_decay_style == "wrmup_cosine":
        return get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=args.warmup_ratio * args.total_iters,
            num_training_steps=args.total_iters,
        )
    raise ValueError(f"lr_scheduler of type {args.lr_decay_style} is not supported yet.")


def setup_model_and_optimizer(args, ds_config, device, set_optim=True):
    import deepspeed

    model = get_model(args, device)
    if set_optim:
        optimizer = get_optimizer(args, model)
        lr_scheduler = get_learning_rate_scheduler(args, optimizer)
    else:
        optimizer, lr_scheduler = None, None

    model, optimizer, _, lr_scheduler = deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        args=args,
        lr_scheduler=lr_scheduler,
        mpu=None,
        config_params=ds_config,
    )
    return model, optimizer, lr_scheduler


def load_ds_config(args):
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
        raise ValueError("Checkpoint saving supports DeepSpeed ZeRO stages 0, 1, 2")
    args.deepspeed_config = None
    return ds_config


def resolve_training_schedule(args, train_size, dp_world_size):
    micro_batches = train_size // (args.batch_size * dp_world_size)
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
    print_rank("Train iters per epoch", args.train_iters_per_epoch)
    print_rank("total_iters", args.total_iters)
    if dist.get_rank() == 0:
        write_json(os.path.join(args.save, "args.json"), vars(args))

    if args.save_interval == -1:
        args.save_interval = args.train_iters_per_epoch
    if args.eval_interval == -1:
        args.eval_interval = args.train_iters_per_epoch
