"""Shared warmup and cosine schedule for all embedding methods."""

import math

from transformers import get_scheduler


def add_scheduler_args(parser):
    parser.add_argument("--warmup_ratio", type=float, default=0.01,
                        help="Fraction of training updates used for warmup (default: 1%%)")
    parser.add_argument("--warmup_steps", type=int, default=None,
                        help="Explicit warmup updates; overrides --warmup_ratio")


def validate_scheduler_args(args):
    if not math.isfinite(args.warmup_ratio) or not 0 <= args.warmup_ratio <= 1:
        raise ValueError("warmup_ratio must be in [0, 1].")
    if args.warmup_steps is not None and args.warmup_steps < 0:
        raise ValueError("warmup_steps must be nonnegative.")


def build_scheduler(optimizer, total_steps, args, *, scheduler_type="cosine", min_lr=None):
    validate_scheduler_args(args)
    warmup_steps = math.ceil(total_steps * args.warmup_ratio) if args.warmup_steps is None else args.warmup_steps
    if not 0 <= warmup_steps <= total_steps:
        raise ValueError("warmup_steps must be between zero and total training updates.")
    scheduler_kwargs = {}
    if scheduler_type == "cosine_with_min_lr":
        if min_lr is None or not math.isfinite(min_lr) or not 0 <= min_lr <= min(
                group["lr"] for group in optimizer.param_groups):
            raise ValueError("min_lr must be finite and between zero and each initial learning rate.")
        scheduler_kwargs["scheduler_specific_kwargs"] = {"min_lr": min_lr}
    elif scheduler_type != "cosine":
        raise ValueError("scheduler_type must be cosine or cosine_with_min_lr.")
    scheduler = get_scheduler(scheduler_type, optimizer=optimizer, num_warmup_steps=warmup_steps,
                              num_training_steps=total_steps, **scheduler_kwargs)
    return scheduler, warmup_steps
