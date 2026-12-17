"""Shared JSON persistence and LoRA/model checkpoint milestone helpers."""

import json
import math
import os
import torch.distributed as dist

from .utils import print_rank


def checkpoint_milestones(total_steps, fractions):
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    result = []
    for fraction in fractions or ():
        if not math.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError("Checkpoint fractions must be finite and in (0, 1]")
        result.append((fraction, math.ceil(total_steps * fraction)))
    return result


def write_json(path, data):
    with open(path, "w") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def append_json(path, data):
    with open(path, "a") as handle:
        handle.write(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")


def save_checkpoint(args, tokenizer, model, global_step, extra_save_fn=None):
    """Save tokenizer and model weights at <args.save>/<global_step> and notify FINAL_CHECKPOINT_FILE."""
    save_dir_path = os.path.join(args.save, str(global_step))
    if dist.get_rank() == 0:
        os.makedirs(save_dir_path, exist_ok=True)
        print_rank(f"Model save to {save_dir_path}")
        tokenizer.save_pretrained(save_dir_path)
        model.module.save_pretrained(save_dir_path, safe_serialization=False)
        if extra_save_fn is not None:
            extra_save_fn(save_dir_path)
        checkpoint_file = os.environ.get("FINAL_CHECKPOINT_FILE")
        if global_step == args.total_iters and checkpoint_file:
            with open(checkpoint_file, "w") as handle:
                handle.write(os.path.abspath(save_dir_path) + "\n")
    dist.barrier()
    return save_dir_path
