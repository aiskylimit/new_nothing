from datetime import timedelta
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed import get_rank
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def print_args(args):
    """Print arguments."""
    print("arguments:", flush=True)
    for arg in vars(args):
        dots = "." * max(1, 29 - len(arg))
        print("  {} {} {}".format(arg, dots, getattr(args, arg)), flush=True)


def save_rank(log_str, save_path, rank=0):
    if not dist.is_initialized() or dist.get_rank() == rank:
        with open(save_path, "a") as f:
            f.write(log_str + "\n")


def print_rank(*args, rank=0, **kwargs):
    if not dist.is_initialized() or dist.get_rank() == rank:
        print(*args, **kwargs)


def all_gather(t, dim=0, world_size=None, group=None, op="cat"):
    if world_size is None:
        world_size = dist.get_world_size()
    all_t = [torch.zeros_like(t) for _ in range(world_size)]
    dist.all_gather(all_t, t, group=group)
    if op == "cat":
        all_t = torch.cat(all_t, dim=dim)
    elif op == "stack":
        all_t = torch.stack(all_t, dim=dim)
    return all_t


def set_random_seed(seed, mp=False):
    """Set random seed for reproducibility."""
    del mp
    seed = dist.get_rank() + seed
    if seed is not None and seed > 0:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)


def init_distributed(args):
    args.rank = int(os.getenv("RANK", "0"))
    args.world_size = int(os.getenv("WORLD_SIZE", "1"))
    args.local_rank = int(os.getenv("LOCAL_RANK", "0"))

    if args.rank == 0:
        print(f"using world size: {args.world_size}")

    device = args.rank % torch.cuda.device_count()
    if args.local_rank is not None:
        device = args.local_rank
    torch.cuda.set_device(device)

    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=300))


def init_distributed_ds(args):
    import deepspeed

    args.rank = int(os.getenv("RANK", "0"))
    args.world_size = int(os.getenv("WORLD_SIZE", "1"))
    args.local_rank = int(os.getenv("LOCAL_RANK", "0"))

    if args.rank == 0:
        print(f"using world size: {args.world_size}")

    device = args.rank % torch.cuda.device_count()
    if args.local_rank is not None:
        device = args.local_rank
    torch.cuda.set_device(device)

    deepspeed.init_distributed(timeout=timedelta(minutes=300))


def initialize(args):
    if args.deepspeed:
        init_distributed_ds(args)
    else:
        init_distributed(args)

    if args.model_parallel:
        raise NotImplementedError

    set_random_seed(args.seed, args.model_parallel)
    if args.save is not None:
        os.makedirs(args.save, exist_ok=True)


def get_model(args, device):
    config = AutoConfig.from_pretrained(args.model_path)

    st_time = time.time()
    if args.model_parallel:
        raise NotImplementedError

    config.is_model_parallel = False
    dtype = torch.float32 if args.fp32 else torch.float16
    if args.bf16:
        dtype = torch.bfloat16
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path, config=config, device_map={"": device}, torch_dtype=dtype
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path, config=config, device_map={"": device}, torch_dtype=torch.float32
        )
        model = model.half()

    if args.peft is not None:
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model

        if args.peft == "lora":
            model.enable_input_require_grads()
            if args.peft_path is not None:
                if args.do_train:
                    _model = PeftModel.from_pretrained(model, args.peft_path)
                    state_dict = dict(_model.state_dict().items())
                    peft_config = LoraConfig(
                        task_type=TaskType.CAUSAL_LM,
                        inference_mode=(not args.do_train),
                        r=args.peft_lora_r,
                        lora_alpha=args.peft_lora_alpha,
                        lora_dropout=args.peft_lora_dropout,
                    )
                    model = get_peft_model(model, peft_config)
                    model.load_state_dict(state_dict)
                    del _model
                    del state_dict
                else:
                    model = PeftModel.from_pretrained(model, args.peft_path)
            else:
                peft_config = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    inference_mode=(not args.do_train),
                    r=args.peft_lora_r,
                    lora_alpha=args.peft_lora_alpha,
                    lora_dropout=args.peft_lora_dropout,
                    target_modules=[
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                        "gate_proj",
                        "up_proj",
                        "down_proj",
                    ],
                )
                model = get_peft_model(model, peft_config)
            model.print_trainable_parameters()
        else:
            raise NotImplementedError
    elif dist.get_rank() == 0:
        print(
            " > number of parameters: {}".format(sum(p.nelement() for p in model.parameters())),
            flush=True,
        )

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    ed_time = time.time()
    print_rank(f"Model load time: {ed_time - st_time}s")
    return model


def get_optimizer_params(args, model: nn.Module):
    del args
    param_optimizer = list(model.named_parameters())
    no_decay = ["bias", "ln_f.weight", "ln_1.weight", "ln_2.weight", "ln_cross_attn"]
    projector_param = ["projectors", "projector"]

    return [
        {
            "params": [
                p
                for n, p in param_optimizer
                if not any(nd in n for nd in no_decay)
                and not any(nd in n for nd in projector_param)
            ]
        },
        {
            "params": [
                p
                for n, p in param_optimizer
                if any(nd in n for nd in no_decay)
                and not any(nd in n for nd in projector_param)
            ],
            "weight_decay": 0.0,
        },
    ]


def get_optimizer_params_peft(args, model: nn.Module):
    del args
    param_optimizer = list(model.named_parameters())
    projector_param = ["projectors", "projector"]
    return [
        {
            "params": [
                p
                for n, p in param_optimizer
                if p.requires_grad and not any(nd in n for nd in projector_param)
            ]
        }
    ]


def get_tokenizer(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, padding_side="right")
    if args.model_type == "qwen":
        tokenizer.eos_token_id = 151645
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer
