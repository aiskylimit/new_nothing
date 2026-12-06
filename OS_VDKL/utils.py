from typing import Dict
import numpy as np
import os
import time
import torch.distributed as dist
from torch.distributed import get_rank
import random
import torch
import torch.nn as nn
from datetime import timedelta
import deepspeed
from accelerate import load_checkpoint_and_dispatch, init_empty_weights
from peft import get_peft_model, LoraConfig, TaskType, PeftModel


from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoConfig,
)

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


# Logging
def print_args(args):
    """Print arguments."""

    print('arguments:', flush=True)
    for arg in vars(args):
        dots = '.' * (29 - len(arg))
        print('  {} {} {}'.format(arg, dots, getattr(args, arg)), flush=True)


def save_rank(log_str, save_path, rank=0):
    if not dist.is_initialized() or dist.get_rank() == rank:
        with open(save_path, "a") as f:
            f.write(log_str + "\n")


def print_rank(*args, rank=0, **kwargs):
    if not dist.is_initialized() or dist.get_rank() == rank:
        print(*args, **kwargs)


# Distributed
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


# Initialize
def set_random_seed(seed, mp=False):
    """Set random seed for reproducability."""
    seed = dist.get_rank() + seed
    if seed is not None and seed > 0:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if mp:
            mpu.model_parallel_cuda_manual_seed(seed)


def init_distributed(args):
    args.rank = int(os.getenv("RANK", "0"))
    args.world_size = int(os.getenv("WORLD_SIZE", "1"))
    args.local_rank = int(os.getenv("LOCAL_RANK", "0"))

    if args.rank == 0:
        print(f"using world size: {args.world_size}")

    # Manually set the device ids.
    device = args.rank % torch.cuda.device_count()
    if args.local_rank is not None:
        device = args.local_rank
    torch.cuda.set_device(device)

    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=300))


def init_distributed_ds(args):
    args.rank = int(os.getenv("RANK", "0"))
    args.world_size = int(os.getenv("WORLD_SIZE", "1"))
    args.local_rank = int(os.getenv("LOCAL_RANK", "0"))

    if args.rank == 0:
        print(f"using world size: {args.world_size}")

    # Manually set the device ids.
    device = args.rank % torch.cuda.device_count()
    if args.local_rank is not None:
        device = args.local_rank
    torch.cuda.set_device(device)

    deepspeed.init_distributed(timeout=timedelta(minutes=300))


def initialize(args):
    # init bmt
    if args.deepspeed:
        init_distributed_ds(args)
    else:
        init_distributed(args)

    if args.model_parallel:
        raise NotImplementedError

    set_random_seed(args.seed, args.model_parallel)
    # init save folder
    if args.save != None:
        os.makedirs(args.save, exist_ok=True)


# Load and save model
def load_causal_lm_checkpoint(model_path, config=None, torch_dtype=None, device=None):
    """Load a local CausalLM checkpoint safely without meta-tensor crashes or corrupted tied weights.

    Some legacy HF checkpoints (notably MiniLLM/init-gpt2-120M) have a model.safetensors
    that stores lm_head.weight while omitting the tied transformer.wte.weight key.
    With low_cpu_mem_usage=True / device_map, transformer.wte.weight stays on the meta
    device (crashing .to(device)); with plain loading, tie_weights() would overwrite
    lm_head.weight with randomly initialized embeddings. We detect that case, recover the
    original embedding matrix from lm_head.weight, and re-tie before moving to device.
    """
    recovered_wte = None
    sf_path = os.path.join(model_path, "model.safetensors")
    if os.path.isfile(sf_path):
        from safetensors import safe_open
        with safe_open(sf_path, framework="pt", device="cpu") as sf:
            keys = set(sf.keys())
            if "lm_head.weight" in keys and "transformer.wte.weight" not in keys:
                recovered_wte = sf.get_tensor("lm_head.weight").clone()

    load_kwargs = {"low_cpu_mem_usage": False}
    if config is not None:
        load_kwargs["config"] = config
    if torch_dtype is not None:
        load_kwargs["torch_dtype"] = torch_dtype

    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)

    if recovered_wte is not None and hasattr(model, "transformer") and hasattr(model.transformer, "wte"):
        with torch.no_grad():
            model.transformer.wte.weight.copy_(recovered_wte.to(dtype=model.transformer.wte.weight.dtype))
        model.tie_weights()
        if hasattr(model, "lm_head") and model.lm_head.weight.data_ptr() != model.transformer.wte.weight.data_ptr():
            raise RuntimeError(f"Failed to re-tie lm_head.weight and transformer.wte.weight for {model_path}")
        print_rank(
            f"[load] restored missing tied transformer.wte.weight from lm_head.weight in {sf_path}"
        )

    meta_params = [n for n, p in model.named_parameters() if p.is_meta]
    if meta_params:
        raise RuntimeError(f"Meta tensors remain after loading {model_path}: {meta_params[:5]}")

    if device is not None:
        model = model.to(device)
    return model


def get_model(args, device):
    config = AutoConfig.from_pretrained(args.model_path)

    st_time = time.time()
    if args.model_parallel:
        raise NotImplementedError
    else:
        config.is_model_parallel = False
        if args.fp32:
            dtype = torch.float32
        elif args.model_type in ["qwen2", "qwen"] and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        else:
            dtype = torch.float16
        model = load_causal_lm_checkpoint(args.model_path, config=config, torch_dtype=dtype, device=device)
        
        if args.peft is not None:
            if args.peft == "lora":
                model.enable_input_require_grads()
                if args.peft_path is not None:
                    if args.do_train:
                        _model = PeftModel.from_pretrained(model, args.peft_path)
                        state_dict = dict(_model.state_dict().items())
                        peft_config = LoraConfig(
                            task_type=TaskType.CAUSAL_LM, inference_mode=(not args.do_train), r=args.peft_lora_r, lora_alpha=args.peft_lora_alpha, lora_dropout=args.peft_lora_dropout
                        )
                        model = get_peft_model(model, peft_config)
                        model.load_state_dict(state_dict)
                        
                        del _model
                        del state_dict
                    else:
                        model = PeftModel.from_pretrained(model, args.peft_path)
                else:
                    peft_config = LoraConfig(
                        task_type=TaskType.CAUSAL_LM, inference_mode=(not args.do_train), r=args.peft_lora_r, lora_alpha=args.peft_lora_alpha, lora_dropout=args.peft_lora_dropout
                    )
                    model = get_peft_model(model, peft_config)
                model.print_trainable_parameters()
            else:
                raise NotImplementedError
        else:
            if dist.get_rank() == 0:
                print(' > number of parameters: {}'.format(
                    sum([p.nelement() for p in model.parameters()])), flush=True)
        # model = DDP(model)
        # NOTE: no need for DDP since deepspeed has done
    if args.gradient_checkpointing:
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    
    ed_time = time.time()
    
    print_rank(f"Model load time: {ed_time - st_time}s")

    if getattr(args, "os_block", False):
        if getattr(args, "os_vdkl", False):
            raise ValueError("--os-block and --os-vdkl are different student designs; pass only one.")
        from os_vdkl.block_lora import attach_block_experts, lora_parameter_count
        freeze_base = bool(getattr(args, "os_freeze_base", False))
        model = attach_block_experts(
            model,
            num_experts=args.os_num_branches,
            rank=args.os_lora_rank,
            alpha=args.os_lora_alpha,
            dropout=args.os_lora_dropout,
            init_scale=args.os_init_scale,
            layers=args.os_block_layers,
            targets=args.os_block_targets,
            freeze_base=freeze_base,
        )
        if not dist.is_initialized() or dist.get_rank() == 0:
            total_p = sum(p.numel() for p in model.parameters())
            train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(
                f" > os-block expert parameters: {lora_parameter_count(model):,} | "
                f"trainable: {train_p:,} / {total_p:,} ({100.0 * train_p / max(1, total_p):.2f}%) | "
                f"freeze_base={freeze_base} | "
                f"K={args.os_num_branches}, r={args.os_lora_rank}, alpha={args.os_lora_alpha}, "
                f"blocks={model.os_block_config['layers']}, targets={args.os_block_targets}",
                flush=True,
            )
        return model

    from os_vdkl.multi_lora import attach_os_multi_lora
    model = attach_os_multi_lora(model, args)
    if getattr(args, "os_vdkl", False) and dist.get_rank() == 0:
        branch_params = model.os_lora_A.numel() + model.os_lora_B.numel()
        print(
            f" > os-vdkl parameters: {branch_params} (K={args.os_num_branches}, r={args.os_lora_rank})",
            flush=True,
        )

    return model


def get_optimizer_params(args, model: nn.Module):
    # taken from https://github.com/facebookresearch/SpanBERT/blob/0670d8b6a38f6714b85ea7a033f16bd8cc162676/code/run_tacred.py
    param_optimizer = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    no_decay = ['bias', 'ln_f.weight', 'ln_1.weight', 'ln_2.weight', 'ln_cross_attn', 'layernorm', 'rmsnorm', 'norm.weight']
    decay_params = [p for n, p in param_optimizer if not any(nd in n.lower() for nd in no_decay)]
    no_decay_params = [p for n, p in param_optimizer if any(nd in n.lower() for nd in no_decay)]
    optimizer_grouped_parameters = []
    if decay_params:
        optimizer_grouped_parameters.append({'params': decay_params})
    if no_decay_params:
        optimizer_grouped_parameters.append({'params': no_decay_params, 'weight_decay': 0.0})
    return optimizer_grouped_parameters


def get_optimizer_params_peft(args, model: nn.Module):
    # taken from https://github.com/facebookresearch/SpanBERT/blob/0670d8b6a38f6714b85ea7a033f16bd8cc162676/code/run_tacred.py
    param_optimizer = list(model.named_parameters())
    optimizer_grouped_parameters = [
        {'params': [p for n, p in param_optimizer if p.requires_grad]},
    ]

    return optimizer_grouped_parameters


def get_tokenizer(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if args.model_type in ["gpt2", "opt", "llama", "gptj", "llama2", "mistral"]:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    elif args.model_type=="qwen":
        tokenizer.pad_token_id = 151646
        tokenizer.eos_token_id = 151643
        tokenizer.pad_token_id = tokenizer.eos_token_id
    elif args.model_type == "qwen2":
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
    
    return tokenizer


def load_parallel(model, load_dir):
    mp_rank = mpu.get_model_parallel_rank()
    assert mpu.get_model_parallel_world_size() != 1
    checkpoint_name = os.path.join(load_dir, f"mp{mpu.get_model_parallel_world_size()}", f"pytorch_model_{mp_rank}.bin")
    assert os.path.exists(checkpoint_name), f"{checkpoint_name} does not exist."
    model = load_checkpoint_and_dispatch(model=model, checkpoint=checkpoint_name, device_map={"": torch.cuda.current_device()}, dtype=torch.float16)
    dist.barrier()
    print(f"Rank {get_rank()}: {checkpoint_name} loaded.")


def save_parallel(model, save_dir):
    mp_rank = mpu.get_model_parallel_rank()
    os.makedirs(os.path.join(save_dir, f"mp{mpu.get_model_parallel_world_size()}"), exist_ok=True)
    checkpoint_name = os.path.join(save_dir, f"mp{mpu.get_model_parallel_world_size()}", f"pytorch_model_{mp_rank}.bin")
    torch.save(model.state_dict(), checkpoint_name)
    print(f"Rank {get_rank()}: {checkpoint_name} saved.")
