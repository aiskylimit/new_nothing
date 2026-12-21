"""Shared, method-agnostic CLI argument groups (model, runtime, data, hp, gen, peft, deepspeed)."""

import argparse
import os
import deepspeed


def add_model_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("model", "model configuration")
    group.add_argument("--model-path", type=str, help="model path")
    group.add_argument("--ckpt-name", type=str)
    group.add_argument("--model-type", type=str, default="gpt2")
    group.add_argument("--teacher-model-type", type=str, default=None)
    group.add_argument("--n-gpu", type=int, default=1)
    group.add_argument("--n-nodes", type=int, default=1)
    group.add_argument("--teacher-model-path", type=str)
    group.add_argument("--teacher-ckpt-name", type=str)
    group.add_argument("--teacher-model-fp16", action="store_true")
    group.add_argument("--model-parallel", action="store_true")
    group.add_argument("--model-parallel-size", type=int, default=None)
    group.add_argument("--no-value", action="store_true")
    group.add_argument("--dropout-path-rate", type=float, default=None)
    group.add_argument("--fp32", action="store_true")
    group.add_argument("--bf16", action="store_true")
    return parser


def add_runtime_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("runtime", "runtime configurations")
    group.add_argument("--type", type=str, default=None)
    group.add_argument("--do-train", action="store_true")
    group.add_argument("--do-valid", action="store_true")
    group.add_argument("--do-eval", action="store_true")
    group.add_argument("--base-path", type=str, default=None, help="Path to the project base directory.")
    group.add_argument("--load", type=str, default=None, help="Path to a model checkpoint directory.")
    group.add_argument("--save", type=str, default=None, help="Output directory to save checkpoints to.")
    group.add_argument("--log-interval", type=int, default=10)
    group.add_argument("--mid-log-num", type=int, default=4)
    group.add_argument("--save-interval", type=int, default=1000, help="Iterations between saves")
    group.add_argument(
        "--save-fractions",
        type=float,
        nargs="+",
        default=None,
        help="Also save at ceil(total optimizer steps * fraction)",
    )
    group.add_argument("--eval-interval", type=int, default=1000)
    group.add_argument("--local_rank", type=int, default=None, help="Local rank from distributed launcher")
    group.add_argument("--save-additional-suffix", type=str, default="")
    group.add_argument("--save-rollout", action="store_true")
    group.add_argument("--eb-sample-times", type=int, default=3)
    return parser


def add_data_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("data", "data configurations")
    group.add_argument("--data-dir", type=str, default=None)
    group.add_argument("--processed-data-dir", type=str, default=None)
    group.add_argument(
        "--data-subset",
        type=str,
        default="both",
        choices=["both", "math", "math_boxed", "original"],
        help="Dataset subset to prepare ('both', 'math', 'math_boxed', or 'original') or train on.",
    )
    group.add_argument("--force-process", action="store_true")
    group.add_argument("--force-process-demo", action="store_true")
    group.add_argument("--data-process-workers", type=int, default=-1)
    group.add_argument("--train-num", type=int, default=-1)
    group.add_argument("--train-ratio", type=float, default=1)
    group.add_argument("--dev-num", type=int, default=-1)
    group.add_argument("--dev-ratio", type=float, default=1)
    group.add_argument("--gen-num", type=int, default=-1)
    group.add_argument("--data-names", type=str, default=None)
    group.add_argument("--prompt-type", type=str, default=None)
    group.add_argument("--num-workers", type=int, default=1)
    group.add_argument("--max-prompt-length", type=int, default=512)
    group.add_argument(
        "--t-max-prompt-length",
        type=int,
        default=1536,
        help="Teacher/reference prompt limit",
    )
    group.add_argument("--min-prompt-length", type=int, default=128)
    group.add_argument("--json-data", action="store_true")
    group.add_argument("--bin-data", action="store_true")
    group.add_argument("--txt-data", action="store_true")
    group.add_argument("--prompt-data-dir", type=str)
    group.add_argument("--lm-data-dir", type=str)
    group.add_argument("--eval-ppl", action="store_true")
    group.add_argument("--eval-rw", action="store_true")
    group.add_argument("--eval-gen", action="store_true")
    group.add_argument("--only-prompt", action="store_true")
    return parser


def add_hp_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("hp", "hyperparameter configurations")
    group.add_argument("--batch-size", type=int, default=32)
    group.add_argument("--eval-batch-size", type=int, default=32)
    group.add_argument("--clip-grad", type=float, default=1.0)
    group.add_argument("--total-iters", type=int, default=None)
    group.add_argument("--train-iters-per-epoch", type=int, default=-1)
    group.add_argument("--max-length", type=int, default=1024)
    group.add_argument("--t-max-length", type=int, default=2560)
    group.add_argument("--seed", type=int, default=1234)
    group.add_argument("--seed-order", type=int, default=42)
    group.add_argument("--seed-data", type=int, default=42)
    group.add_argument("--seed-ppo", type=int, default=42)
    group.add_argument("--seed-lm", type=int, default=7)
    group.add_argument("--epochs", type=int, default=None)
    group.add_argument("--training-epochs", type=int, default=10000)
    group.add_argument("--gradient-accumulation-steps", type=int, default=1)
    group.add_argument("--gradient-checkpointing", action="store_true")
    group.add_argument("--attn-dtype", default=None)
    group.add_argument("--lr", type=float, help="initial learning rate")
    group.add_argument("--lr-min", type=float, default=0.0000001)
    group.add_argument("--weight-decay", type=float, default=1.0e-2)
    group.add_argument("--loss-scale", type=float, default=65536)
    group.add_argument("--kd-ratio", type=float, default=None)
    group.add_argument("--warmup-iters", type=int, default=0)
    group.add_argument("--warmup-ratio", type=float, default=0.0)
    group.add_argument("--lr-decay-iters", type=int, default=None)
    group.add_argument(
        "--lr-decay-style",
        type=str,
        default="noam",
        choices=["constant", "linear", "cosine", "exponential", "noam", "wrmup_cosine"],
    )
    group.add_argument("--scheduler-name", type=str, default="constant_trm")
    return parser


def add_gen_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("generation", "generation configurations")
    group.add_argument("--top-k", type=int, default=0)
    group.add_argument("--top-p", type=float, default=1.0)
    group.add_argument("--do-sample", action="store_true")
    group.add_argument("--no-repeat-ngram-size", type=int, default=6)
    group.add_argument("--repetition-penalty", type=float, default=None)
    group.add_argument("--num-beams", type=int, default=1)
    group.add_argument("--temperature", type=float, default=1.0)
    group.add_argument(
        "--use-vllm",
        action="store_true",
        help="Use colocated vLLM for on-policy student generation",
    )
    group.add_argument(
        "--vllm-gpu-memory-utilization",
        type=float,
        default=0.20,
        help="Fraction of GPU memory reserved for the colocated vLLM engine",
    )
    group.add_argument(
        "--vllm-enable-sleep-mode",
        action="store_true",
        help="Sleep colocated vLLM engine (level=1) between generation calls",
    )
    group.add_argument(
        "--vllm-enforce-eager",
        action="store_true",
        help="Disable CUDA graph capture in colocated vLLM",
    )
    return parser


def add_peft_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("peft", "PEFT configurations")
    group.add_argument("--peft", type=str, default=None)
    group.add_argument("--peft-lora-r", type=int, default=16)
    group.add_argument("--peft-lora-alpha", type=int, default=64)
    group.add_argument("--peft-lora-dropout", type=float, default=0.1)
    group.add_argument("--peft-name", type=str, default=None)
    group.add_argument("--peft-path", type=str, default=None)
    group.add_argument("--teacher-peft-name", type=str, default=None)
    group.add_argument("--teacher-peft-path", type=str, default=None)
    return parser


def add_distillm_replay_args(parser: argparse.ArgumentParser):
    """DistiLLM student-generation + replay buffer flags shared by AMID and CSD baselines."""
    group = parser.add_argument_group("distillm", "DistiLLM replay buffer configurations")
    group.add_argument("--student-gen", action="store_true")
    group.add_argument("--gen-top-p", type=float, default=1.0)
    group.add_argument("--gen-num-beams", type=int, default=1)
    group.add_argument("--init-threshold", type=float, default=0.0)
    group.add_argument("--loss-eps", type=float, default=0.1)
    group.add_argument("--capacity", type=int, default=1000)
    group.add_argument(
        "--replay-ratio",
        type=str,
        default="decreasing",
        choices=["decreasing", "constant", "increasing"],
    )
    return parser


def build_base_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser = add_model_args(parser)
    parser = add_runtime_args(parser)
    parser = add_data_args(parser)
    parser = add_hp_args(parser)
    parser = add_gen_args(parser)
    parser = add_peft_args(parser)
    return parser


def finalize_base_args(args):
    args.local_rank = int(os.getenv("LOCAL_RANK", "0"))
    args.n_gpu = args.n_gpu * args.n_nodes

    if args.save is not None and args.type == "lm":
        args.save = os.path.join(
            args.save,
            (f"{args.ckpt_name}-{args.peft_name}" if args.peft_name is not None else ""),
            (
                f"e{args.epochs}-bs{args.batch_size}-lr{args.lr}"
                f"-G{args.gradient_accumulation_steps}-N{args.n_gpu}-NN{args.n_nodes}"
            )
            + (f"-mp{args.model_parallel_size}" if args.model_parallel > 0 else "")
            + (
                f"-lora-{args.peft_lora_r}-{args.peft_lora_alpha}-{args.peft_lora_dropout}"
                if args.peft == "lora"
                else ""
            )
            + args.save_additional_suffix,
        )
    elif args.save is not None and args.type == "kd":
        prefix = f"{args.ckpt_name}-{args.peft_name}" if args.peft_name is not None else (
            f"-{args.teacher_ckpt_name}-{args.teacher_peft_name}"
            if args.teacher_peft_name is not None
            else ""
        )
        args.save = os.path.join(
            args.save,
            prefix,
            (
                f"e{args.epochs}-bs{args.batch_size}-lr{args.lr}"
                f"-G{args.gradient_accumulation_steps}-N{args.n_gpu}-NN{args.n_nodes}-kd{args.kd_ratio}"
            )
            + (f"-mp{args.model_parallel_size}" if args.model_parallel > 0 else "")
            + (
                f"-lora-{args.peft_lora_r}-{args.peft_lora_alpha}-{args.peft_lora_dropout}"
                if args.peft == "lora"
                else ""
            )
            + args.save_additional_suffix,
        )
    return args


def get_base_args(argv=None, default_type=None):
    parser = build_base_parser()
    parser = deepspeed.add_config_arguments(parser)
    if default_type is not None:
        parser.set_defaults(type=default_type)
    args, unknown = parser.parse_known_args(argv)
    assert all("--" not in x for x in unknown), unknown
    return finalize_base_args(args)
