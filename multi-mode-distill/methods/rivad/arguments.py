"""RIVAD CLI argument definitions and validation."""

import argparse
import math

import deepspeed

from common.arguments import build_base_parser, finalize_base_args
from common.checkpoints import checkpoint_milestones
from methods.csd.loss import CSD_MODES
from methods.distillm.loss import DISTILLM_LOSS_TYPES
from .losses import DISTILL_LOSS_TYPES

MODES = ("off_policy", "self_distill", "on_policy")


def add_rivad_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    group = parser.add_argument_group("rivad", "RIVAD block-level adaptive distillation")

    # Block scheduler
    group.add_argument(
        "--block-size",
        type=int,
        default=100,
        help="Optimizer steps per block (offline CE eval + mode decision every block_size steps)",
    )
    group.add_argument(
        "--off-policy-warmup-ratio",
        type=float,
        default=0.3,
        help="Fraction of total optimizer steps spent in initial off_policy warmup",
    )
    group.add_argument(
        "--ratio-threshold",
        type=float,
        default=1.0,
        help="Eval CE loss ratio threshold tau (r = L_cur / L_prev > tau) for mode selection",
    )
    group.add_argument(
        "--fixed-mode",
        choices=list(MODES),
        default=None,
        help="Optional single-mode ablation bypassing the block scheduler",
    )
    group.add_argument(
        "--improvement-threshold",
        type=float,
        default=0.05,
        help="Deprecated/unused legacy scheduler threshold kept for CLI compatibility",
    )
    group.add_argument(
        "--max-consecutive-blocks",
        type=int,
        default=2,
        help="Deprecated/unused legacy scheduler limit kept for CLI compatibility",
    )
    group.add_argument("--scheduler-eps", type=float, default=1e-8)

    # Distillation loss (pure KD across all modes)
    group.add_argument(
        "--step-separator",
        type=str,
        default="\n",
        help="Step joiner and fallback separator when `Step <N>` headers are absent",
    )
    group.add_argument(
        "--distill-top-k",
        type=int,
        default=50,
        help="Teacher top-k vocabulary candidates per response position",
    )
    group.add_argument(
        "--distill-temperature",
        type=float,
        default=2.0,
        help="Distillation temperature for teacher-selected top-k logits",
    )
    group.add_argument(
        "--distill-loss-type",
        choices=list(DISTILL_LOSS_TYPES),
        default="topk_fkl",
        help="Distillation loss operator",
    )
    group.add_argument(
        "--self-distill-loss-type",
        choices=list(DISTILL_LOSS_TYPES),
        default=None,
        help="Optional override loss operator for self_distill mode",
    )
    group.add_argument("--amid-div-name", type=str, default="ab", choices=["fkl", "rkl", "ab"])
    group.add_argument("--amid-div-order", type=str, default="pr", choices=["pr", "qr", "rp", "rq"])
    group.add_argument("--amid-alpha", type=float, default=-5.0)
    group.add_argument("--amid-lam", type=float, default=0.1)
    group.add_argument("--amid-ab-alpha", type=float, default=0.2)
    group.add_argument("--amid-ab-beta", type=float, default=0.7)
    group.add_argument("--csd-mode", type=str, default="TS", choices=list(CSD_MODES))
    group.add_argument(
        "--distillm-loss-type",
        type=str,
        default="srkl",
        choices=list(DISTILLM_LOSS_TYPES),
    )
    group.add_argument("--skew-alpha", type=float, default=0.1)
    group.add_argument("--jsd-lam", type=float, default=0.5)

    # Self-distillation privileged context (final step always kept; no kept-step masking)
    group.add_argument(
        "--self-distill-context-drop-ratio",
        type=float,
        default=0.4,
        help="Fraction of non-final steps dropped; final step is always kept",
    )
    group.add_argument("--self-distill-context-max-tokens", type=int, default=1024)
    group.add_argument("--self-distill-eval-seed", type=int, default=1234)
    group.add_argument(
        "--self-distill-context-template",
        type=str,
        default="\n\nAdditional context:\n{context}\n\n",
    )
    group.add_argument(
        "--self-distill-context-source",
        type=str,
        choices=["original_response", "output", "auto"],
        default="original_response",
        help="Field used to split self-distillation context steps ('original_response', 'output', or 'auto')",
    )

    # Legacy on-policy verification flags (deprecated/unused; generation is unverified)
    group.add_argument(
        "--on-policy-verify-timeout",
        type=int,
        default=2,
        help="Deprecated/unused legacy flag kept for CLI compatibility",
    )
    group.add_argument(
        "--on-policy-max-gen-rounds",
        type=int,
        default=10,
        help="Deprecated/unused legacy flag kept for CLI compatibility",
    )
    group.add_argument(
        "--on-policy-round-max-prompts",
        type=int,
        default=0,
        help="Deprecated/unused legacy flag kept for CLI compatibility",
    )
    group.add_argument(
        "--on-policy-min-verified-ratio",
        type=float,
        default=0.10,
        help="Deprecated/unused legacy flag kept for CLI compatibility",
    )

    return parser


def validate_rivad_args(args):
    if getattr(args, "load", None):
        raise ValueError(
            "--load is unavailable without training-state checkpoints; "
            "start a new run with --model-path or --peft-path"
        )

    # Pure KD across all modes.
    args.kd_ratio = 1.0

    if args.block_size < 1:
        raise ValueError("--block-size must be >= 1")
    if not math.isfinite(args.off_policy_warmup_ratio) or not (
        0.0 <= args.off_policy_warmup_ratio <= 1.0
    ):
        raise ValueError("--off-policy-warmup-ratio must be finite and in [0, 1]")
    if not math.isfinite(args.ratio_threshold) or args.ratio_threshold <= 0.0:
        raise ValueError("--ratio-threshold must be finite and > 0")
    if not math.isfinite(args.improvement_threshold) or args.improvement_threshold < 0:
        raise ValueError("--improvement-threshold must be finite and >= 0")
    if args.max_consecutive_blocks < 1:
        raise ValueError("--max-consecutive-blocks must be >= 1")
    if not math.isfinite(args.scheduler_eps) or args.scheduler_eps <= 0:
        raise ValueError("--scheduler-eps must be finite and > 0")

    if not math.isfinite(args.self_distill_context_drop_ratio) or not (
        0.0 <= args.self_distill_context_drop_ratio <= 1.0
    ):
        raise ValueError("--self-distill-context-drop-ratio must be finite and in [0, 1]")
    if args.self_distill_context_max_tokens < 0:
        raise ValueError("--self-distill-context-max-tokens must be >= 0")
    if "{context}" not in args.self_distill_context_template:
        raise ValueError("--self-distill-context-template must include {context}")
    try:
        args.self_distill_context_template.format(context="")
    except (KeyError, ValueError) as error:
        raise ValueError("Invalid --self-distill-context-template") from error

    if args.distill_top_k < 2:
        raise ValueError("--distill-top-k must be >= 2")
    if not math.isfinite(args.distill_temperature) or args.distill_temperature <= 0:
        raise ValueError("--distill-temperature must be finite and > 0")
    if args.distill_loss_type not in DISTILL_LOSS_TYPES:
        raise ValueError(
            f"Unsupported --distill-loss-type {args.distill_loss_type!r}; choose from {DISTILL_LOSS_TYPES}"
        )
    if args.self_distill_loss_type is not None and args.self_distill_loss_type not in DISTILL_LOSS_TYPES:
        raise ValueError(
            f"Unsupported --self-distill-loss-type {args.self_distill_loss_type!r}; choose from {DISTILL_LOSS_TYPES}"
        )

    active_losses = {args.distill_loss_type}
    if args.self_distill_loss_type is not None:
        active_losses.add(args.self_distill_loss_type)
    if "amid" in active_losses:
        if not math.isfinite(args.amid_lam) or not (0.0 <= args.amid_lam <= 1.0):
            raise ValueError("--amid-lam must be finite and in [0, 1]")
        if not math.isfinite(args.amid_alpha) or args.amid_alpha > 1.0:
            raise ValueError("--amid-alpha must be finite and <= 1.0")
    if "csd" in active_losses and args.csd_mode not in CSD_MODES:
        raise ValueError(f"Unsupported --csd-mode {args.csd_mode!r}; choose from {CSD_MODES}")
    if active_losses & {"distillm", "sfkl", "srkl"}:
        if not math.isfinite(args.skew_alpha) or not (0.0 <= args.skew_alpha < 1.0):
            raise ValueError("--skew-alpha must be finite and in [0, 1)")
    if "distillm" in active_losses:
        if args.distillm_loss_type not in DISTILLM_LOSS_TYPES:
            raise ValueError(
                f"Unsupported --distillm-loss-type {args.distillm_loss_type!r}; choose from {DISTILLM_LOSS_TYPES}"
            )
        if args.distillm_loss_type == "jsd" and (
            not math.isfinite(args.jsd_lam) or not (0.0 < args.jsd_lam < 1.0)
        ):
            raise ValueError("--jsd-lam must be finite and strictly in (0, 1)")
    if "jsd" in active_losses and (not math.isfinite(args.jsd_lam) or not (0.0 < args.jsd_lam < 1.0)):
        raise ValueError("--jsd-lam must be finite and strictly in (0, 1)")

    if args.on_policy_verify_timeout < 1:
        raise ValueError("--on-policy-verify-timeout must be >= 1")
    if args.on_policy_max_gen_rounds < 1:
        raise ValueError("--on-policy-max-gen-rounds must be >= 1")
    if args.on_policy_round_max_prompts < 0:
        raise ValueError("--on-policy-round-max-prompts must be >= 0")
    if not math.isfinite(args.on_policy_min_verified_ratio) or not (
        0.0 <= args.on_policy_min_verified_ratio <= 1.0
    ):
        raise ValueError("--on-policy-min-verified-ratio must be finite and in [0, 1]")

    if not (0 < args.max_prompt_length < args.max_length):
        raise ValueError("Require 0 < --max-prompt-length < --max-length")
    if not (0 < args.t_max_prompt_length < args.t_max_length):
        raise ValueError("Require 0 < --t-max-prompt-length < --t-max-length")
    if args.t_max_length < args.max_length:
        raise ValueError("Reference/teacher max length must fit the full student response")

    if getattr(args, "do_train", False):
        if args.fixed_mode != "self_distill" and not getattr(args, "teacher_model_path", None):
            raise ValueError("Training requires --teacher-model-path unless --fixed-mode self_distill")
        if args.batch_size < 1 or args.gradient_accumulation_steps < 1 or args.log_interval < 1:
            raise ValueError("Batch size, gradient accumulation and log interval must be positive")

    checkpoint_milestones(1, getattr(args, "save_fractions", None))
    args.eval_interval = args.block_size
    return args


def get_rivad_args(argv=None, default_type="kd"):
    parser = build_base_parser()
    parser = add_rivad_args(parser)
    parser = deepspeed.add_config_arguments(parser)
    if default_type is not None:
        parser.set_defaults(type=default_type, kd_ratio=1.0)
    else:
        parser.set_defaults(kd_ratio=1.0)

    args, unknown = parser.parse_known_args(argv)
    assert all("--" not in x for x in unknown), unknown

    args = finalize_base_args(args)
    return validate_rivad_args(args)
