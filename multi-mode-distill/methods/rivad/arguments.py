"""RIVAD-specific CLI argument definitions."""

import argparse
import math
import deepspeed

from common.arguments import build_base_parser, finalize_base_args
from .adaptive import AdaptiveConfig, DEPRECATED_ADAPTIVE_ARGUMENTS
from .predetermined import PredeterminedConfig


def add_rivad_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("rivad", "RIVAD velocity, mode routing, and logit distillation")

    # Experiment tracking
    group.add_argument(
        "--track-experiment",
        action="store_true",
        help="Write distributed exposure/token/timing statistics",
    )
    group.add_argument("--experiment-log-interval", type=int, default=100)

    # Reasoning velocity distillation on marker-delimited JSONL trajectories.
    group.add_argument("--step-pooling", choices=["mean", "last_token"], default="mean")
    group.add_argument(
        "--step-separator",
        type=str,
        default="\n\n",
        help="Literal reasoning-step separator; defaults to a blank line (LF LF)",
    )
    group.add_argument("--magnitude-normalization", choices=["zscore", "mean"], default="zscore")
    group.add_argument("--eps", type=float, default=1e-6)
    group.add_argument("--ce-weight", type=float, default=1.0)
    group.add_argument("--mag-weight", type=float, default=1.0)
    group.add_argument("--gram-weight", type=float, default=1.0)
    group.add_argument("--logit-weight", type=float, default=1.0)
    group.add_argument(
        "--distill-top-k",
        type=int,
        default=32,
        help="Teacher top-k vocabulary candidates per response position for distillation",
    )
    group.add_argument(
        "--distill-temperature",
        type=float,
        default=1.0,
        help="Distillation temperature for teacher-selected top-k logits",
    )

    # Explicit distillation modes and losses
    group.add_argument(
        "--distill-mode",
        choices=["off_policy", "on_policy", "self_distill", "opsd"],
        default=None,
    )
    group.add_argument(
        "--kd-loss",
        choices=["fkl", "rkl", "sfkl", "srkl", "jsd", "tvd"],
        default=None,
    )
    group.add_argument("--skew-alpha", type=float, default=0.1)
    group.add_argument("--off-policy-geometry", action="store_true")
    group.add_argument("--geometry", action="store_true")
    group.add_argument("--cka", action="store_true")
    group.add_argument("--cka-weight", type=float, default=1.0)
    group.add_argument("--disable-lm-loss", action="store_true")

    # Self-distillation and OPSD context settings
    group.add_argument("--self-distill-context-drop-ratio", type=float, default=0.5)
    group.add_argument("--self-distill-context-fixed-drop-ratio", type=float, default=None)
    group.add_argument("--self-distill-context-max-tokens", type=int, default=512)
    group.add_argument("--self-distill-eval-seed", type=int, default=1234)
    group.add_argument(
        "--self-distill-context-template",
        default="\n\nAdditional context:\n{context}\n\n",
    )
    group.add_argument(
        "--opsd-context-template",
        default="\n\nVerified solution:\n{context}\n\nSolve the problem again using this solution as guidance.\n\n",
    )
    group.add_argument("--opsd-token-clip", type=float, default=0.05)
    group.add_argument("--student-gen", action="store_true", help=argparse.SUPPRESS)

    # Adaptive and predetermined multi-mode exposure scheduling
    defaults = AdaptiveConfig()
    group.add_argument(
        "--dual-adaptive-exposure",
        "--adaptive-on-policy",
        dest="adaptive_on_policy",
        action="store_true",
        help="Sample one enabled distillation mode per optimizer step using dev discrepancies",
    )
    group.add_argument(
        "--adaptive-mode-set",
        choices=["all", "on_self", "off_self"],
        default="all",
    )
    for name in (
        "rho_self_init",
        "rho_on_init",
        "rho_self_max",
        "rho_on_max",
        "rho_self_increment",
        "rho_on_increment",
    ):
        group.add_argument(
            "--" + name.replace("_", "-"), type=float, default=getattr(defaults, name)
        )
    group.add_argument(
        "--adaptive-deterioration-threshold",
        "--adaptive-threshold",
        dest="adaptive_deterioration_threshold",
        type=float,
        default=defaults.deterioration_threshold,
    )
    group.add_argument("--adaptive-eps", type=float, default=defaults.eps)

    predetermined = PredeterminedConfig()
    group.add_argument("--predetermined-schedule", action="store_true")
    for name in (
        "off_init",
        "self_init",
        "on_init",
        "self_increment",
        "on_increment",
        "self_max",
        "on_max",
    ):
        group.add_argument(
            "--predetermined-" + name.replace("_", "-"),
            type=float,
            default=getattr(predetermined, name),
        )
    group.add_argument(
        "--predetermined-update-interval",
        type=int,
        default=predetermined.update_interval,
    )

    for name in DEPRECATED_ADAPTIVE_ARGUMENTS:
        group.add_argument(
            "--" + name.replace("_", "-"), default=argparse.SUPPRESS, help=argparse.SUPPRESS
        )
    return parser


def get_rivad_args(argv=None, default_type="kd"):
    parser = build_base_parser()
    parser = add_rivad_args(parser)
    parser = deepspeed.add_config_arguments(parser)
    if default_type is not None:
        parser.set_defaults(type=default_type)

    args, unknown = parser.parse_known_args(argv)
    assert all("--" not in x for x in unknown), unknown

    if args.type == "sft_cot":
        if args.teacher_model_path is not None or args.teacher_peft_path is not None:
            parser.error("--type sft_cot trains with CE only and must not receive a teacher")
        if args.kd_ratio is not None or args.student_gen:
            parser.error("--type sft_cot does not use --kd-ratio or --student-gen")
        if not 0 < args.max_prompt_length < args.max_length:
            parser.error("Require 0 < --max-prompt-length < --max-length")

    if args.type == "rvd":
        if args.do_train and not args.teacher_model_path:
            parser.error("--type rvd requires --teacher-model-path for training")
        if args.student_gen:
            parser.error("--type rvd uses paired training responses and does not support --student-gen")
        if args.kd_ratio is not None:
            parser.error("--type rvd uses --{ce,mag,gram}-weight instead of --kd-ratio")
        if args.do_train:
            if args.distill_top_k < 1 or (args.logit_weight > 0 and args.distill_top_k < 2):
                parser.error("--distill-top-k must be at least 2 when top-k KL is enabled")
            if not math.isfinite(args.distill_temperature) or args.distill_temperature <= 0:
                parser.error("--distill-temperature must be finite and positive")
            weights = (args.ce_weight, args.mag_weight, args.gram_weight, args.logit_weight)
            if any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) == 0:
                parser.error("RIVAD weights must be finite, nonnegative, and not all zero")
            if not math.isfinite(args.eps) or args.eps <= 0:
                parser.error("--eps must be finite and positive")
        if not 0 < args.max_prompt_length < args.max_length:
            parser.error("Require 0 < --max-prompt-length < --max-length")
        if args.do_train and not 0 < args.t_max_prompt_length < args.t_max_length:
            parser.error("Require 0 < --t-max-prompt-length < --t-max-length")

    return finalize_base_args(args)
