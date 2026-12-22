"""RIVAD-specific CLI argument definitions."""

import argparse
import math
import deepspeed

from common.arguments import build_base_parser, finalize_base_args
from methods.csd.loss import CSD_MODES
from .adaptive import AdaptiveConfig, AdaptiveScheduler, DEPRECATED_ADAPTIVE_ARGUMENTS
from .losses import DISTILL_LOSS_TYPES
from .predetermined import PredeterminedConfig


def add_rivad_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("rivad", "RIVAD adaptive multi-mode reasoning distillation")

    # Experiment tracking
    group.add_argument(
        "--track-experiment",
        action="store_true",
        help="Write distributed exposure/token/timing statistics",
    )
    group.add_argument("--experiment-log-interval", type=int, default=100)

    # Periodic bulk rollout pool for ON-policy distillation
    group.add_argument(
        "--on-policy-replay",
        action="store_true",
        help="Enable periodic bulk rollout pool for ON-policy distillation",
    )
    group.add_argument(
        "--on-policy-pool-size",
        type=int,
        default=128,
        help="Single-use trajectories generated per rank per bulk refill",
    )
    group.add_argument(
        "--on-policy-pool-max-age",
        type=int,
        default=50,
        help="Flush and refill pool when older than this many optimizer steps (0 = disable age limit)",
    )
    group.add_argument(
        "--on-policy-pool-flush-on-eval",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Flush rollout pool at each eval_interval when reference_model refreshes",
    )
    group.add_argument(
        "--on-policy-start-epoch",
        type=int,
        default=0,
        help="0-indexed epoch before which on_policy routing and dev generation are disabled",
    )

    # Epoch-start verified buffer settings (used by methods/rivad/finetune_v2.py)
    group.add_argument(
        "--epoch-buffer-ratio",
        type=float,
        default=0.25,
        help="Fraction of base train dataset prompts generated at the start of each epoch >= --epoch-buffer-start-epoch in finetune_v2.py",
    )
    group.add_argument(
        "--epoch-buffer-start-epoch",
        type=int,
        default=1,
        help="0-indexed epoch at which epoch-start buffer generation begins in finetune_v2.py (default: 1 = Epoch 2)",
    )
    group.add_argument(
        "--epoch-buffer-verify-timeout",
        type=int,
        default=2,
        help="Per-sample timeout in seconds for math_verify verification in finetune_v2.py",
    )
    group.add_argument(
        "--epoch-buffer-max-samples",
        type=int,
        default=0,
        help="Optional cap on verified buffer samples merged per epoch (0 = no cap)",
    )
    group.add_argument(
        "--epoch-buffer-keep-unverified",
        action="store_true",
        help="Skip verification filter and merge all epoch-generated trajectories (for ablation)",
    )
    group.add_argument(
        "--epoch-buffer-lm-loss",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include verified epoch-buffer samples in LM loss when kd_ratio < 1",
    )

    # Step segmentation and top-k forward KL distillation
    group.add_argument(
        "--step-separator",
        type=str,
        default="\n",
        help="Step joiner and fallback separator when `Step <N>` headers are absent; defaults to newline",
    )
    group.add_argument(
        "--distill-top-k",
        type=int,
        default=50,
        help="Teacher top-k vocabulary candidates per response position for distillation",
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
        help="Distillation loss operator (default: topk_fkl to preserve original RIVAD behavior)",
    )
    group.add_argument(
        "--self-distill-loss-type",
        choices=list(DISTILL_LOSS_TYPES),
        default=None,
        help="Optional override loss operator for self_distill mode (defaults to --distill-loss-type)",
    )
    group.add_argument("--amid-div-name", type=str, default="ab", choices=["fkl", "rkl", "ab"])
    group.add_argument("--amid-div-order", type=str, default="pr", choices=["pr", "qr", "rp", "rq"])
    group.add_argument("--amid-alpha", type=float, default=-5.0)
    group.add_argument("--amid-lam", type=float, default=0.1)
    group.add_argument("--amid-ab-alpha", type=float, default=0.2)
    group.add_argument("--amid-ab-beta", type=float, default=0.7)
    group.add_argument("--csd-mode", type=str, default="TS", choices=list(CSD_MODES))
    group.add_argument("--jsd-lam", type=float, default=0.5)

    # Explicit distillation modes and losses
    group.add_argument(
        "--distill-mode",
        choices=["off_policy", "on_policy", "self_distill"],
        default=None,
    )
    group.add_argument("--disable-lm-loss", action="store_true")

    # Self-distillation privileged context settings
    group.add_argument(
        "--self-distill-context-drop-ratio",
        type=float,
        default=0.5,
        help="Fixed per-step drop probability for self-distillation context",
    )
    group.add_argument("--self-distill-context-fixed-drop-ratio", type=float, default=None)
    group.add_argument("--self-distill-context-max-tokens", type=int, default=1024)
    group.add_argument("--self-distill-eval-seed", type=int, default=1234)
    group.add_argument(
        "--self-distill-context-template",
        default="\n\nAdditional context:\n{context}\n\n",
    )
    group.add_argument(
        "--self-distill-mask-kept-steps",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mask out self-distill KD loss on steps kept in the reference prompt to prevent copy-leakage",
    )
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
    group.add_argument(
        "--adaptive-scheduler-type",
        choices=list(AdaptiveScheduler.SCHEDULER_TYPES),
        default="legacy",
        help="Adaptive routing rule: legacy (monotonic one-way) or teacher_anchored (symmetric 3-branch using eval_off_loss, 0 new hyperparams)",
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
        "--adaptive-improvement-threshold",
        "--adaptive-threshold",
        "--adaptive-deterioration-threshold",
        dest="adaptive_improvement_threshold",
        type=float,
        default=defaults.improvement_threshold,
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

    return finalize_base_args(args)
