"""RIVAD-specific CLI argument definitions."""

import argparse
import math
import deepspeed

from common.arguments import build_base_parser, finalize_base_args
from .adaptive import AdaptiveConfig, DEPRECATED_ADAPTIVE_ARGUMENTS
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

    # Explicit distillation modes and losses
    group.add_argument(
        "--distill-mode",
        choices=["off_policy", "on_policy", "self_distill"],
        default=None,
    )
    group.add_argument("--disable-lm-loss", action="store_true")

    # Self-distillation privileged context settings
    group.add_argument("--self-distill-context-drop-ratio", type=float, default=0.5)
    group.add_argument("--self-distill-context-fixed-drop-ratio", type=float, default=None)
    group.add_argument("--self-distill-context-max-tokens", type=int, default=1024)
    group.add_argument("--self-distill-eval-seed", type=int, default=1234)
    group.add_argument(
        "--self-distill-context-template",
        default="\n\nAdditional context:\n{context}\n\n",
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
