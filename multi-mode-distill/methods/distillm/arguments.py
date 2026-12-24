"""DistiLLM baseline CLI argument definitions (ICML 2024: jongwooko/distillm)."""

import argparse
import math

import deepspeed

from common.arguments import add_distillm_replay_args, build_base_parser, finalize_base_args
from .loss import DISTILLM_LOSS_TYPES


def add_distillm_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("distillm_loss", "DistiLLM objective configurations")
    group.add_argument(
        "--distillm-loss-type",
        type=str,
        default="srkl",
        choices=list(DISTILLM_LOSS_TYPES),
    )
    group.add_argument("--skew-alpha", type=float, default=0.1)
    group.add_argument("--jsd-lam", type=float, default=0.1)
    return parser


def get_distillm_args(argv=None):
    parser = build_base_parser()
    parser = add_distillm_replay_args(parser)
    parser = add_distillm_args(parser)
    parser = deepspeed.add_config_arguments(parser)
    parser.set_defaults(type="distillm")

    args, unknown = parser.parse_known_args(argv)
    assert all("--" not in x for x in unknown), unknown

    if args.kd_ratio is None:
        args.kd_ratio = 1.0
    if not math.isfinite(args.kd_ratio) or not 0.0 <= args.kd_ratio <= 1.0:
        parser.error("--kd-ratio must be in [0, 1]")
    if not math.isfinite(args.skew_alpha) or not 0.0 <= args.skew_alpha < 1.0:
        parser.error("--skew-alpha must be finite and in [0, 1)")
    if args.distillm_loss_type == "jsd" and (
        not math.isfinite(args.jsd_lam) or not 0.0 < args.jsd_lam < 1.0
    ):
        parser.error("--jsd-lam must be finite and strictly in (0, 1)")
    if not 0 < args.max_prompt_length < args.max_length:
        parser.error("Require 0 < --max-prompt-length < --max-length")
    if args.do_train and not args.teacher_model_path:
        parser.error("DistiLLM training requires --teacher-model-path")

    return finalize_base_args(args)
