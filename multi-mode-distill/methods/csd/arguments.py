"""CSD baseline CLI argument definitions (ICLR 2026: aailab-kaist/CSD)."""

import argparse
import math
import deepspeed

from common.arguments import add_distillm_replay_args, build_base_parser, finalize_base_args
from .loss import CSD_MODES


def add_csd_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("csd", "Concrete Score Distillation configurations")
    group.add_argument("--csd-mode", type=str, default="TS", choices=list(CSD_MODES))
    return parser


def get_csd_args(argv=None):
    parser = build_base_parser()
    parser = add_distillm_replay_args(parser)
    parser = add_csd_args(parser)
    parser = deepspeed.add_config_arguments(parser)
    parser.set_defaults(type="csd")

    args, unknown = parser.parse_known_args(argv)
    assert all("--" not in x for x in unknown), unknown

    if args.kd_ratio is None:
        args.kd_ratio = 1.0
    if not math.isfinite(args.kd_ratio) or not 0.0 <= args.kd_ratio <= 1.0:
        parser.error("--kd-ratio must be in [0, 1]")
    if not 0 < args.max_prompt_length < args.max_length:
        parser.error("Require 0 < --max-prompt-length < --max-length")
    if args.do_train and not args.teacher_model_path:
        parser.error("CSD training requires --teacher-model-path")

    return finalize_base_args(args)
