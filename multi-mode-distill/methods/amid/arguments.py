"""AMiD baseline CLI argument definitions (ICLR 2026: arXiv:2510.15982)."""

import argparse
import math
import deepspeed

from common.arguments import add_distillm_replay_args, build_base_parser, finalize_base_args


def add_amid_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("amid", "AMiD assistant distribution configurations")
    group.add_argument("--amid-div-name", type=str, default="ab", choices=["fkl", "rkl", "ab"])
    group.add_argument("--amid-div-order", type=str, default="pr", choices=["pr", "qr", "rp", "rq"])
    group.add_argument("--amid-alpha", type=float, default=-5.0)
    group.add_argument("--amid-lam", type=float, default=0.1)
    group.add_argument("--amid-ab-alpha", type=float, default=0.2)
    group.add_argument("--amid-ab-beta", type=float, default=0.7)
    return parser


def get_amid_args(argv=None):
    parser = build_base_parser()
    parser = add_distillm_replay_args(parser)
    parser = add_amid_args(parser)
    parser = deepspeed.add_config_arguments(parser)
    parser.set_defaults(type="amid")

    args, unknown = parser.parse_known_args(argv)
    assert all("--" not in x for x in unknown), unknown

    if args.kd_ratio is None:
        args.kd_ratio = 1.0
    if not math.isfinite(args.kd_ratio) or not 0.0 <= args.kd_ratio <= 1.0:
        parser.error("--kd-ratio must be in [0, 1]")
    if not math.isfinite(args.amid_lam) or not 0.0 <= args.amid_lam <= 1.0:
        parser.error("--amid-lam must be in [0, 1]")
    if not math.isfinite(args.amid_alpha) or args.amid_alpha > 1.0:
        parser.error("--amid-alpha must be finite and <= 1.0 (per AMiD paper)")
    if not 0 < args.max_prompt_length < args.max_length:
        parser.error("Require 0 < --max-prompt-length < --max-length")
    if args.do_train and not args.teacher_model_path:
        parser.error("AMiD training requires --teacher-model-path")

    return finalize_base_args(args)
