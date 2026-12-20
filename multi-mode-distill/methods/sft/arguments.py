"""SFT baseline CLI argument definitions."""

import deepspeed

from common.arguments import build_base_parser, finalize_base_args


def get_sft_args(argv=None):
    parser = build_base_parser()
    parser = deepspeed.add_config_arguments(parser)
    parser.set_defaults(type="sft")

    args, unknown = parser.parse_known_args(argv)
    assert all("--" not in x for x in unknown), unknown

    if not 0 < args.max_prompt_length < args.max_length:
        parser.error("Require 0 < --max-prompt-length < --max-length")
    if args.teacher_model_path:
        parser.error("SFT training does not use --teacher-model-path")

    args.kd_ratio = 0.0
    args.student_gen = False
    return finalize_base_args(args)
