"""RIVAD-2 CLI argument definitions and validation."""

import argparse
import math

import deepspeed

from common.arguments import build_base_parser, finalize_base_args
from common.checkpoints import checkpoint_milestones
from methods.csd.loss import CSD_MODES
from methods.distillm.loss import DISTILLM_LOSS_TYPES
from methods.rivad.losses import DISTILL_LOSS_TYPES

MODES = ("off_policy", "self_distill", "on_policy")
MODE_ALIASES = {
    "off": "off_policy",
    "off_policy": "off_policy",
    "self": "self_distill",
    "self_distill": "self_distill",
    "on": "on_policy",
    "on_policy": "on_policy",
}


def parse_mode_schedule(value) -> tuple[str, ...] | None:
    """Parse a comma-separated stage schedule (e.g. 'off_policy,self_distill,on_policy')."""
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        raw_items = stripped.split(",")
    else:
        raw_items = list(value)
        if not raw_items:
            return None

    parsed: list[str] = []
    for item in raw_items:
        token = str(item).strip()
        if not token:
            raise ValueError(f"Empty stage entry in --mode-schedule {value!r}")
        if token not in MODE_ALIASES:
            raise ValueError(
                f"Unsupported mode {token!r} in --mode-schedule {value!r}; "
                f"choose from {sorted(MODE_ALIASES)}"
            )
        parsed.append(MODE_ALIASES[token])
    return tuple(parsed)


def add_rivad2_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    group = parser.add_argument_group(
        "rivad_2", "RIVAD-2 Canonical-CE Online Influence Short-Block Distillation"
    )

    # Short-block online influence scheduler
    group.add_argument(
        "--block-size",
        type=int,
        default=50,
        help="Optimizer steps per short block (influence probe + mode decision every block_size steps)",
    )
    group.add_argument(
        "--warmup-blocks",
        type=int,
        default=4,
        help="Initial off_policy warmup blocks to initialize Adam second moment v_hat (default: 4 blocks = 200 steps)",
    )
    group.add_argument(
        "--off-policy-warmup-ratio",
        type=float,
        default=None,
        help="Optional warmup fraction override (if set, overrides --warmup-blocks)",
    )
    group.add_argument(
        "--influence-probe-size",
        type=int,
        default=32,
        help="Number of shared training prompts X_probe used to probe all 3 modes",
    )
    group.add_argument(
        "--influence-val-canon-size",
        type=int,
        default=64,
        help="Number of dev canonical samples (x, y+) used for canonical CE validation L_val^ce",
    )
    group.add_argument(
        "--influence-val-roll-size",
        type=int,
        default=32,
        help="Deprecated/unused legacy flag kept for CLI compatibility (dev validation uses canonical CE only)",
    )
    group.add_argument(
        "--influence-val-roll-refresh-blocks",
        type=int,
        default=1,
        help="Deprecated/unused legacy flag kept for CLI compatibility (dev validation uses canonical CE only)",
    )
    group.add_argument(
        "--influence-probe-batch-size",
        type=int,
        default=0,
        help="Per-GPU micro-batch size during probe autograd.grad (0 -> min(batch_size, 2))",
    )
    group.add_argument(
        "--probe-skew-alpha",
        type=float,
        default=0.1,
        help="Deprecated/unused legacy flag kept for CLI compatibility (all 3 mode probes use fkl; dev validation uses ce)",
    )
    group.add_argument(
        "--influence-adam-beta2",
        type=float,
        default=0.999,
        help="AdamW beta2 used by SecondMomentTracker to reconstruct v_hat",
    )
    group.add_argument(
        "--influence-adam-eps",
        type=float,
        default=1e-8,
        help="AdamW epsilon in P_t = diag(1 / (sqrt(v_hat) + eps))",
    )
    group.add_argument(
        "--fixed-mode",
        choices=list(MODES),
        default=None,
        help="Optional single-mode ablation bypassing the influence scheduler",
    )
    group.add_argument(
        "--mode-schedule",
        type=str,
        default=None,
        help=(
            "Optional comma-separated equal-length stage schedule bypassing the influence scheduler "
            "(e.g. 'off_policy,self_distill,on_policy' or 'off,on,off')"
        ),
    )
    group.add_argument(
        "--random-mode",
        action="store_true",
        default=False,
        help=(
            "Randomly select the next mode uniformly (1/3, 1/3, 1/3) at each block boundary, "
            "bypassing the influence scheduler"
        ),
    )

    # Training distillation loss (pure KD across all modes; independent of probe SRKL)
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
        default="srkl",
        help="Training distillation loss operator for off_policy/on_policy (self_distill uses --self-distill-loss-type, default fkl)",
    )
    group.add_argument(
        "--self-distill-loss-type",
        choices=list(DISTILL_LOSS_TYPES),
        default="fkl",
        help="Training distillation loss operator for self_distill mode (default: fkl, full-vocab Forward KL)",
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

    # Self-distillation privileged context (kept identical to RIVAD for clean A/B comparison)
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

    return parser


def validate_rivad2_args(args):
    if getattr(args, "load", None):
        raise ValueError(
            "--load is unavailable without training-state checkpoints; "
            "start a new run with --model-path or --peft-path"
        )

    # Pure KD across all modes.
    args.kd_ratio = 1.0

    args.mode_schedule = parse_mode_schedule(getattr(args, "mode_schedule", None))
    active_overrides = (
        int(args.fixed_mode is not None)
        + int(args.mode_schedule is not None)
        + int(bool(getattr(args, "random_mode", False)))
    )
    if active_overrides > 1:
        raise ValueError("Specify at most one of --fixed-mode, --mode-schedule, and --random-mode")

    if args.block_size < 1:
        raise ValueError("--block-size must be >= 1")
    if args.warmup_blocks < 0:
        raise ValueError("--warmup-blocks must be >= 0")
    if args.off_policy_warmup_ratio is not None and (
        not math.isfinite(args.off_policy_warmup_ratio)
        or not (0.0 <= args.off_policy_warmup_ratio <= 1.0)
    ):
        raise ValueError("--off-policy-warmup-ratio must be finite and in [0, 1]")

    if args.influence_probe_size < 1:
        raise ValueError("--influence-probe-size must be >= 1")
    if args.influence_val_canon_size < 1:
        raise ValueError("--influence-val-canon-size must be >= 1")
    if args.influence_val_roll_size < 1:
        raise ValueError("--influence-val-roll-size must be >= 1")
    if args.influence_val_roll_refresh_blocks < 1:
        raise ValueError("--influence-val-roll-refresh-blocks must be >= 1")
    if args.influence_probe_batch_size < 0:
        raise ValueError("--influence-probe-batch-size must be >= 0")
    if not math.isfinite(args.probe_skew_alpha) or not (0.0 <= args.probe_skew_alpha < 1.0):
        raise ValueError("--probe-skew-alpha must be finite and in [0, 1)")
    if not math.isfinite(args.influence_adam_beta2) or not (0.0 < args.influence_adam_beta2 < 1.0):
        raise ValueError("--influence-adam-beta2 must be finite and in (0, 1)")
    if not math.isfinite(args.influence_adam_eps) or args.influence_adam_eps <= 0.0:
        raise ValueError("--influence-adam-eps must be finite and > 0")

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

    if not (0 < args.max_prompt_length < args.max_length):
        raise ValueError("Require 0 < --max-prompt-length < --max-length")
    if not (0 < args.t_max_prompt_length < args.t_max_length):
        raise ValueError("Require 0 < --t-max-prompt-length < --t-max-length")
    if args.t_max_length < args.max_length:
        raise ValueError("Reference/teacher max length must fit the full student response")

    if getattr(args, "do_train", False):
        if args.mode_schedule is not None:
            needs_teacher = any(mode != "self_distill" for mode in args.mode_schedule)
        else:
            needs_teacher = args.fixed_mode != "self_distill"
        if needs_teacher and not getattr(args, "teacher_model_path", None):
            raise ValueError(
                "Training requires --teacher-model-path unless only self_distill mode is active"
            )
        if args.batch_size < 1 or args.gradient_accumulation_steps < 1 or args.log_interval < 1:
            raise ValueError("Batch size, gradient accumulation and log interval must be positive")

    checkpoint_milestones(1, getattr(args, "save_fractions", None))
    args.eval_interval = args.block_size
    return args


def get_rivad2_args(argv=None, default_type="kd"):
    parser = build_base_parser()
    parser = add_rivad2_args(parser)
    parser = deepspeed.add_config_arguments(parser)
    if default_type is not None:
        parser.set_defaults(type=default_type, kd_ratio=1.0)
    else:
        parser.set_defaults(kd_ratio=1.0)

    args, unknown = parser.parse_known_args(argv)
    assert all("--" not in x for x in unknown), unknown

    args = finalize_base_args(args)
    return validate_rivad2_args(args)
