"""RIVAD-3 CLI argument definitions and validation."""

import argparse
import math

import deepspeed

from common.arguments import build_base_parser, finalize_base_args
from common.checkpoints import checkpoint_milestones
from methods.csd.loss import CSD_MODES
from methods.distillm.loss import DISTILLM_LOSS_TYPES
from methods.rivad.losses import DISTILL_LOSS_TYPES

RIVAD3_DISTILL_LOSS_TYPES = tuple(DISTILL_LOSS_TYPES) + ("pad_opd",)

MODES = ("off_policy", "self_distill", "on_policy")
DEFAULT_ANSWER_HINT_TEMPLATE = (
    "\n\n[Internal reference: the verified final answer is \\boxed{{{answer}}}. "
    "Do not mention this reference; write a complete, step-by-step solution leading to this answer.]\n\n"
)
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


def add_rivad3_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    group = parser.add_argument_group(
        "rivad_3", "RIVAD-3 Information-Theoretic Bridge Decomposition & Soft Mode Mixing"
    )

    group.add_argument(
        "--routing-strategy",
        choices=["bridge", "instance_3regime", "contrastive"],
        default="bridge",
        help=(
            "Adaptive routing strategy: 'bridge' (block-level soft mix), "
            "'instance_3regime' (per-sample Teacher x Student partition), or "
            "'contrastive' (paired SFKL/SRKL: distillm2 baseline or outcome_priv OCPD)"
        ),
    )
    group.add_argument(
        "--contrastive-mode",
        choices=["distillm2", "outcome_priv"],
        default="outcome_priv",
        help="Contrastive pairing mode when --routing-strategy=contrastive",
    )
    group.add_argument(
        "--contrastive-num-rollouts",
        type=int,
        default=4,
        help="Number of vLLM student rollouts K per prompt for outcome_priv (distillm2 always uses 1)",
    )
    group.add_argument(
        "--contrastive-pos-weight",
        type=float,
        default=0.5,
        help="Target weight on positive branch KD loss (1 - weight on negative branch)",
    )
    group.add_argument(
        "--contrastive-base-alpha-1",
        type=float,
        default=0.1,
        help="Base skew coefficient alpha_1 for positive/SFKL branch (DistiLLM-2)",
    )
    group.add_argument(
        "--contrastive-base-alpha-2",
        type=float,
        default=0.1,
        help="Base skew coefficient alpha_2 for negative/SRKL branch (DistiLLM-2)",
    )
    group.add_argument(
        "--contrastive-adaptive-alpha",
        action="store_true",
        default=False,
        help=(
            "Enable DistiLLM-2 sample-wise adaptive skew alpha via geometric-mean target prob gap: "
            "clip(1 - (1 - base_a) * anchor / (delta + 1e-5), 0.01, base_a)"
        ),
    )
    group.add_argument(
        "--contrastive-gradual-beta",
        action="store_true",
        default=False,
        help=(
            "Enable DistiLLM-2 gradual beta schedule: "
            "beta = 1.0 + 0.5 * min(1.0, 2.0 * progress) (normalized pos/neg weights 0.50/0.50 -> 0.25/0.75)"
        ),
    )
    group.add_argument(
        "--contrastive-margin-weight",
        type=float,
        default=0.0,
        help="Weight on SimPO-style length-normalized contrastive margin for Case-1 on-policy pairs",
    )
    group.add_argument(
        "--contrastive-margin-beta",
        type=float,
        default=2.0,
        help="Temperature beta for length-normalized contrastive margin",
    )
    group.add_argument(
        "--contrastive-margin-gamma",
        type=float,
        default=0.5,
        help="Target margin gamma for length-normalized contrastive margin",
    )
    group.add_argument(
        "--instance-student-criterion",
        choices=["pure_on_gated", "verifier_2x2", "teacher_nll", "valid_format", "correct_answer"],
        default="teacher_nll",
        help="Criterion for classifying a student rollout in instance_3regime routing",
    )
    group.add_argument(
        "--instance-teacher-wrong-policy",
        choices=["skip_double_fail", "priv_all", "drop_all"],
        default="skip_double_fail",
        help=(
            "Handling of teacher-wrong examples when --instance-student-criterion=pure_on_gated: "
            "'skip_double_fail' (main: skip teacher_wrong & student_wrong, priv_on_student if student_correct), "
            "'priv_all' (ablation: priv_on_student for all teacher_wrong), "
            "'drop_all' (ablation: filter out all teacher_wrong before rollout and train pure on_policy)"
        ),
    )
    group.add_argument(
        "--instance-trust-kappa",
        type=float,
        default=2.0,
        help="Std multiplier kappa in tau_trust = mu_T + kappa * sigma_T for teacher_nll trust-region screening",
    )
    group.add_argument(
        "--instance-keep-student-rollout",
        action="store_true",
        default=False,
        help="Ablation: keep 100%% student rollouts (disable Off-policy fallback and priv_on_sft)",
    )
    group.add_argument(
        "--instance-allow-priv-sft-fallback",
        action="store_true",
        default=False,
        help="Opt-in legacy fallback to original_response in Regime 3 when student_valid is False (default: 100%% priv_on_student)",
    )
    group.add_argument(
        "--train-longest-k",
        type=int,
        default=0,
        help="Deterministically keep only the K longest training examples by reference response length (0 keeps all)",
    )
    group.add_argument(
        "--instance-no-require-boxed",
        action="store_true",
        default=False,
        help="Do not require a balanced \\boxed{...} answer for student_valid in instance_3regime routing",
    )
    group.add_argument(
        "--instance-priv-context-mode",
        choices=["answer_hint", "sft_steps", "answer_plus_steps"],
        default="answer_hint",
        help="Privileged context format for Regime 3 (teacher wrong) in instance_3regime routing",
    )
    group.add_argument(
        "--instance-answer-hint-template",
        type=str,
        default=DEFAULT_ANSWER_HINT_TEMPLATE,
        help="Template for minimal verified final-answer hint containing {answer}",
    )
    group.add_argument(
        "--instance-disable-privileged",
        action="store_true",
        default=False,
        help="Ablation: skip teacher verification and treat all samples as teacher_correct=True (2-regime On<->Off)",
    )
    group.add_argument(
        "--instance-teacher-verify-workers",
        type=int,
        default=8,
        help="Number of CPU workers for startup teacher-vs-SFT symbolic verification",
    )
    group.add_argument(
        "--instance-verify-timeout",
        type=int,
        default=2,
        help="Per-item timeout in seconds for math_verify symbolic checks in instance_3regime routing",
    )

    # Block scheduler & baseline controls
    group.add_argument(
        "--block-size",
        type=int,
        default=50,
        help="Optimizer steps per block (bridge evaluation + mode mixing every block_size steps)",
    )
    group.add_argument(
        "--warmup-blocks",
        type=int,
        default=1,
        help="Initial off_policy warmup blocks before adaptive bridge scheduling (default: 1 block = 50 steps)",
    )
    group.add_argument(
        "--off-policy-warmup-ratio",
        type=float,
        default=None,
        help="Optional warmup fraction override (if set, overrides --warmup-blocks)",
    )
    group.add_argument(
        "--bridge-dev-size",
        type=int,
        default=128,
        help="Number of fixed dev prompts D_dev used to estimate D_off, D_roll, D_ref_to_T",
    )
    group.add_argument(
        "--bridge-eval-batch-size",
        type=int,
        default=0,
        help="Per-GPU micro-batch size for no-grad bridge evaluation (0 -> eval_batch_size else batch_size)",
    )
    group.add_argument(
        "--bridge-eval-chunk-tokens",
        type=int,
        default=512,
        help="Token chunk size for full-vocab float32 Forward KL evaluation to bound peak VRAM",
    )
    group.add_argument(
        "--bridge-ema",
        type=float,
        default=0.6,
        help="EMA smoothing factor lambda in (0, 1] for w^(b) = (1-lambda)*w^(b-1) + lambda*w_hat^(b)",
    )
    group.add_argument(
        "--bridge-gamma",
        type=float,
        default=3.0,
        help="Exponent gamma > 0 in support weighting w_off = d_off^gamma / (d_off^gamma + d_roll^gamma)",
    )
    group.add_argument(
        "--bridge-eps",
        type=float,
        default=1e-8,
        help="Numerical stability epsilon > 0 for bridge ratios and normalization",
    )
    group.add_argument(
        "--hard-switch",
        action="store_true",
        default=False,
        help="Ablation: select hard argmax mode for the entire block instead of soft interleaved mixing",
    )
    group.add_argument(
        "--disable-bridge-gate",
        action="store_true",
        default=False,
        help="Ablation: fix rho_bridge=0.5 (50/50 split of rollout weight between self_distill and on_policy)",
    )
    group.add_argument(
        "--uniform-mix",
        action="store_true",
        default=False,
        help="Ablation baseline: bypass bridge scheduler and run uniform soft interleaved mixing (1/3, 1/3, 1/3)",
    )
    group.add_argument(
        "--fixed-mode",
        choices=list(MODES),
        default=None,
        help="Optional single-mode ablation bypassing the bridge scheduler",
    )
    group.add_argument(
        "--mode-schedule",
        type=str,
        default=None,
        help=(
            "Optional comma-separated equal-length stage schedule bypassing the bridge scheduler "
            "(e.g. 'off_policy,self_distill,on_policy' or 'off,on,off')"
        ),
    )
    group.add_argument(
        "--random-mode",
        action="store_true",
        default=False,
        help=(
            "Randomly select the next mode uniformly (1/3, 1/3, 1/3) at each block boundary, "
            "bypassing the bridge scheduler"
        ),
    )

    # Training distillation loss (pure KD across all modes)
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
        choices=list(RIVAD3_DISTILL_LOSS_TYPES),
        default="srkl",
        help="Training distillation loss operator for off_policy/on_policy (self_distill uses --self-distill-loss-type)",
    )
    group.add_argument(
        "--self-distill-loss-type",
        choices=list(RIVAD3_DISTILL_LOSS_TYPES),
        default="srkl",
        help="Training distillation loss operator for self_distill mode (default: srkl)",
    )
    group.add_argument("--pad-prefix-margin", type=float, default=1.5)
    group.add_argument("--pad-prefix-beta", type=float, default=10.0)
    group.add_argument("--pad-prefix-min-weight", type=float, default=0.05)
    group.add_argument("--pad-pivotal-eta", type=float, default=1.0)
    group.add_argument("--pad-entropy-quantile", type=float, default=0.75)
    group.add_argument("--pad-entropy-temp", type=float, default=0.5)
    group.add_argument("--pad-entropy-gate", type=str, choices=["onesided", "sigmoid"], default="onesided")
    group.add_argument("--pad-loss-chunk-tokens", type=int, default=512)
    group.add_argument("--pad-disable-prefix-trust", action="store_true", default=False)
    group.add_argument("--pad-prefix-wrong-only", action="store_true", default=False)
    group.add_argument("--pad-disable-pivotal", action="store_true", default=False)
    group.add_argument("--pad-disable-seq-norm", action="store_true", default=False)
    group.add_argument("--pad-disable-adaptive-div", action="store_true", default=False)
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

    group.add_argument(
        "--privileged-source",
        type=str,
        choices=["teacher", "student"],
        default="teacher",
        help=(
            "Source model for privileged hindsight distillation ('self_distill' mode): "
            "'teacher' uses external teacher p_T(.|x,c,y_hat); 'student' uses EMA student reference_model"
        ),
    )
    # Self-distillation privileged context (kept identical to RIVAD-2 for clean A/B comparison)
    group.add_argument(
        "--self-distill-context-drop-ratio",
        type=float,
        default=0.4,
        help="Fraction of context steps dropped uniformly at random across all steps (unless --self-distill-keep-final-step is set)",
    )
    group.add_argument("--self-distill-context-max-tokens", type=int, default=1024)
    group.add_argument("--self-distill-eval-seed", type=int, default=1234)
    group.add_argument(
        "--self-distill-context-template",
        type=str,
        default="\n\n[Hint - Reference reasoning steps for internal guidance only. Do NOT mention this hint and do NOT skip steps; write a complete step-by-step solution]:\n{context}\n\n",
    )
    group.add_argument(
        "--self-distill-ema-tau",
        type=float,
        default=0.1,
        help="EMA update rate tau in [0, 1] for self_distill reference_model at block boundaries (0=frozen initial, 1=hard refresh)",
    )
    group.add_argument(
        "--self-distill-keep-final-step",
        action="store_true",
        default=False,
        help="Legacy ablation: always retain the final step when dropping self_distill context steps",
    )
    group.add_argument(
        "--self-distill-context-source",
        type=str,
        choices=["original_response", "output", "auto"],
        default="original_response",
        help="Field used to split self-distillation context steps ('original_response', 'output', or 'auto')",
    )

    return parser


def validate_rivad3_args(args):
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
        + int(bool(getattr(args, "uniform_mix", False)))
    )
    if active_overrides > 1:
        raise ValueError(
            "Specify at most one of --fixed-mode, --mode-schedule, --random-mode, and --uniform-mix"
        )

    if args.block_size < 1:
        raise ValueError("--block-size must be >= 1")
    if args.warmup_blocks < 0:
        raise ValueError("--warmup-blocks must be >= 0")
    if args.off_policy_warmup_ratio is not None and (
        not math.isfinite(args.off_policy_warmup_ratio)
        or not (0.0 <= args.off_policy_warmup_ratio <= 1.0)
    ):
        raise ValueError("--off-policy-warmup-ratio must be finite and in [0, 1]")

    if args.bridge_dev_size < 1:
        raise ValueError("--bridge-dev-size must be >= 1")
    if args.bridge_eval_batch_size < 0:
        raise ValueError("--bridge-eval-batch-size must be >= 0")
    if args.bridge_eval_chunk_tokens < 0:
        raise ValueError("--bridge-eval-chunk-tokens must be >= 0")
    if not math.isfinite(args.bridge_ema) or not (0.0 < args.bridge_ema <= 1.0):
        raise ValueError("--bridge-ema must be finite and in (0, 1]")
    if not math.isfinite(args.bridge_gamma) or args.bridge_gamma <= 0.0:
        raise ValueError("--bridge-gamma must be finite and > 0")
    if not math.isfinite(args.bridge_eps) or args.bridge_eps <= 0.0:
        raise ValueError("--bridge-eps must be finite and > 0")

    if args.instance_teacher_verify_workers < 1:
        raise ValueError("--instance-teacher-verify-workers must be >= 1")
    if args.instance_verify_timeout < 1:
        raise ValueError("--instance-verify-timeout must be >= 1")
    if not math.isfinite(args.instance_trust_kappa) or args.instance_trust_kappa < 0.0:
        raise ValueError("--instance-trust-kappa must be finite and >= 0")
    if args.train_longest_k < 0:
        raise ValueError("--train-longest-k must be >= 0")
    if "{answer}" not in args.instance_answer_hint_template:
        raise ValueError("--instance-answer-hint-template must include {answer}")
    try:
        args.instance_answer_hint_template.format(answer="0")
    except (KeyError, ValueError) as error:
        raise ValueError("Invalid --instance-answer-hint-template") from error

    if not math.isfinite(args.self_distill_context_drop_ratio) or not (
        0.0 <= args.self_distill_context_drop_ratio <= 1.0
    ):
        raise ValueError("--self-distill-context-drop-ratio must be finite and in [0, 1]")
    if not math.isfinite(args.self_distill_ema_tau) or not (
        0.0 <= args.self_distill_ema_tau <= 1.0
    ):
        raise ValueError("--self-distill-ema-tau must be finite and in [0, 1]")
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
    if args.distill_loss_type not in RIVAD3_DISTILL_LOSS_TYPES:
        raise ValueError(
            f"Unsupported --distill-loss-type {args.distill_loss_type!r}; choose from {RIVAD3_DISTILL_LOSS_TYPES}"
        )
    if args.self_distill_loss_type is not None and args.self_distill_loss_type not in RIVAD3_DISTILL_LOSS_TYPES:
        raise ValueError(
            f"Unsupported --self-distill-loss-type {args.self_distill_loss_type!r}; choose from {RIVAD3_DISTILL_LOSS_TYPES}"
        )

    if not math.isfinite(args.pad_prefix_margin) or args.pad_prefix_margin < 0.0:
        raise ValueError("--pad-prefix-margin must be finite and >= 0")
    if not math.isfinite(args.pad_prefix_beta) or args.pad_prefix_beta <= 0.0:
        raise ValueError("--pad-prefix-beta must be finite and > 0")
    if not math.isfinite(args.pad_prefix_min_weight) or not (0.0 < args.pad_prefix_min_weight <= 1.0):
        raise ValueError("--pad-prefix-min-weight must be finite and in (0, 1]")
    if not math.isfinite(args.pad_pivotal_eta) or args.pad_pivotal_eta < 0.0:
        raise ValueError("--pad-pivotal-eta must be finite and >= 0")
    if not math.isfinite(args.pad_entropy_quantile) or not (0.0 <= args.pad_entropy_quantile <= 1.0):
        raise ValueError("--pad-entropy-quantile must be finite and in [0, 1]")
    if not math.isfinite(args.pad_entropy_temp) or args.pad_entropy_temp <= 0.0:
        raise ValueError("--pad-entropy-temp must be finite and > 0")
    if args.pad_loss_chunk_tokens < 0:
        raise ValueError("--pad-loss-chunk-tokens must be >= 0")

    if args.routing_strategy == "contrastive":
        if args.contrastive_num_rollouts < 1:
            raise ValueError("--contrastive-num-rollouts must be >= 1")
        if not math.isfinite(args.contrastive_pos_weight) or not (0.0 <= args.contrastive_pos_weight <= 1.0):
            raise ValueError("--contrastive-pos-weight must be finite and in [0, 1]")
        if not math.isfinite(args.contrastive_base_alpha_1) or not (0.0 <= args.contrastive_base_alpha_1 < 1.0):
            raise ValueError("--contrastive-base-alpha-1 must be finite and in [0, 1)")
        if not math.isfinite(args.contrastive_base_alpha_2) or not (0.0 <= args.contrastive_base_alpha_2 < 1.0):
            raise ValueError("--contrastive-base-alpha-2 must be finite and in [0, 1)")
        if not math.isfinite(args.contrastive_margin_weight) or args.contrastive_margin_weight < 0.0:
            raise ValueError("--contrastive-margin-weight must be finite and >= 0")
        if not math.isfinite(args.contrastive_margin_beta) or args.contrastive_margin_beta <= 0.0:
            raise ValueError("--contrastive-margin-beta must be finite and > 0")
        if not math.isfinite(args.contrastive_margin_gamma) or args.contrastive_margin_gamma < 0.0:
            raise ValueError("--contrastive-margin-gamma must be finite and >= 0")
        if getattr(args, "do_train", False) and (args.batch_size < 2 or args.batch_size % 2 != 0):
            raise ValueError(
                f"--routing-strategy=contrastive requires even --batch-size >= 2 (got {args.batch_size})"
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
    if active_losses & {"distillm", "sfkl", "srkl", "pad_opd"}:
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
            only_self = all(mode == "self_distill" for mode in args.mode_schedule)
        else:
            only_self = args.fixed_mode == "self_distill"
        needs_teacher = not (only_self and args.privileged_source == "student")
        if needs_teacher and not getattr(args, "teacher_model_path", None):
            raise ValueError(
                "Training requires --teacher-model-path unless --privileged-source student with only self_distill mode active"
            )
        if args.batch_size < 1 or args.gradient_accumulation_steps < 1 or args.log_interval < 1:
            raise ValueError("Batch size, gradient accumulation and log interval must be positive")

    checkpoint_milestones(1, getattr(args, "save_fractions", None))
    if args.eval_interval is None or args.eval_interval <= 0 or args.eval_interval == 1000:
        args.eval_interval = args.block_size if args.block_size >= 10 else 50
    return args


def get_rivad3_args(argv=None, default_type="kd"):
    parser = build_base_parser()
    parser = add_rivad3_args(parser)
    parser = deepspeed.add_config_arguments(parser)
    if default_type is not None:
        parser.set_defaults(type=default_type, kd_ratio=1.0)
    else:
        parser.set_defaults(kd_ratio=1.0)

    args, unknown = parser.parse_known_args(argv)
    assert all("--" not in x for x in unknown), unknown

    args = finalize_base_args(args)
    return validate_rivad3_args(args)
