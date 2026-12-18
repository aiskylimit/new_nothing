"""Validation and response alignment helpers for RIVAD."""

import math

import torch


def validate_mode_args(args):
    from .adaptive import DEPRECATED_ADAPTIVE_ARGUMENTS
    old_flags = [name.replace("_", "-") for name in DEPRECATED_ADAPTIVE_ARGUMENTS
                 if hasattr(args, name)]
    if old_flags:
        raise ValueError("Old adaptive scheduler arguments were removed: " +
                         ", ".join("--" + name for name in old_flags))
    adaptive = getattr(args, "adaptive_on_policy", False)
    predetermined = getattr(args, "predetermined_schedule", False)
    if adaptive and predetermined:
        raise ValueError("Adaptive and predetermined schedules are mutually exclusive")
    if predetermined:
        from .predetermined import PredeterminedConfig
        PredeterminedConfig.from_args(args)
        if (args.student_gen or args.distill_mode not in (None, "off_policy")
                or args.type not in (None, "kd") or not args.do_train):
            raise ValueError("Predetermined scheduling requires --do-train --type kd and no fixed mode")
        if not args.teacher_model_path:
            raise ValueError("Predetermined scheduling requires --teacher-model-path")
    if getattr(args, 'experiment_log_interval', 100) < 1:
        raise ValueError("Experiment log interval must be positive")
    from common.checkpoints import checkpoint_milestones
    checkpoint_milestones(1, getattr(args, 'save_fractions', None))
    adaptive_mode_set = getattr(args, "adaptive_mode_set", "all")
    if adaptive_mode_set != "all" and not adaptive:
        raise ValueError("--adaptive-mode-set requires --dual-adaptive-exposure")
    if adaptive:
        from .adaptive import AdaptiveConfig
        AdaptiveConfig.from_args(args)
        if args.student_gen or args.distill_mode not in (None, "off_policy") or args.type not in (None, "kd"):
            raise ValueError("--adaptive-on-policy requires --type kd and no fixed ON/self mode or --student-gen")
        if not args.teacher_model_path:
            raise ValueError("--adaptive-on-policy requires --teacher-model-path")
        if args.do_train and (not args.eval_interval or args.eval_interval < -1):
            raise ValueError("--adaptive-on-policy requires positive --eval-interval (or -1 for each epoch)")
        if not getattr(args, "do_train", False):
            raise ValueError("Adaptive exposure requires --do-train")
    legacy_type = args.type or "kd"
    if "adaptive" in legacy_type or "mixed" in legacy_type:
        raise ValueError("Use --distill-mode; "
                         "adaptive/mixed routing is not supported by finetune_v2")
    if legacy_type not in ("kd", "lm", "off_policy", "on_policy", "self_distill"):
        raise ValueError(f"Unsupported --type {legacy_type!r} for RIVAD")
    if args.student_gen:
        if args.distill_mode not in (None, "on_policy"):
            raise ValueError("--student-gen conflicts with --distill-mode")
        args.distill_mode = "on_policy"
    args.distill_mode = args.distill_mode or (
        legacy_type if legacy_type in ("on_policy", "self_distill") else "off_policy"
    )
    if args.kd_ratio is None:
        args.kd_ratio = 1.0
    if not math.isfinite(args.kd_ratio) or not 0 <= args.kd_ratio <= 1:
        raise ValueError("--kd-ratio must be in [0, 1]")
    args.distill_top_k = getattr(args, "distill_top_k", 50)
    if args.distill_top_k < 2:
        raise ValueError("--distill-top-k must be at least 2")
    args.distill_temperature = getattr(args, "distill_temperature", 2.0)
    if not math.isfinite(args.distill_temperature) or args.distill_temperature <= 0:
        raise ValueError("--distill-temperature must be finite and positive")
    uses_generation = args.distill_mode == "on_policy"
    if args.do_train and not args.teacher_model_path and legacy_type != "lm" and args.distill_mode != "self_distill":
        raise ValueError("Distillation requires --teacher-model-path")
    if legacy_type == "lm" and (uses_generation or args.distill_mode == "self_distill" or args.disable_lm_loss):
        raise ValueError("--type lm requires canonical LM supervision")
    if not 0 < args.max_prompt_length < args.max_length:
        raise ValueError("Require 0 < --max-prompt-length < --max-length")
    if (args.distill_mode == "self_distill" or adaptive or predetermined) and not 0 < args.t_max_prompt_length < args.t_max_length:
        raise ValueError("Require 0 < --t-max-prompt-length < --t-max-length")
    if (args.distill_mode == "self_distill" or adaptive or predetermined) and args.t_max_length < args.max_length:
        raise ValueError("Self-distillation reference length must fit the full student response")
    if not 0 <= args.self_distill_context_drop_ratio <= 1 or not math.isfinite(args.self_distill_context_drop_ratio):
        raise ValueError("--self-distill-context-drop-ratio must be finite and in [0, 1]")
    args.self_distill_context_fixed_drop_ratio = getattr(
        args, "self_distill_context_fixed_drop_ratio", None)
    fixed_drop_ratio = args.self_distill_context_fixed_drop_ratio
    if (fixed_drop_ratio is not None
            and (not math.isfinite(fixed_drop_ratio)
                 or not 0 <= fixed_drop_ratio <= 1)):
        raise ValueError(
            "--self-distill-context-fixed-drop-ratio must be finite and in [0, 1]")
    if args.self_distill_context_max_tokens < 0:
        raise ValueError("--self-distill-context-max-tokens must be nonnegative")
    if "{context}" not in args.self_distill_context_template:
        raise ValueError("--self-distill-context-template must include {context}")
    try:
        args.self_distill_context_template.format(context="")
    except (KeyError, ValueError) as error:
        raise ValueError("Invalid --self-distill-context-template") from error
    if args.do_train and (args.batch_size < 1 or args.gradient_accumulation_steps < 1 or args.log_interval < 1):
        raise ValueError("Batch size, gradient accumulation and log interval must be positive")


from common.modeling import require_shared_vocabulary


def align_response_logits(student_logits, student_labels, teacher_logits, teacher_labels):
    """[B,Ls,V], [B,Ls], [B,Lt,V], [B,Lt] -> [N,V], [N,V], [N].

    Labels already contain next-token targets. Compare prediction positions by
    response index, including EOS. Reject mismatches rather than silently crop.
    """
    if student_logits.ndim != 3 or teacher_logits.ndim != 3:
        raise ValueError("Expected student/teacher logits [B, L, V]")
    if student_logits.shape[:2] != student_labels.shape or teacher_logits.shape[:2] != teacher_labels.shape:
        raise ValueError("Logit sequence dimensions must match labels")
    if (student_logits.shape[0] != teacher_logits.shape[0]):
        raise ValueError("Batch size must match")
    sm, tm = student_labels != -100, teacher_labels != -100
    if not torch.equal(sm.sum(-1), tm.sum(-1)):
        raise ValueError("Student/teacher response lengths differ")
    if not torch.equal(student_labels[sm], teacher_labels[tm]):
        raise ValueError("Student/teacher response token IDs differ")
    return student_logits[sm], teacher_logits[tm], student_labels[sm]
