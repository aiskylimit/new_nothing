"""DistiLLM divergence losses (ICML 2024: jongwooko/distillm).

Matches the Skewed Forward/Reverse KL formulations from `distillm/losses.py`
with vocabulary alignment, response-token slicing prior to float32 upcasting,
and inf-safe `logaddexp` computation so gradients stay finite under bf16/fp16.
"""

import math

import torch
import torch.nn.functional as F

from common.modeling import align_vocab_logits

DISTILLM_LOSS_TYPES = ("srkl", "sfkl", "fkl", "rkl", "jsd", "tvd")


def _prepare_valid_logits(logits, teacher_logits, no_model_batch):
    """Align vocab dimensions and slice supervised response tokens before float32 upcast."""
    logits, teacher_logits = align_vocab_logits(logits, teacher_logits)
    valid = no_model_batch["label"] != -100
    if not bool(valid.any()):
        return None, None, logits.reshape(-1)[:0].sum().float()
    return logits[valid], teacher_logits[valid], None


def skewed_forward_kl_loss(logits, teacher_logits, no_model_batch, skew_alpha=0.1):
    """True non-negative Skewed Forward KL (DistiLLM Eq. 5): D_KL(p || a*p + (1-a)*q)."""
    s, t, empty = _prepare_valid_logits(logits, teacher_logits, no_model_batch)
    if empty is not None:
        return empty

    inf_mask = torch.isinf(s) | torch.isinf(t)
    log_p = F.log_softmax(t, dim=-1, dtype=torch.float32)
    log_q = F.log_softmax(s, dim=-1, dtype=torch.float32)
    p = F.softmax(t, dim=-1, dtype=torch.float32)

    safe_log_p = torch.where(inf_mask, torch.zeros_like(log_p), log_p)
    safe_log_q = torch.where(inf_mask, torch.zeros_like(log_q), log_q)

    alpha = float(skew_alpha)
    if alpha <= 0.0:
        mixed_logprobs = safe_log_q
    elif alpha >= 1.0:
        mixed_logprobs = safe_log_p
    else:
        mixed_logprobs = torch.logaddexp(
            math.log(alpha) + safe_log_p,
            math.log(1.0 - alpha) + safe_log_q,
        )

    per_token = torch.where(
        inf_mask, torch.zeros_like(log_p), p * (safe_log_p - mixed_logprobs)
    ).sum(dim=-1)
    return per_token.mean()


def skewed_reverse_kl_loss(logits, teacher_logits, no_model_batch, skew_alpha=0.1):
    """True non-negative Skewed Reverse KL (DistiLLM Eq. 6): D_KL(q || (1-a)*p + a*q)."""
    s, t, empty = _prepare_valid_logits(logits, teacher_logits, no_model_batch)
    if empty is not None:
        return empty

    inf_mask = torch.isinf(s) | torch.isinf(t)
    log_p = F.log_softmax(t, dim=-1, dtype=torch.float32)
    log_q = F.log_softmax(s, dim=-1, dtype=torch.float32)
    q = F.softmax(s, dim=-1, dtype=torch.float32)

    safe_log_p = torch.where(inf_mask, torch.zeros_like(log_p), log_p)
    safe_log_q = torch.where(inf_mask, torch.zeros_like(log_q), log_q)

    alpha = float(skew_alpha)
    if alpha <= 0.0:
        mixed_logprobs = safe_log_p
    elif alpha >= 1.0:
        mixed_logprobs = safe_log_q
    else:
        mixed_logprobs = torch.logaddexp(
            math.log(1.0 - alpha) + safe_log_p,
            math.log(alpha) + safe_log_q,
        )

    per_token = torch.where(
        inf_mask, torch.zeros_like(log_q), q * (safe_log_q - mixed_logprobs)
    ).sum(dim=-1)
    return per_token.mean()


def _jsd_loss(logits, teacher_logits, no_model_batch, lam=0.1):
    """Numerically stable Jensen-Shannon divergence matching DistiLLM weighting."""
    lam = float(lam)
    if lam <= 0.0:
        return skewed_forward_kl_loss(logits, teacher_logits, no_model_batch, skew_alpha=0.0)
    if lam >= 1.0:
        return skewed_reverse_kl_loss(logits, teacher_logits, no_model_batch, skew_alpha=0.0)

    s, t, empty = _prepare_valid_logits(logits, teacher_logits, no_model_batch)
    if empty is not None:
        return empty

    inf_mask = torch.isinf(s) | torch.isinf(t)
    log_p = F.log_softmax(t, dim=-1, dtype=torch.float32)
    log_q = F.log_softmax(s, dim=-1, dtype=torch.float32)
    p = F.softmax(t, dim=-1, dtype=torch.float32)
    q = F.softmax(s, dim=-1, dtype=torch.float32)

    safe_log_p = torch.where(inf_mask, torch.zeros_like(log_p), log_p)
    safe_log_q = torch.where(inf_mask, torch.zeros_like(log_q), log_q)
    mixed_logprobs = torch.logaddexp(
        math.log(1.0 - lam) + safe_log_p,
        math.log(lam) + safe_log_q,
    )

    term_s = torch.where(
        inf_mask, torch.zeros_like(log_q), q * (safe_log_q - mixed_logprobs)
    ).sum(dim=-1)
    term_t = torch.where(
        inf_mask, torch.zeros_like(log_p), p * (safe_log_p - mixed_logprobs)
    ).sum(dim=-1)
    return (lam * term_s + (1.0 - lam) * term_t).mean()


def _tvd_loss(logits, teacher_logits, no_model_batch):
    """Total variation distance between teacher and student distributions."""
    s, t, empty = _prepare_valid_logits(logits, teacher_logits, no_model_batch)
    if empty is not None:
        return empty

    inf_mask = torch.isinf(s) | torch.isinf(t)
    p = F.softmax(t, dim=-1, dtype=torch.float32)
    q = F.softmax(s, dim=-1, dtype=torch.float32)
    per_token = 0.5 * torch.where(inf_mask, torch.zeros_like(p), torch.abs(p - q)).sum(dim=-1)
    return per_token.mean()


def distillm_loss(
    logits, teacher_logits, no_model_batch, args=None, loss_type=None, skew_alpha=None, **kwargs
):
    """Dispatch the configured DistiLLM loss objective."""
    del kwargs
    resolved_type = (
        loss_type if loss_type is not None else getattr(args, "distillm_loss_type", "srkl")
    )
    alpha = float(
        skew_alpha if skew_alpha is not None else getattr(args, "skew_alpha", 0.1)
    )

    if resolved_type == "srkl":
        return skewed_reverse_kl_loss(logits, teacher_logits, no_model_batch, skew_alpha=alpha)
    if resolved_type == "sfkl":
        return skewed_forward_kl_loss(logits, teacher_logits, no_model_batch, skew_alpha=alpha)
    if resolved_type == "fkl":
        return skewed_forward_kl_loss(logits, teacher_logits, no_model_batch, skew_alpha=0.0)
    if resolved_type == "rkl":
        return skewed_reverse_kl_loss(logits, teacher_logits, no_model_batch, skew_alpha=0.0)
    if resolved_type == "jsd":
        lam = float(getattr(args, "jsd_lam", 0.1))
        return _jsd_loss(logits, teacher_logits, no_model_batch, lam=lam)
    if resolved_type == "tvd":
        return _tvd_loss(logits, teacher_logits, no_model_batch)
    raise ValueError(
        f"Unsupported distillm_loss_type: {resolved_type!r}; expected one of {DISTILLM_LOSS_TYPES}"
    )
