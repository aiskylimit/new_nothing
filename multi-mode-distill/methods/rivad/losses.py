"""Selectable distillation losses and adaptive discrepancies for RIVAD."""

import torch
import torch.nn.functional as F

from common.losses import reverse_kl
from common.modeling import align_vocab_logits
from methods.amid.loss import amid_loss
from methods.csd.loss import _resolve_weights as _resolve_csd_weights, csd_loss
from methods.distillm.loss import (
    distillm_loss,
    skewed_forward_kl_loss,
    skewed_reverse_kl_loss,
)

DISTILL_LOSS_TYPES = ("topk_fkl", "amid", "csd", "distillm", "sfkl", "srkl", "fkl", "rkl", "jsd")


def _teacher_topk_logits(args, teacher_logits, student_logits):
    """Gather each model's logits at the teacher's top-k token IDs per position."""
    vocab_size = min(student_logits.shape[-1], teacher_logits.shape[-1])
    top_k = getattr(args, "distill_top_k", 50)
    if top_k < 2 or vocab_size < 2:
        raise ValueError("Top-k distillation requires at least two shared vocabulary tokens")
    teacher_logits, token_ids = teacher_logits[..., :vocab_size].topk(
        min(top_k, vocab_size), dim=-1
    )
    student_logits = student_logits[..., :vocab_size].gather(-1, token_ids)
    return teacher_logits, student_logits


def _topk_forward_kl(args, teacher_logits, student_logits, mask=None):
    """Forward KL on teacher-selected top-k logits with temperature scaling (Eq. 2)."""
    teacher_topk, student_topk = _teacher_topk_logits(args, teacher_logits, student_logits)
    temperature = getattr(args, "distill_temperature", 2.0)
    teacher_logprobs = F.log_softmax(teacher_topk.float() / temperature, dim=-1)
    student_logprobs = F.log_softmax(student_topk.float() / temperature, dim=-1)
    per_token_kl = (teacher_logprobs.exp() * (teacher_logprobs - student_logprobs)).sum(-1)
    if mask is None:
        kl = per_token_kl.mean()
    else:
        kl = (per_token_kl * mask).sum() / mask.sum().clamp_min(1)
    return kl * (temperature ** 2)


def _full_forward_kl(student_logits, teacher_logits, no_model_batch):
    """Non-negative full-vocabulary forward KL D_KL(teacher || student) in float32."""
    student_logits, teacher_logits = align_vocab_logits(student_logits, teacher_logits)
    inf_mask = torch.isinf(student_logits) | torch.isinf(teacher_logits)
    teacher_logprobs = F.log_softmax(teacher_logits, dim=-1, dtype=torch.float32)
    student_logprobs = F.log_softmax(student_logits, dim=-1, dtype=torch.float32)
    teacher_probs = F.softmax(teacher_logits, dim=-1, dtype=torch.float32)
    per_token = torch.masked_fill(
        teacher_probs * (teacher_logprobs - student_logprobs), inf_mask, 0.0
    ).sum(-1)
    mask = (no_model_batch["label"] != -100).float()
    return (per_token * mask).sum() / mask.sum().clamp_min(1.0)


def _full_reverse_kl(student_logits, teacher_logits, no_model_batch):
    """Full-vocabulary reverse KL D_KL(student || teacher) with vocab alignment."""
    student_logits, teacher_logits = align_vocab_logits(student_logits, teacher_logits)
    return reverse_kl(student_logits, teacher_logits, no_model_batch)


def _full_jsd(student_logits, teacher_logits, no_model_batch, lam=0.5):
    """Numerically stable full-vocabulary Jensen-Shannon divergence in float32."""
    student_logits, teacher_logits = align_vocab_logits(student_logits, teacher_logits)
    inf_mask = torch.isinf(student_logits) | torch.isinf(teacher_logits)
    teacher_probs = F.softmax(teacher_logits, dim=-1, dtype=torch.float32)
    student_probs = F.softmax(student_logits, dim=-1, dtype=torch.float32)
    mixed_probs = ((1.0 - lam) * teacher_probs + lam * student_probs).clamp_min(1e-12)

    teacher_logprobs = F.log_softmax(teacher_logits, dim=-1, dtype=torch.float32)
    student_logprobs = F.log_softmax(student_logits, dim=-1, dtype=torch.float32)
    mixed_logprobs = torch.log(mixed_probs)

    term_s = torch.masked_fill(
        student_probs * (student_logprobs - mixed_logprobs), inf_mask, 0.0
    ).sum(-1)
    term_t = torch.masked_fill(
        teacher_probs * (teacher_logprobs - mixed_logprobs), inf_mask, 0.0
    ).sum(-1)
    per_token = lam * term_s + (1.0 - lam) * term_t
    mask = (no_model_batch["label"] != -100).float()
    return (per_token * mask).sum() / mask.sum().clamp_min(1.0)


def _csd_discrepancy(student_logits, teacher_logits, no_model_batch, args=None, mode=None, epoch=0):
    """Non-negative centered logit squared discrepancy matching CSD weight modes.

    `csd_loss` is a linear surrogate whose scalar value can be negative, so the
    adaptive scheduler evaluates this squared discrepancy instead.
    """
    resolved_mode = mode if mode is not None else getattr(args, "csd_mode", "TS")
    total_epochs = getattr(args, "epochs", 1) if args is not None else 1

    student_logits, teacher_logits = align_vocab_logits(student_logits, teacher_logits)
    token_mask = no_model_batch["label"] != -100
    if not bool(token_mask.any()):
        return student_logits.reshape(-1)[:0].sum()

    s = student_logits[token_mask]
    t = teacher_logits[token_mask]
    inf_mask = torch.isinf(s) | torch.isinf(t)
    valid_mask = ~inf_mask

    s_f32 = s.float()
    t_f32 = t.float()
    student_probs = F.softmax(s_f32, dim=-1).masked_fill(inf_mask, 0.0).detach()
    teacher_probs = F.softmax(t_f32, dim=-1).masked_fill(inf_mask, 0.0).detach()
    student_probs = student_probs / student_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    teacher_probs = teacher_probs / teacher_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    w1, w2 = _resolve_csd_weights(
        resolved_mode, student_probs, teacher_probs, valid_mask, epoch=epoch, total_epochs=total_epochs
    )
    diff = torch.where(valid_mask, s_f32 - t_f32, torch.zeros_like(s_f32))
    centered_w2 = diff - torch.sum(w2 * diff, dim=-1, keepdim=True)
    if resolved_mode in ("SS", "TT"):
        per_token = 0.5 * torch.sum(w1 * centered_w2.square(), dim=-1)
    else:
        centered_w1 = diff - torch.sum(w1 * diff, dim=-1, keepdim=True)
        per_token = 0.25 * (
            torch.sum(w1 * centered_w2.square(), dim=-1)
            + torch.sum(w2 * centered_w1.square(), dim=-1)
        )
    return per_token.mean()


def resolve_loss_type(args, mode=None):
    """Return the configured distillation loss type for the active routing mode."""
    if mode == "self_distill":
        override = getattr(args, "self_distill_loss_type", None)
        if override is not None:
            return override
    return getattr(args, "distill_loss_type", "topk_fkl")


def get_distil_loss(args, teacher_logits, no_model_batch, logits, mode=None, epoch=0):
    """Compute the configured distillation loss over supervised response positions."""
    mask = no_model_batch["label"] != -100
    if not mask.any():
        return logits.reshape(-1)[:0].sum()
    loss_type = resolve_loss_type(args, mode=mode)
    if loss_type == "topk_fkl":
        return _topk_forward_kl(args, teacher_logits, logits, mask=mask.float())
    if loss_type == "amid":
        return amid_loss(logits, teacher_logits, no_model_batch, args)
    if loss_type == "csd":
        return csd_loss(logits, teacher_logits, no_model_batch, args=args, epoch=epoch)
    if loss_type == "distillm":
        return distillm_loss(logits, teacher_logits, no_model_batch, args=args)
    if loss_type == "sfkl":
        return skewed_forward_kl_loss(
            logits, teacher_logits, no_model_batch, skew_alpha=float(getattr(args, "skew_alpha", 0.1))
        )
    if loss_type == "srkl":
        return skewed_reverse_kl_loss(
            logits, teacher_logits, no_model_batch, skew_alpha=float(getattr(args, "skew_alpha", 0.1))
        )
    if loss_type == "fkl":
        return _full_forward_kl(logits, teacher_logits, no_model_batch)
    if loss_type == "rkl":
        return _full_reverse_kl(logits, teacher_logits, no_model_batch)
    if loss_type == "jsd":
        return _full_jsd(logits, teacher_logits, no_model_batch, lam=float(getattr(args, "jsd_lam", 0.5)))
    raise ValueError(f"Unsupported --distill-loss-type {loss_type!r}; choose from {DISTILL_LOSS_TYPES}")


def get_adaptive_discrepancy(args, teacher_logits, labels, student_logits, mode=None, epoch=0):
    """Measure non-negative teacher/student discrepancy on selected response positions."""
    loss_type = resolve_loss_type(args, mode=mode)
    if loss_type == "topk_fkl":
        return _topk_forward_kl(args, teacher_logits, student_logits).clamp_min(0)

    def _one(t_logits, s_logits, lab):
        if loss_type == "csd":
            return _csd_discrepancy(
                s_logits, t_logits, {"label": lab}, args=args, epoch=epoch
            ).clamp_min(0)
        return get_distil_loss(
            args, t_logits, {"label": lab}, s_logits, mode=mode, epoch=epoch
        ).clamp_min(0)

    # Full-vocab losses create many float32 [tokens, vocab] temporaries; evaluate in
    # token chunks (token-weighted mean) to bound peak memory. Eval is no-grad.
    chunk = int(getattr(args, "adaptive_eval_chunk_tokens", 512))
    n = student_logits.shape[0]
    if chunk <= 0 or n <= chunk or student_logits.dim() != 2:
        return _one(teacher_logits, student_logits, labels)
    total = None
    count = 0
    for i in range(0, n, chunk):
        lab = labels[i:i + chunk]
        c = int((lab != -100).sum())
        if c == 0:
            continue
        val = _one(teacher_logits[i:i + chunk], student_logits[i:i + chunk], lab).float() * c
        total = val if total is None else total + val
        count += c
    if total is None:
        return student_logits.reshape(-1)[:0].sum().float()
    return total / count


def align_response_logits(student_logits, student_labels, teacher_logits, teacher_labels):
    """[B,Ls,V], [B,Ls], [B,Lt,V], [B,Lt] -> [N,V], [N,V], [N].

    Labels already contain next-token targets. Compare prediction positions by
    response index, including EOS. Reject mismatches rather than silently crop.
    """
    if student_logits.ndim != 3 or teacher_logits.ndim != 3:
        raise ValueError("Expected student/teacher logits [B, L, V]")
    if student_logits.shape[:2] != student_labels.shape or teacher_logits.shape[:2] != teacher_labels.shape:
        raise ValueError("Logit sequence dimensions must match labels")
    if student_logits.shape[0] != teacher_logits.shape[0]:
        raise ValueError("Batch size must match")
    sm, tm = student_labels != -100, teacher_labels != -100
    if not torch.equal(sm.sum(-1), tm.sum(-1)):
        raise ValueError("Student/teacher response lengths differ")
    if not torch.equal(student_labels[sm], teacher_labels[tm]):
        raise ValueError("Student/teacher response token IDs differ")
    return student_logits[sm], teacher_logits[tm], student_labels[sm]
