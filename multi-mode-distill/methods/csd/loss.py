import torch
import torch.nn.functional as F

from common.modeling import align_vocab_logits

CSD_MODES = ("SS", "TS", "US", "TT", "TS2SS", "SS2TS")


def _resolve_weights(mode: str, student_probs, teacher_probs, valid_mask, epoch: int, total_epochs: int):
    if mode == "SS":
        return student_probs, student_probs
    if mode == "TS":
        return teacher_probs, student_probs
    if mode == "TT":
        return teacher_probs, teacher_probs
    if mode == "US":
        valid_counts = valid_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        uniform_probs = valid_mask.float() / valid_counts
        return uniform_probs, student_probs
    if mode in ("TS2SS", "SS2TS"):
        denom = max(1, (total_epochs or 1) - 1)
        progress = min(1.0, max(0.0, float(epoch) / float(denom)))
        if mode == "TS2SS":
            w1 = (1.0 - progress) * teacher_probs + progress * student_probs
        else:
            w1 = (1.0 - progress) * student_probs + progress * teacher_probs
        return w1, student_probs
    raise ValueError(f"Unsupported CSD mode: {mode!r}; expected one of {CSD_MODES}")


def csd_loss(logits, teacher_logits, no_model_batch, args=None, mode=None, epoch=0, **kwargs):
    del kwargs
    resolved_mode = mode if mode is not None else getattr(args, "csd_mode", "SS")
    total_epochs = getattr(args, "epochs", 1) if args is not None else 1

    logits, teacher_logits = align_vocab_logits(logits, teacher_logits)
    token_mask = no_model_batch["label"] != -100
    if not bool(token_mask.any()):
        return logits.float().sum() * 0.0

    # Restrict to response tokens before float32 casting to cut peak VRAM without changing math.
    logits = logits[token_mask]
    teacher_logits = teacher_logits[token_mask]
    inf_mask = torch.isinf(logits) | torch.isinf(teacher_logits)
    valid_mask = ~inf_mask

    # Compute probabilities and centered logit residuals in float32 to avoid bf16 rounding across |V|.
    logits_f32 = logits.float()
    teacher_logits_f32 = teacher_logits.float()
    student_probs = F.softmax(logits_f32, dim=-1).masked_fill(inf_mask, 0.0).detach()
    teacher_probs = F.softmax(teacher_logits_f32, dim=-1).masked_fill(inf_mask, 0.0).detach()

    # Re-normalize if inf_mask excluded non-zero probability positions.
    student_probs = student_probs / student_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    teacher_probs = teacher_probs / teacher_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    w1, w2 = _resolve_weights(
        resolved_mode, student_probs, teacher_probs, valid_mask, epoch=epoch, total_epochs=total_epochs
    )
    w1 = w1.detach()
    w2 = w2.detach()

    diff = torch.where(valid_mask, logits_f32 - teacher_logits_f32, torch.zeros_like(logits_f32))
    centered_w2 = diff - torch.sum(w2 * diff, dim=-1, keepdim=True)
    if resolved_mode in ("SS", "TT"):
        grad_coeff = w1 * centered_w2
    else:
        centered_w1 = diff - torch.sum(w1 * diff, dim=-1, keepdim=True)
        grad_coeff = 0.5 * (w2 * centered_w1 + w1 * centered_w2)

    grad_coeff = grad_coeff.masked_fill(inf_mask, 0.0).detach()
    safe_student_logits = torch.where(valid_mask, logits_f32, torch.zeros_like(logits_f32))

    per_token = torch.sum(grad_coeff * safe_student_logits, dim=-1)
    return per_token.mean()
