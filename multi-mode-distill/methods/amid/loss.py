import math
import torch
import torch.nn.functional as F

from common.modeling import align_vocab_logits


def _ab_divergence_from_logs(log_first, log_second, ab_alpha: float, ab_beta: float):
    """Compute token-wise D^{(ab_alpha, ab_beta)}(first || second) in float32."""
    eps = 1e-8
    if abs(ab_alpha) < eps or abs(ab_beta) < eps or abs(ab_alpha + ab_beta) < eps:
        diff = log_second - log_first
        safe_diff = torch.where(torch.isfinite(diff), diff, 0.0)
        if abs(ab_alpha) < eps and abs(ab_beta) < eps:
            return 0.5 * torch.sum(safe_diff.pow(2), dim=-1)
        if abs(ab_alpha) < eps:
            return (
                torch.sum(
                    torch.exp(ab_beta * log_second) * (ab_beta * safe_diff - 1.0)
                    + torch.exp(ab_beta * log_first),
                    dim=-1,
                )
                / (ab_beta**2)
            )
        if abs(ab_beta) < eps:
            return (
                torch.sum(
                    torch.exp(ab_alpha * log_first) * (-ab_alpha * safe_diff - 1.0)
                    + torch.exp(ab_alpha * log_second),
                    dim=-1,
                )
                / (ab_alpha**2)
            )
        return (
            torch.sum(ab_alpha * safe_diff + torch.exp(-ab_alpha * safe_diff) - 1.0, dim=-1)
            / (ab_alpha**2)
        )

    apb = ab_alpha + ab_beta
    term1 = torch.exp(torch.logsumexp(ab_alpha * log_first + ab_beta * log_second, dim=-1))
    term2 = (ab_alpha / apb) * torch.exp(torch.logsumexp(apb * log_first, dim=-1))
    term3 = (ab_beta / apb) * torch.exp(torch.logsumexp(apb * log_second, dim=-1))
    return -(term1 - term2 - term3) / (ab_alpha * ab_beta)


def amid_loss(logits, teacher_logits, no_model_batch, args, **kwargs):
    del kwargs
    div_name = args.amid_div_name
    div_order = args.amid_div_order

    # Map 'rkl' with order XY to 'fkl' with reversed order YX: D_RKL(X || Y) == D_KL(Y || X).
    if div_name == "rkl":
        div_name = "fkl"
        div_order = div_order[::-1]

    if div_name not in ("fkl", "ab"):
        raise ValueError(f"Unsupported amid_div_name: {div_name}")
    if div_order not in ("pr", "qr", "rp", "rq"):
        raise ValueError(f"Unsupported amid_div_order: {div_order}")

    logits, teacher_logits = align_vocab_logits(logits, teacher_logits)
    valid = no_model_batch["label"] != -100
    if not bool(valid.any()):
        return logits.reshape(-1)[:0].sum().float()

    # Drop prompt, padding, and masked positions before upcasting to float32.
    logits = logits[valid]
    teacher_logits = teacher_logits[valid]

    alpha = float(args.amid_alpha)
    lam = float(args.amid_lam)
    is_e_mixture = 0.0 < lam < 1.0 and (abs(1.0 - alpha) < 1e-6 or alpha >= 1.0)
    need_inf_mask = div_name == "fkl" or is_e_mixture
    inf_mask = (torch.isinf(teacher_logits) | torch.isinf(logits)) if need_inf_mask else None

    # Always compute log-probabilities in float32 for stability under bf16/fp16.
    logp = F.log_softmax(teacher_logits, dim=-1, dtype=torch.float32)
    logq = F.log_softmax(logits, dim=-1, dtype=torch.float32)

    # Alpha-mixture assistant distribution r^{(alpha, lam)}(p, q)
    logr_unnorm = None
    if lam <= 0.0:
        logr = logq
    elif lam >= 1.0:
        logr = logp
    elif is_e_mixture:
        # Limit alpha -> 1 (e-mixture / geometric interpolation)
        safe_logp = torch.where(inf_mask, torch.zeros_like(logp), logp)
        safe_logq = torch.where(inf_mask, torch.zeros_like(logq), logq)
        logr_unnorm = torch.where(
            inf_mask,
            torch.full_like(logp, float("-inf")),
            lam * safe_logp + (1.0 - lam) * safe_logq,
        )
        logr = F.log_softmax(logr_unnorm, dim=-1, dtype=torch.float32)
    else:
        t1 = math.log(lam) + 0.5 * (1.0 - alpha) * logp
        t2 = math.log(1.0 - lam) + 0.5 * (1.0 - alpha) * logq
        logr_unnorm = (2.0 / (1.0 - alpha)) * torch.logaddexp(t1, t2)
        logr = F.log_softmax(logr_unnorm, dim=-1, dtype=torch.float32)

    if div_name == "fkl":
        if div_order == "pr":
            p = F.softmax(teacher_logits, dim=-1, dtype=torch.float32)
            prod_probs = torch.masked_fill(p * (logp - logr), inf_mask, 0.0)
        elif div_order == "qr":
            q = F.softmax(logits, dim=-1, dtype=torch.float32)
            prod_probs = torch.masked_fill(q * (logq - logr), inf_mask, 0.0)
        elif div_order in ("rp", "rq"):
            if lam <= 0.0:
                r = F.softmax(logits, dim=-1, dtype=torch.float32)
            elif lam >= 1.0:
                r = F.softmax(teacher_logits, dim=-1, dtype=torch.float32)
            else:
                r = F.softmax(logr_unnorm, dim=-1, dtype=torch.float32)
            other = logp if div_order == "rp" else logq
            prod_probs = torch.masked_fill(r * (logr - other), inf_mask, 0.0)
        return torch.sum(prod_probs, dim=-1).mean()

    ab_alpha = float(getattr(args, "amid_ab_alpha", 0.2))
    ab_beta = float(getattr(args, "amid_ab_beta", 0.7))
    pairs = {
        "pr": (logp, logr),
        "qr": (logq, logr),
        "rp": (logr, logp),
        "rq": (logr, logq),
    }
    log_first, log_second = pairs[div_order]
    divergence = _ab_divergence_from_logs(log_first, log_second, ab_alpha, ab_beta)
    safe_divergence = torch.where(torch.isfinite(divergence), divergence, 0.0)
    return safe_divergence.mean()
