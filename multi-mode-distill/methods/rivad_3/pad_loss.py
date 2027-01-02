"""PAD-OPD: Prefix-Trust & Adaptive-Divergence On-Policy Distillation loss.

Three synergistic token-level mechanisms derived purely from the teacher distribution
p_t = p_T(. | x, y_hat_{<t}) and student distribution q_t = p_theta(. | x, y_hat_{<t}):

1. Causal Prefix-Trust Decay (error-onset & prefix-hint conflict gating):
     Delta_j = max(0, -log p_T(y_hat_j | y_hat_{<j}) - H(p_j) - margin)
     C_t     = sum_{j < t} Delta_j  (exclusive causal cumsum -> blunder t* keeps full weight!)
     w_pre_t = max(w_min, exp(-C_t / beta))

2. Pivotal-Token Focusing + Per-Sequence Normalization:
     w_piv_t = 1 + eta * tanh(d_t / (d_bar_i + eps))
     w_tilde = normalize(w_pre * w_piv) per sequence (eliminates length bias)

3. Entropy-Gated Adaptive Divergence (SFKL <-> SRKL geometry):
     tau_H   = quantile(H, q)
     lam_t   = sigmoid((H_t - tau_H) / (max(0.1, std(H)) * T_H))
     L_t     = lam_t * D_SFKL(p_t || q_t) + (1 - lam_t) * D_SRKL(q_t || p_t)

Implemented with no_grad token-chunked stat collection + checkpointed chunked forward/backward
so peak VRAM remains bounded even for large vocabularies (e.g. Gemma-3 V=262,144).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from common.modeling import align_vocab_logits


def _per_token_skewed_kls(
    s: torch.Tensor,
    t: torch.Tensor,
    skew_alpha: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return inf-safe float32 (sfkl_per_token, srkl_per_token) for [M, V] logits."""
    inf_mask = torch.isinf(s) | torch.isinf(t)
    log_p = F.log_softmax(t, dim=-1, dtype=torch.float32)
    log_q = F.log_softmax(s, dim=-1, dtype=torch.float32)
    p = F.softmax(t, dim=-1, dtype=torch.float32)
    q = F.softmax(s, dim=-1, dtype=torch.float32)

    safe_log_p = torch.where(inf_mask, torch.zeros_like(log_p), log_p)
    safe_log_q = torch.where(inf_mask, torch.zeros_like(log_q), log_q)

    alpha = float(skew_alpha)
    if alpha <= 0.0:
        sfkl_mix = safe_log_q
        srkl_mix = safe_log_p
    elif alpha >= 1.0:
        sfkl_mix = safe_log_p
        srkl_mix = safe_log_q
    else:
        log_a = math.log(alpha)
        log_1ma = math.log(1.0 - alpha)
        sfkl_mix = torch.logaddexp(log_a + safe_log_p, log_1ma + safe_log_q)
        srkl_mix = torch.logaddexp(log_1ma + safe_log_p, log_a + safe_log_q)

    sfkl = torch.where(inf_mask, torch.zeros_like(log_p), p * (safe_log_p - sfkl_mix)).sum(dim=-1)
    srkl = torch.where(inf_mask, torch.zeros_like(log_q), q * (safe_log_q - srkl_mix)).sum(dim=-1)
    return sfkl, srkl


def _chunk_adaptive_kl(
    s_c: torch.Tensor,
    t_c: torch.Tensor,
    w_c: torch.Tensor,
    lam_c: torch.Tensor,
    skew_alpha: float,
) -> torch.Tensor:
    sfkl, srkl = _per_token_skewed_kls(s_c, t_c, skew_alpha=skew_alpha)
    per_tok = lam_c * sfkl + (1.0 - lam_c) * srkl
    return (w_c * per_tok).sum()


def _collect_token_stats(
    s: torch.Tensor,
    t: torch.Tensor,
    labels: torch.Tensor,
    skew_alpha: float,
    chunk_tokens: int,
    compute_disc: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute detached float32 (entropy, surprisal, ref_discrepancy) in bounded chunks."""
    n = s.shape[0]
    step = n if (chunk_tokens <= 0 or n <= chunk_tokens) else int(chunk_tokens)
    ent_parts: list[torch.Tensor] = []
    surp_parts: list[torch.Tensor] = []
    disc_parts: list[torch.Tensor] = []

    with torch.no_grad():
        for start in range(0, n, step):
            end = min(start + step, n)
            sc = s[start:end]
            tc = t[start:end]
            lc = labels[start:end].clamp_min(0).clamp_max(tc.shape[-1] - 1)

            inf_mask = torch.isinf(sc) | torch.isinf(tc)
            log_p = F.log_softmax(tc, dim=-1, dtype=torch.float32)
            p = F.softmax(tc, dim=-1, dtype=torch.float32)
            safe_log_p = torch.where(inf_mask, torch.zeros_like(log_p), log_p)

            ent = -torch.where(inf_mask, torch.zeros_like(log_p), p * safe_log_p).sum(dim=-1)
            surp = -safe_log_p.gather(dim=-1, index=lc.unsqueeze(-1)).squeeze(-1)

            if compute_disc:
                sfkl, srkl = _per_token_skewed_kls(sc, tc, skew_alpha=skew_alpha)
                disc = 0.5 * (sfkl + srkl)
            else:
                disc = torch.zeros_like(ent)

            ent_parts.append(ent.clamp_min(0.0))
            surp_parts.append(surp.clamp_min(0.0))
            disc_parts.append(disc.clamp_min(0.0))

    return torch.cat(ent_parts, dim=0), torch.cat(surp_parts, dim=0), torch.cat(disc_parts, dim=0)


def pad_opd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    response_labels: torch.Tensor,
    seq_lens: list[int],
    args,
    return_metrics: bool = False,
    seq_apply_prefix: list[bool] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """Compute PAD-OPD loss over aligned response tokens [N, V].

    When all four ablation disables are True (prefix_trust, pivotal, seq_norm,
    adaptive_div), degrades exactly to global-mean Skewed Reverse KL (SRKL).
    """
    student_logits, teacher_logits = align_vocab_logits(student_logits, teacher_logits)
    n = int(student_logits.shape[0])
    if n == 0 or response_labels.numel() == 0:
        empty = student_logits.reshape(-1)[:0].sum().float()
        if return_metrics:
            return empty, {
                "mean_prefix_w": 1.0,
                "decayed_frac": 0.0,
                "mean_piv_w": 1.0,
                "mean_lam": 0.0,
                "active_lam_frac": 0.0,
                "mean_H": 0.0,
            }
        return empty

    if sum(int(L) for L in seq_lens) != n:
        raise ValueError(
            f"PAD-OPD seq_lens sum ({sum(int(L) for L in seq_lens)}) != response tokens ({n})"
        )
    if seq_apply_prefix is not None and len(seq_apply_prefix) != len(seq_lens):
        raise ValueError(
            f"PAD-OPD seq_apply_prefix len ({len(seq_apply_prefix)}) != seq_lens len ({len(seq_lens)})"
        )

    skew_alpha = float(getattr(args, "skew_alpha", 0.1))
    margin = float(getattr(args, "pad_prefix_margin", 1.5))
    beta = float(getattr(args, "pad_prefix_beta", 10.0))
    min_w = float(getattr(args, "pad_prefix_min_weight", 0.05))
    eta = float(getattr(args, "pad_pivotal_eta", 1.0))
    ent_q = float(getattr(args, "pad_entropy_quantile", 0.75))
    ent_temp = float(getattr(args, "pad_entropy_temp", 0.5))
    ent_gate = str(getattr(args, "pad_entropy_gate", "onesided") or "onesided").strip().lower()
    chunk_tokens = int(getattr(args, "pad_loss_chunk_tokens", 512))

    disable_prefix = bool(getattr(args, "pad_disable_prefix_trust", False))
    disable_pivotal = bool(getattr(args, "pad_disable_pivotal", False))
    disable_seq_norm = bool(getattr(args, "pad_disable_seq_norm", False))
    disable_adaptive_div = bool(getattr(args, "pad_disable_adaptive_div", False))

    device = student_logits.device
    need_stats = not (disable_prefix and disable_pivotal and disable_adaptive_div)
    if need_stats:
        ent, surp, disc = _collect_token_stats(
            student_logits.detach(),
            teacher_logits.detach(),
            response_labels.detach(),
            skew_alpha=skew_alpha,
            chunk_tokens=chunk_tokens,
            compute_disc=not disable_pivotal,
        )
    else:
        ent = torch.zeros(n, dtype=torch.float32, device=device)
        surp = torch.zeros(n, dtype=torch.float32, device=device)
        disc = torch.zeros(n, dtype=torch.float32, device=device)

    with torch.no_grad():
        # Pillar 1 & 2: sequence-aware Prefix-Trust and Pivotal-Token weights.
        prefix_w = torch.ones(n, dtype=torch.float32, device=device)
        piv_w = torch.ones(n, dtype=torch.float32, device=device)
        combined_w = torch.ones(n, dtype=torch.float32, device=device)

        valid_seq_lens = [int(L) for L in seq_lens if int(L) > 0]
        b_valid = max(1, len(valid_seq_lens))
        offset = 0
        for seq_idx, raw_len in enumerate(seq_lens):
            L = int(raw_len)
            if L <= 0:
                continue
            sl = slice(offset, offset + L)

            apply_pre = (not disable_prefix) and (
                True if seq_apply_prefix is None else bool(seq_apply_prefix[seq_idx])
            )
            if apply_pre:
                delta = (surp[sl] - ent[sl] - margin).clamp_min(0.0)
                if L > 1:
                    # Exclusive causal cumsum: C_0 = 0, C_t = sum_{j < t} delta_j.
                    excl_cumsum = torch.zeros(L, dtype=torch.float32, device=device)
                    excl_cumsum[1:] = torch.cumsum(delta[:-1], dim=0)
                    pw = torch.exp(-excl_cumsum / max(1e-6, beta)).clamp_min(min_w)
                else:
                    pw = torch.ones(1, dtype=torch.float32, device=device)
                prefix_w[sl] = pw
            else:
                pw = prefix_w[sl]

            if not disable_pivotal:
                d_seq = disc[sl]
                d_bar = (pw * d_seq).sum() / pw.sum().clamp_min(1e-8)
                pv = 1.0 + eta * torch.tanh(d_seq / (d_bar + 1e-6))
                piv_w[sl] = pv
            else:
                pv = piv_w[sl]

            raw_w = pw * pv
            if not disable_seq_norm:
                combined_w[sl] = (raw_w / raw_w.sum().clamp_min(1e-8)) / float(b_valid)
            else:
                combined_w[sl] = raw_w
            offset += L

        if disable_seq_norm:
            combined_w = combined_w / combined_w.sum().clamp_min(1e-8)

        # Pillar 3: scale-free batch-quantile entropy gate for SFKL <-> SRKL.
        if not disable_adaptive_div:
            tau_h = torch.quantile(ent, ent_q)
            std_h = ent.std(unbiased=False).clamp_min(0.1) if n > 1 else ent.new_tensor(1.0)
            denom = std_h * max(1e-6, ent_temp)
            if ent_gate == "onesided":
                lam = torch.tanh((ent - tau_h).clamp_min(0.0) / denom)
            elif ent_gate == "sigmoid":
                lam = torch.sigmoid((ent - tau_h) / denom)
            else:
                raise ValueError(f"Unsupported pad_entropy_gate: {ent_gate!r}")
        else:
            lam = torch.zeros(n, dtype=torch.float32, device=device)

    # Differentiable chunked adaptive KL with activation checkpointing when beneficial.
    use_ckpt = (
        student_logits.requires_grad
        and chunk_tokens > 0
        and n > chunk_tokens
    )
    step = n if (chunk_tokens <= 0 or n <= chunk_tokens) else int(chunk_tokens)
    total_loss: torch.Tensor | None = None
    for start in range(0, n, step):
        end = min(start + step, n)
        s_c = student_logits[start:end]
        t_c = teacher_logits[start:end]
        w_c = combined_w[start:end]
        lam_c = lam[start:end]
        if use_ckpt:
            part = checkpoint(
                _chunk_adaptive_kl,
                s_c,
                t_c,
                w_c,
                lam_c,
                skew_alpha,
                use_reentrant=False,
            )
        else:
            part = _chunk_adaptive_kl(s_c, t_c, w_c, lam_c, skew_alpha)
        total_loss = part if total_loss is None else (total_loss + part)

    loss = total_loss if total_loss is not None else student_logits.reshape(-1)[:0].sum().float()

    if not return_metrics:
        return loss

    metrics: dict[str, float] = {
        "mean_prefix_w": float(prefix_w.mean().item()),
        "decayed_frac": float((prefix_w < 0.5).float().mean().item()),
        "mean_piv_w": float(piv_w.mean().item()),
        "mean_lam": float(lam.mean().item()),
        "active_lam_frac": float((lam > 0).float().mean().item()),
        "mean_H": float(ent.mean().item()),
    }
    return loss, metrics
