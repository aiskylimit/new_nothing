"""Step 0 diagnostic: measure exact 1-step LoRA NTK alignment vs ADFP & LoRA-ADFP."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from utils.offline import enable_offline_mode, resolve_local_model_path

enable_offline_mode()

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from tqdm.auto import tqdm

from config import ExperimentLayout, ModelSpec
from data.gsm8k import GSM8KProvider
from data.oasst1 import OASST1Provider
from hashing import BigramHash, HashConfig, load_hash_config
from models.loader import load_causal_lm
from models.logits import _detect_logits_to_keep_kwargs
from models.prompts import OASST1_SYSTEM_PROMPT, PromptBuilder
from utils.env import set_global_seed
from utils.io import read_jsonl_rows
from utils.tokenization import compute_overlap, load_tokenizer

_LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

_ENTROPY_BUCKETS = (
    ("low(<0.5)", 0.0, 0.5),
    ("mid(0.5-1.5)", 0.5, 1.5),
    ("high(>=1.5)", 1.5, float("inf")),
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via a temporary file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _maybe_resize_embeddings(model, target_vocab_size: int) -> None:
    """Resize token embeddings only if vocabulary size differs."""
    emb = model.get_input_embeddings()
    if emb is None or emb.weight.shape[0] != target_vocab_size:
        model.resize_token_embeddings(target_vocab_size)


def _find_final_norm(model):
    """Locate the final RMSNorm / LayerNorm module right before lm_head."""
    target = model.get_base_model() if hasattr(model, "get_base_model") else model
    for attr_chain in (("model", "norm"), ("transformer", "ln_f"), ("norm",)):
        cur = target
        for attr in attr_chain:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if cur is not None and hasattr(cur, "weight"):
            return cur
    return None


def _prompt_from_row(
    builder: PromptBuilder, tokenizer, row: Dict[str, Any], *, add_system: bool
) -> str:
    """Extract or render prompt text from a trace row."""
    if "messages" in row and row["messages"]:
        return builder.build_from_messages(tokenizer, row["messages"], add_system=add_system)
    prompt = row.get("prompt")
    if not prompt:
        raise ValueError("Trace row missing prompt/messages")
    return prompt


def _needs_think_prefix(model_name: str) -> bool:
    """Return True if the teacher model expects a <think> prefix."""
    lowered = model_name.lower()
    return "r1" in lowered and "qwen" in lowered


def _discover_exp_dirs(exp_root: Path, dataset: str) -> List[Path]:
    """Find experiment directories matching dataset under exp_root."""
    if not exp_root.is_dir():
        return []
    out: List[Path] = []
    for child in sorted(exp_root.iterdir()):
        if not child.is_dir() or child.name in {"final", "trace_collect"}:
            continue
        if f"_{dataset}_" in child.name or child.name.endswith(f"_{dataset}"):
            out.append(child)
    return out


def _discover_traces_and_hash(
    exp_root: Path,
    dataset: str,
    traces_arg: Path | None,
    hash_arg: Path | None,
) -> Tuple[Path | None, Path | None]:
    """Locate existing traces.jsonl and hash_config.json if available."""
    exp_dirs = _discover_exp_dirs(exp_root, dataset)
    traces_path = traces_arg
    if traces_path is None:
        for exp_dir in exp_dirs:
            cand = exp_dir / "training_traces" / "control" / "traces.jsonl"
            if cand.is_file():
                traces_path = cand
                break
        if traces_path is None:
            for exp_dir in exp_dirs:
                for cand in sorted((exp_dir / "training_traces").glob("*/traces.jsonl")):
                    if cand.is_file():
                        traces_path = cand
                        break
                if traces_path is not None:
                    break

    hash_path = hash_arg
    if hash_path is None:
        for exp_dir in exp_dirs:
            cand = exp_dir / "hash_seed" / "hash_config.json"
            if cand.is_file():
                hash_path = cand
                break

    return traces_path, hash_path


def _discover_lora_checkpoint(
    exp_root: Path,
    dataset: str,
    student_model: str,
    lora_arg: Path | None,
) -> Path | None:
    """Find an existing Stage 3 LoRA checkpoint for the target student & dataset."""
    if lora_arg is not None and (lora_arg / "adapter_config.json").is_file():
        return lora_arg
    student_tag = ExperimentLayout._abbrev(student_model)
    for exp_dir in _discover_exp_dirs(exp_root, dataset):
        models_dir = exp_dir / "models"
        if not models_dir.is_dir():
            continue
        preferred = sorted(models_dir.glob(f"{student_tag}_control_*/student_lora"))
        fallback = sorted(models_dir.glob(f"{student_tag}_*/student_lora"))
        for cand in preferred + fallback:
            if (cand / "adapter_config.json").is_file():
                return cand
    return None


def _build_traces_from_dataset(
    dataset: str,
    dataset_path: Path | None,
    teacher_model,
    teacher_tokenizer,
    num_traces: int,
    *,
    use_gold_solutions: bool,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Fallback: load prompts from dataset and generate short teacher responses."""
    add_system = dataset == "oasst1"
    builder = PromptBuilder(system_prompt=OASST1_SYSTEM_PROMPT if add_system else None)
    if dataset == "gsm8k":
        provider = GSM8KProvider(data_path=dataset_path)
    elif dataset == "oasst1":
        provider = OASST1Provider(data_path=dataset_path)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    examples = list(provider.load("train", limit=num_traces))
    if not examples:
        raise RuntimeError(f"No examples loaded for dataset={dataset}")

    if use_gold_solutions and dataset == "gsm8k":
        rows = []
        for ex in examples:
            if ex.prompt and ex.solution:
                rows.append({"prompt": builder.build(teacher_tokenizer, ex.prompt), "response": ex.solution})
        if rows:
            return rows

    prompts: List[str] = []
    meta_rows: List[Dict[str, Any]] = []
    add_think = _needs_think_prefix(getattr(teacher_model.config, "_name_or_path", ""))
    for ex in examples:
        if ex.messages:
            rendered = builder.build_from_messages(teacher_tokenizer, ex.messages, add_system=True)
            meta_rows.append({"messages": ex.messages})
        elif ex.prompt:
            rendered = builder.build(teacher_tokenizer, ex.prompt)
            meta_rows.append({"prompt": rendered})
        else:
            continue
        prompts.append(rendered + ("<think>" if add_think else ""))

    rows_out: List[Dict[str, Any]] = []
    batch_size = 8
    for start in range(0, len(prompts), batch_size):
        chunk_p = prompts[start : start + batch_size]
        chunk_m = meta_rows[start : start + batch_size]
        enc = teacher_tokenizer(
            chunk_p, padding=True, return_tensors="pt", add_special_tokens=False
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.inference_mode():
            gen = teacher_model.generate(
                **enc,
                max_new_tokens=192,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                pad_token_id=teacher_tokenizer.pad_token_id,
                eos_token_id=teacher_tokenizer.eos_token_id,
            )
        win = enc["input_ids"].shape[-1]
        decoded = teacher_tokenizer.batch_decode(
            gen[:, win:], skip_special_tokens=True, clean_up_tokenization_spaces=True
        )
        for meta, resp in zip(chunk_m, decoded):
            row = dict(meta)
            row["response"] = ("<think>" + resp.strip()) if add_think else resp.strip()
            rows_out.append(row)
    return rows_out


def _run_lora_warmup(
    student_model,
    student_tokenizer,
    traces: Sequence[Dict[str, Any]],
    *,
    dataset: str,
    warmup_steps: int,
    max_seq_len: int,
    device: torch.device,
) -> None:
    """Run a few AdamW steps matching Stage 3 so LoRA B weights are populated."""
    add_system = dataset == "oasst1"
    builder = PromptBuilder(system_prompt=OASST1_SYSTEM_PROMPT if add_system else None)
    trainable = [p for p in student_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    student_model.train()

    step = 0
    idx = 0
    while step < warmup_steps and traces:
        row = traces[idx % len(traces)]
        idx += 1
        resp = row.get("response") or ""
        if not resp:
            continue
        prompt_txt = _prompt_from_row(builder, student_tokenizer, row, add_system=add_system)
        p_ids = student_tokenizer(prompt_txt, add_special_tokens=False)["input_ids"]
        r_ids = student_tokenizer(resp, add_special_tokens=False)["input_ids"]
        ids = (p_ids + r_ids)[:max_seq_len]
        p_len = min(len(p_ids), len(ids))
        if len(ids) <= p_len + 1:
            continue
        labels = [-100] * p_len + ids[p_len:]
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        label_t = torch.tensor([labels], dtype=torch.long, device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = student_model(input_ids=input_ids, labels=label_t).loss
        loss.backward()
        optimizer.step()
        step += 1

    optimizer.zero_grad(set_to_none=True)
    student_model.eval()


def compute_exact_lora_ntk(
    model,
    input_ids: torch.LongTensor,
    pos_idx: int,
    loss_fn,
    *,
    eps: float = 1e-3,
    trainable_params: Sequence[torch.nn.Parameter] | None = None,
    orig_params: Sequence[torch.Tensor] | None = None,
    keep_kwargs: dict[str, Any] | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Compute exact 1-step LoRA NTK logit perturbation via 1 VJP + central FD JVP.

    Args:
        model: Causal LM with trainable LoRA parameters (preferably in float32).
        input_ids: Tensor of shape [1, seq_len].
        pos_idx: Token logit index (predicting token at pos_idx + 1).
        loss_fn: Callable mapping logits_1d [V] -> scalar target L(z).
        eps: Central finite difference step size along unit gradient direction.
        trainable_params: Optional pre-filtered list of trainable LoRA params.
        orig_params: Optional pre-cloned baseline tensors matching trainable_params.
        keep_kwargs: Optional dict e.g. {'logits_to_keep': 1} when pos_idx is last token.

    Returns:
        Tuple of (delta_exact [V], u_ntk [V], probs_q [V], grad_norm).
    """
    params = (
        list(trainable_params)
        if trainable_params is not None
        else [p for p in model.parameters() if p.requires_grad]
    )
    if not params:
        raise RuntimeError("No trainable LoRA parameters found on model.")

    use_keep = bool(keep_kwargs) and pos_idx == (input_ids.shape[1] - 1)
    fwd_kwargs: dict[str, Any] = {"use_cache": False}
    if use_keep and keep_kwargs is not None:
        fwd_kwargs.update(keep_kwargs)

    def _extract_pos_logits() -> torch.Tensor:
        out_logits = model(input_ids=input_ids, **fwd_kwargs).logits
        idx = -1 if (use_keep or out_logits.shape[1] == 1) else pos_idx
        return out_logits[0, idx, :].float()

    model.zero_grad(set_to_none=True)
    logits = _extract_pos_logits()
    probs_q = F.softmax(logits.detach(), dim=-1)
    target_l = loss_fn(logits)
    grads = torch.autograd.grad(target_l, params, allow_unused=False)

    norms = torch._foreach_norm(grads)
    grad_norm = float(torch.linalg.vector_norm(torch.stack(list(norms))).item())
    if grad_norm == 0.0:
        zeros = torch.zeros_like(logits.detach())
        return zeros, zeros, probs_q, 0.0

    inv_norm = 1.0 / grad_norm
    saved = (
        list(orig_params)
        if orig_params is not None
        else [p.detach().clone() for p in params]
    )
    grads_cast = (
        list(grads)
        if all(g.dtype == p.dtype for g, p in zip(grads, params))
        else [g.to(p.dtype) for g, p in zip(grads, params)]
    )
    try:
        with torch.no_grad():
            torch._foreach_add_(params, grads_cast, alpha=eps * inv_norm)
            z_plus = _extract_pos_logits()

            torch._foreach_copy_(params, saved)
            torch._foreach_add_(params, grads_cast, alpha=-eps * inv_norm)
            z_minus = _extract_pos_logits()
    finally:
        with torch.no_grad():
            torch._foreach_copy_(params, saved)

    u_ntk = ((z_plus - z_minus) / (2.0 * eps)) * grad_norm
    delta_exact = u_ntk - (probs_q * u_ntk).sum()
    return delta_exact.detach(), u_ntk.detach(), probs_q.detach(), grad_norm


def _rankdata(x: torch.Tensor) -> torch.Tensor:
    """Compute average ranks (1..N) handling ties cleanly."""
    n = x.numel()
    order = torch.argsort(x)
    sorted_x = x[order]
    ranks = torch.empty(n, dtype=torch.float64, device=x.device)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _weighted_corr(x: torch.Tensor, y: torch.Tensor, weights: torch.Tensor) -> float | None:
    """Compute weighted Pearson correlation (scale- and shift-invariant)."""
    x64 = x.to(torch.float64)
    y64 = y.to(torch.float64)
    w64 = weights.to(torch.float64).clamp(min=0.0)
    w_sum = float(w64.sum().item())
    if w_sum <= 0.0:
        return None
    w = w64 / w_sum
    mx = (w * x64).sum()
    my = (w * y64).sum()
    dx = x64 - mx
    dy = y64 - my
    vx = float((w * dx * dx).sum().item())
    vy = float((w * dy * dy).sum().item())
    if vx <= 1e-24 or vy <= 1e-24:
        return None
    cov = float((w * dx * dy).sum().item())
    return max(-1.0, min(1.0, cov / math.sqrt(vx * vy)))


def _spearman_corr(x: torch.Tensor, y: torch.Tensor) -> float | None:
    """Compute Spearman rank correlation."""
    if x.numel() < 2:
        return None
    rx = _rankdata(x)
    ry = _rankdata(y)
    ones = torch.ones_like(rx)
    return _weighted_corr(rx, ry, ones)


def _compute_surrogates(
    *,
    q_proxy: torch.Tensor,
    m_proxy: torch.Tensor,
    L_proxy: torch.Tensor,
    teacher_logits: torch.Tensor,
    teacher_logits_raw: torch.Tensor,
    W_p_raw: torch.Tensor,
    W_p_norm: torch.Tensor,
    mean_wp_norm_sq: float,
    W_t_norm: torch.Tensor,
    norm_gamma: torch.Tensor | None,
    x_pre_norm: torch.Tensor | None,
    topk: int,
    alphas: Sequence[float] = (0.2, 0.4, 0.6, 0.8),
    self_taus: Sequence[float] = (1.0, 1.5, 2.0),
    teacher_alphas: Sequence[float] = (0.4, 0.6, 0.8),
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    """Compute all ADFP and LoRA-ADFP surrogates in proxy/teacher vocab space."""
    v_p = min(q_proxy.numel(), W_p_raw.shape[0])
    q = q_proxy[:v_p].float()
    m = m_proxy[:v_p].float()
    L = L_proxy.float()
    t_logits = teacher_logits[:v_p].float()

    r = q * (m - L)  # [V_p]

    # 1. Original ADFP
    adfp_orig = r

    # 2. Full W_p W_p^T r (scaled by mean ||w||^2)
    v_raw = torch.matmul(r, W_p_raw[:v_p])
    ww_raw_full = torch.matmul(W_p_raw[:v_p], v_raw) / max(mean_wp_norm_sq, 1e-12)

    # 3. Full normalized W_p_hat W_p_hat^T r
    v_norm = torch.matmul(r, W_p_norm[:v_p])
    ww_norm_full = torch.matmul(W_p_norm[:v_p], v_norm)

    # 4. Teacher unembedding normalized W_t_hat W_t_hat^T r
    v_t = min(v_p, W_t_norm.shape[0])
    v_t_dir = torch.matmul(r[:v_t], W_t_norm[:v_t])
    ww_t_norm_full = torch.zeros_like(r)
    ww_t_norm_full[:v_t] = torch.matmul(W_t_norm[:v_t], v_t_dir)

    # 5. Split top-k (proxy top-k with zero-sum r -> teacher top-k)
    k = min(topk, v_p)
    idx_p = q.topk(k).indices
    idx_t = t_logits.topk(k).indices

    q_kp = q[idx_p]
    m_kp = m[idx_p]
    q_kp_sum = q_kp.sum().clamp(min=1e-12)
    L_kp = (q_kp * m_kp).sum() / q_kp_sum
    r_kp = q_kp * (m_kp - L_kp)

    v_split_norm = torch.matmul(r_kp, W_p_norm[idx_p])
    ww_norm_topk_split = torch.zeros_like(r)
    ww_norm_topk_split[idx_t] = torch.matmul(W_p_norm[idx_t], v_split_norm)

    v_split_raw = torch.matmul(r_kp, W_p_raw[idx_p])
    ww_raw_topk_split = torch.zeros_like(r)
    ww_raw_topk_split[idx_t] = torch.matmul(W_p_raw[idx_t], v_split_raw) / max(
        mean_wp_norm_sq, 1e-12
    )

    # 6. Teacher-only top-k snippet from prompt
    r_kt = r[idx_t]
    v_t_only = torch.matmul(r_kt, W_p_norm[idx_t])
    ww_norm_topk_teacher = torch.zeros_like(r)
    ww_norm_topk_teacher[idx_t] = torch.matmul(W_p_norm[idx_t], v_t_only)

    surrogates: Dict[str, torch.Tensor] = {
        "adfp_orig": adfp_orig,
        "lora_ww_raw_full": ww_raw_full,
        "lora_ww_norm_full": ww_norm_full,
        "lora_ww_norm_topk_split": ww_norm_topk_split,
        "lora_ww_raw_topk_split": ww_raw_topk_split,
        "lora_ww_norm_topk_teacher": ww_norm_topk_teacher,
        "lora_ww_teacher_norm_full": ww_t_norm_full,
    }

    # Damped / shrinkage interpolation: (1 - alpha) * r + alpha * WW^T r
    r_idx_t = r[idx_t]
    ww_norm_idx_t = ww_norm_topk_split[idx_t]
    ww_raw_idx_t = ww_raw_topk_split[idx_t]
    for alpha in alphas:
        a_f = float(alpha)
        label = f"{a_f:g}"
        d_norm = torch.zeros_like(r)
        d_norm[idx_t] = (1.0 - a_f) * r_idx_t + a_f * ww_norm_idx_t
        surrogates[f"lora_norm_split_a{label}"] = d_norm

        d_raw = torch.zeros_like(r)
        d_raw[idx_t] = (1.0 - a_f) * r_idx_t + a_f * ww_raw_idx_t
        surrogates[f"lora_raw_split_a{label}"] = d_raw

    # Sign-preserving clamp on green/red tokens
    m_t_bool = m[idx_t] > 0.5
    noflip_vals = torch.where(
        m_t_bool,
        ww_norm_idx_t.clamp(min=0.0),
        ww_norm_idx_t.clamp(max=0.0),
    )
    ww_norm_noflip = torch.zeros_like(r)
    ww_norm_noflip[idx_t] = noflip_vals
    surrogates["lora_norm_split_noflip"] = ww_norm_noflip

    # Gate 1c: Teacher lm_head top-k split + shrinkage
    v_t_lim = min(v_p, W_t_norm.shape[0], teacher_logits_raw.numel())
    idx_p_t = idx_p[idx_p < v_t_lim]
    idx_t_t = idx_t[idx_t < v_t_lim]
    q_kp_t = q[idx_p_t]
    m_kp_t = m[idx_p_t]
    L_kp_t = (q_kp_t * m_kp_t).sum() / q_kp_t.sum().clamp(min=1e-12)
    r_kp_t = q_kp_t * (m_kp_t - L_kp_t)
    v_t_split = torch.matmul(r_kp_t, W_t_norm[idx_p_t])
    ww_t_topk_split = torch.zeros_like(r)
    ww_t_topk_split[idx_t_t] = torch.matmul(W_t_norm[idx_t_t], v_t_split)
    surrogates["lora_teacher_norm_split_a1"] = ww_t_topk_split

    for ta in teacher_alphas:
        ta_f = float(ta)
        d_ta = torch.zeros_like(r)
        d_ta[idx_t_t] = (1.0 - ta_f) * r[idx_t_t] + ta_f * ww_t_topk_split[idx_t_t]
        surrogates[f"lora_teacher_norm_split_a{ta_f:g}"] = d_ta

    # Gate 1b: Zero-cost teacher baselines (0 proxy, 0 train)
    z_t_raw = teacher_logits_raw[:v_t_lim].float()
    m_t_lim = m[:v_t_lim]
    for tau in self_taus:
        tau_f = float(tau)
        tau_tag = f"{tau_f:g}"
        p_tau = F.softmax(z_t_raw / max(tau_f, 1e-6), dim=-1)
        L_tau = (p_tau * m_t_lim).sum()
        r_tau = p_tau * (m_t_lim - L_tau)

        out_self_adfp = torch.zeros_like(r)
        out_self_adfp[:v_t_lim] = r_tau
        surrogates[f"self_proxy_teacher_tau{tau_tag}"] = out_self_adfp

        p_tk = p_tau[idx_t_t]
        m_tk = m_t_lim[idx_t_t]
        L_tk = (p_tk * m_tk).sum() / p_tk.sum().clamp(min=1e-12)
        r_tk_zero = p_tk * (m_tk - L_tk)
        v_self = torch.matmul(r_tk_zero, W_t_norm[idx_t_t])
        ww_self = torch.matmul(W_t_norm[idx_t_t], v_self)
        out_self_lora = torch.zeros_like(r)
        out_self_lora[idx_t_t] = 0.2 * r_tau[idx_t_t] + 0.8 * ww_self
        self_lora_name = (
            "self_lora_teacher_a0.8"
            if abs(tau_f - 1.0) < 1e-9
            else f"self_lora_teacher_tau{tau_tag}_a0.8"
        )
        surrogates[self_lora_name] = out_self_lora

    # 7. RMSNorm-corrected LoRA NTK surrogate (when available)
    if norm_gamma is not None and x_pre_norm is not None:
        g = norm_gamma.float()
        x_hat = F.normalize(x_pre_norm.float(), dim=-1)
        g_v_raw = g * v_raw
        proj = g_v_raw - (x_hat * g_v_raw).sum() * x_hat
        g_proj = g * proj
        rms_scale = max(float((g * g).mean().item()) * mean_wp_norm_sq, 1e-12)
        ww_rmsnorm_full = torch.matmul(W_p_raw[:v_p], g_proj) / rms_scale
        surrogates["lora_ww_rmsnorm_full"] = ww_rmsnorm_full

    # Structural diagnostics on teacher top-k
    W_t_k = W_p_norm[idx_t]
    gram = torch.matmul(W_t_k, W_t_k.T)
    if k > 1:
        off_diag = gram - torch.diag(torch.diag(gram))
        mean_abs_cos = float(off_diag.abs().sum().item() / (k * (k - 1)))
    else:
        mean_abs_cos = 0.0

    # Cross vs diag decomposition of full normalized WW^T r on teacher top-k
    diag_norm_k = r[idx_t]
    full_norm_k = ww_norm_full[idx_t]
    cross_norm_k = full_norm_k - diag_norm_k
    diag_l2 = float(diag_norm_k.norm().item())
    cross_l2 = float(cross_norm_k.norm().item())

    m_t = m[idx_t] > 0.5
    red_mask = ~m_t
    green_mask = m_t
    red_flipped = (
        float((full_norm_k[red_mask] > 0).float().mean().item())
        if int(red_mask.sum().item()) > 0
        else None
    )
    green_flipped = (
        float((full_norm_k[green_mask] < 0).float().mean().item())
        if int(green_mask.sum().item()) > 0
        else None
    )

    diag_stats: Dict[str, float] = {
        "mean_pairwise_abs_cos_topk": mean_abs_cos,
        "cross_to_diag_ratio_norm": cross_l2 / max(diag_l2, 1e-12),
    }
    if red_flipped is not None:
        diag_stats["red_flipped_pos_rate"] = red_flipped
    if green_flipped is not None:
        diag_stats["green_flipped_neg_rate"] = green_flipped

    diag_raw_k = (W_p_raw[idx_t].pow(2).sum(dim=-1) / max(mean_wp_norm_sq, 1e-12)) * r[idx_t]
    cross_raw_k = ww_raw_full[idx_t] - diag_raw_k
    diag_stats["cross_to_diag_ratio_raw"] = float(cross_raw_k.norm().item()) / max(
        float(diag_raw_k.norm().item()), 1e-12
    )

    return surrogates, diag_stats


def _score_surrogates_on_cpu(
    surrogates: Dict[str, torch.Tensor],
    cand_t_idx: torch.Tensor,
    p_cand: torch.Tensor,
    d_exact_cand: torch.Tensor,
    *,
    exclude: Sequence[str] = (),
) -> Dict[str, Dict[str, Any]]:
    """Transfer candidate vectors once to CPU and score all surrogates without GPU syncs."""
    names = [n for n in surrogates.keys() if n not in exclude]
    if not names:
        return {}
    mat_cpu = torch.stack([surrogates[n][cand_t_idx] for n in names], dim=0).detach().cpu()
    p_cpu = p_cand.detach().cpu()
    exact_cpu = d_exact_cand.detach().cpu()

    exact_centered = exact_cpu - (p_cpu * exact_cpu).sum()
    active_sign = exact_centered.abs() > 1e-12
    has_active_sign = bool(int(active_sign.sum().item()) > 0)
    top1_exact = int(exact_cpu.argmax().item())
    ones_w = torch.ones_like(p_cpu)
    exact_ranks = _rankdata(exact_cpu)

    pos_metrics: Dict[str, Dict[str, Any]] = {}
    for idx, s_name in enumerate(names):
        d_surr = mat_cpu[idx]
        pareto = _weighted_corr(d_surr, exact_cpu, p_cpu)
        pearson = _weighted_corr(d_surr, exact_cpu, ones_w)
        spearman = (
            _weighted_corr(_rankdata(d_surr), exact_ranks, ones_w)
            if d_surr.numel() >= 2
            else None
        )
        top1_match = 1.0 if int(d_surr.argmax().item()) == top1_exact else 0.0
        if has_active_sign:
            surr_centered = d_surr - (p_cpu * d_surr).sum()
            sign_match = float(
                ((surr_centered[active_sign] * exact_centered[active_sign]) > 0)
                .float()
                .mean()
                .item()
            )
        else:
            sign_match = None
        pos_metrics[s_name] = {
            "pareto_eff": pareto,
            "pearson_topk": pearson,
            "spearman_topk": spearman,
            "top1_match": top1_match,
            "sign_match": sign_match,
        }
    return pos_metrics


def _summarize_metric_list(records: Sequence[Dict[str, Any]], surrogate_names: Sequence[str]) -> Dict[str, Any]:
    """Aggregate per-position correlation and accuracy metrics."""
    out: Dict[str, Any] = {"num_positions": len(records), "surrogates": {}, "structural": {}}
    if not records:
        return out

    struct_keys = sorted({k for r in records for k in r["structural"].keys()})
    for sk in struct_keys:
        vals = [r["structural"][sk] for r in records if sk in r["structural"]]
        if vals:
            out["structural"][sk] = float(sum(vals) / len(vals))

    for name in surrogate_names:
        pareto_vals = []
        pearson_vals = []
        spearman_vals = []
        top1_vals = []
        sign_vals = []
        for rec in records:
            m = rec["metrics"].get(name)
            if not m:
                continue
            if m["pareto_eff"] is not None:
                pareto_vals.append(m["pareto_eff"])
            if m["pearson_topk"] is not None:
                pearson_vals.append(m["pearson_topk"])
            if m["spearman_topk"] is not None:
                spearman_vals.append(m["spearman_topk"])
            top1_vals.append(m["top1_match"])
            if m["sign_match"] is not None:
                sign_vals.append(m["sign_match"])
        out["surrogates"][name] = {
            "pareto_eff": float(sum(pareto_vals) / len(pareto_vals)) if pareto_vals else None,
            "pearson_topk": float(sum(pearson_vals) / len(pearson_vals)) if pearson_vals else None,
            "spearman_topk": float(sum(spearman_vals) / len(spearman_vals)) if spearman_vals else None,
            "top1_match": float(sum(top1_vals) / len(top1_vals)) if top1_vals else None,
            "sign_match": float(sum(sign_vals) / len(sign_vals)) if sign_vals else None,
        }
    return out


def print_summary_table(payload: Dict[str, Any]) -> None:
    """Print a compact summary table for one diagnostic payload."""
    cfg = payload.get("config", {})
    overall = payload.get("overall", {})
    print(
        f"\n=== {Path(cfg.get('student_model', '')).name} | dataset={cfg.get('dataset')} "
        f"| lora={cfg.get('lora_mode_resolved')} | positions={overall.get('num_positions', 0)} ==="
    )
    fd_check = payload.get("fd_self_check")
    if fd_check:
        print(
            f"FD check (eps vs 2*eps): cos={fd_check.get('cos_sim'):.6f}, "
            f"rel_l2={fd_check.get('rel_l2'):.2e}"
        )
    proxy_fd_check = payload.get("proxy_fd_self_check")
    if proxy_fd_check:
        print(
            f"Proxy FD check (eps vs 2*eps): cos={proxy_fd_check.get('cos_sim'):.6f}, "
            f"rel_l2={proxy_fd_check.get('rel_l2'):.2e}"
        )
    structural = overall.get("structural", {})
    if structural:
        parts = [f"{k}={v:.4f}" for k, v in sorted(structural.items())]
        print("Structural:", " | ".join(parts))

    by_ent = payload.get("by_entropy", {})
    if by_ent:
        canonical = [b for b, _, _ in _ENTROPY_BUCKETS if b in by_ent]
        extras = [b for b in by_ent.keys() if b not in canonical]
        b_names = canonical + extras
        b_counts = {b: int(by_ent[b].get("num_positions", 0)) for b in b_names}
        print("Entropy bins: " + " | ".join(f"{b}={b_counts[b]}" for b in b_names))
    else:
        b_names = []
        b_counts = {}

    header = f"{'Surrogate':<28} {'ParetoEff':>10} {'Pearson':>10} {'Spearman':>10} {'Top1':>8} {'Sign':>8}"
    print(header)
    print("-" * len(header))
    for name, stats in overall.get("surrogates", {}).items():
        def _fmt(v):
            return f"{v:.4f}" if isinstance(v, (int, float)) else "  n/a "

        print(
            f"{name:<28} {_fmt(stats.get('pareto_eff')):>10} {_fmt(stats.get('pearson_topk')):>10} "
            f"{_fmt(stats.get('spearman_topk')):>10} {_fmt(stats.get('top1_match')):>8} "
            f"{_fmt(stats.get('sign_match')):>8}"
        )

    if by_ent:
        print("\nBy proxy entropy (pareto_eff):")
        col_hdrs = [f"{b}(n={b_counts[b]})" for b in b_names]
        sub_hdr = f"{'Surrogate':<28} " + " ".join(f"{lbl:>20}" for lbl in col_hdrs)
        print(sub_hdr)
        for name in overall.get("surrogates", {}).keys():
            vals = []
            for b in b_names:
                v = by_ent[b].get("surrogates", {}).get(name, {}).get("pareto_eff")
                vals.append(f"{v:.4f}" if isinstance(v, (int, float)) else "n/a")
            print(f"{name:<28} " + " ".join(f"{v:>20}" for v in vals))


def summarize_directory(summary_dir: Path) -> None:
    """Read all JSON files in summary_dir and print combined comparison tables."""
    if not summary_dir.is_dir():
        raise FileNotFoundError(f"Summary directory not found: {summary_dir}")
    json_files = sorted(p for p in summary_dir.glob("*.json") if p.is_file())
    if not json_files:
        print(f"No JSON diagnostic files found in {summary_dir}")
        return
    payloads: List[Tuple[str, Dict[str, Any]]] = []
    for jf in json_files:
        with jf.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        payloads.append((jf.stem, data))
        print_summary_table(data)

    print("\n==================== COMBINED PARETO_EFF SUMMARY ====================")
    all_surrogates: List[str] = []
    for _, p in payloads:
        for s_name in p.get("overall", {}).get("surrogates", {}).keys():
            if s_name not in all_surrogates:
                all_surrogates.append(s_name)

    cols = [name for name, _ in payloads]
    hdr = f"{'Surrogate':<28} " + " ".join(f"{c:>20}" for c in cols)
    print(hdr)
    print("-" * len(hdr))
    for s_name in all_surrogates:
        vals = []
        for _, p in payloads:
            v = p.get("overall", {}).get("surrogates", {}).get(s_name, {}).get("pareto_eff")
            vals.append(f"{v:.4f}" if isinstance(v, (int, float)) else "n/a")
        print(f"{s_name:<28} " + " ".join(f"{v:>20}" for v in vals))

    # Gate 2 Oracle Verdict summary (when proxy_exact_fd was evaluated)
    for name, p in payloads:
        surr_map = p.get("overall", {}).get("surrogates", {})
        if "proxy_exact_fd" in surr_map and "adfp_orig" in surr_map:
            oracle = surr_map["proxy_exact_fd"]
            adfp = surr_map["adfp_orig"]
            op = oracle.get("pareto_eff")
            ap = adfp.get("pareto_eff")
            print(f"\n=== GATE 2 CROSS-FAMILY ORACLE VERDICT ({name}) ===")
            print(
                f"Qwen_exact_FD (proxy_exact_fd): ParetoEff={op:.4f} | "
                f"Pearson={oracle.get('pearson_topk'):.4f} | Spearman={oracle.get('spearman_topk'):.4f}"
            )
            print(
                f"Qwen_adfp_orig (adfp_orig):     ParetoEff={ap:.4f} | "
                f"Pearson={adfp.get('pearson_topk'):.4f} | Spearman={adfp.get('spearman_topk'):.4f}"
            )
            if isinstance(op, (int, float)) and isinstance(ap, (int, float)):
                diff = op - ap
                verdict = (
                    "PASS (cross-family Sigma_h transfers positively)"
                    if diff > 0
                    else "FAIL (Sigma_h is architecture-specific; proxy_exact_fd < adfp_orig)"
                )
                print(f"Delta ParetoEff (Oracle - ADFP): {diff:+.4f} -> {verdict}")


def run_diagnostic(args: argparse.Namespace) -> Dict[str, Any]:
    """Run the Step 0 LoRA NTK alignment diagnostic."""
    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        # Keep fp32 exactness (avoid TF32 rounding during finite-diff JVP)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    traces_path, hash_path = _discover_traces_and_hash(
        args.exp_root, args.dataset, args.traces, args.hash_config
    )
    if hash_path is not None and hash_path.is_file():
        hash_cfg = load_hash_config(hash_path)
    else:
        hash_cfg = HashConfig(seed=42, gamma=0.5)

    teacher_spec = ModelSpec(name=args.teacher_model, dtype="bfloat16")
    teacher_tokenizer = load_tokenizer(teacher_spec, padding_side="left")
    teacher_model = load_causal_lm(teacher_spec)
    _maybe_resize_embeddings(teacher_model, len(teacher_tokenizer))
    teacher_model.eval().to(device)

    if traces_path is not None and traces_path.is_file():
        traces = read_jsonl_rows(traces_path)
    else:
        traces = _build_traces_from_dataset(
            args.dataset,
            args.dataset_path,
            teacher_model,
            teacher_tokenizer,
            args.num_traces,
            use_gold_solutions=args.use_gold_solutions,
            device=device,
        )
    traces = [r for r in traces if r.get("response")]
    if not traces:
        raise RuntimeError("No valid traces with responses found.")
    random.Random(args.seed).shuffle(traces)
    eval_traces = traces[: args.num_traces]

    student_spec = ModelSpec(name=args.student_model, dtype="float32")
    student_tokenizer = load_tokenizer(student_spec, padding_side="left")
    base_student = load_causal_lm(student_spec)
    _maybe_resize_embeddings(base_student, len(student_tokenizer))
    if hasattr(base_student, "config"):
        base_student.config.use_cache = False

    resolved_lora_mode = args.lora_mode
    ckpt_dir = (
        _discover_lora_checkpoint(args.exp_root, args.dataset, args.student_model, args.lora_dir)
        if args.lora_mode == "checkpoint"
        else None
    )

    if ckpt_dir is not None:
        student_model = PeftModel.from_pretrained(
            base_student, ckpt_dir, is_trainable=True, local_files_only=True
        )
        resolved_lora_mode = f"checkpoint({ckpt_dir.parent.name})"
    else:
        if args.lora_mode == "checkpoint":
            print(
                f"[Step 0] No checkpoint found for {args.student_model} ({args.dataset}); falling back to warmup={args.warmup_steps} steps.",
                flush=True,
            )
            resolved_lora_mode = f"warmup({args.warmup_steps})"
        lora_cfg = LoraConfig(
            r=128,
            lora_alpha=128,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=_LORA_TARGET_MODULES,
        )
        student_model = get_peft_model(base_student, lora_cfg)
        if args.lora_mode in ("warmup", "checkpoint") and args.warmup_steps > 0:
            student_model.to(device)
            _run_lora_warmup(
                student_model,
                student_tokenizer,
                traces[args.num_traces :] or traces,
                dataset=args.dataset,
                warmup_steps=args.warmup_steps,
                max_seq_len=args.max_seq_len,
                device=device,
            )
            resolved_lora_mode = f"warmup({args.warmup_steps})"

    student_model.eval().to(device)
    student_trainable: List[torch.nn.Parameter] = []
    for name, param in student_model.named_parameters():
        if "lora_" in name:
            param.requires_grad_(True)
            student_trainable.append(param)
        else:
            param.requires_grad_(False)
    student_orig_params = [p.detach().clone() for p in student_trainable]
    student_keep_kwargs = _detect_logits_to_keep_kwargs(student_model, 1)

    same_proxy_student = resolve_local_model_path(
        args.proxy_model, label="proxy"
    ) == resolve_local_model_path(args.student_model, label="student")

    oracle_proxy_active = bool(args.oracle_proxy_lora and not same_proxy_student)
    resolved_proxy_lora_mode = "disabled"
    proxy_trainable: List[torch.nn.Parameter] = []
    proxy_orig_params: List[torch.Tensor] = []
    proxy_keep_kwargs: dict[str, Any] = {}
    if same_proxy_student:
        proxy_model = student_model
        proxy_tokenizer = student_tokenizer
    else:
        proxy_dtype = "float32" if oracle_proxy_active else "bfloat16"
        proxy_spec = ModelSpec(name=args.proxy_model, dtype=proxy_dtype)
        proxy_tokenizer = load_tokenizer(proxy_spec, padding_side="left")
        proxy_model = load_causal_lm(proxy_spec)
        _maybe_resize_embeddings(proxy_model, len(proxy_tokenizer))
        if oracle_proxy_active:
            if hasattr(proxy_model, "config"):
                proxy_model.config.use_cache = False
            p_ckpt_dir = (
                _discover_lora_checkpoint(
                    args.exp_root, args.dataset, args.proxy_model, args.proxy_lora_dir
                )
                if args.proxy_lora_mode == "checkpoint"
                else None
            )
            if p_ckpt_dir is not None:
                proxy_model = PeftModel.from_pretrained(
                    proxy_model, p_ckpt_dir, is_trainable=True, local_files_only=True
                )
                resolved_proxy_lora_mode = f"checkpoint({p_ckpt_dir.parent.name})"
            else:
                if args.proxy_lora_mode == "checkpoint":
                    print(
                        f"[Gate 2] No proxy checkpoint found for {args.proxy_model} ({args.dataset}); "
                        f"falling back to warmup={args.warmup_steps} steps.",
                        flush=True,
                    )
                p_lora_cfg = LoraConfig(
                    r=128,
                    lora_alpha=128,
                    lora_dropout=0.0,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=_LORA_TARGET_MODULES,
                )
                proxy_model = get_peft_model(proxy_model, p_lora_cfg)
                if args.proxy_lora_mode in ("warmup", "checkpoint") and args.warmup_steps > 0:
                    proxy_model.to(device)
                    _run_lora_warmup(
                        proxy_model,
                        proxy_tokenizer,
                        traces[args.num_traces :] or traces,
                        dataset=args.dataset,
                        warmup_steps=args.warmup_steps,
                        max_seq_len=args.max_seq_len,
                        device=device,
                    )
                    resolved_proxy_lora_mode = f"warmup({args.warmup_steps})"
                else:
                    resolved_proxy_lora_mode = "init"
            proxy_model.eval().to(device)
            for p_name, p_param in proxy_model.named_parameters():
                is_lora = "lora_" in p_name
                p_param.requires_grad_(is_lora)
                if is_lora:
                    proxy_trainable.append(p_param)
            proxy_orig_params = [p.detach().clone() for p in proxy_trainable]
            proxy_keep_kwargs = _detect_logits_to_keep_kwargs(proxy_model, 1)
        else:
            proxy_model.eval().to(device)

    # Unembedding matrices (float32 on GPU)
    W_p_raw = proxy_model.get_output_embeddings().weight.detach().to(device=device, dtype=torch.float32)
    W_p_norm = F.normalize(W_p_raw, dim=-1)
    mean_wp_norm_sq = float(W_p_raw.pow(2).sum(dim=-1).mean().item())

    W_t_raw = teacher_model.get_output_embeddings().weight.detach().to(device=device, dtype=torch.float32)
    W_t_norm = F.normalize(W_t_raw, dim=-1)

    # Hook final RMSNorm on student (used for lora_ww_rmsnorm_full when proxy == student)
    final_norm = _find_final_norm(student_model)
    norm_gamma = (
        final_norm.weight.detach().to(device=device, dtype=torch.float32)
        if final_norm is not None
        else None
    )
    hook_state: Dict[str, torch.Tensor | None] = {"x": None}
    hook_handle = None
    if final_norm is not None and same_proxy_student:
        def _pre_hook(_mod, inputs):
            if inputs and torch.is_grad_enabled():
                hook_state["x"] = inputs[0].detach()
            return None
        hook_handle = final_norm.register_forward_pre_hook(_pre_hook)

    hash_fn = BigramHash(
        hash_cfg,
        vocab_size=len(teacher_tokenizer),
        excluded_token_ids=getattr(teacher_tokenizer, "all_special_ids", None),
    )

    # Token mappings (always align teacher <-> student via compute_overlap)
    t2s_overlap = compute_overlap(teacher_tokenizer, student_tokenizer)
    t2s_map = t2s_overlap.source_to_target.to(device)
    t_vocab = len(teacher_tokenizer)
    if t2s_map.shape[0] < t_vocab:
        pad_t = torch.full((t_vocab,), -1, device=device, dtype=torch.long)
        pad_t[: t2s_map.shape[0]] = t2s_map
        t2s_map = pad_t
    else:
        t2s_map = t2s_map[:t_vocab]

    s_vocab = len(student_tokenizer)
    s_shared_mask = torch.zeros(s_vocab, dtype=torch.bool, device=device)
    s_vocab_dict = student_tokenizer.get_vocab()
    for tok_str, idx in s_vocab_dict.items():
        if tok_str in t2s_overlap.shared_token_strings and idx < s_vocab:
            s_shared_mask[idx] = True

    s_map_idx = t2s_map.clone()
    s_map_idx[s_map_idx < 0] = s_vocab

    if oracle_proxy_active:
        t2p_overlap = compute_overlap(teacher_tokenizer, proxy_tokenizer)
        t2p_map = t2p_overlap.source_to_target.to(device)
        if t2p_map.shape[0] < t_vocab:
            pad_tp = torch.full((t_vocab,), -1, device=device, dtype=torch.long)
            pad_tp[: t2p_map.shape[0]] = t2p_map
            t2p_map = pad_tp
        else:
            t2p_map = t2p_map[:t_vocab]

        p_vocab_len = len(proxy_tokenizer)
        p_shared_mask = torch.zeros(p_vocab_len, dtype=torch.bool, device=device)
        for tok_str, idx in proxy_tokenizer.get_vocab().items():
            if tok_str in t2p_overlap.shared_token_strings and idx < p_vocab_len:
                p_shared_mask[idx] = True
        p_map_idx = t2p_map.clone()
        p_map_idx[p_map_idx < 0] = p_vocab_len
    else:
        t2p_map = None
        p_shared_mask = None
        p_map_idx = None

    add_system = args.dataset == "oasst1"
    builder = PromptBuilder(system_prompt=OASST1_SYSTEM_PROMPT if add_system else None)
    rng = random.Random(args.seed)

    # Sample positions evenly across eval_traces
    per_trace = max(1, (args.num_positions + len(eval_traces) - 1) // len(eval_traces))
    records: List[Dict[str, Any]] = []
    proxy_records: List[Dict[str, Any]] = []
    collect_proxy_eval = bool(oracle_proxy_active and args.proxy_output is not None)
    fd_self_check: Dict[str, float] | None = None
    proxy_fd_self_check: Dict[str, float] | None = None

    pbar = tqdm(total=args.num_positions, desc=f"Step 0 NTK ({Path(args.student_model).name})")
    try:
        for row in eval_traces:
            if len(records) >= args.num_positions:
                break
            resp_txt = row.get("response") or ""
            if not resp_txt:
                continue

            prompt_t = _prompt_from_row(builder, teacher_tokenizer, row, add_system=add_system)
            full_t = prompt_t + resp_txt
            t_enc = teacher_tokenizer(full_t, add_special_tokens=False, return_offsets_mapping=True)
            t_ids_list = t_enc["input_ids"]
            t_offsets = t_enc["offset_mapping"]
            if len(t_ids_list) < 4:
                continue

            prompt_s = _prompt_from_row(builder, student_tokenizer, row, add_system=add_system)
            full_s = prompt_s + resp_txt
            s_enc = student_tokenizer(full_s, add_special_tokens=False, return_offsets_mapping=True)
            s_ids_list = s_enc["input_ids"]
            s_offsets = s_enc["offset_mapping"]
            s_end_to_idx = {int(end): i for i, (_, end) in enumerate(s_offsets)}
            s_enc_len = len(s_ids_list)

            # Align teacher response token positions to student (and proxy when oracle active)
            resp_start_t = len(prompt_t)
            resp_start_s = len(prompt_s)
            if oracle_proxy_active:
                prompt_p = _prompt_from_row(builder, proxy_tokenizer, row, add_system=add_system)
                full_p = prompt_p + resp_txt
                p_enc = proxy_tokenizer(full_p, add_special_tokens=False, return_offsets_mapping=True)
                p_ids_list = p_enc["input_ids"]
                p_offsets = p_enc["offset_mapping"]
                p_end_to_idx = {int(end): i for i, (_, end) in enumerate(p_offsets)}
                p_enc_len = len(p_ids_list)
                resp_start_p = len(prompt_p)
            else:
                p_ids_list = []
                p_end_to_idx = {}
                p_enc_len = 0
                resp_start_p = 0

            aligned_pairs = []
            for t_pos, (_, t_end) in enumerate(t_offsets):
                if t_end <= resp_start_t or t_pos < 1 or t_pos >= len(t_ids_list) - 1:
                    continue
                rel_end = int(t_end) - resp_start_t
                s_pos = s_end_to_idx.get(resp_start_s + rel_end)
                if s_pos is None or not (1 <= s_pos < s_enc_len - 1):
                    continue
                if oracle_proxy_active:
                    p_pos = p_end_to_idx.get(resp_start_p + rel_end)
                    if p_pos is None or not (1 <= p_pos < p_enc_len - 1):
                        continue
                    aligned_pairs.append((t_pos, s_pos, p_pos))
                else:
                    aligned_pairs.append((t_pos, s_pos, -1))

            # Truncate candidate positions to max_seq_len
            aligned_pairs = [
                (tp, sp, pp)
                for tp, sp, pp in aligned_pairs
                if tp < args.max_seq_len and sp < args.max_seq_len and (not oracle_proxy_active or pp < args.max_seq_len)
            ]
            if not aligned_pairs:
                continue

            chosen = (
                aligned_pairs
                if len(aligned_pairs) <= per_trace
                else rng.sample(aligned_pairs, per_trace)
            )

            t_prefix_full = torch.tensor([t_ids_list[: args.max_seq_len]], dtype=torch.long, device=device)
            with torch.inference_mode():
                teacher_logits_seq = teacher_model(input_ids=t_prefix_full, use_cache=False).logits[0].float()
                if same_proxy_student:
                    with student_model.disable_adapter():
                        proxy_logits_seq = student_model(
                            input_ids=t_prefix_full, use_cache=False
                        ).logits[0].float()
                elif oracle_proxy_active:
                    with proxy_model.disable_adapter():
                        proxy_logits_seq = proxy_model(
                            input_ids=t_prefix_full, use_cache=False
                        ).logits[0].float()
                else:
                    proxy_logits_seq = proxy_model(input_ids=t_prefix_full, use_cache=False).logits[0].float()

            for t_pos, s_pos, p_pos in chosen:
                if len(records) >= args.num_positions:
                    break

                # Bigram (t_pos - 1, t_pos) predicts token at t_pos + 1
                bigram = torch.tensor(
                    [[int(t_ids_list[t_pos - 1]), int(t_ids_list[t_pos])]],
                    dtype=torch.long,
                    device=device,
                )
                teacher_mask = hash_fn.mask_batch(bigram, device=device, dtype=torch.bool)[0]

                s_prefix = torch.tensor(
                    [s_ids_list[: s_pos + 1]], dtype=torch.long, device=device
                )

                s_vocab = student_model.get_output_embeddings().weight.shape[0]
                t_vocab_m = teacher_mask.shape[0]
                s_green = torch.zeros(s_vocab + 1, device=device, dtype=torch.bool)
                s_green.scatter_(0, s_map_idx[:t_vocab_m], teacher_mask[:t_vocab_m])
                s_green = s_green[:s_vocab]
                s_shared = s_shared_mask[:s_vocab]

                def _loss_fn(logits_1d: torch.Tensor) -> torch.Tensor:
                    q_s = F.softmax(logits_1d, dim=-1)
                    g_mass = (q_s * s_green.to(q_s.dtype)).sum()
                    s_mass = (q_s * s_shared.to(q_s.dtype)).sum().clamp(min=1e-12)
                    return g_mass / s_mass

                hook_state["x"] = None
                delta_exact, _, _, grad_norm = compute_exact_lora_ntk(
                    student_model,
                    s_prefix,
                    s_pos,
                    _loss_fn,
                    eps=1e-3,
                    trainable_params=student_trainable,
                    orig_params=student_orig_params,
                    keep_kwargs=student_keep_kwargs,
                )
                if grad_norm == 0.0:
                    continue

                x_pre_norm = None
                if hook_state["x"] is not None:
                    x_pre_norm = hook_state["x"][0, s_pos, :]

                if fd_self_check is None:
                    delta_2eps, _, _, _ = compute_exact_lora_ntk(
                        student_model,
                        s_prefix,
                        s_pos,
                        _loss_fn,
                        eps=2e-3,
                        trainable_params=student_trainable,
                        orig_params=student_orig_params,
                        keep_kwargs=student_keep_kwargs,
                    )
                    cos_chk = float(
                        F.cosine_similarity(delta_exact.unsqueeze(0), delta_2eps.unsqueeze(0)).item()
                    )
                    rel_l2 = float(
                        (delta_exact - delta_2eps).norm().item()
                        / max(delta_exact.norm().item(), 1e-12)
                    )
                    fd_self_check = {"cos_sim": cos_chk, "rel_l2": rel_l2}

                t_logits_raw_pos = teacher_logits_seq[t_pos]
                t_logits_pos = t_logits_raw_pos / max(args.temperature, 1e-6)
                p_logits_pos = proxy_logits_seq[t_pos]

                v_p = min(p_logits_pos.numel(), teacher_mask.numel())
                q_proxy = F.softmax(p_logits_pos[:v_p], dim=-1)
                m_proxy = teacher_mask[:v_p].float()
                L_proxy = (q_proxy * m_proxy).sum()
                proxy_entropy = float(
                    (-(q_proxy * torch.log(q_proxy.clamp(min=1e-12))).sum()).item()
                )

                surrogates, struct_stats = _compute_surrogates(
                    q_proxy=q_proxy,
                    m_proxy=m_proxy,
                    L_proxy=L_proxy,
                    teacher_logits=t_logits_pos[:v_p],
                    teacher_logits_raw=t_logits_raw_pos,
                    W_p_raw=W_p_raw,
                    W_p_norm=W_p_norm,
                    mean_wp_norm_sq=mean_wp_norm_sq,
                    W_t_norm=W_t_norm,
                    norm_gamma=norm_gamma,
                    x_pre_norm=x_pre_norm,
                    topk=args.topk,
                    alphas=args.alphas,
                    self_taus=args.self_taus,
                )

                if oracle_proxy_active:
                    p_prefix = torch.tensor(
                        [p_ids_list[: p_pos + 1]], dtype=torch.long, device=device
                    )
                    p_vocab_out = proxy_model.get_output_embeddings().weight.shape[0]
                    p_green = torch.zeros(p_vocab_out + 1, device=device, dtype=torch.bool)
                    p_green.scatter_(0, p_map_idx[:t_vocab_m], teacher_mask[:t_vocab_m])
                    p_green = p_green[:p_vocab_out]
                    p_shared = p_shared_mask[:p_vocab_out]

                    def _proxy_loss_fn(logits_1d: torch.Tensor) -> torch.Tensor:
                        q_p = F.softmax(logits_1d, dim=-1)
                        g_mass = (q_p * p_green.to(q_p.dtype)).sum()
                        s_mass = (q_p * p_shared.to(q_p.dtype)).sum().clamp(min=1e-12)
                        return g_mass / s_mass

                    delta_proxy_exact, _, _, p_grad_norm = compute_exact_lora_ntk(
                        proxy_model,
                        p_prefix,
                        p_pos,
                        _proxy_loss_fn,
                        eps=1e-3,
                        trainable_params=proxy_trainable,
                        orig_params=proxy_orig_params,
                        keep_kwargs=proxy_keep_kwargs,
                    )
                    if proxy_fd_self_check is None and p_grad_norm > 0.0:
                        delta_p_2eps, _, _, _ = compute_exact_lora_ntk(
                            proxy_model,
                            p_prefix,
                            p_pos,
                            _proxy_loss_fn,
                            eps=2e-3,
                            trainable_params=proxy_trainable,
                            orig_params=proxy_orig_params,
                            keep_kwargs=proxy_keep_kwargs,
                        )
                        p_cos = float(
                            F.cosine_similarity(
                                delta_proxy_exact.unsqueeze(0), delta_p_2eps.unsqueeze(0)
                            ).item()
                        )
                        p_rel = float(
                            (delta_proxy_exact - delta_p_2eps).norm().item()
                            / max(delta_proxy_exact.norm().item(), 1e-12)
                        )
                        proxy_fd_self_check = {"cos_sim": p_cos, "rel_l2": p_rel}

                    valid_tp = (t2p_map[:v_p] >= 0) & (t2p_map[:v_p] < delta_proxy_exact.numel())
                    proxy_exact_fd_t = torch.zeros_like(surrogates["adfp_orig"])
                    proxy_exact_fd_t[:v_p][valid_tp] = delta_proxy_exact[t2p_map[:v_p][valid_tp]]
                    surrogates["proxy_exact_fd"] = proxy_exact_fd_t

                # Candidate set: top-k teacher tokens mapped to student vocab
                k = min(args.topk, v_p)
                cand_t_idx = t_logits_pos[:v_p].topk(k).indices
                mapped = t2s_map[cand_t_idx]
                valid = (mapped >= 0) & (mapped < delta_exact.numel())
                cand_t_idx = cand_t_idx[valid]
                cand_s_idx = mapped[valid]

                if cand_t_idx.numel() < 4:
                    continue

                p_cand = F.softmax(t_logits_pos[cand_t_idx], dim=-1)
                d_exact_cand = delta_exact[cand_s_idx]
                pos_metrics = _score_surrogates_on_cpu(
                    surrogates, cand_t_idx, p_cand, d_exact_cand
                )

                records.append(
                    {
                        "proxy_entropy": proxy_entropy,
                        "grad_norm": grad_norm,
                        "metrics": pos_metrics,
                        "structural": struct_stats,
                    }
                )

                if collect_proxy_eval and p_grad_norm > 0.0:
                    p_cand_t = t_logits_pos[:v_p].topk(k).indices
                    p_mapped = t2p_map[p_cand_t]
                    p_valid = (p_mapped >= 0) & (p_mapped < delta_proxy_exact.numel())
                    p_cand_t = p_cand_t[p_valid]
                    p_cand_p = p_mapped[p_valid]
                    if p_cand_t.numel() >= 4:
                        p_w_proxy = F.softmax(t_logits_pos[p_cand_t], dim=-1)
                        d_p_exact_cand = delta_proxy_exact[p_cand_p]
                        p_pos_metrics = _score_surrogates_on_cpu(
                            surrogates,
                            p_cand_t,
                            p_w_proxy,
                            d_p_exact_cand,
                            exclude=("proxy_exact_fd",),
                        )
                        proxy_records.append(
                            {
                                "proxy_entropy": proxy_entropy,
                                "grad_norm": p_grad_norm,
                                "metrics": p_pos_metrics,
                                "structural": struct_stats,
                            }
                        )

                pbar.update(1)
    finally:
        pbar.close()
        if hook_handle is not None:
            hook_handle.remove()

    surrogate_names = list(records[0]["metrics"].keys()) if records else []
    overall = _summarize_metric_list(records, surrogate_names)
    by_entropy: Dict[str, Any] = {}
    for b_label, lo, hi in _ENTROPY_BUCKETS:
        bucket_recs = [r for r in records if lo <= r["proxy_entropy"] < hi]
        by_entropy[b_label] = _summarize_metric_list(bucket_recs, surrogate_names)

    payload: Dict[str, Any] = {
        "config": {
            "dataset": args.dataset,
            "student_model": args.student_model,
            "proxy_model": args.proxy_model,
            "teacher_model": args.teacher_model,
            "same_proxy_student": same_proxy_student,
            "lora_mode_requested": args.lora_mode,
            "lora_mode_resolved": resolved_lora_mode,
            "oracle_proxy_lora": oracle_proxy_active,
            "proxy_lora_mode_resolved": resolved_proxy_lora_mode,
            "traces_path": str(traces_path) if traces_path else "generated",
            "hash_path": str(hash_path) if hash_path else "default(seed=42,gamma=0.5)",
            "topk": args.topk,
            "alphas": list(args.alphas),
            "self_taus": list(args.self_taus),
            "temperature": args.temperature,
            "seed": args.seed,
        },
        "fd_self_check": fd_self_check,
        "proxy_fd_self_check": proxy_fd_self_check,
        "overall": overall,
        "by_entropy": by_entropy,
    }

    if args.output is not None:
        _atomic_write_json(args.output, payload)
    print_summary_table(payload)

    if collect_proxy_eval and args.proxy_output is not None and proxy_records:
        p_surr_names = list(proxy_records[0]["metrics"].keys())
        p_overall = _summarize_metric_list(proxy_records, p_surr_names)
        p_by_ent: Dict[str, Any] = {}
        for b_label, lo, hi in _ENTROPY_BUCKETS:
            b_recs = [r for r in proxy_records if lo <= r["proxy_entropy"] < hi]
            p_by_ent[b_label] = _summarize_metric_list(b_recs, p_surr_names)
        proxy_payload: Dict[str, Any] = {
            "config": {
                "dataset": args.dataset,
                "student_model": args.proxy_model,
                "proxy_model": args.proxy_model,
                "teacher_model": args.teacher_model,
                "same_proxy_student": True,
                "lora_mode_requested": args.proxy_lora_mode,
                "lora_mode_resolved": resolved_proxy_lora_mode,
                "oracle_proxy_lora": False,
                "proxy_lora_mode_resolved": "self",
                "traces_path": str(traces_path) if traces_path else "generated",
                "hash_path": str(hash_path) if hash_path else "default(seed=42,gamma=0.5)",
                "topk": args.topk,
                "alphas": list(args.alphas),
                "self_taus": list(args.self_taus),
                "temperature": args.temperature,
                "seed": args.seed,
            },
            "fd_self_check": proxy_fd_self_check,
            "overall": p_overall,
            "by_entropy": p_by_ent,
        }
        _atomic_write_json(args.proxy_output, proxy_payload)
        print_summary_table(proxy_payload)

    del student_model, teacher_model
    if not same_proxy_student:
        del proxy_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return payload


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for Step 0 diagnostic."""
    parser = argparse.ArgumentParser(
        description="Step 0 diagnostic: exact 1-step LoRA NTK alignment vs ADFP & LoRA-ADFP."
    )
    parser.add_argument("--summarize-dir", type=Path, default=None)
    parser.add_argument("--dataset", type=str, default="gsm8k", choices=["gsm8k", "oasst1"])
    parser.add_argument("--student-model", type=str, default="models/Qwen2.5-3B")
    parser.add_argument("--proxy-model", type=str, default="models/Qwen2.5-3B")
    parser.add_argument("--teacher-model", type=str, default="models/DeepSeek-R1-Distill-Qwen-7B")
    parser.add_argument("--exp-root", type=Path, default=Path("experiments"))
    parser.add_argument("--traces", type=Path, default=None)
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--hash-config", type=Path, default=None)
    parser.add_argument(
        "--lora-mode",
        type=str,
        default="checkpoint",
        choices=["init", "warmup", "checkpoint"],
    )
    parser.add_argument("--lora-dir", type=Path, default=None)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--num-traces", type=int, default=32)
    parser.add_argument("--num-positions", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=1536)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        default=[0.2, 0.4, 0.6, 0.8],
        help="Damping/shrinkage weights for (1 - alpha) * r + alpha * WW^T r.",
    )
    parser.add_argument(
        "--self-taus",
        nargs="+",
        type=float,
        default=[1.0, 1.5, 2.0],
        help="Temperatures for Gate 1 zero-cost teacher self-proxy baselines.",
    )
    parser.add_argument(
        "--oracle-proxy-lora",
        action="store_true",
        help="Gate 2: compute exact LoRA NTK on proxy model and evaluate on student ground-truth.",
    )
    parser.add_argument(
        "--proxy-lora-mode",
        type=str,
        default="checkpoint",
        choices=["init", "warmup", "checkpoint"],
    )
    parser.add_argument("--proxy-lora-dir", type=Path, default=None)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-gold-solutions", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--proxy-output",
        type=Path,
        default=None,
        help="Optional output JSON for Gate 1 metrics evaluated on the proxy LoRA when --oracle-proxy-lora is active.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.summarize_dir is not None:
        summarize_directory(args.summarize_dir)
        return
    run_diagnostic(args)


if __name__ == "__main__":
    main()
