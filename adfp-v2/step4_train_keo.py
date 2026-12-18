"""Step 4: Decision-Focused Primal-Dual Offline Training for KEO-ADFP.

Updates:
- Optional extraction & caching of pre-RMSNorm norm ||x_t||_2 (fp32) and
  post-RMSNorm final hidden state h_t (bf16) in the same single Teacher pass.
- Ablation flags: --use_x_norm, --use_hidden_state, --hidden_bottleneck,
  --hidden_cond_mode (film|add), --hidden_dropout, --extract_hidden,
  --overwrite_extract_cache.
- Fixed weighted_cosine_score / evaluate_split masking near-deterministic
  positions (vd, vt > 1e-10) so Oracle reports cos = 1.0000 cleanly.
- Exact-KL checkpoint selection (gain_at_exact_kl at KL == tau inside KL band).
- Amplitude regularization (--delta_reg) and end-of-run benchmark.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import os
import random
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from models.keo_operator import KEOOperator, TeacherGeometry, _get_final_norm_module
except ImportError:
    from keo_operator import KEOOperator, TeacherGeometry, _get_final_norm_module

try:
    from hashing import bigram_mask_for_ids, compute_mask_sha256
except ImportError:
    from utils.hashing import bigram_mask_for_ids, compute_mask_sha256


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_and_tokenize_rollouts(path: str, tokenizer) -> List[np.ndarray]:
    """Khớp chính xác quy ước tokenize của Step 2 và Step 3."""
    opener = gzip.open if path.endswith(".gz") else open
    seqs = []
    with opener(path, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            rec = json.loads(line)
            assert rec["sample_id"] == idx, f"sample_id mismatch at line {idx}"
            p_ids = tokenizer.encode(rec["prompt"], add_special_tokens=False)
            r_ids = tokenizer.encode(rec["response"], add_special_tokens=False)
            seqs.append(np.asarray(p_ids + r_ids, dtype=np.int32))
    return seqs


def unpack_topk_ids(vocab_map: torch.Tensor, topk_ids_local: torch.Tensor) -> torch.Tensor:
    if vocab_map.numel() > 0:
        return vocab_map[topk_ids_local.to(torch.int64)].to(torch.int64)
    return topk_ids_local.to(torch.int64)


def dequantize_delta(blob: dict) -> torch.Tensor:
    """Giải lượng tử delta_q -> fp32 (hỗ trợ cả [N, k] OOB và [N, M, k] Multi-M)."""
    return blob["delta_q"].float() * blob["delta_scale"].float().unsqueeze(-1)


def verify_and_build_masks(
    blob: dict,
    seqs: List[np.ndarray],
    topk_ids_all: torch.Tensor,
    tag: str,
) -> torch.Tensor:
    """Tái tạo mask trên đầy đủ k_cache bằng BigramHash và đối chiếu mask_sha256."""
    header = blob["header"]
    meta = blob["meta"]
    w = int(header["window_w"])
    assert w == 2, f"BigramHash yêu cầu window_w=2, nhưng {tag} có window_w={w}"

    sample_ids = meta["sample_id"].numpy()
    pos_ts = meta["pos_t"].numpy().astype(np.int64)
    secret_keys = meta["secret_key"]
    gamma = float(header["gamma"])
    excluded = header.get("excluded_token_ids", None)

    N = len(sample_ids)
    bigrams_np = np.stack(
        [seqs[int(sample_ids[i])][int(pos_ts[i]) - w : int(pos_ts[i])] for i in range(N)]
    )
    mask_topk = bigram_mask_for_ids(
        torch.from_numpy(bigrams_np),
        secret_keys,
        topk_ids_all,
        gamma=gamma,
        excluded_token_ids=excluded,
    )

    expected_sha = header.get("mask_sha256")
    if expected_sha is not None:
        got_sha = compute_mask_sha256(mask_topk)
        assert got_sha == expected_sha, (
            f"[{tag}] mask_sha256 MISMATCH! expected={expected_sha[:16]} vs got={got_sha[:16]}. "
            "Kiểm tra lại rollouts_path, excluded_token_ids hoặc BigramHash."
        )
        print(
            f"[{tag}] mask_sha256 verified ({got_sha[:16]}...) | "
            f"green_rate={mask_topk.float().mean().item():.4f}"
        )
    return mask_topk


@torch.inference_mode()
def gather_teacher_logits_one_pass(
    teacher_model: str,
    seqs: List[np.ndarray],
    splits: Dict[str, Tuple[np.ndarray, np.ndarray, torch.Tensor]],
    batch_size: int,
    lm_head_chunk: int,
    attn_impl: str,
    device: torch.device,
    extract_hidden: bool = False,
) -> Tuple[
    TeacherGeometry,
    Dict[str, torch.Tensor],
    Optional[Dict[str, torch.Tensor]],
    Optional[Dict[str, torch.Tensor]],
]:
    """
    Forward Base Teacher đúng 1 lượt (bf16, sdpa/eager, không FlashAttention):
      1. Trích TeacherGeometry tĩnh (w_tilde_unit, w_tilde_norm, lm_bias).
      2. Gom mọi (pos_t, topk_ids) theo sample_id và dùng torch.gather lấy đúng
         topk_logits khớp 1-1 với delta_exact.
      3. Nếu extract_hidden=True: lưu thêm h_t (post-RMSNorm, bf16) và
         ||x_t||_2 (pre-RMSNorm, fp32) qua 1 forward_pre_hook tạm thời trên norm cuối.
      4. Giải phóng hoàn toàn Teacher khỏi VRAM ngay sau đó.
    """
    print(
        f"[Teacher] Loading {teacher_model} (bf16, attn_impl={attn_impl}, "
        f"extract_hidden={extract_hidden})..."
    )
    model = AutoModelForCausalLM.from_pretrained(
        teacher_model,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        device_map={"": device},
    ).eval()

    geometry = TeacherGeometry.extract_from_model(
        model, unit_dtype=torch.bfloat16, device=device
    )

    backbone = getattr(model, model.base_model_prefix)
    lm_head = model.get_output_embeddings()
    d_hidden = geometry.d_model

    tokenizer = AutoTokenizer.from_pretrained(teacher_model)
    eos_id = tokenizer.eos_token_id
    if isinstance(eos_id, list):
        eos_id = eos_id[0]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (eos_id or 0)

    by_sid: Dict[int, List[Tuple[str, int, int]]] = defaultdict(list)
    out_logits: Dict[str, torch.Tensor] = {}
    out_hidden: Optional[Dict[str, torch.Tensor]] = {} if extract_hidden else None
    out_x_norm: Optional[Dict[str, torch.Tensor]] = {} if extract_hidden else None

    for split_name, (sample_ids, pos_ts, topk_ids) in splits.items():
        N, k_cache = topk_ids.shape
        out_logits[split_name] = torch.empty((N, k_cache), dtype=torch.float32)
        if extract_hidden:
            out_hidden[split_name] = torch.empty((N, d_hidden), dtype=torch.bfloat16)
            out_x_norm[split_name] = torch.empty((N,), dtype=torch.float32)
        for idx in range(N):
            by_sid[int(sample_ids[idx])].append((split_name, idx, int(pos_ts[idx])))

    captured: Dict[str, torch.Tensor] = {}
    hook_handle = None
    if extract_hidden:
        norm_mod = _get_final_norm_module(model)

        def _pre_norm_hook(_mod, inp, kw):
            captured["x_pre"] = inp[0] if inp else kw.get("hidden_states")

        hook_handle = norm_mod.register_forward_pre_hook(_pre_norm_hook, with_kwargs=True)

    active_sids = sorted(by_sid.keys(), key=lambda s: len(seqs[s]), reverse=True)
    print(f"[Teacher] Single-pass forward on {len(active_sids)} unique sequences...")

    try:
        for b0 in tqdm(range(0, len(active_sids), batch_size), desc="Teacher gather logits"):
            batch_sids = active_sids[b0 : b0 + batch_size]
            batch_seqs = [seqs[s] for s in batch_sids]
            max_len = max(len(s) for s in batch_seqs)

            input_ids = torch.full((len(batch_seqs), max_len), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((len(batch_seqs), max_len), dtype=torch.long)
            for i, s in enumerate(batch_seqs):
                input_ids[i, : len(s)] = torch.from_numpy(s)
                attn_mask[i, : len(s)] = 1

            hidden = backbone(
                input_ids=input_ids.to(device, non_blocking=True),
                attention_mask=attn_mask.to(device, non_blocking=True),
                use_cache=False,
            ).last_hidden_state

            x_pre = captured.pop("x_pre", None) if extract_hidden else None
            if extract_hidden:
                if x_pre is None or x_pre.shape != hidden.shape:
                    raise RuntimeError(
                        "Không bắt được tensor x_pre đúng shape [B, L, d] trước lớp norm cuối."
                    )

            h_sel_list, x_sel_list, tk_sel_list, refs = [], [], [], []
            for i, sid in enumerate(batch_sids):
                for split_name, row_idx, pos_t in by_sid[sid]:
                    h_sel_list.append(hidden[i, pos_t - 1])
                    if extract_hidden:
                        x_sel_list.append(x_pre[i, pos_t - 1])
                    tk_sel_list.append(splits[split_name][2][row_idx])
                    refs.append((split_name, row_idx))

            h_sel = torch.stack(h_sel_list, dim=0)
            tk_sel = torch.stack(tk_sel_list, dim=0).to(device, non_blocking=True)

            gathered_chunks = []
            for c0 in range(0, h_sel.shape[0], lm_head_chunk):
                c1 = min(c0 + lm_head_chunk, h_sel.shape[0])
                logits_c = lm_head(h_sel[c0:c1]).float()
                gathered_chunks.append(
                    torch.gather(logits_c, dim=-1, index=tk_sel[c0:c1]).cpu()
                )
            gathered = torch.cat(gathered_chunks, dim=0)

            h_cpu = h_sel.to(torch.bfloat16).cpu() if extract_hidden else None
            xn_cpu = (
                torch.stack(x_sel_list, dim=0).float().norm(dim=-1).cpu()
                if extract_hidden
                else None
            )

            for j, (split_name, row_idx) in enumerate(refs):
                out_logits[split_name][row_idx] = gathered[j]
                if extract_hidden:
                    out_hidden[split_name][row_idx] = h_cpu[j]
                    out_x_norm[split_name][row_idx] = xn_cpu[j]

            del x_pre
    finally:
        if hook_handle is not None:
            hook_handle.remove()
        captured.clear()

    del model, backbone, lm_head
    gc.collect()
    torch.cuda.empty_cache()
    print("[Teacher] Unloaded Teacher from VRAM. Geometry retained on GPU.")
    return geometry, out_logits, out_hidden, out_x_norm


def normalize_deltas_global(
    delta_train: torch.Tensor,
    delta_val: torch.Tensor,
    lora_id_train: Optional[torch.Tensor],
    lora_id_val: Optional[torch.Tensor],
    clip_quantile: float = 0.99,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """
    Chuẩn hóa toàn cục (tuyệt đối KHÔNG chuẩn hóa per-token):
      - Chỉ tính ngưỡng cắt L2 (p99) và độ lệch chuẩn toàn cục sigma_m trên TRAIN.
      - Cắt ngoại lệ L2 tại p99 trên train, rồi chia cả train và val theo sigma_m.
    """
    stats = {"clip_quantile": clip_quantile, "groups": {}}

    if delta_train.ndim == 3:
        M = delta_train.shape[1]
        tr_parts, va_parts = [], []
        for j in range(M):
            d_tr = delta_train[:, j, :].clone()
            d_va = delta_val[:, j, :].clone()
            norms = d_tr.norm(dim=-1)
            p99 = float(torch.quantile(norms, clip_quantile).item())
            scale = (p99 / norms.clamp_min(1e-12)).clamp_max(1.0)
            d_tr_clip = d_tr * scale.unsqueeze(-1)
            sigma = float(d_tr_clip.std().clamp_min(1e-12).item())

            tr_parts.append(d_tr_clip / sigma)
            va_parts.append(d_va / sigma)
            stats["groups"][f"m{j}"] = {"p99": p99, "sigma": sigma}

        return (
            torch.stack(tr_parts, dim=0).mean(dim=0),
            torch.stack(va_parts, dim=0).mean(dim=0),
            stats,
        )

    tr_out = torch.empty_like(delta_train)
    va_out = torch.empty_like(delta_val)

    if lora_id_train is None:
        lid_tr = torch.zeros(delta_train.shape[0], dtype=torch.long)
        lid_va = torch.zeros(delta_val.shape[0], dtype=torch.long)
    else:
        lid_tr = lora_id_train.long()
        lid_va = lora_id_val.long()

    unique_m = torch.unique(lid_tr).tolist()
    global_sigma_fallback = float(delta_train.std().clamp_min(1e-12).item())

    for m in unique_m:
        sel_tr = lid_tr == m
        d_tr = delta_train[sel_tr]
        norms = d_tr.norm(dim=-1)
        p99 = float(torch.quantile(norms, clip_quantile).item())
        scale = (p99 / norms.clamp_min(1e-12)).clamp_max(1.0)
        d_tr_clip = d_tr * scale.unsqueeze(-1)
        sigma = float(d_tr_clip.std().clamp_min(1e-12).item())

        tr_out[sel_tr] = d_tr_clip / sigma
        sel_va = lid_va == m
        if sel_va.any():
            va_out[sel_va] = delta_val[sel_va] / sigma
        stats["groups"][f"m{m}"] = {
            "n_train": int(sel_tr.sum().item()),
            "n_val": int(sel_va.sum().item()),
            "p99": p99,
            "sigma": sigma,
        }

    seen_va = torch.isin(lid_va, torch.tensor(unique_m, dtype=torch.long))
    if not bool(seen_va.all()):
        va_out[~seen_va] = delta_val[~seen_va] / global_sigma_fallback

    return tr_out, va_out, stats


def split_train_val_by_sample_id(
    sample_ids: torch.Tensor, val_ratio: float, seed: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tách train/val nghiêm ngặt theo sample_id (0% trùng câu, 0% trùng secret_key)."""
    uniq = sorted(set(sample_ids.tolist()))
    rng = random.Random(seed)
    rng.shuffle(uniq)
    n_val_sids = max(1, int(round(len(uniq) * val_ratio)))
    val_set = set(uniq[:n_val_sids])

    is_val = torch.tensor([int(s) in val_set for s in sample_ids.tolist()], dtype=torch.bool)
    train_idx = torch.nonzero(~is_val, as_tuple=False).squeeze(-1)
    val_idx = torch.nonzero(is_val, as_tuple=False).squeeze(-1)
    return train_idx, val_idx


@torch.no_grad()
def gain_at_exact_kl(
    z: torch.Tensor,
    direction: torch.Tensor,
    target: torch.Tensor,
    tau: float,
    steps: int = 25,
    chunk_size: int = 4096,
) -> Tuple[float, float, float]:
    """Tìm vô hướng s >= 0 sao cho E[KL(softmax(z + s*d) || softmax(z))] == tau."""
    if float(direction.abs().max().item()) < 1e-12:
        return 0.0, 0.0, 0.0

    N = z.shape[0]
    log_p_chunks, p_chunks = [], []
    for c0 in range(0, N, chunk_size):
        lp = F.log_softmax(z[c0 : c0 + chunk_size], dim=-1)
        log_p_chunks.append(lp)
        p_chunks.append(lp.exp())

    def _eval(s: float) -> Tuple[float, float]:
        gain_sum = 0.0
        kl_sum = 0.0
        for idx_c, c0 in enumerate(range(0, N, chunk_size)):
            c1 = min(c0 + chunk_size, N)
            lp = log_p_chunks[idx_c]
            p = p_chunks[idx_c]
            lpt = F.log_softmax(z[c0:c1] + s * direction[c0:c1], dim=-1)
            pt = lpt.exp()
            kl_sum += float((pt * (lpt - lp)).sum(dim=-1).sum().item())
            gain_sum += float(((pt - p) * target[c0:c1]).sum(dim=-1).sum().item())
        return gain_sum / N, kl_sum / N

    lo, hi = 0.0, 1.0
    while _eval(hi)[1] < tau and hi < 1e4:
        hi *= 2.0

    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if _eval(mid)[1] < tau:
            lo = mid
        else:
            hi = mid

    s_opt = 0.5 * (lo + hi)
    g_opt, kl_opt = _eval(s_opt)
    return g_opt, kl_opt, s_opt


@torch.no_grad()
def weighted_cosine_score(
    direction: torch.Tensor,
    target: torch.Tensor,
    p: torch.Tensor,
    eps: float = 1e-10,
) -> float:
    """Within-position p-weighted cosine chỉ tính trên các vị trí không suy biến."""
    dc = direction - (p * direction).sum(dim=-1, keepdim=True)
    tc = target - (p * target).sum(dim=-1, keepdim=True)
    vd = (p * dc * dc).sum(dim=-1)
    vt = (p * tc * tc).sum(dim=-1)
    valid = (vt > eps) & (vd > eps)
    if not bool(valid.any()):
        return 0.0
    num = (p * dc * tc).sum(dim=-1)[valid]
    den = torch.sqrt(vd[valid] * vt[valid])
    return float((num / den).mean().item())


def _slice_optional_inputs(
    data: Dict[str, torch.Tensor],
    idx,
    operator: KEOOperator,
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    h_b = (
        data["hidden_state"][idx].to(device, non_blocking=True)
        if operator.use_hidden_state
        else None
    )
    x_b = (
        data["log_x_norm"][idx].to(device, non_blocking=True)
        if operator.use_x_norm
        else None
    )
    return h_b, x_b


@torch.no_grad()
def evaluate_split(
    operator: KEOOperator,
    geometry: TeacherGeometry,
    data: Dict[str, torch.Tensor],
    batch_size: int,
    tau: float,
    device: torch.device,
    cos_eps: float = 1e-10,
) -> dict:
    operator.eval()
    N, K = data["topk_logits"].shape

    gain_all = torch.empty(N, dtype=torch.float32)
    kl_all = torch.empty(N, dtype=torch.float32)
    gshift_all = torch.empty(N, dtype=torch.float32)
    delta_rms_all = torch.empty(N, dtype=torch.float32)
    cos_all = torch.empty(N, dtype=torch.float32)
    cos_valid_all = torch.zeros(N, dtype=torch.bool)
    delta_pred_gpu = torch.empty((N, K), dtype=torch.float32, device=device)

    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        tk_ids = data["topk_ids"][s:e].to(device, non_blocking=True)
        z = data["topk_logits"][s:e].to(device, non_blocking=True)
        mask = data["mask"][s:e].to(device, non_blocking=True)
        target = data["delta_norm"][s:e].to(device, non_blocking=True)
        h_b, x_b = _slice_optional_inputs(data, slice(s, e), operator, device)

        a_vec, c_mat, c_perp = geometry.compute_geometry(tk_ids, z)
        delta_psi = operator(z, mask, a_vec, c_mat, c_perp, h_t=h_b, log_x_norm=x_b)
        delta_pred_gpu[s:e] = delta_psi

        log_p = F.log_softmax(z, dim=-1)
        p = log_p.exp()
        log_p_tilde = F.log_softmax(z + delta_psi, dim=-1)
        p_tilde = log_p_tilde.exp()

        gain = ((p_tilde - p) * target).sum(dim=-1)
        kl = (p_tilde * (log_p_tilde - log_p)).sum(dim=-1)
        gshift = ((p_tilde - p) * mask.float()).sum(dim=-1)
        d_rms = torch.sqrt((delta_psi ** 2).mean(dim=-1))

        dc = delta_psi - (p * delta_psi).sum(dim=-1, keepdim=True)
        tc = target - (p * target).sum(dim=-1, keepdim=True)
        vd = (p * dc * dc).sum(dim=-1)
        vt = (p * tc * tc).sum(dim=-1)
        valid = (vt > cos_eps) & (vd > cos_eps)
        cos = torch.zeros_like(vd)
        if bool(valid.any()):
            num = (p * dc * tc).sum(dim=-1)[valid]
            cos[valid] = num / torch.sqrt(vd[valid] * vt[valid])

        gain_all[s:e] = gain.cpu()
        kl_all[s:e] = kl.cpu()
        gshift_all[s:e] = gshift.cpu()
        delta_rms_all[s:e] = d_rms.cpu()
        cos_all[s:e] = cos.cpu()
        cos_valid_all[s:e] = valid.cpu()

    z_gpu = data["topk_logits"].to(device, non_blocking=True)
    t_gpu = data["delta_norm"].to(device, non_blocking=True)
    gain_at_tau, kl_at_tau, scale_at_tau = gain_at_exact_kl(
        z_gpu, delta_pred_gpu, t_gpu, tau=tau
    )

    mean_gain = float(gain_all.mean().item())
    mean_kl = float(kl_all.mean().item())
    mean_cos = float(cos_all[cos_valid_all].mean().item()) if bool(cos_valid_all.any()) else 0.0

    breakdown = {}
    dom = data["domain_id"]
    for d_id, d_name in [(0, "Math_Cot"), (1, "Logic")]:
        sel = dom == d_id
        if sel.any():
            sel_c = sel & cos_valid_all
            breakdown[d_name] = {
                "n": int(sel.sum().item()),
                "n_cos": int(sel_c.sum().item()),
                "gain": float(gain_all[sel].mean().item()),
                "kl": float(kl_all[sel].mean().item()),
                "cos": float(cos_all[sel_c].mean().item()) if sel_c.any() else 0.0,
                "green_shift": float(gshift_all[sel].mean().item()),
            }

    ent = data["teacher_entropy"].float()
    for b_name, sel in [
        ("ent_low", ent < 0.5),
        ("ent_mid", (ent >= 0.5) & (ent < 1.5)),
        ("ent_high", ent >= 1.5),
    ]:
        if sel.any():
            sel_c = sel & cos_valid_all
            breakdown[b_name] = {
                "n": int(sel.sum().item()),
                "n_cos": int(sel_c.sum().item()),
                "gain": float(gain_all[sel].mean().item()),
                "kl": float(kl_all[sel].mean().item()),
                "cos": float(cos_all[sel_c].mean().item()) if sel_c.any() else 0.0,
                "green_shift": float(gshift_all[sel].mean().item()),
            }

    return {
        "learn_loss": -mean_gain,
        "gain": mean_gain,
        "kl": mean_kl,
        "pareto_eff": mean_gain / max(mean_kl, 1e-6),
        "gain_at_tau": gain_at_tau,
        "kl_at_tau": kl_at_tau,
        "scale_at_tau": scale_at_tau,
        "eff_at_tau": gain_at_tau / max(kl_at_tau, 1e-6),
        "cos": mean_cos,
        "cos_valid_frac": float(cos_valid_all.float().mean().item()),
        "green_shift": float(gshift_all.mean().item()),
        "delta_rms": float(delta_rms_all.mean().item()),
        "breakdown": breakdown,
    }


@torch.no_grad()
def run_val_benchmark(
    operator: KEOOperator,
    geometry: TeacherGeometry,
    val_data: Dict[str, torch.Tensor],
    batch_size: int,
    tau: float,
    device: torch.device,
) -> Dict[str, dict]:
    """Đối chiếu Radioactive / Analytical C / Analytical C_perp / KEO-ADFP / Oracle tại đúng KL == tau."""
    operator.eval()
    N, K = val_data["topk_logits"].shape
    z = val_data["topk_logits"].to(device)
    t = val_data["delta_norm"].to(device)
    m = val_data["mask"].to(device).float()
    log_p = F.log_softmax(z, dim=-1)
    p = log_p.exp()
    g_bar = (p * m).sum(dim=-1, keepdim=True)
    m_sym = 2.0 * m - 1.0

    keo_dir = torch.empty((N, K), dtype=torch.float32, device=device)
    iso_c = torch.empty((N, K), dtype=torch.float32, device=device)
    iso_cp = torch.empty((N, K), dtype=torch.float32, device=device)

    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        tk_b = val_data["topk_ids"][s:e].to(device, non_blocking=True)
        z_b = z[s:e]
        m_b = val_data["mask"][s:e].to(device, non_blocking=True)
        h_b, x_b = _slice_optional_inputs(val_data, slice(s, e), operator, device)

        a_b, c_b, cp_b = geometry.compute_geometry(tk_b, z_b)
        keo_dir[s:e] = operator(z_b, m_b, a_b, c_b, cp_b, h_t=h_b, log_x_norm=x_b)
        w_sign = p[s:e] * (m[s:e] - g_bar[s:e])
        iso_c[s:e] = torch.bmm(c_b, w_sign.unsqueeze(-1)).squeeze(-1)
        iso_cp[s:e] = torch.bmm(cp_b, w_sign.unsqueeze(-1)).squeeze(-1)

    results = {}
    for name, d in [
        ("Radioactive (m_sym)", m_sym),
        ("Analytical C @ p(m-g)", iso_c),
        ("Analytical C_perp @ p(m-g)", iso_cp),
        ("KEO-ADFP (best)", keo_dir),
        ("Oracle (exact Delta)", t),
    ]:
        g, kl, s_opt = gain_at_exact_kl(z, d, t, tau=tau)
        cos = weighted_cosine_score(d, t, p)
        results[name] = {
            "gain_at_tau": g,
            "kl_at_tau": kl,
            "eff_at_tau": g / max(kl, 1e-6),
            "scale_at_tau": s_opt,
            "cos": cos,
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    # Dữ liệu
    parser.add_argument("--train_cache", type=str, required=True, help="cache/fd_cache_train.pt")
    parser.add_argument(
        "--val_cache",
        type=str,
        default=None,
        help="Tùy chọn cache/fd_cache_val.pt; nếu bỏ trống sẽ tự cắt 90/10 theo sample_id từ train_cache.",
    )
    parser.add_argument("--val_split_ratio", type=float, default=0.10)
    parser.add_argument("--rollouts_path", type=str, default=None, help="Ghi đè đường dẫn rollouts nếu đổi vị trí file.")
    parser.add_argument("--teacher_model", type=str, default=None, help="Mặc định đọc từ header của train_cache.")
    parser.add_argument(
        "--extract_cache",
        type=str,
        default=None,
        help="Đường dẫn lưu/tái dùng topk_logits + TeacherGeometry (và h_t / ||x_t||_2 nếu bật).",
    )
    parser.add_argument(
        "--extract_hidden",
        action="store_true",
        help="Trích và lưu cả h_t (bf16) lẫn ||x_t||_2 (fp32) vào extract_cache dù chưa bật ablation.",
    )
    parser.add_argument(
        "--overwrite_extract_cache",
        action="store_true",
        help="Cho phép ghi đè extract_cache cũ nếu file đó chưa có h_t / ||x_t||_2.",
    )
    parser.add_argument("--out_dir", type=str, default="checkpoints/keo_tau0.10")

    # Kiến trúc KEOOperator
    parser.add_argument("--k_train", type=int, default=64, help="Số ứng viên Top-k (<= k_cache, VD: 50, 64, 128)")
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--delta_max", type=float, default=4.0)
    parser.add_argument("--use_ffn", action="store_true")
    parser.add_argument("--no_c_mat", action="store_true", help="Ablation: tắt C_t trong attention")
    parser.add_argument("--no_c_perp", action="store_true", help="Ablation: tắt C_t^perp trong attention")
    parser.add_argument("--no_ell_bias", action="store_true", help="Ablation: tắt bias gamma * ell")
    parser.add_argument("--no_geo_features", action="store_true", help="Ablation: chỉ dùng 4 đặc trưng nút gốc")
    parser.add_argument("--no_center_output", action="store_true", help="Ablation: tắt trừ trung bình p-weighted trước tanh")

    # Ablation bổ sung: pre-RMSNorm ||x_t||_2 và post-RMSNorm h_t
    parser.add_argument(
        "--use_x_norm",
        action="store_true",
        help="Ablation A: thêm log(||x_t||_2) trước RMSNorm (chỉ +1 scalar/vị trí).",
    )
    parser.add_argument(
        "--use_hidden_state",
        action="store_true",
        help="Ablation B: điều kiện hóa bằng h_t cuối (nén qua bottleneck).",
    )
    parser.add_argument("--hidden_bottleneck", type=int, default=16)
    parser.add_argument("--hidden_cond_mode", type=str, default="film", choices=["film", "add"])
    parser.add_argument("--hidden_dropout", type=float, default=0.0)

    # Tối ưu Primal-Dual trên Reverse KL & Điều chuẩn biên độ
    parser.add_argument("--tau", type=float, default=0.10)
    parser.add_argument("--delta_reg", type=float, default=1e-3)
    parser.add_argument("--beta_init", type=float, default=1.0)
    parser.add_argument("--beta_min", type=float, default=0.01)
    parser.add_argument("--beta_max", type=float, default=50.0)
    parser.add_argument("--eta_beta", type=float, default=0.05)
    parser.add_argument("--kl_ema_decay", type=float, default=0.98)
    parser.add_argument("--kl_tol_rel", type=float, default=0.15)

    # Siêu tham số huấn luyện & logging
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--min_lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--clip_quantile", type=float, default=0.99)
    parser.add_argument("--log_steps", type=int, default=50)
    parser.add_argument("--teacher_batch_size", type=int, default=16)
    parser.add_argument("--lm_head_chunk", type=int, default=256)
    parser.add_argument("--attn_impl", type=str, default="sdpa", choices=["sdpa", "eager"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    need_hidden = bool(args.extract_hidden or args.use_x_norm or args.use_hidden_state)

    # 1. Nạp fd_cache
    tr_blob = torch.load(args.train_cache, map_location="cpu", weights_only=False)
    tr_header = tr_blob["header"]
    teacher_model = args.teacher_model or tr_header["teacher_model"]
    rollouts_path = args.rollouts_path or tr_header["rollouts_path"]
    k_cache = int(tr_header["k_cache"])
    assert 1 <= args.k_train <= k_cache, f"k_train={args.k_train} vượt quá k_cache={k_cache}"

    tokenizer = AutoTokenizer.from_pretrained(teacher_model)
    seqs = load_and_tokenize_rollouts(rollouts_path, tokenizer)

    tr_topk_full = unpack_topk_ids(tr_blob["vocab_map"], tr_blob["topk_ids_local"])
    tr_mask_full = verify_and_build_masks(tr_blob, seqs, tr_topk_full, tag="train_cache")
    tr_delta_full = dequantize_delta(tr_blob)

    splits_for_teacher = {
        "train": (
            tr_blob["meta"]["sample_id"].numpy(),
            tr_blob["meta"]["pos_t"].numpy().astype(np.int64),
            tr_topk_full,
        )
    }

    va_blob = None
    val_mask_sha = None
    if args.val_cache is not None:
        va_blob = torch.load(args.val_cache, map_location="cpu", weights_only=False)
        val_mask_sha = va_blob["header"].get("mask_sha256")
        va_topk_full = unpack_topk_ids(va_blob["vocab_map"], va_blob["topk_ids_local"])
        va_mask_full = verify_and_build_masks(va_blob, seqs, va_topk_full, tag="val_cache")
        va_delta_full = dequantize_delta(va_blob)
        splits_for_teacher["val"] = (
            va_blob["meta"]["sample_id"].numpy(),
            va_blob["meta"]["pos_t"].numpy().astype(np.int64),
            va_topk_full,
        )

    # 2. Forward 1 lượt Base Teacher để lấy topk_logits + TeacherGeometry (+ h_t / ||x_t||_2 nếu cần)
    gathered_hidden = None
    gathered_x_norm = None
    loaded_from_cache = False

    if args.extract_cache and os.path.exists(args.extract_cache):
        print(f"[Extract] Loading cached Teacher features from {args.extract_cache}")
        ext = torch.load(args.extract_cache, map_location="cpu", weights_only=False)
        assert ext["teacher_model"] == teacher_model, "extract_cache teacher_model mismatch"
        assert ext["train_mask_sha256"] == tr_header.get("mask_sha256"), "extract_cache train_mask_sha256 mismatch"
        assert ext.get("val_mask_sha256") == val_mask_sha, "extract_cache val_mask_sha256 mismatch"

        has_hidden = ("hidden_states" in ext) and ("x_norm" in ext) and (ext["hidden_states"] is not None)
        if need_hidden and not has_hidden:
            if not args.overwrite_extract_cache:
                raise ValueError(
                    f"File {args.extract_cache} chưa chứa hidden_states/x_norm. "
                    "Hãy truyền đường dẫn mới (VD: --extract_cache cache/teacher_extract_train_h.pt) "
                    "hoặc thêm --overwrite_extract_cache."
                )
            print("[Extract] --overwrite_extract_cache set; re-extracting with hidden_states & x_norm...")
        else:
            geometry = TeacherGeometry(
                w_tilde_unit=ext["w_tilde_unit"],
                w_tilde_norm=ext["w_tilde_norm"],
                lm_bias=ext["lm_bias"],
            ).to(device)
            gathered_logits = ext["gathered_logits"]
            gathered_hidden = ext.get("hidden_states")
            gathered_x_norm = ext.get("x_norm")
            loaded_from_cache = True

    if not loaded_from_cache:
        geometry, gathered_logits, gathered_hidden, gathered_x_norm = gather_teacher_logits_one_pass(
            teacher_model=teacher_model,
            seqs=seqs,
            splits=splits_for_teacher,
            batch_size=args.teacher_batch_size,
            lm_head_chunk=args.lm_head_chunk,
            attn_impl=args.attn_impl,
            device=device,
            extract_hidden=need_hidden,
        )
        if args.extract_cache:
            os.makedirs(os.path.dirname(args.extract_cache) or ".", exist_ok=True)
            payload = {
                "teacher_model": teacher_model,
                "train_mask_sha256": tr_header.get("mask_sha256"),
                "val_mask_sha256": val_mask_sha,
                "w_tilde_unit": geometry.w_tilde_unit.cpu(),
                "w_tilde_norm": geometry.w_tilde_norm.cpu(),
                "lm_bias": geometry.lm_bias.cpu() if geometry.lm_bias is not None else None,
                "gathered_logits": gathered_logits,
            }
            if need_hidden:
                payload["hidden_states"] = gathered_hidden
                payload["x_norm"] = gathered_x_norm
            torch.save(payload, args.extract_cache)
            mb = os.path.getsize(args.extract_cache) / (1024**2)
            print(f"[Extract] Saved cache -> {args.extract_cache} ({mb:.1f} MB)")

    # 3. Cắt về k_train và tách train / val
    k = args.k_train
    if va_blob is not None:
        train_raw = {
            "topk_ids": tr_topk_full[:, :k],
            "topk_logits": gathered_logits["train"][:, :k],
            "mask": tr_mask_full[:, :k],
            "delta_raw": tr_delta_full[..., :k],
            "domain_id": tr_blob["meta"]["domain_id"],
            "teacher_entropy": tr_blob["meta"]["teacher_entropy"],
            "proxy_lora_id": tr_blob["meta"].get("proxy_lora_id", None),
        }
        val_raw = {
            "topk_ids": va_topk_full[:, :k],
            "topk_logits": gathered_logits["val"][:, :k],
            "mask": va_mask_full[:, :k],
            "delta_raw": va_delta_full[..., :k],
            "domain_id": va_blob["meta"]["domain_id"],
            "teacher_entropy": va_blob["meta"]["teacher_entropy"],
            "proxy_lora_id": va_blob["meta"].get("proxy_lora_id", None),
        }
        if gathered_hidden is not None:
            train_raw["hidden_state"] = gathered_hidden["train"]
            val_raw["hidden_state"] = gathered_hidden["val"]
        if gathered_x_norm is not None:
            train_raw["log_x_norm"] = torch.log(gathered_x_norm["train"].float().clamp_min(1e-6))
            val_raw["log_x_norm"] = torch.log(gathered_x_norm["val"].float().clamp_min(1e-6))
    else:
        tr_idx, va_idx = split_train_val_by_sample_id(
            tr_blob["meta"]["sample_id"], args.val_split_ratio, args.seed
        )
        tr_sids = set(tr_blob["meta"]["sample_id"][tr_idx].tolist())
        va_sids = set(tr_blob["meta"]["sample_id"][va_idx].tolist())
        tr_keys = set(tr_blob["meta"]["secret_key"][tr_idx].tolist())
        va_keys = set(tr_blob["meta"]["secret_key"][va_idx].tolist())
        assert tr_sids.isdisjoint(va_sids) and tr_keys.isdisjoint(va_keys)
        print(
            f"[Split] 0%-leakage split by sample_id -> "
            f"train={len(tr_idx)} ({len(tr_sids)} seqs), val={len(va_idx)} ({len(va_sids)} seqs)"
        )

        lid_all = tr_blob["meta"].get("proxy_lora_id", None)
        train_raw = {
            "topk_ids": tr_topk_full[tr_idx, :k],
            "topk_logits": gathered_logits["train"][tr_idx, :k],
            "mask": tr_mask_full[tr_idx, :k],
            "delta_raw": tr_delta_full[tr_idx, ..., :k],
            "domain_id": tr_blob["meta"]["domain_id"][tr_idx],
            "teacher_entropy": tr_blob["meta"]["teacher_entropy"][tr_idx],
            "proxy_lora_id": lid_all[tr_idx] if lid_all is not None else None,
        }
        val_raw = {
            "topk_ids": tr_topk_full[va_idx, :k],
            "topk_logits": gathered_logits["train"][va_idx, :k],
            "mask": tr_mask_full[va_idx, :k],
            "delta_raw": tr_delta_full[va_idx, ..., :k],
            "domain_id": tr_blob["meta"]["domain_id"][va_idx],
            "teacher_entropy": tr_blob["meta"]["teacher_entropy"][va_idx],
            "proxy_lora_id": lid_all[va_idx] if lid_all is not None else None,
        }
        if gathered_hidden is not None:
            train_raw["hidden_state"] = gathered_hidden["train"][tr_idx]
            val_raw["hidden_state"] = gathered_hidden["train"][va_idx]
        if gathered_x_norm is not None:
            log_xn_all = torch.log(gathered_x_norm["train"].float().clamp_min(1e-6))
            train_raw["log_x_norm"] = log_xn_all[tr_idx]
            val_raw["log_x_norm"] = log_xn_all[va_idx]

    # 4. Chuẩn hóa toàn cục theo từng adapter (p99 + sigma chỉ tính trên TRAIN)
    delta_tr_norm, delta_va_norm, norm_stats = normalize_deltas_global(
        train_raw["delta_raw"],
        val_raw["delta_raw"],
        train_raw["proxy_lora_id"],
        val_raw["proxy_lora_id"],
        clip_quantile=args.clip_quantile,
    )
    train_data = {
        "topk_ids": train_raw["topk_ids"],
        "topk_logits": train_raw["topk_logits"],
        "mask": train_raw["mask"],
        "delta_norm": delta_tr_norm,
        "domain_id": train_raw["domain_id"],
        "teacher_entropy": train_raw["teacher_entropy"],
    }
    val_data = {
        "topk_ids": val_raw["topk_ids"],
        "topk_logits": val_raw["topk_logits"],
        "mask": val_raw["mask"],
        "delta_norm": delta_va_norm,
        "domain_id": val_raw["domain_id"],
        "teacher_entropy": val_raw["teacher_entropy"],
    }
    if "hidden_state" in train_raw:
        train_data["hidden_state"] = train_raw["hidden_state"]
        val_data["hidden_state"] = val_raw["hidden_state"]
    if "log_x_norm" in train_raw:
        train_data["log_x_norm"] = train_raw["log_x_norm"]
        val_data["log_x_norm"] = val_raw["log_x_norm"]

    # 5. Khởi tạo toán tử KEOOperator
    d_hidden = geometry.d_model if args.use_hidden_state else 0
    operator = KEOOperator(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        delta_max=args.delta_max,
        use_ffn=args.use_ffn,
        use_c_mat=not args.no_c_mat,
        use_c_perp=not args.no_c_perp,
        use_ell_bias=not args.no_ell_bias,
        use_geo_features=not args.no_geo_features,
        center_output=not args.no_center_output,
        use_x_norm=args.use_x_norm,
        use_hidden_state=args.use_hidden_state,
        d_hidden=d_hidden,
        hidden_bottleneck=args.hidden_bottleneck,
        hidden_cond_mode=args.hidden_cond_mode,
        hidden_dropout=args.hidden_dropout,
    ).to(device)

    if args.use_x_norm:
        xn_mean = float(train_data["log_x_norm"].mean().item())
        xn_std = float(train_data["log_x_norm"].std().clamp_min(1e-6).item())
        operator.set_x_norm_stats(xn_mean, xn_std)
        norm_stats["log_x_norm"] = {"mean": xn_mean, "std": xn_std}
        print(f"[Norm] log(||x_t||_2) train mean={xn_mean:.4f}, std={xn_std:.4f}")

    n_params = sum(p.numel() for p in operator.parameters())
    print(
        f"[Model] KEOOperator params={n_params:,} | k={k} | tau={args.tau} | "
        f"delta_reg={args.delta_reg:.1e} | cfg={operator.config}"
    )

    optimizer = torch.optim.AdamW(
        operator.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.min_lr
    )

    val_init = evaluate_split(operator, geometry, val_data, args.batch_size, args.tau, device)
    print(
        f"[Epoch 00] val_gain={val_init['gain']:.5f} | val_kl={val_init['kl']:.6f} "
        f"(Zero-Init check)"
    )

    # 6. Vòng lặp huấn luyện Primal-Dual trên Reverse KL
    N_tr = train_data["topk_logits"].shape[0]
    beta = float(args.beta_init)
    kl_ema: Optional[float] = None
    kl_tol = max(0.005, args.tau * args.kl_tol_rel)

    best_in_band_score = -1e18
    best_fallback_score = -1e18
    best_ckpt_path = os.path.join(args.out_dir, "keo_best.pt")
    last_ckpt_path = os.path.join(args.out_dir, "keo_last.pt")
    step_log_path = os.path.join(args.out_dir, "train_steps.jsonl")
    history = []

    global_step = 0
    win_loss = win_gain = win_kl = win_gnorm = win_drms = 0.0
    win_n = 0
    t_start = time.time()

    def _build_ckpt_payload(epoch_i: int, val_metrics: dict) -> dict:
        return {
            "model_config": operator.config,
            "state_dict": {k_n: v.cpu() for k_n, v in operator.state_dict().items()},
            "train_args": vars(args),
            "teacher_model": teacher_model,
            "k_train": k,
            "epoch": epoch_i,
            "global_step": global_step,
            "beta": beta,
            "val_metrics": val_metrics,
            "norm_stats": norm_stats,
            "hash_info": {
                "window_w": int(tr_header["window_w"]),
                "gamma": float(tr_header["gamma"]),
                "hash_version": tr_header.get("hash_version"),
                "excluded_token_ids": tr_header.get("excluded_token_ids"),
            },
        }

    with open(step_log_path, "w", encoding="utf-8") as step_f:
        for epoch in range(1, args.epochs + 1):
            operator.train()
            perm = torch.randperm(N_tr)
            tr_gain_sum, tr_kl_sum, tr_count = 0.0, 0.0, 0

            for s in range(0, N_tr, args.batch_size):
                idx = perm[s : s + args.batch_size]
                tk_ids = train_data["topk_ids"][idx].to(device, non_blocking=True)
                z = train_data["topk_logits"][idx].to(device, non_blocking=True)
                mask = train_data["mask"][idx].to(device, non_blocking=True)
                target = train_data["delta_norm"][idx].to(device, non_blocking=True)
                h_b, x_b = _slice_optional_inputs(train_data, idx, operator, device)

                a_vec, c_mat, c_perp = geometry.compute_geometry(tk_ids, z)
                delta_psi = operator(z, mask, a_vec, c_mat, c_perp, h_t=h_b, log_x_norm=x_b)

                log_p = F.log_softmax(z, dim=-1)
                p = log_p.exp()
                log_p_tilde = F.log_softmax(z + delta_psi, dim=-1)
                p_tilde = log_p_tilde.exp()

                l_learn = -((p_tilde - p) * target).sum(dim=-1).mean()
                l_kl = (p_tilde * (log_p_tilde - log_p)).sum(dim=-1).mean()
                l_reg = args.delta_reg * (delta_psi ** 2).mean() if args.delta_reg > 0 else 0.0
                loss = l_learn + beta * l_kl + l_reg

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        operator.parameters(), args.max_grad_norm
                    ).item()
                )
                optimizer.step()
                global_step += 1

                kl_val = float(l_kl.detach().item())
                gain_val = -float(l_learn.detach().item())
                loss_val = float(loss.detach().item())
                drms_val = float(torch.sqrt((delta_psi.detach() ** 2).mean()).item())

                kl_ema = kl_val if kl_ema is None else (
                    args.kl_ema_decay * kl_ema + (1.0 - args.kl_ema_decay) * kl_val
                )
                beta = float(
                    np.clip(
                        beta + args.eta_beta * (kl_ema - args.tau),
                        args.beta_min,
                        args.beta_max,
                    )
                )

                bs = idx.numel()
                tr_gain_sum += gain_val * bs
                tr_kl_sum += kl_val * bs
                tr_count += bs

                win_loss += loss_val
                win_gain += gain_val
                win_kl += kl_val
                win_gnorm += grad_norm
                win_drms += drms_val
                win_n += 1

                if args.log_steps > 0 and (global_step % args.log_steps == 0):
                    lr_now = float(optimizer.param_groups[0]["lr"])
                    step_rec = {
                        "step": global_step,
                        "epoch": epoch,
                        "loss": win_loss / win_n,
                        "gain": win_gain / win_n,
                        "kl": win_kl / win_n,
                        "kl_ema": kl_ema,
                        "beta": beta,
                        "delta_rms": win_drms / win_n,
                        "grad_norm": win_gnorm / win_n,
                        "lr": lr_now,
                        "elapsed_s": time.time() - t_start,
                    }
                    step_f.write(json.dumps(step_rec) + "\n")
                    step_f.flush()
                    print(
                        f"  [Step {global_step:05d} | Ep {epoch:02d}] "
                        f"loss={step_rec['loss']:.4f} gain={step_rec['gain']:.4f} "
                        f"kl={step_rec['kl']:.4f} (ema={kl_ema:.4f}) "
                        f"beta={beta:.3f} d_rms={step_rec['delta_rms']:.3f} "
                        f"gnorm={step_rec['grad_norm']:.2f} lr={lr_now:.2e}"
                    )
                    win_loss = win_gain = win_kl = win_gnorm = win_drms = 0.0
                    win_n = 0

            scheduler.step()
            val_m = evaluate_split(operator, geometry, val_data, args.batch_size, args.tau, device)
            tr_gain = tr_gain_sum / tr_count
            tr_kl = tr_kl_sum / tr_count

            in_band = abs(val_m["kl"] - args.tau) <= kl_tol
            score_exact = val_m["gain_at_tau"]

            saved_tag = ""
            save_now = False
            if in_band and score_exact > best_in_band_score:
                best_in_band_score = score_exact
                save_now = True
                saved_tag = " *BEST*"
            elif best_in_band_score <= -1e17 and score_exact > best_fallback_score:
                best_fallback_score = score_exact
                save_now = True
                saved_tag = " *BEST(fallback)*"

            if save_now:
                torch.save(_build_ckpt_payload(epoch, val_m), best_ckpt_path)

            rec = {
                "step": global_step,
                "epoch": epoch,
                "lr": scheduler.get_last_lr()[0],
                "beta": beta,
                "tr_gain": tr_gain,
                "tr_kl": tr_kl,
                "val_gain": val_m["gain"],
                "val_kl": val_m["kl"],
                "val_gain_at_tau": val_m["gain_at_tau"],
                "val_scale_at_tau": val_m["scale_at_tau"],
                "val_eff_at_tau": val_m["eff_at_tau"],
                "val_cos": val_m["cos"],
                "val_cos_valid_frac": val_m["cos_valid_frac"],
                "val_green_shift": val_m["green_shift"],
                "val_delta_rms": val_m["delta_rms"],
            }
            history.append(rec)

            print(
                f"[Epoch {epoch:02d}/{args.epochs} | step={global_step}] "
                f"tr_gain={tr_gain:.4f} tr_kl={tr_kl:.4f} | "
                f"val_gain@tau={val_m['gain_at_tau']:.4f} (raw={val_m['gain']:.4f}, kl={val_m['kl']:.4f}) "
                f"cos={val_m['cos']:.4f} ({val_m['cos_valid_frac']*100:.0f}%v) "
                f"d_rms={val_m['delta_rms']:.3f} gshift={val_m['green_shift']:+.4f} "
                f"beta={beta:.3f}{saved_tag}"
            )

    torch.save(_build_ckpt_payload(args.epochs, val_m), last_ckpt_path)

    # 7. Tổng kết & Đối chiếu công bằng trên best checkpoint tại chính xác KL == tau
    elapsed = time.time() - t_start
    best_op, best_blob = KEOOperator.from_checkpoint(best_ckpt_path, device=device)
    bench = run_val_benchmark(best_op, geometry, val_data, args.batch_size, args.tau, device)

    print(
        f"\n[Done] Finished in {elapsed:.1f}s | Best ckpt -> {best_ckpt_path} "
        f"(epoch={best_blob['epoch']}, step={best_blob['global_step']})"
    )
    print(f"[Val Benchmark @ exact KL={args.tau:.4f}]")
    rad_g = bench["Radioactive (m_sym)"]["gain_at_tau"]
    ora_g = bench["Oracle (exact Delta)"]["gain_at_tau"]
    for name, st in bench.items():
        rel_rad = (st["gain_at_tau"] / max(rad_g, 1e-12) - 1.0) * 100.0
        print(
            f"  {name:26s} | gain={st['gain_at_tau']:.4f} ({rel_rad:+5.1f}% vs Rad) "
            f"| eff={st['eff_at_tau']:.2f} | cos={st['cos']:.4f} | s={st['scale_at_tau']:.3f}"
        )
    keo_g = bench["KEO-ADFP (best)"]["gain_at_tau"]
    gap_pct = (keo_g - rad_g) / max(ora_g - rad_g, 1e-12) * 100.0
    print(f"  --> KEO captures {gap_pct:.1f}% of the Radioactive-to-Oracle gap.")

    print("[Best Val Breakdown]")
    for k_b, v_b in best_blob["val_metrics"]["breakdown"].items():
        print(
            f"  {k_b:10s} (n={v_b['n']:5d}, n_cos={v_b['n_cos']:5d}): gain={v_b['gain']:.4f}, "
            f"kl={v_b['kl']:.4f}, cos={v_b['cos']:.4f}, green_shift={v_b['green_shift']:+.4f}"
        )

    history_path = os.path.join(args.out_dir, "train_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "args": vars(args),
                "n_params": n_params,
                "best_epoch": best_blob["epoch"],
                "best_step": best_blob["global_step"],
                "best_val_metrics": best_blob["val_metrics"],
                "val_benchmark": bench,
                "norm_stats": norm_stats,
                "history": history,
            },
            f,
            indent=2,
        )
    print(f"[Logs] Step logs -> {step_log_path} | History -> {history_path}")


if __name__ == "__main__":
    main()
