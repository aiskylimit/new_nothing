"""Step 4: Decision-Focused Primal-Dual Offline Training for KEO-ADFP.

Updates:
- Exact-KL checkpoint selection (gain_at_exact_kl at KL == tau inside KL band).
- Amplitude regularization (--delta_reg) preventing d_rms drift on tail tokens.
- Within-position p-weighted cosine logging (val_cos) per epoch.
- End-of-training comparative benchmark (Radioactive / Analytical C / KEO / Oracle)
  at exact KL == tau.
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
    from models.keo_operator import KEOOperator, TeacherGeometry
except ImportError:
    from keo_operator import KEOOperator, TeacherGeometry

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
) -> Tuple[TeacherGeometry, Dict[str, torch.Tensor]]:
    """
    Forward Base Teacher đúng 1 lượt (bf16, sdpa/eager, không FlashAttention):
      1. Trích TeacherGeometry tĩnh (w_tilde_unit, w_tilde_norm, lm_bias).
      2. Gom mọi (pos_t, topk_ids) theo sample_id và dùng torch.gather lấy đúng
         topk_logits khớp 1-1 với delta_exact.
      3. Giải phóng hoàn toàn Teacher khỏi VRAM ngay sau đó.
    """
    print(f"[Teacher] Loading {teacher_model} (bf16, attn_impl={attn_impl})...")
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
    tokenizer = AutoTokenizer.from_pretrained(teacher_model)
    eos_id = tokenizer.eos_token_id
    if isinstance(eos_id, list):
        eos_id = eos_id[0]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (eos_id or 0)

    by_sid: Dict[int, List[Tuple[str, int, int]]] = defaultdict(list)
    out_logits: Dict[str, torch.Tensor] = {}
    for split_name, (sample_ids, pos_ts, topk_ids) in splits.items():
        N, k_cache = topk_ids.shape
        out_logits[split_name] = torch.empty((N, k_cache), dtype=torch.float32)
        for idx in range(N):
            by_sid[int(sample_ids[idx])].append((split_name, idx, int(pos_ts[idx])))

    active_sids = sorted(by_sid.keys(), key=lambda s: len(seqs[s]), reverse=True)
    print(f"[Teacher] Single-pass forward on {len(active_sids)} unique sequences...")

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

        h_sel_list, tk_sel_list, refs = [], [], []
        for i, sid in enumerate(batch_sids):
            for split_name, row_idx, pos_t in by_sid[sid]:
                h_sel_list.append(hidden[i, pos_t - 1])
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

        for j, (split_name, row_idx) in enumerate(refs):
            out_logits[split_name][row_idx] = gathered[j]

    del model, backbone, lm_head
    gc.collect()
    torch.cuda.empty_cache()
    print("[Teacher] Unloaded Teacher from VRAM. Geometry retained on GPU.")
    return geometry, out_logits


def apply_delta_normalization(
    delta: torch.Tensor,
    lora_id: Optional[torch.Tensor],
    stats: dict,
    clip: bool = True,
) -> torch.Tensor:
    """Áp dụng thống kê p99 và sigma (tính từ TRAIN) lên split bất kỳ (train/val/test)."""
    if delta.ndim == 3 or stats.get("ndim") == 3:
        M = delta.shape[1]
        parts = []
        for j in range(M):
            d = delta[:, j, :]
            g = stats["groups"][f"m{j}"]
            if clip:
                norms = d.norm(dim=-1)
                scale = (g["p99"] / norms.clamp_min(1e-12)).clamp_max(1.0)
                d = d * scale.unsqueeze(-1)
            parts.append(d / g["sigma"])
        return torch.stack(parts, dim=0).mean(dim=0)

    out = torch.empty_like(delta)
    lid = torch.zeros(delta.shape[0], dtype=torch.long) if lora_id is None else lora_id.long()
    global_p99 = float(stats["global_p99"])
    global_sigma = float(stats["global_sigma"])

    for m in torch.unique(lid).tolist():
        sel = lid == m
        g = stats["groups"].get(f"m{m}")
        p99 = float(g["p99"]) if g is not None else global_p99
        sigma = float(g["sigma"]) if g is not None else global_sigma
        d = delta[sel]
        if clip:
            norms = d.norm(dim=-1)
            scale = (p99 / norms.clamp_min(1e-12)).clamp_max(1.0)
            d = d * scale.unsqueeze(-1)
        out[sel] = d / sigma
    return out


def normalize_deltas_global(
    delta_train: torch.Tensor,
    delta_val: torch.Tensor,
    lora_id_train: Optional[torch.Tensor],
    lora_id_val: Optional[torch.Tensor],
    clip_quantile: float = 0.99,
    clip_eval: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """
    Chuẩn hóa toàn cục (tuyệt đối KHÔNG chuẩn hóa per-token):
      - Chỉ tính ngưỡng cắt L2 (p99) và độ lệch chuẩn toàn cục sigma_m trên TRAIN.
      - Cắt ngoại lệ L2 tại p99 trên train, rồi áp dụng đồng nhất (clip + chia sigma) lên val/test.
    """
    stats = {"clip_quantile": clip_quantile, "ndim": int(delta_train.ndim), "groups": {}}

    if delta_train.ndim == 3:
        M = delta_train.shape[1]
        for j in range(M):
            d_tr = delta_train[:, j, :]
            norms = d_tr.norm(dim=-1)
            p99 = float(torch.quantile(norms, clip_quantile).item())
            scale = (p99 / norms.clamp_min(1e-12)).clamp_max(1.0)
            d_tr_clip = d_tr * scale.unsqueeze(-1)
            sigma = float(d_tr_clip.std().clamp_min(1e-12).item())
            stats["groups"][f"m{j}"] = {"p99": p99, "sigma": sigma}

        tr_out = apply_delta_normalization(delta_train, None, stats, clip=True)
        va_out = apply_delta_normalization(delta_val, None, stats, clip=clip_eval)
        return tr_out, va_out, stats

    lid_tr = torch.zeros(delta_train.shape[0], dtype=torch.long) if lora_id_train is None else lora_id_train.long()
    lid_va = torch.zeros(delta_val.shape[0], dtype=torch.long) if lora_id_val is None else lora_id_val.long()

    all_norms = delta_train.norm(dim=-1)
    global_p99 = float(torch.quantile(all_norms, clip_quantile).item())
    global_clip = delta_train * (global_p99 / all_norms.clamp_min(1e-12)).clamp_max(1.0).unsqueeze(-1)
    global_sigma = float(global_clip.std().clamp_min(1e-12).item())
    stats["global_p99"] = global_p99
    stats["global_sigma"] = global_sigma

    for m in torch.unique(lid_tr).tolist():
        sel_tr = lid_tr == m
        d_tr = delta_train[sel_tr]
        norms = d_tr.norm(dim=-1)
        p99 = float(torch.quantile(norms, clip_quantile).item())
        scale = (p99 / norms.clamp_min(1e-12)).clamp_max(1.0)
        d_tr_clip = d_tr * scale.unsqueeze(-1)
        sigma = float(d_tr_clip.std().clamp_min(1e-12).item())
        sel_va = lid_va == m
        stats["groups"][f"m{m}"] = {
            "n_train": int(sel_tr.sum().item()),
            "n_val": int(sel_va.sum().item()),
            "p99": p99,
            "sigma": sigma,
        }

    tr_out = apply_delta_normalization(delta_train, lora_id_train, stats, clip=True)
    va_out = apply_delta_normalization(delta_val, lora_id_val, stats, clip=clip_eval)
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
    z: torch.Tensor,          # [N, K] fp32
    direction: torch.Tensor,  # [N, K] fp32
    target: torch.Tensor,     # [N, K] fp32
    tau: float,
    steps: int = 25,
    chunk_size: int = 4096,
) -> Tuple[float, float, float]:
    """Tìm vô hướng s >= 0 sao cho E[KL(softmax(z + s*d) || softmax(z))] == tau.

    Trả về (gain_at_tau, kl_at_tau, scale_s).
    """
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
    direction: torch.Tensor,  # [N, K]
    target: torch.Tensor,     # [N, K]
    p: torch.Tensor,          # [N, K]
) -> float:
    """Within-position p-weighted cosine similarity giữa direction và Delta_exact."""
    dc = direction - (p * direction).sum(dim=-1, keepdim=True)
    tc = target - (p * target).sum(dim=-1, keepdim=True)
    num = (p * dc * tc).sum(dim=-1)
    den = torch.sqrt(
        (p * dc * dc).sum(dim=-1).clamp_min(1e-12)
        * (p * tc * tc).sum(dim=-1).clamp_min(1e-12)
    )
    return float((num / den).mean().item())


def project_to_exact_kl(
    z: torch.Tensor,
    delta_raw: torch.Tensor,
    log_p: torch.Tensor,
    p: torch.Tensor,
    tau: float,
    max_iters: int = 6,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Chuẩn hoá hướng delta_raw sao cho E[KL(softmax(z + s*delta_raw) || softmax(z))] == tau.

    Giải s* bằng Newton trong log(s) (không grad) và lan truyền gradient qua
    vi phân ẩn chính xác (implicit differentiation), tránh bẫy gradient chảy trực
    tiếp qua phương sai q để triệt tiêu delta_raw.
    """
    with torch.no_grad():
        dc = delta_raw - (p * delta_raw).sum(dim=-1, keepdim=True)
        q = 0.5 * (p * dc.pow(2)).sum(dim=-1).mean()
        if float(q.item()) < 1e-12:
            return delta_raw, torch.zeros((), device=z.device, dtype=z.dtype), 1.0
        tau_t = torch.tensor(float(tau), device=z.device, dtype=z.dtype)
        s_star = torch.sqrt(tau_t / q.clamp_min(1e-12)).clamp(1e-4, 1e4)
        for _ in range(max_iters):
            d_try = s_star * delta_raw
            lpt_try = F.log_softmax(z + d_try, dim=-1)
            pt_try = lpt_try.exp()
            kl_try = (pt_try * (lpt_try - log_p)).sum(dim=-1).mean()
            if abs(float(kl_try.item()) - tau) <= 1e-4 * tau:
                break
            d_c = d_try - (pt_try * d_try).sum(dim=-1, keepdim=True)
            dkl_dlogs = (pt_try * d_c.pow(2)).sum(dim=-1).mean().clamp_min(1e-8)
            step_log = (
                (torch.log(tau_t) - torch.log(kl_try.clamp_min(1e-12)))
                * kl_try
                / dkl_dlogs
            ).clamp(-3.0, 3.0)
            s_star = (s_star * torch.exp(step_log)).clamp(1e-4, 1e4)

    delta_0 = s_star * delta_raw
    lpt_0 = F.log_softmax(z + delta_0, dim=-1)
    pt_0 = lpt_0.exp()
    kl_0 = (pt_0 * (lpt_0 - log_p)).sum(dim=-1).mean()
    with torch.no_grad():
        d_c0 = delta_0 - (pt_0 * delta_0).sum(dim=-1, keepdim=True)
        dkl_dlogs_0 = (pt_0 * d_c0.pow(2)).sum(dim=-1).mean().clamp_min(1e-8)

    s_imp = s_star * (1.0 - (kl_0 - kl_0.detach()) / dkl_dlogs_0)
    delta = s_imp * delta_raw
    return delta, kl_0.detach(), float(s_star.item())


@torch.no_grad()
def compute_train_feature_stats(
    operator: KEOOperator,
    geometry: TeacherGeometry,
    train_data: Dict[str, torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tính mean/std toàn cục trên tập TRAIN (không rò rỉ val/test) và lưu vào buffer."""
    operator.eval()
    N = train_data["topk_logits"].shape[0]
    in_dim = int(operator.feat_mean.numel())
    sum_u = torch.zeros(in_dim, dtype=torch.float64, device=device)
    sum_sq = torch.zeros(in_dim, dtype=torch.float64, device=device)
    count = 0

    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        tk_ids = train_data["topk_ids"][s:e].to(device, non_blocking=True)
        z = train_data["topk_logits"][s:e].to(device, non_blocking=True)
        mask = train_data["mask"][s:e].to(device, non_blocking=True)
        a_vec, c_mat, c_perp = geometry.compute_geometry(tk_ids, z)
        u, _, _ = operator.build_node_features(z, mask, a_vec, c_mat, c_perp)
        u64 = u.to(torch.float64)
        sum_u += u64.sum(dim=(0, 1))
        sum_sq += (u64 * u64).sum(dim=(0, 1))
        count += u.shape[0] * u.shape[1]

    mean = (sum_u / max(count, 1)).float()
    var = (sum_sq / max(count, 1) - (sum_u / max(count, 1)).pow(2)).clamp_min(1e-12)
    std = torch.sqrt(var).float().clamp_min(1e-6)
    operator.set_feature_stats(mean, std)
    return mean.cpu(), std.cpu()


@torch.no_grad()
def evaluate_split(
    operator: KEOOperator,
    geometry: TeacherGeometry,
    data: Dict[str, torch.Tensor],
    batch_size: int,
    tau: float,
    device: torch.device,
    target_key: str = "delta_norm",
    calibrate_for_metrics: bool = False,
    compute_breakdown: bool = True,
) -> dict:
    operator.eval()
    N, K = data["topk_logits"].shape

    gain_all = torch.empty(N, dtype=torch.float32)
    kl_all = torch.empty(N, dtype=torch.float32)
    gshift_all = torch.empty(N, dtype=torch.float32)
    delta_rms_all = torch.empty(N, dtype=torch.float32)
    cos_all = torch.empty(N, dtype=torch.float32)
    delta_pred_gpu = torch.empty((N, K), dtype=torch.float32, device=device)

    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        tk_ids = data["topk_ids"][s:e].to(device, non_blocking=True)
        z = data["topk_logits"][s:e].to(device, non_blocking=True)
        mask = data["mask"][s:e].to(device, non_blocking=True)
        target = data[target_key][s:e].to(device, non_blocking=True)

        a_vec, c_mat, c_perp = geometry.compute_geometry(tk_ids, z)
        delta_psi = operator(z, mask, a_vec, c_mat, c_perp)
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
        num = (p * dc * tc).sum(dim=-1)
        den = torch.sqrt(
            (p * dc * dc).sum(dim=-1).clamp_min(1e-12)
            * (p * tc * tc).sum(dim=-1).clamp_min(1e-12)
        )
        cos = torch.where(
            (p * dc * dc).sum(dim=-1) > 1e-12,
            num / den,
            torch.zeros_like(num),
        )

        gain_all[s:e] = gain.cpu()
        kl_all[s:e] = kl.cpu()
        gshift_all[s:e] = gshift.cpu()
        delta_rms_all[s:e] = d_rms.cpu()
        cos_all[s:e] = cos.cpu()

    z_gpu = data["topk_logits"].to(device, non_blocking=True)
    t_gpu = data[target_key].to(device, non_blocking=True)
    gain_at_tau, kl_at_tau, scale_at_tau = gain_at_exact_kl(
        z_gpu, delta_pred_gpu, t_gpu, tau=tau
    )

    if calibrate_for_metrics and scale_at_tau > 0.0:
        gain_cal_all = torch.empty(N, dtype=torch.float32)
        kl_cal_all = torch.empty(N, dtype=torch.float32)
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            z_b = z_gpu[s:e]
            t_b = t_gpu[s:e]
            m_b = data["mask"][s:e].to(device, non_blocking=True).float()
            d_cal = delta_pred_gpu[s:e] * scale_at_tau
            lp = F.log_softmax(z_b, dim=-1)
            p_b = lp.exp()
            lpt = F.log_softmax(z_b + d_cal, dim=-1)
            pt = lpt.exp()
            gain_cal_all[s:e] = ((pt - p_b) * t_b).sum(dim=-1).cpu()
            kl_cal_all[s:e] = (pt * (lpt - lp)).sum(dim=-1).cpu()
            gshift_all[s:e] = ((pt - p_b) * m_b).sum(dim=-1).cpu()
            delta_rms_all[s:e] = torch.sqrt((d_cal ** 2).mean(dim=-1)).cpu()
        bd_gain, bd_kl = gain_cal_all, kl_cal_all
    else:
        bd_gain, bd_kl = gain_all, kl_all

    mean_gain = float(gain_all.mean().item())
    mean_kl = float(kl_all.mean().item())

    breakdown = {}
    if compute_breakdown:
        dom = data["domain_id"]
        for d_id, d_name in [(0, "Math_Cot"), (1, "Logic")]:
            sel = dom == d_id
            if sel.any():
                breakdown[d_name] = {
                    "n": int(sel.sum().item()),
                    "gain": float(bd_gain[sel].mean().item()),
                    "kl": float(bd_kl[sel].mean().item()),
                    "cos": float(cos_all[sel].mean().item()),
                    "green_shift": float(gshift_all[sel].mean().item()),
                }

        ent = data["teacher_entropy"].float()
        for b_name, sel in [
            ("ent_low", ent < 0.5),
            ("ent_mid", (ent >= 0.5) & (ent < 1.5)),
            ("ent_high", ent >= 1.5),
        ]:
            if sel.any():
                breakdown[b_name] = {
                    "n": int(sel.sum().item()),
                    "gain": float(bd_gain[sel].mean().item()),
                    "kl": float(bd_kl[sel].mean().item()),
                    "cos": float(cos_all[sel].mean().item()),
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
        "cos": float(cos_all.mean().item()),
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
    target_key: str = "delta_norm",
) -> Dict[str, dict]:
    """Đối chiếu Radioactive / Analytical C / Analytical C_perp / KEO-ADFP / Oracle tại đúng KL == tau."""
    operator.eval()
    N, K = val_data["topk_logits"].shape
    z = val_data["topk_logits"].to(device)
    t = val_data[target_key].to(device)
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
        a_b, c_b, cp_b = geometry.compute_geometry(tk_b, z_b)
        keo_dir[s:e] = operator(z_b, m_b, a_b, c_b, cp_b)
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


def _slice_blob_split(
    topk_full: torch.Tensor,
    logits_full: torch.Tensor,
    mask_full: torch.Tensor,
    delta_full: torch.Tensor,
    meta: dict,
    idx: Optional[torch.Tensor],
    k: int,
) -> dict:
    lid = meta.get("proxy_lora_id", None)
    if idx is None:
        return {
            "topk_ids": topk_full[:, :k].to(torch.int32),
            "topk_logits": logits_full[:, :k],
            "mask": mask_full[:, :k],
            "delta_raw": delta_full[..., :k],
            "domain_id": meta["domain_id"],
            "teacher_entropy": meta["teacher_entropy"],
            "proxy_lora_id": lid,
        }
    return {
        "topk_ids": topk_full[idx, :k].to(torch.int32),
        "topk_logits": logits_full[idx, :k],
        "mask": mask_full[idx, :k],
        "delta_raw": delta_full[idx, ..., :k],
        "domain_id": meta["domain_id"][idx],
        "teacher_entropy": meta["teacher_entropy"][idx],
        "proxy_lora_id": lid[idx] if lid is not None else None,
    }


def maybe_move_split_to_device(
    split_dict: Optional[Dict[str, torch.Tensor]],
    device: torch.device,
    name: str,
    enabled: bool = True,
) -> Optional[Dict[str, torch.Tensor]]:
    if split_dict is None or not enabled or device.type != "cuda":
        return split_dict
    gpu_keys = ("topk_ids", "topk_logits", "mask", "delta_norm", "delta_norm_unclipped")
    moved = {}
    try:
        for k_name, v in split_dict.items():
            if k_name in gpu_keys and isinstance(v, torch.Tensor):
                moved[k_name] = v.to(device, non_blocking=True)
            else:
                moved[k_name] = v
        return moved
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            torch.cuda.empty_cache()
            print(f"[Data] GPU OOM while preloading {name}; keeping {name} on CPU.")
            return split_dict
        raise


def build_optimizer_param_groups(operator: KEOOperator, weight_decay: float) -> List[dict]:
    """Tách param groups: không áp weight_decay cho bias, LayerNorm, beta1/beta2/gamma."""
    decay_params, no_decay_params = [], []
    for name, param in operator.named_parameters():
        if not param.requires_grad:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if (
            param.ndim <= 1
            or name.endswith(".bias")
            or leaf == "bias"
            or "norm" in name.lower()
            or leaf in {"beta1", "beta2", "gamma"}
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def print_benchmark(title: str, bench: Dict[str, dict]) -> None:
    print(title)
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
        help="Đường dẫn lưu/tái dùng topk_logits + TeacherGeometry để sweep ablation không phải load lại Teacher.",
    )
    parser.add_argument("--out_dir", type=str, default="checkpoints/keo_tau0.10")
    parser.add_argument("--cpu_dataset", action="store_true", help="Giữ tensor dữ liệu trên CPU thay vì preload lên GPU.")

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
    parser.add_argument("--no_feat_norm", action="store_true", help="Tắt chuẩn hóa mean/std đặc trưng đầu vào trên tập train")

    # Tối ưu mục tiêu (Exact-KL mặc định hoặc Primal-Dual đã sửa) & Điều chuẩn biên độ
    parser.add_argument(
        "--loss_mode",
        type=str,
        default="exact_kl",
        choices=["exact_kl", "primal_dual"],
        help="exact_kl: chuẩn hóa hướng ngay trong forward tại KL==tau; primal_dual: giữ beta log-space.",
    )
    parser.add_argument("--tau", type=float, default=0.10, help="Ngân sách Reverse KL mục tiêu (VD: 0.05, 0.10, 0.20)")
    parser.add_argument("--delta_reg", type=float, default=1e-3, help="Hệ số phạt L2 trên delta cuối chống trôi tail tokens")
    parser.add_argument("--beta_init", type=float, default=1.0)
    parser.add_argument("--beta_min", type=float, default=0.01)
    parser.add_argument("--beta_max", type=float, default=50.0)
    parser.add_argument("--eta_beta", type=float, default=0.25, help="(Legacy arg, giữ tương thích CLI)")
    parser.add_argument("--eta_beta_log", type=float, default=0.02, help="Tốc độ cập nhật log-space beta cho primal_dual")
    parser.add_argument("--beta_warmup_epochs", type=int, default=1, help="Số epoch đầu đóng băng beta trong primal_dual")
    parser.add_argument("--kl_ema_decay", type=float, default=0.98)
    parser.add_argument("--kl_tol_rel", type=float, default=0.15, help="(Legacy arg, giữ tương thích CLI)")

    # Siêu tham số huấn luyện & logging
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min_lr", type=float, default=1e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--adam_beta2", type=float, default=0.98)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--clip_quantile", type=float, default=0.99)
    parser.add_argument("--log_steps", type=int, default=10, help="Ghi log console + train_steps.jsonl mỗi N step")
    parser.add_argument("--eval_steps", type=int, default=250, help="Đo gain_at_tau định kỳ trên train subset + val mỗi N step (0 để tắt)")
    parser.add_argument("--train_eval_size", type=int, default=20000, help="Số mẫu cố định của tập train để theo dõi gain_at_tau")
    parser.add_argument("--teacher_batch_size", type=int, default=16)
    parser.add_argument("--lm_head_chunk", type=int, default=256)
    parser.add_argument("--attn_impl", type=str, default="sdpa", choices=["sdpa", "eager"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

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

    # 2. Forward 1 lượt Base Teacher để lấy topk_logits (torch.gather) + TeacherGeometry
    if args.extract_cache and os.path.exists(args.extract_cache):
        print(f"[Extract] Loading cached Teacher logits & geometry from {args.extract_cache}")
        ext = torch.load(args.extract_cache, map_location="cpu", weights_only=False)
        assert ext["teacher_model"] == teacher_model, "extract_cache teacher_model mismatch"
        assert ext["train_mask_sha256"] == tr_header.get("mask_sha256"), "extract_cache train_mask_sha256 mismatch"
        assert ext.get("val_mask_sha256") == val_mask_sha, "extract_cache val_mask_sha256 mismatch"
        geometry = TeacherGeometry(
            w_tilde_unit=ext["w_tilde_unit"],
            w_tilde_norm=ext["w_tilde_norm"],
            lm_bias=ext["lm_bias"],
        ).to(device)
        gathered_logits = ext["gathered_logits"]
    else:
        geometry, gathered_logits = gather_teacher_logits_one_pass(
            teacher_model=teacher_model,
            seqs=seqs,
            splits=splits_for_teacher,
            batch_size=args.teacher_batch_size,
            lm_head_chunk=args.lm_head_chunk,
            attn_impl=args.attn_impl,
            device=device,
        )
        if args.extract_cache:
            os.makedirs(os.path.dirname(args.extract_cache) or ".", exist_ok=True)
            torch.save(
                {
                    "teacher_model": teacher_model,
                    "train_mask_sha256": tr_header.get("mask_sha256"),
                    "val_mask_sha256": val_mask_sha,
                    "w_tilde_unit": geometry.w_tilde_unit.cpu(),
                    "w_tilde_norm": geometry.w_tilde_norm.cpu(),
                    "lm_bias": geometry.lm_bias.cpu() if geometry.lm_bias is not None else None,
                    "gathered_logits": gathered_logits,
                },
                args.extract_cache,
            )
            print(f"[Extract] Saved cache -> {args.extract_cache}")

    # 3. Cắt về k_train và tách train / val
    k = args.k_train
    if va_blob is not None:
        train_raw = _slice_blob_split(
            tr_topk_full, gathered_logits["train"], tr_mask_full, tr_delta_full, tr_blob["meta"], None, k
        )
        val_raw = _slice_blob_split(
            va_topk_full, gathered_logits["val"], va_mask_full, va_delta_full, va_blob["meta"], None, k
        )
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

        train_raw = _slice_blob_split(
            tr_topk_full, gathered_logits["train"], tr_mask_full, tr_delta_full, tr_blob["meta"], tr_idx, k
        )
        val_raw = _slice_blob_split(
            tr_topk_full, gathered_logits["train"], tr_mask_full, tr_delta_full, tr_blob["meta"], va_idx, k
        )

    # 4. Chuẩn hóa toàn cục theo từng adapter (p99 + sigma chỉ tính trên TRAIN, áp dụng đồng nhất cho val)
    delta_tr_norm, delta_va_norm, norm_stats = normalize_deltas_global(
        train_raw["delta_raw"],
        val_raw["delta_raw"],
        train_raw["proxy_lora_id"],
        val_raw["proxy_lora_id"],
        clip_quantile=args.clip_quantile,
        clip_eval=True,
    )
    delta_va_unclipped = apply_delta_normalization(
        val_raw["delta_raw"], val_raw["proxy_lora_id"], norm_stats, clip=False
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
        "delta_norm_unclipped": delta_va_unclipped,
        "domain_id": val_raw["domain_id"],
        "teacher_entropy": val_raw["teacher_entropy"],
    }

    # Giải phóng tensor raw CPU không còn dùng trước khi preload lên GPU
    del train_raw, val_raw
    gc.collect()

    preload_gpu = (not args.cpu_dataset) and (device.type == "cuda")
    train_data = maybe_move_split_to_device(train_data, device, "train", enabled=preload_gpu)
    val_data = maybe_move_split_to_device(val_data, device, "val", enabled=preload_gpu)
    print(f"[Data] train_device={train_data['topk_logits'].device} | val_device={val_data['topk_logits'].device}")

    # 5. Khởi tạo toán tử KEOOperator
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
        zero_init_output=(args.loss_mode == "primal_dual"),
    ).to(device)

    if not args.no_feat_norm:
        f_mean, f_std = compute_train_feature_stats(
            operator, geometry, train_data, max(args.batch_size, 512), device
        )
        print(
            "[FeatNorm] train-only mean="
            + np.array2string(f_mean.numpy(), precision=3, suppress_small=True)
            + " std="
            + np.array2string(f_std.numpy(), precision=3, suppress_small=True)
        )

    n_params = sum(p.numel() for p in operator.parameters())
    print(
        f"[Model] KEOOperator params={n_params:,} | k={k} | tau={args.tau} | "
        f"loss_mode={args.loss_mode} | delta_reg={args.delta_reg:.1e} | cfg={operator.config}"
    )

    N_tr = train_data["topk_logits"].shape[0]
    steps_per_epoch = max(1, (N_tr + args.batch_size - 1) // args.batch_size)
    total_steps = max(1, args.epochs * steps_per_epoch)
    warm_steps = int(round(args.warmup_ratio * total_steps))
    eta_min = min(args.min_lr, args.lr)

    param_groups = build_optimizer_param_groups(operator, args.weight_decay)
    optimizer = torch.optim.AdamW(
        param_groups, lr=args.lr, betas=(0.9, args.adam_beta2)
    )
    if 0 < warm_steps < total_steps:
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=1e-2, end_factor=1.0, total_iters=warm_steps
                ),
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=total_steps - warm_steps, eta_min=eta_min
                ),
            ],
            milestones=[warm_steps],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=eta_min
        )

    # Tập con cố định trên train để theo dõi gain_at_tau (không bị nhiễu mini-batch)
    n_tr_eval = min(N_tr, args.train_eval_size)
    g_sub = torch.Generator().manual_seed(args.seed)
    sub_idx = torch.randperm(N_tr, generator=g_sub)[:n_tr_eval]
    sub_idx_dev = sub_idx.to(train_data["topk_logits"].device)
    train_eval_sub = {
        "topk_ids": train_data["topk_ids"][sub_idx_dev],
        "topk_logits": train_data["topk_logits"][sub_idx_dev],
        "mask": train_data["mask"][sub_idx_dev],
        "delta_norm": train_data["delta_norm"][sub_idx_dev],
        "domain_id": train_data["domain_id"][sub_idx],
        "teacher_entropy": train_data["teacher_entropy"][sub_idx],
    }

    # Kiểm tra ở epoch 0
    calibrate_eval = (args.loss_mode == "exact_kl")
    val_init = evaluate_split(
        operator, geometry, val_data, args.batch_size, args.tau, device,
        calibrate_for_metrics=calibrate_eval,
    )
    print(
        f"[Epoch 00] val_gain@tau={val_init['gain_at_tau']:.5f} | cos={val_init['cos']:.4f} "
        f"| raw_gain={val_init['gain']:.5f} | raw_kl={val_init['kl']:.6f} (Init check)"
    )

    # 6. Vòng lặp huấn luyện
    beta = float(args.beta_init)
    kl_ema: Optional[float] = None

    best_val_score = -1e18
    best_ckpt_path = os.path.join(args.out_dir, "keo_best.pt")
    last_ckpt_path = os.path.join(args.out_dir, "keo_last.pt")
    step_log_path = os.path.join(args.out_dir, "train_steps.jsonl")
    eval_log_path = os.path.join(args.out_dir, "eval_steps.jsonl")
    history = []
    eval_history = []

    global_step = 0
    win_loss = win_gain = win_kl = win_gnorm = win_drms = 0.0
    win_n = 0
    t_start = time.time()
    data_device = train_data["topk_logits"].device

    def _build_ckpt_payload(epoch_i: int, val_metrics: dict) -> dict:
        sd = {k_n: v.detach().cpu().clone() for k_n, v in operator.state_dict().items()}
        if args.loss_mode == "exact_kl" and val_metrics.get("scale_at_tau", 0.0) > 0:
            sd["output_scale"] = torch.tensor(
                float(val_metrics["scale_at_tau"]), dtype=torch.float32
            )
        return {
            "model_config": operator.config,
            "state_dict": sd,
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

    def _maybe_save_best(epoch_i: int, val_metrics: dict) -> str:
        nonlocal best_val_score
        score_exact = float(val_metrics["gain_at_tau"])
        if score_exact > best_val_score:
            best_val_score = score_exact
            torch.save(_build_ckpt_payload(epoch_i, val_metrics), best_ckpt_path)
            return " *BEST*"
        return ""

    val_m = val_init
    with (
        open(step_log_path, "w", encoding="utf-8") as step_f,
        open(eval_log_path, "w", encoding="utf-8") as eval_f,
    ):
        for epoch in range(1, args.epochs + 1):
            operator.train()
            perm = torch.randperm(N_tr, device=data_device)
            tr_gain_sum, tr_kl_sum, tr_count = 0.0, 0.0, 0

            for s in range(0, N_tr, args.batch_size):
                idx = perm[s : s + args.batch_size]
                tk_ids = train_data["topk_ids"][idx].to(device, non_blocking=True)
                z = train_data["topk_logits"][idx].to(device, non_blocking=True)
                mask = train_data["mask"][idx].to(device, non_blocking=True)
                target = train_data["delta_norm"][idx].to(device, non_blocking=True)

                a_vec, c_mat, c_perp = geometry.compute_geometry(tk_ids, z)
                delta_raw = operator(z, mask, a_vec, c_mat, c_perp)

                log_p = F.log_softmax(z, dim=-1)
                p = log_p.exp()

                if args.loss_mode == "exact_kl":
                    delta, l_kl_detach, _ = project_to_exact_kl(
                        z, delta_raw, log_p, p, args.tau
                    )
                    log_p_tilde = F.log_softmax(z + delta, dim=-1)
                    p_tilde = log_p_tilde.exp()
                    l_learn = -((p_tilde - p) * target).sum(dim=-1).mean()
                    l_reg = args.delta_reg * (delta ** 2).mean() if args.delta_reg > 0 else 0.0
                    loss = l_learn + l_reg
                    kl_val = float(l_kl_detach.item())
                else:
                    delta = delta_raw
                    log_p_tilde = F.log_softmax(z + delta, dim=-1)
                    p_tilde = log_p_tilde.exp()
                    l_learn = -((p_tilde - p) * target).sum(dim=-1).mean()
                    l_kl = (p_tilde * (log_p_tilde - log_p)).sum(dim=-1).mean()
                    l_reg = args.delta_reg * (delta ** 2).mean() if args.delta_reg > 0 else 0.0
                    loss = l_learn + beta * l_kl + l_reg
                    kl_val = float(l_kl.detach().item())

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        operator.parameters(), args.max_grad_norm
                    ).item()
                )
                optimizer.step()
                scheduler.step()
                global_step += 1

                gain_val = -float(l_learn.detach().item())
                loss_val = float(loss.detach().item())
                drms_val = float(torch.sqrt((delta.detach() ** 2).mean()).item())

                kl_ema = kl_val if kl_ema is None else (
                    args.kl_ema_decay * kl_ema + (1.0 - args.kl_ema_decay) * kl_val
                )
                if args.loss_mode == "primal_dual" and epoch > args.beta_warmup_epochs:
                    err = float(np.clip(kl_ema / max(args.tau, 1e-8) - 1.0, -1.0, 1.0))
                    beta = float(
                        np.clip(
                            beta * np.exp(args.eta_beta_log * err),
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

                if args.eval_steps > 0 and (global_step % args.eval_steps == 0):
                    tr_sub_m = evaluate_split(
                        operator, geometry, train_eval_sub, args.batch_size, args.tau, device,
                        calibrate_for_metrics=calibrate_eval, compute_breakdown=False,
                    )
                    val_step_m = evaluate_split(
                        operator, geometry, val_data, args.batch_size, args.tau, device,
                        calibrate_for_metrics=calibrate_eval,
                    )
                    operator.train()
                    saved_tag = _maybe_save_best(epoch, val_step_m)
                    lr_now = float(optimizer.param_groups[0]["lr"])
                    ev_rec = {
                        "step": global_step,
                        "epoch": epoch,
                        "lr": lr_now,
                        "train_sub_gain_at_tau": tr_sub_m["gain_at_tau"],
                        "train_sub_cos": tr_sub_m["cos"],
                        "val_gain_at_tau": val_step_m["gain_at_tau"],
                        "val_cos": val_step_m["cos"],
                        "val_scale_at_tau": val_step_m["scale_at_tau"],
                        "elapsed_s": time.time() - t_start,
                    }
                    eval_history.append(ev_rec)
                    eval_f.write(json.dumps(ev_rec) + "\n")
                    eval_f.flush()
                    print(
                        f"  [Eval @ Step {global_step:05d}] "
                        f"tr_sub_gain@tau={tr_sub_m['gain_at_tau']:.4f} (cos={tr_sub_m['cos']:.4f}) | "
                        f"val_gain@tau={val_step_m['gain_at_tau']:.4f} (cos={val_step_m['cos']:.4f}, "
                        f"s={val_step_m['scale_at_tau']:.3f}){saved_tag}"
                    )

            val_m = evaluate_split(
                operator, geometry, val_data, args.batch_size, args.tau, device,
                calibrate_for_metrics=calibrate_eval,
            )
            tr_gain = tr_gain_sum / max(tr_count, 1)
            tr_kl = tr_kl_sum / max(tr_count, 1)

            saved_tag = _maybe_save_best(epoch, val_m)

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
                "val_green_shift": val_m["green_shift"],
                "val_delta_rms": val_m["delta_rms"],
            }
            history.append(rec)

            print(
                f"[Epoch {epoch:02d}/{args.epochs} | step={global_step}] "
                f"tr_gain={tr_gain:.4f} tr_kl={tr_kl:.4f} | "
                f"val_gain@tau={val_m['gain_at_tau']:.4f} (raw={val_m['gain']:.4f}, kl={val_m['kl']:.4f}) "
                f"cos={val_m['cos']:.4f} d_rms={val_m['delta_rms']:.3f} "
                f"gshift={val_m['green_shift']:+.4f} beta={beta:.3f}{saved_tag}"
            )

    # Lưu thêm checkpoint cuối cùng
    torch.save(_build_ckpt_payload(args.epochs, val_m), last_ckpt_path)

    # 7. Tổng kết & Đối chiếu công bằng trên best checkpoint tại chính xác KL == tau
    elapsed = time.time() - t_start
    best_op, best_blob = KEOOperator.from_checkpoint(best_ckpt_path, device=device)
    val_bench = run_val_benchmark(
        best_op, geometry, val_data, args.batch_size, args.tau, device, target_key="delta_norm"
    )
    val_bench_unclipped = run_val_benchmark(
        best_op, geometry, val_data, args.batch_size, args.tau, device, target_key="delta_norm_unclipped"
    )

    print(
        f"\n[Done] Finished in {elapsed:.1f}s | Best ckpt -> {best_ckpt_path} "
        f"(epoch={best_blob['epoch']}, step={best_blob['global_step']})"
    )
    print_benchmark(f"[Val Benchmark (clipped p99) @ exact KL={args.tau:.4f}]", val_bench)
    print_benchmark(f"[Val Benchmark (unclipped) @ exact KL={args.tau:.4f}]", val_bench_unclipped)

    print("[Best Val Breakdown]")
    for k_b, v_b in best_blob["val_metrics"]["breakdown"].items():
        print(
            f"  {k_b:10s} (n={v_b['n']:5d}): gain={v_b['gain']:.4f}, "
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
                "val_benchmark": val_bench,
                "val_benchmark_unclipped": val_bench_unclipped,
                "norm_stats": norm_stats,
                "history": history,
                "eval_history": eval_history,
            },
            f,
            indent=2,
        )
    print(
        f"[Logs] Step logs -> {step_log_path} | Eval logs -> {eval_log_path} | History -> {history_path}"
    )


if __name__ == "__main__":
    main()
