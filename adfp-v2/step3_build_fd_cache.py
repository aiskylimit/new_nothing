import argparse
import datetime
import gzip
import json
import os
import random
import time
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from hashing import HASH_VERSION, compute_mask_sha256, green_mask_for_ids


def init_distributed() -> Tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        n_gpus = max(1, torch.cuda.device_count())
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
        device_id = local_rank % n_gpus
        torch.cuda.set_device(device_id)
        backend = "gloo" if local_world_size > n_gpus else "nccl"
        dist.init_process_group(
            backend=backend, timeout=datetime.timedelta(hours=12)
        )
        return rank, world_size, device_id
    torch.cuda.set_device(0)
    return 0, 1, 0


def load_and_tokenize_rollouts(path: str, tokenizer) -> List[np.ndarray]:
    """Khớp chính xác quy ước tokenize của step2_extract_meta_topk.py."""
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


def resolve_lora_bank(
    lora_bank_dir: str | None, lora_ckpts: List[str] | None
) -> Tuple[List[str], List[Dict], List[Set[int]]]:
    """Đọc danh sách checkpoint LoRA và tập train_sample_ids của từng adapter."""
    if lora_bank_dir is not None:
        manifest = os.path.join(lora_bank_dir, "bank_manifest.json")
        if os.path.exists(manifest):
            with open(manifest, "r", encoding="utf-8") as f:
                paths = [entry["path"] for entry in json.load(f)["adapters"]]
        else:
            paths = sorted(
                os.path.join(lora_bank_dir, d)
                for d in os.listdir(lora_bank_dir)
                if os.path.isdir(os.path.join(lora_bank_dir, d))
                and os.path.exists(os.path.join(lora_bank_dir, d, "bank_meta.json"))
            )
    elif lora_ckpts:
        paths = list(lora_ckpts)
    else:
        raise ValueError("Cần truyền --lora_bank_dir hoặc --lora_ckpts.")

    assert len(paths) > 0, "Không tìm thấy checkpoint LoRA nào trong bank."

    metas, train_sets = [], []
    for p in paths:
        meta_file = os.path.join(p, "bank_meta.json")
        if not os.path.exists(meta_file):
            raise FileNotFoundError(
                f"Thiếu {meta_file} (cần train_sample_ids để gán OOB an toàn)."
            )
        with open(meta_file, "r", encoding="utf-8") as f:
            m = json.load(f)
        sids = set(int(x) for x in m["train_sample_ids"])
        train_sets.append(sids)
        metas.append(
            {
                "path": os.path.abspath(p),
                "epochs": m.get("epochs"),
                "lora_r": m.get("lora_r"),
                "lora_alpha": m.get("lora_alpha"),
                "seed": m.get("seed"),
                "num_train_samples": len(sids),
            }
        )
    return paths, metas, train_sets


def assign_oob_adapters(
    sample_ids: np.ndarray, train_sets: List[Set[int]], seed: int
) -> np.ndarray:
    """
    Gán xác định (deterministic) đúng 1 LoRA OOB cho mỗi vị trí token:
    - Bắt buộc sample_id[i] KHÔNG nằm trong train_sets[m_i].
    - Cân bằng đều số vị trí giữa các LoRA để ước lượng sigma_m ổn định lúc train.
    """
    M = len(train_sets)
    N = len(sample_ids)
    rng = random.Random(seed)
    counts = [0] * M
    assigned = np.empty(N, dtype=np.uint8)

    for i in range(N):
        sid = int(sample_ids[i])
        elig = [m for m in range(M) if sid not in train_sets[m]]
        if not elig:
            raise RuntimeError(
                f"sample_id={sid} xuất hiện trong tất cả {M} LoRA — không thể gán OOB!"
            )
        min_c = min(counts[m] for m in elig)
        best = [m for m in elig if counts[m] == min_c]
        chosen = rng.choice(best)
        assigned[i] = chosen
        counts[chosen] += 1

    # Kiểm định tuyệt đối 0% rò rỉ OOB
    for i in range(N):
        assert int(sample_ids[i]) not in train_sets[int(assigned[i])]

    return assigned


def load_base_proxy(
    proxy_model_path: str,
    attn_impl: str,
    proxy_dtype: torch.dtype,
    device: torch.device,
    use_grad_ckpt: bool,
):
    """Nạp Base Proxy 1 lần và bật gradient checkpointing (hook có điều kiện để no_grad không bị ảnh hưởng)."""
    base_model = AutoModelForCausalLM.from_pretrained(
        proxy_model_path,
        torch_dtype=proxy_dtype,
        attn_implementation=attn_impl,
    ).to(device)
    base_model.eval()
    base_model.config.use_cache = False
    if hasattr(base_model.config, "attention_dropout"):
        base_model.config.attention_dropout = 0.0
    for mod in base_model.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = 0.0
        if hasattr(mod, "attention_dropout"):
            mod.attention_dropout = 0.0
    for p in base_model.parameters():
        p.requires_grad_(False)

    if use_grad_ckpt:
        base_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

        def _make_inputs_require_grad(module, inp, out):
            if torch.is_grad_enabled():
                out.requires_grad_(True)

        base_model.get_input_embeddings().register_forward_hook(
            _make_inputs_require_grad
        )

    return base_model


def attach_single_adapter(
    base_model,
    lora_path: str,
    device: torch.device,
    offload_orig: bool,
):
    """Gắn duy nhất 1 LoRA lên Base Proxy để giảm mạnh peak VRAM (thay vì giữ cả M adapter)."""
    peft_model = PeftModel.from_pretrained(
        base_model, lora_path, adapter_name="active", is_trainable=True
    )
    peft_model.eval()

    # Tắt tuyệt đối dropout trong LoRA để backward và FD nhất quán
    for mod in peft_model.modules():
        if hasattr(mod, "lora_dropout") and isinstance(mod.lora_dropout, nn.ModuleDict):
            for k in list(mod.lora_dropout.keys()):
                mod.lora_dropout[k] = nn.Identity()

    for p in peft_model.parameters():
        p.requires_grad_(False)

    lora_params: List[nn.Parameter] = []
    for pname, p in peft_model.named_parameters():
        if ("lora_" in pname) and (".active." in pname):
            p.data = p.data.to(device=device, dtype=torch.float32)
            p.requires_grad_(True)
            lora_params.append(p)
    assert len(lora_params) > 0, f"Không tìm thấy tham số LoRA cho adapter '{lora_path}'"

    orig_weights = [
        p.detach().cpu().clone() if offload_orig else p.detach().clone()
        for p in lora_params
    ]

    raw_base = peft_model.get_base_model()
    backbone = getattr(raw_base, raw_base.base_model_prefix)
    lm_head = raw_base.get_output_embeddings()
    return peft_model, backbone, lm_head, lora_params, orig_weights


def detach_single_adapter(peft_model):
    """Gỡ LoRA hiện tại và dọn sạch attribute instance để Base Proxy tái sử dụng cho adapter tiếp theo."""
    base_model = peft_model.unload()
    for attr in ("peft_config", "_hf_peft_config_loaded"):
        base_model.__dict__.pop(attr, None)
    return base_model


def forward_last_logits(backbone, lm_head, prefix_ids: torch.Tensor) -> torch.Tensor:
    h = backbone(input_ids=prefix_ids, use_cache=False).last_hidden_state
    return lm_head(h[0, -1, :]).float()


def compute_fd_delta_for_adapter(
    backbone,
    lm_head,
    prefix_ids: torch.Tensor,
    green_mask_full: torch.Tensor,
    safe_topk_ids: torch.Tensor,
    valid_topk_mask: torch.Tensor,
    lora_params: List[nn.Parameter],
    orig_weights: List[torch.Tensor],
    eps: float,
    fd_mode: str,
    verify_double_eps: bool = False,
    use_grad_ckpt: bool = False,
):
    # HF chỉ chạy gradient checkpointing khi backbone.training=True; dropout đã bị tắt = 0.0 nên hoàn toàn nhất quán với eval()
    if use_grad_ckpt:
        backbone.train()
    try:
        logits_base = forward_last_logits(backbone, lm_head, prefix_ids)
        log_q_base = F.log_softmax(logits_base, dim=-1)
        q_base = log_q_base.exp()
        proxy_ent = float(-(q_base * log_q_base).sum().item())
        log_q_base_k = log_q_base.detach()[safe_topk_ids]

        L_t = (q_base * green_mask_full).sum()
        grads = torch.autograd.grad(L_t, lora_params, retain_graph=False, allow_unused=False)
        del logits_base, log_q_base, q_base, L_t
    finally:
        if use_grad_ckpt:
            backbone.eval()

    g_norm_sq = sum((g.float() * g.float()).sum() for g in grads)
    g_norm = float(torch.sqrt(g_norm_sq).item())

    k = safe_topk_ids.numel()
    if g_norm < 1e-12 or not np.isfinite(g_norm):
        del grads
        return torch.zeros(k, dtype=torch.float32), proxy_ent, None

    def _eval_fd(step_eps: float) -> torch.Tensor:
        scale = step_eps / g_norm
        with torch.no_grad():
            for p, o, g in zip(lora_params, orig_weights, grads):
                p.data.copy_(o, non_blocking=True).add_(g.float(), alpha=scale)
            log_q_plus = F.log_softmax(
                forward_last_logits(backbone, lm_head, prefix_ids), dim=-1
            )[safe_topk_ids]

            if fd_mode == "central":
                for p, o, g in zip(lora_params, orig_weights, grads):
                    p.data.copy_(o, non_blocking=True).add_(g.float(), alpha=-scale)
                log_q_minus = F.log_softmax(
                    forward_last_logits(backbone, lm_head, prefix_ids), dim=-1
                )[safe_topk_ids]
                delta = (log_q_plus - log_q_minus) * (g_norm / (2.0 * step_eps))
            else:
                delta = (log_q_plus - log_q_base_k) * (g_norm / step_eps)

            for p, o in zip(lora_params, orig_weights):
                p.data.copy_(o, non_blocking=True)

        if not bool(valid_topk_mask.all()):
            delta = delta.masked_fill(~valid_topk_mask, 0.0)
        return delta.cpu()

    delta_1 = _eval_fd(eps)
    vstats = None
    if verify_double_eps:
        delta_2 = _eval_fd(2.0 * eps)
        n1 = float(delta_1.norm().item())
        if n1 > 1e-6:
            cos = float(F.cosine_similarity(delta_1, delta_2, dim=0).item())
            rel_l2 = float((delta_1 - delta_2).norm().item() / n1)
            vstats = {"cos": cos, "rel_l2": rel_l2}
    del grads
    return delta_1, proxy_ent, vstats


def quantize_delta(delta_fp32: torch.Tensor, quant: str):
    """Nén đối xứng theo từng hàng [N, k] -> int16 (gần như lossless) hoặc int8."""
    qmax = 32767.0 if quant == "int16" else 127.0
    qdtype = torch.int16 if quant == "int16" else torch.int8
    scale = delta_fp32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / qmax
    delta_q = torch.round(delta_fp32 / scale).clamp(-qmax, qmax).to(qdtype)
    return delta_q, scale.squeeze(-1).to(torch.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta_path", type=str, required=True, help="cache/meta_topk_train.pt")
    parser.add_argument("--out_path", type=str, required=True, help="cache/fd_cache_train.pt")
    parser.add_argument("--rollouts_path", type=str, default=None)
    parser.add_argument("--proxy_model", type=str, required=True, help="VD: Qwen/Qwen2.5-3B")
    parser.add_argument("--lora_bank_dir", type=str, default=None, help="VD: checkpoints/qwen2.5-3b_bank")
    parser.add_argument("--lora_ckpts", type=str, nargs="+", default=None)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--fd_eps", type=float, default=1e-3)
    parser.add_argument("--fd_mode", type=str, default="forward", choices=["forward", "central"])
    parser.add_argument("--proxy_dtype", type=str, default="fp32", choices=["fp32", "bf16"])
    parser.add_argument("--attn_impl", type=str, default="sdpa", choices=["sdpa", "eager"])
    parser.add_argument("--quant", type=str, default="int16", choices=["int16", "int8"])
    parser.add_argument("--oob_seed", type=int, default=42)
    parser.add_argument("--verify_fd_n", type=int, default=32)
    parser.add_argument("--verify_min_cos", type=float, default=0.999)
    parser.add_argument("--flush_every", type=int, default=250)
    parser.add_argument("--keep_shards", action="store_true")
    parser.add_argument(
        "--no_grad_ckpt",
        action="store_true",
        help="Tắt gradient checkpointing trên Base Proxy (mặc định bật để tiết kiệm VRAM).",
    )
    parser.add_argument(
        "--grad_ckpt_min_len",
        type=int,
        default=1024,
        help="Chỉ bật gradient checkpointing khi prefix_len t >= ngưỡng này (0 = luôn bật; bị bỏ qua nếu bật --no_grad_ckpt).",
    )
    parser.add_argument(
        "--offload_orig",
        action="store_true",
        help="Giữ bản sao trọng số LoRA gốc trên CPU RAM thay vì GPU để giảm thêm VRAM.",
    )
    args = parser.parse_args()

    rank, world_size, device_id = init_distributed()
    device = torch.device(f"cuda:{device_id}")
    if world_size > 1:
        print(f"[Dist] rank={rank}/{world_size} -> cuda:{device_id}")

    if args.proxy_dtype == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        proxy_dtype = torch.float32
    else:
        proxy_dtype = torch.bfloat16

    os.makedirs(os.path.dirname(args.out_path) or ".", exist_ok=True)
    meta_pack = torch.load(args.meta_path, map_location="cpu", weights_only=False)
    header = meta_pack["header"]
    meta = meta_pack["meta"]

    rollouts_path = args.rollouts_path or header["rollouts_path"]
    w = int(header["window_w"])
    k_cache = int(header["k_cache"])

    sample_ids = meta["sample_id"].numpy()
    pos_ts = meta["pos_t"].numpy().astype(np.int64)
    secret_keys = meta["secret_key"]  # int64 [N]
    topk_ids_all = unpack_topk_ids(meta_pack["vocab_map"], meta_pack["topk_ids_local"])  # int64 [N, k]

    lora_paths, lora_metas, train_sets = resolve_lora_bank(args.lora_bank_dir, args.lora_ckpts)
    N = len(sample_ids)
    M = len(lora_paths)

    # Gán OOB đồng nhất trên mọi rank (cùng seed -> cùng mảng assigned_m)
    assigned_m = assign_oob_adapters(sample_ids, train_sets, seed=args.oob_seed)
    adapter_counts = [int((assigned_m == m).sum()) for m in range(M)]
    if rank == 0:
        print(f"[OOB Bank] M={M} adapters | N={N} positions | counts={adapter_counts} (0% leakage verified)")

    tokenizer = AutoTokenizer.from_pretrained(header["teacher_model"])
    seqs = load_and_tokenize_rollouts(rollouts_path, tokenizer)

    chunk_size = (N + world_size - 1) // world_size
    start_idx = min(rank * chunk_size, N)
    end_idx = min(start_idx + chunk_size, N)
    n_local = end_idx - start_idx

    shard_path = f"{args.out_path}.shard{rank}_of_{world_size}.pt"
    done_mask = torch.zeros((n_local,), dtype=torch.bool)
    delta_local = torch.zeros((n_local, k_cache), dtype=torch.float32)
    proxy_ent_local = torch.zeros((n_local,), dtype=torch.float16)

    if os.path.exists(shard_path):
        prev = torch.load(shard_path, map_location="cpu", weights_only=False)
        if prev.get("start_idx") == start_idx and prev.get("end_idx") == end_idx and prev.get("M") == M:
            if "done_mask" in prev:
                done_mask = prev["done_mask"].to(dtype=torch.bool)
                delta_local[done_mask] = prev["delta_local"][done_mask]
                proxy_ent_local[done_mask] = prev["proxy_ent_local"][done_mask]
            else:
                done_prev = int(prev["done_local"])
                done_mask[:done_prev] = True
                delta_local[:done_prev] = prev["delta_local"][:done_prev]
                proxy_ent_local[:done_prev] = prev["proxy_ent_local"][:done_prev]
            print(
                f"[Rank {rank}] Resuming from {int(done_mask.sum().item())}/{n_local} ({shard_path})"
            )
    elif world_size > 1:
        legacy_shard = f"{args.out_path}.shard0_of_1.pt"
        if os.path.exists(legacy_shard):
            prev = torch.load(legacy_shard, map_location="cpu", weights_only=False)
            if prev.get("start_idx") == 0 and prev.get("end_idx") == N and prev.get("M") == M:
                if "done_mask" in prev:
                    leg_mask = prev["done_mask"][start_idx:end_idx].to(dtype=torch.bool)
                else:
                    done_prev = int(prev["done_local"])
                    leg_mask = torch.zeros((N,), dtype=torch.bool)
                    leg_mask[:done_prev] = True
                    leg_mask = leg_mask[start_idx:end_idx]
                done_mask = leg_mask
                delta_local[done_mask] = prev["delta_local"][start_idx:end_idx][done_mask]
                proxy_ent_local[done_mask] = prev["proxy_ent_local"][start_idx:end_idx][done_mask]
                print(
                    f"[Rank {rank}] Migrated {int(done_mask.sum().item())}/{n_local} from {legacy_shard}"
                )

    done_before = int(done_mask.sum().item())
    total_todo = n_local - done_before

    def _save_shard_atomic():
        tmp_shard = f"{shard_path}.tmp"
        torch.save(
            {
                "start_idx": start_idx,
                "end_idx": end_idx,
                "M": M,
                "done_local": int(done_mask.sum().item()),
                "done_mask": done_mask,
                "delta_local": delta_local,
                "proxy_ent_local": proxy_ent_local,
            },
            tmp_shard,
        )
        os.replace(tmp_shard, shard_path)

    if total_todo > 0:
        base_model = load_base_proxy(
            proxy_model_path=args.proxy_model,
            attn_impl=args.attn_impl,
            proxy_dtype=proxy_dtype,
            device=device,
            use_grad_ckpt=not args.no_grad_ckpt,
        )
        if rank == 0:
            raw_bb = getattr(base_model, base_model.base_model_prefix)
            print(
                f"[Proxy] dtype={args.proxy_dtype}, grad_ckpt={getattr(raw_bb, 'gradient_checkpointing', False)}, "
                f"grad_ckpt_min_len={args.grad_ckpt_min_len}"
            )

        by_adapter: List[List[int]] = [[] for _ in range(M)]
        for loc_i in range(n_local):
            if not bool(done_mask[loc_i]):
                by_adapter[int(assigned_m[start_idx + loc_i])].append(loc_i)

        V_proxy = base_model.get_output_embeddings().weight.shape[0]
        all_vocab_ids = torch.arange(V_proxy, dtype=torch.int64, device=device)
        verify_logs = []
        oob_vocab_count = 0
        ckpt_used_count = 0
        completed_this_run = 0
        t0 = time.time()

        pbar = tqdm(
            total=total_todo,
            desc=f"Rank {rank} OOB-FD ({args.proxy_dtype})",
            disable=(rank != 0 and world_size > 1),
        )

        for m_idx in range(M):
            loc_indices = by_adapter[m_idx]
            if not loc_indices:
                continue

            peft_model, backbone, lm_head, lora_params, orig_weights = attach_single_adapter(
                base_model=base_model,
                lora_path=lora_paths[m_idx],
                device=device,
                offload_orig=args.offload_orig,
            )

            for loc_i in loc_indices:
                g_i = start_idx + loc_i
                sid = int(sample_ids[g_i])
                t = int(pos_ts[g_i])

                seq = seqs[sid]
                assert t >= w and t <= len(seq), f"Invalid pos_t={t} for sample_id={sid} (len={len(seq)})"

                prefix_ids = torch.from_numpy(seq[:t]).to(device=device, dtype=torch.long).unsqueeze(0)
                wgram_ids = torch.from_numpy(seq[t - w : t]).to(device=device, dtype=torch.int64)
                key_t = secret_keys[g_i].to(device=device, dtype=torch.int64)

                green_full = green_mask_for_ids(wgram_ids, key_t, all_vocab_ids, gamma=args.gamma).float()

                tk = topk_ids_all[g_i].to(device=device, dtype=torch.long)
                valid_tk = tk < V_proxy
                if not bool(valid_tk.all()):
                    oob_vocab_count += int((~valid_tk).sum().item())
                safe_tk = tk.clamp(max=V_proxy - 1)

                do_verify = (completed_this_run < args.verify_fd_n) and (done_before == 0)
                use_grad_ckpt = (not args.no_grad_ckpt) and (t >= args.grad_ckpt_min_len)
                if use_grad_ckpt:
                    ckpt_used_count += 1

                delta_k, ent_val, vstats = compute_fd_delta_for_adapter(
                    backbone=backbone,
                    lm_head=lm_head,
                    prefix_ids=prefix_ids,
                    green_mask_full=green_full,
                    safe_topk_ids=safe_tk,
                    valid_topk_mask=valid_tk,
                    lora_params=lora_params,
                    orig_weights=orig_weights,
                    eps=args.fd_eps,
                    fd_mode=args.fd_mode,
                    verify_double_eps=do_verify,
                    use_grad_ckpt=use_grad_ckpt,
                )
                delta_local[loc_i] = delta_k
                proxy_ent_local[loc_i] = ent_val
                done_mask[loc_i] = True
                completed_this_run += 1
                pbar.update(1)

                if vstats is not None:
                    verify_logs.append((m_idx, vstats))

                if do_verify and (completed_this_run == min(args.verify_fd_n, total_todo)) and verify_logs:
                    cos_vals = [v["cos"] for _, v in verify_logs]
                    mean_cos = float(np.mean(cos_vals))
                    med_cos = float(np.median(cos_vals))
                    min_cos = float(np.min(cos_vals))
                    mean_rel = float(np.mean([v["rel_l2"] for _, v in verify_logs]))
                    print(
                        f"[Rank {rank} FD Verify] n={len(verify_logs)} | "
                        f"mean_cos={mean_cos:.6f}, med_cos={med_cos:.6f}, min_cos={min_cos:.6f}, mean_rel_l2={mean_rel:.5f}"
                    )
                    if med_cos < args.verify_min_cos:
                        raise RuntimeError(
                            f"FD verification failed (med_cos={med_cos:.6f} < {args.verify_min_cos}, "
                            f"mean_cos={mean_cos:.6f}). "
                            "Hãy dùng --proxy_dtype fp32 hoặc chỉnh --fd_eps / --fd_mode central."
                        )

                if completed_this_run % args.flush_every == 0:
                    _save_shard_atomic()

            del orig_weights, lora_params
            base_model = detach_single_adapter(peft_model)
            del peft_model
            torch.cuda.empty_cache()
            _save_shard_atomic()

        pbar.close()
        elapsed = time.time() - t0
        print(
            f"[Rank {rank}] Finished {total_todo} positions in {elapsed / 60:.1f}m "
            f"(oob_vocab_ids={oob_vocab_count}, grad_ckpt_steps={ckpt_used_count}/{total_todo})"
        )
        del base_model
        torch.cuda.empty_cache()

    if world_size > 1:
        dist.barrier()

    if rank == 0:
        deltas_all, ents_all = [], []
        for r in range(world_size):
            sp = f"{args.out_path}.shard{r}_of_{world_size}.pt"
            sh = torch.load(sp, map_location="cpu", weights_only=False)
            n_r = sh["end_idx"] - sh["start_idx"]
            is_complete = bool(sh["done_mask"].all()) if "done_mask" in sh else (sh["done_local"] == n_r)
            assert is_complete, f"Incomplete shard {sp}: {sh.get('done_local')}/{n_r}"
            deltas_all.append(sh["delta_local"])
            ents_all.append(sh["proxy_ent_local"])

        delta_fp32 = torch.cat(deltas_all, dim=0)  # [N, k_cache]
        proxy_ent = torch.cat(ents_all, dim=0)     # [N]
        assert delta_fp32.shape == (N, k_cache)
        assert torch.isfinite(delta_fp32).all(), "Phát hiện NaN/Inf trong delta_exact!"

        # Checksum mặt nạ để khóa khớp từng bit với pha Train (không lưu mask xuống đĩa)
        wgrams_np = np.stack(
            [seqs[int(sample_ids[i])][int(pos_ts[i]) - w : int(pos_ts[i])] for i in range(N)]
        )
        mask_topk = green_mask_for_ids(
            torch.from_numpy(wgrams_np), secret_keys, topk_ids_all, gamma=args.gamma
        )
        mask_sha256 = compute_mask_sha256(mask_topk)
        green_rate = float(mask_topk.float().mean().item())

        delta_q, delta_scale = quantize_delta(delta_fp32, args.quant)

        # Thống kê riêng từng LoRA (dùng để kiểm tra thang đo trước khi chuẩn hóa theo sigma_m lúc train)
        per_adapter_stats = []
        for m_idx in range(M):
            sel = assigned_m == m_idx
            cnt_m = int(sel.sum())
            if cnt_m == 0:
                per_adapter_stats.append(
                    {
                        "adapter_id": m_idx,
                        "count": 0,
                        "std": 0.0,
                        "norm_p50": 0.0,
                        "norm_p95": 0.0,
                        "norm_p99": 0.0,
                        "norm_max": 0.0,
                    }
                )
                continue
            d_m = delta_fp32[sel]
            norms = d_m.norm(dim=-1).numpy()
            p50, p95, p99, pmax = np.percentile(norms, [50, 95, 99, 100])
            std_m = float(d_m.std().item())
            per_adapter_stats.append(
                {
                    "adapter_id": m_idx,
                    "count": cnt_m,
                    "std": std_m,
                    "norm_p50": float(p50),
                    "norm_p95": float(p95),
                    "norm_p99": float(p99),
                    "norm_max": float(pmax),
                }
            )
            lm = lora_metas[m_idx]
            print(
                f"[Stats m={m_idx} r={lm['lora_r']} e={lm['epochs']} n={cnt_m}] "
                f"std={std_m:.3e} | ||delta||_2 p50={p50:.3e}, p99={p99:.3e}, max={pmax:.3e}"
            )

        out_meta = dict(meta)
        out_meta["proxy_lora_id"] = torch.from_numpy(assigned_m)  # uint8 [N]
        out_meta["proxy_entropy"] = proxy_ent                     # fp16  [N]

        final_blob = {
            "header": {
                **header,
                "proxy_model": args.proxy_model,
                "lora_bank": lora_metas,
                "oob_verified": True,
                "oob_seed": args.oob_seed,
                "adapter_counts": adapter_counts,
                "per_adapter_stats": per_adapter_stats,
                "fd_eps": args.fd_eps,
                "fd_mode": args.fd_mode,
                "proxy_dtype": args.proxy_dtype,
                "gamma": args.gamma,
                "hash_version": HASH_VERSION,
                "mask_sha256": mask_sha256,
                "mask_green_rate": green_rate,
                "delta_quant": args.quant,
            },
            "vocab_map": meta_pack["vocab_map"],
            "topk_ids_local": meta_pack["topk_ids_local"],
            "meta": out_meta,
            "delta_q": delta_q,          # int16/int8 [N, k_cache]
            "delta_scale": delta_scale,  # fp32       [N]
        }
        torch.save(final_blob, args.out_path)
        mb = os.path.getsize(args.out_path) / (1024**2)
        print(
            f"[Saved] {args.out_path} ({mb:.2f} MB) | N={N}, M={M} (1 OOB/pos), k={k_cache} | "
            f"green_rate={green_rate:.4f} | mask_sha256={mask_sha256[:16]}..."
        )

        if not args.keep_shards:
            for r in range(world_size):
                sp = f"{args.out_path}.shard{r}_of_{world_size}.pt"
                if os.path.exists(sp):
                    os.remove(sp)
            legacy_shard = f"{args.out_path}.shard0_of_1.pt"
            if os.path.exists(legacy_shard):
                os.remove(legacy_shard)

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()