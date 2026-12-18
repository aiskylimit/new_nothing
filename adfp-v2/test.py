import torch
import torch.nn.functional as F
from models.keo_operator import KEOOperator, TeacherGeometry
from step4_train_keo import (
    dequantize_delta, load_and_tokenize_rollouts, normalize_deltas_global,
    split_train_val_by_sample_id, unpack_topk_ids, verify_and_build_masks,
)
from transformers import AutoTokenizer

@torch.no_grad()
def gain_at_exact_kl(z, direction, target, tau=0.10, steps=25):
    log_p = F.log_softmax(z, dim=-1)
    p = log_p.exp()
    def eval_s(s):
        log_pt = F.log_softmax(z + s * direction, dim=-1)
        pt = log_pt.exp()
        kl = float((pt * (log_pt - log_p)).sum(-1).mean().item())
        gain = float(((pt - p) * target).sum(-1).mean().item())
        return gain, kl
    lo, hi = 0.0, 1.0
    while eval_s(hi)[1] < tau and hi < 1e4:
        hi *= 2.0
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if eval_s(mid)[1] < tau:
            lo = mid
        else:
            hi = mid
    return eval_s(0.5 * (lo + hi))

device = "cuda"
ckpt_path = "checkpoints/keo_k64_tau0.10/keo_best.pt"
fd_path = "cache/Distill-Qwen-7B/fd_cache_train.pt"
ext_path = "cache/Distill-Qwen-7B/teacher_extract_train.pt"

op, ckpt = KEOOperator.from_checkpoint(ckpt_path, device=device)
blob = torch.load(fd_path, map_location="cpu", weights_only=False)
ext = torch.load(ext_path, map_location="cpu", weights_only=False)
geom = TeacherGeometry(ext["w_tilde_unit"], ext["w_tilde_norm"], ext["lm_bias"]).to(device)

tok = AutoTokenizer.from_pretrained("models/DeepSeek-R1-Distill-Qwen-7B")
seqs = load_and_tokenize_rollouts("cache/rollouts_train_deepseek_qwen.jsonl.gz", tok)
tk_all = unpack_topk_ids(blob["vocab_map"], blob["topk_ids_local"])
mask_all = verify_and_build_masks(blob, seqs, tk_all, "diag")
delta_all = dequantize_delta(blob)

k = ckpt["k_train"]
tr_idx, va_idx = split_train_val_by_sample_id(blob["meta"]["sample_id"], 0.10, 42)
lid = blob["meta"].get("proxy_lora_id", None)
_, delta_va, _ = normalize_deltas_global(
    delta_all[tr_idx, ..., :k], delta_all[va_idx, ..., :k],
    lid[tr_idx] if lid is not None else None,
    lid[va_idx] if lid is not None else None,
)

z_va = ext["gathered_logits"]["train"][va_idx, :k].to(device)
tk_va = tk_all[va_idx, :k].to(device)
m_va = mask_all[va_idx, :k].to(device)
t_va = delta_va.to(device)

# Tính output KEO theo batch
preds = []
with torch.no_grad():
    for s in range(0, z_va.shape[0], 512):
        a, c, cp = geom.compute_geometry(tk_va[s:s+512], z_va[s:s+512])
        preds.append(op(z_va[s:s+512], m_va[s:s+512], a, c, cp))
keo_dir = torch.cat(preds, dim=0)
rad_dir = m_va.float() * 2.0 - 1.0

for name, d in [("Radioactive (m_sym)", rad_dir), ("KEO-ADFP", keo_dir), ("Oracle (exact Delta)", t_va)]:
    g, kl = gain_at_exact_kl(z_va, d, t_va, tau=0.10)
    print(f"{name:22s} @ kl={kl:.5f} -> gain={g:.4f} (eff={g/kl:.2f})")
