"""Fold phase-1 block experts into plain CausalLM checkpoints and cache them for phase 2.

Usage:
  python tools/os_block_merge.py --phase1-ckpt <phase1 run>/<best step> --out <cache dir> \
      [--ties-density 0.5] [--ties-lambda 0.8] [--save-dtype fp32|bf16]

Writes to --out:
  expert<k>/              W + s * A_k^T B_k^T for every hooked module (exact fold of expert k)
  merged_avg/             W + (1/K) * sum_k tau_k  (naive uniform average ablation baseline)
  merged_ties/            W + lam * TIES(tau_0..tau_{K-1}, density)
  manifest.json           source, LoRA config, TIES settings, fold accuracy, candidate paths
  bridge_diagnostics.json rich merging diagnostics for method analysis:
                            - expert Frobenius norms & relative norms ||dW_k|| / ||W_0||
                            - global, per-layer, and per-projection pairwise cosine matrices
                            - TIES sign-conflict rates (before/after trim) & kept entry fraction
                            - cosine similarities between merged_{avg,ties} and each expert

Every output is a standard CausalLM checkpoint with no LoRA sidecar, so phase 2
and evaluators load it directly via AutoModelForCausalLM.
"""

import argparse
import json
import os
import re
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from os_vdkl.block_lora import (  # noqa: E402
    _get_module,
    attach_block_experts,
    fold_into_model,
    load_sidecar,
    route,
    task_vectors,
    ties_merge,
)


def flat_ties(vectors, names, density, lam):
    """TIES over all modules at once, returning merged deltas and detailed conflict stats."""
    shapes = [vectors[n].shape[1:] for n in names]
    flat = torch.cat([vectors[n].reshape(vectors[n].size(0), -1).float() for n in names], dim=1)
    num = flat.size(0)

    signs_before = torch.sign(flat)
    conflict_before = ((signs_before > 0).any(0) & (signs_before < 0).any(0)).float().mean().item()

    if density < 1.0:
        keep = max(1, int(round(density * flat.size(1))))
        thresh = flat.abs().kthvalue(flat.size(1) - keep + 1, dim=1, keepdim=True).values
        trimmed = torch.where(flat.abs() >= thresh, flat, torch.zeros_like(flat))
    else:
        trimmed = flat

    signs_after = torch.sign(trimmed)
    active_any = (trimmed != 0).any(0)
    conflict_after = (
        ((signs_after > 0).any(0) & (signs_after < 0).any(0)).float().sum().item()
        / max(1.0, active_any.float().sum().item())
    )
    kept_union_frac = active_any.float().mean().item()

    merged_flat = ties_merge(flat, density=density, lam=lam).double()
    out, offset = {}, 0
    for name, shape in zip(names, shapes):
        size = int(torch.tensor(shape).prod().item())
        out[name] = merged_flat[offset:offset + size].reshape(shape)
        offset += size

    stats = {
        "sign_conflict_fraction_before_trim": round(conflict_before, 6),
        "sign_conflict_fraction_after_trim_on_active": round(conflict_after, 6),
        "active_union_fraction_after_trim": round(kept_union_frac, 6),
        "num_experts": int(num),
        "total_task_vector_params": int(flat.size(1)),
    }
    return out, stats


def flat_avg(vectors, names):
    """Simple uniform average ``(1/K) * sum_k tau_k`` per module."""
    return {n: vectors[n].mean(dim=0) for n in names}


def _cosine_matrix(mat):
    """Row-wise cosine similarity matrix for ``mat: [K, D]``."""
    normed = F.normalize(mat.float(), p=2, dim=1, eps=1e-12)
    sim = (normed @ normed.transpose(0, 1)).cpu().tolist()
    return [[round(float(v), 6) for v in row] for row in sim]


def _mean_offdiag(mat_list):
    k = len(mat_list)
    if k < 2:
        return 0.0
    vals = [mat_list[i][j] for i in range(k) for j in range(i + 1, k)]
    return round(sum(vals) / len(vals), 6)


def compute_bridge_diagnostics(base_model, vectors, merged_avg, merged_ties, names, ties_stats):
    """Compute rich geometric diagnostics of expert deltas and merge quality."""
    num_experts = next(iter(vectors.values())).size(0)
    flat_experts = torch.cat([vectors[n].reshape(num_experts, -1).float() for n in names], dim=1)
    flat_avg_vec = torch.cat([merged_avg[n].reshape(-1).float() for n in names], dim=0)
    flat_ties_vec = torch.cat([merged_ties[n].reshape(-1).float() for n in names], dim=0)

    base_flat_norms = []
    for n in names:
        mod = _get_module(base_model, n)
        base_flat_norms.append(mod.weight.detach().float().norm().item() ** 2)
    base_total_norm = max(1e-12, sum(base_flat_norms) ** 0.5)

    expert_norms = [float(flat_experts[k].norm().item()) for k in range(num_experts)]
    expert_rel_norms = [round(v / base_total_norm, 6) for v in expert_norms]
    norm_avg = float(flat_avg_vec.norm().item())
    norm_ties = float(flat_ties_vec.norm().item())

    cos_global = _cosine_matrix(flat_experts)
    cos_avg_vs_experts = [
        round(float(F.cosine_similarity(flat_avg_vec.unsqueeze(0), flat_experts[k].unsqueeze(0)).item()), 6)
        for k in range(num_experts)
    ]
    cos_ties_vs_experts = [
        round(float(F.cosine_similarity(flat_ties_vec.unsqueeze(0), flat_experts[k].unsqueeze(0)).item()), 6)
        for k in range(num_experts)
    ]
    cos_ties_vs_avg = round(
        float(F.cosine_similarity(flat_ties_vec.unsqueeze(0), flat_avg_vec.unsqueeze(0)).item()), 6
    )

    # Group by layer index and projection type (attn vs mlp)
    by_layer = {}
    by_proj_group = {}
    layer_re = re.compile(r"\.(\d+)\.")
    for n in names:
        m = layer_re.search(n)
        lid = m.group(1) if m else "unknown"
        by_layer.setdefault(lid, []).append(n)
        group = "attn" if "attn" in n else ("mlp" if "mlp" in n else "other")
        by_proj_group.setdefault(group, []).append(n)

    per_layer = {}
    for lid, mod_names in sorted(by_layer.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 9999):
        fe = torch.cat([vectors[n].reshape(num_experts, -1).float() for n in mod_names], dim=1)
        w0_norm = max(
            1e-12,
            sum(_get_module(base_model, n).weight.detach().float().norm().item() ** 2 for n in mod_names) ** 0.5,
        )
        cmat = _cosine_matrix(fe)
        per_layer[lid] = {
            "expert_norms": [round(float(fe[k].norm().item()), 6) for k in range(num_experts)],
            "expert_rel_norms": [round(float(fe[k].norm().item()) / w0_norm, 6) for k in range(num_experts)],
            "mean_pairwise_cosine": _mean_offdiag(cmat),
            "pairwise_cosine": cmat,
        }

    per_group = {}
    for grp, mod_names in sorted(by_proj_group.items()):
        fe = torch.cat([vectors[n].reshape(num_experts, -1).float() for n in mod_names], dim=1)
        w0_norm = max(
            1e-12,
            sum(_get_module(base_model, n).weight.detach().float().norm().item() ** 2 for n in mod_names) ** 0.5,
        )
        cmat = _cosine_matrix(fe)
        per_group[grp] = {
            "num_modules": len(mod_names),
            "expert_norms": [round(float(fe[k].norm().item()), 6) for k in range(num_experts)],
            "expert_rel_norms": [round(float(fe[k].norm().item()) / w0_norm, 6) for k in range(num_experts)],
            "mean_pairwise_cosine": _mean_offdiag(cmat),
        }

    return {
        "base_hooked_frobenius_norm": round(base_total_norm, 6),
        "expert_norms": [round(v, 6) for v in expert_norms],
        "expert_rel_norms": expert_rel_norms,
        "mean_expert_norm": round(sum(expert_norms) / max(1, num_experts), 6),
        "merged_avg_norm": round(norm_avg, 6),
        "merged_avg_rel_norm": round(norm_avg / base_total_norm, 6),
        "merged_ties_norm": round(norm_ties, 6),
        "merged_ties_rel_norm": round(norm_ties / base_total_norm, 6),
        "ties_to_avg_norm_ratio": round(norm_ties / max(1e-12, norm_avg), 6),
        "pairwise_cosine_global": cos_global,
        "mean_pairwise_cosine_global": _mean_offdiag(cos_global),
        "cos_avg_vs_experts": cos_avg_vs_experts,
        "cos_ties_vs_experts": cos_ties_vs_experts,
        "cos_ties_vs_avg": cos_ties_vs_avg,
        "ties_stats": ties_stats,
        "per_projection_group": per_group,
        "per_layer": per_layer,
    }


def load_plain(path, device):
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.float32, low_cpu_mem_usage=False
    ).to(device)
    model.eval()
    return model


def save_plain(model, tokenizer, path, save_dtype="fp32"):
    os.makedirs(path, exist_ok=True)
    if save_dtype == "bf16":
        model = model.to(dtype=torch.bfloat16)
    model.save_pretrained(path, safe_serialization=False)
    tokenizer.save_pretrained(path)
    assert not os.path.exists(os.path.join(path, "os_block_lora.pt"))


def tied(model):
    if hasattr(model, "transformer") and hasattr(model.transformer, "wte"):
        return model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr()
    if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
        return model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase1-ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ties-density", type=float, default=0.5)
    parser.add_argument("--ties-lambda", type=float, default=0.8)
    parser.add_argument("--verify-tokens", type=int, default=64)
    parser.add_argument("--save-dtype", choices=["fp32", "bf16"], default="fp32")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = load_sidecar(args.phase1_ckpt)
    cfg = state["config"]
    names = list(state["modules"].keys())
    num_experts = int(cfg["num_experts"])
    tokenizer = AutoTokenizer.from_pretrained(args.phase1_ckpt)
    vectors = task_vectors(state)

    routed = load_plain(args.phase1_ckpt, device)
    attach_block_experts(routed, num_experts, cfg["rank"], cfg["alpha"], state=state)
    routed.eval()
    torch.manual_seed(0)
    probe = torch.randint(0, routed.config.vocab_size, (2, args.verify_tokens), device=device)

    manifest = {
        "source": os.path.abspath(args.phase1_ckpt),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "lora": cfg,
        "modules": names,
        "ties": {"density": args.ties_density, "lambda": args.ties_lambda},
        "experts": {},
    }

    for k in range(num_experts):
        model = load_plain(args.phase1_ckpt, device)
        fold_into_model(model, {n: vectors[n][k] for n in names})
        with torch.no_grad(), route(routed, k):
            ref = routed(input_ids=probe).logits
        with torch.no_grad():
            got = model(input_ids=probe).logits
        diff = (ref - got).abs().max().item()
        path = os.path.join(args.out, f"expert{k}")
        save_plain(model, tokenizer, path, save_dtype=args.save_dtype)
        reloaded = load_plain(path, "cpu")
        manifest["experts"][f"expert{k}"] = {
            "path": os.path.abspath(path),
            "max_logit_diff_vs_routed": diff,
            "tied_head": tied(reloaded),
            "params": sum(p.numel() for p in reloaded.parameters()),
        }
        print(f"[merge] expert{k}: max |logit diff| vs routed phase-1 = {diff:.2e}", flush=True)
        if diff > 1e-2:
            sys.exit(f"[merge] expert{k} does not match the routed model (diff {diff}); refusing to cache it")
        del model, reloaded

    # Compute merged_avg (uniform average ablation) and merged_ties
    avg_deltas = flat_avg(vectors, names)
    ties_deltas, ties_stats = flat_ties(vectors, names, args.ties_density, args.ties_lambda)

    # Compute geometric diagnostics against base weights before mutating
    diagnostics = compute_bridge_diagnostics(routed, vectors, avg_deltas, ties_deltas, names, ties_stats)
    del routed

    # Save merged_avg
    model_avg = load_plain(args.phase1_ckpt, device)
    fold_into_model(model_avg, avg_deltas)
    avg_path = os.path.join(args.out, "merged_avg")
    save_plain(model_avg, tokenizer, avg_path, save_dtype=args.save_dtype)
    reloaded_avg = load_plain(avg_path, "cpu")
    manifest["merged_avg"] = {
        "path": os.path.abspath(avg_path),
        "tied_head": tied(reloaded_avg),
        "params": sum(p.numel() for p in reloaded_avg.parameters()),
    }
    del model_avg, reloaded_avg

    # Save merged_ties
    model_ties = load_plain(args.phase1_ckpt, device)
    fold_into_model(model_ties, ties_deltas)
    ties_path = os.path.join(args.out, "merged_ties")
    save_plain(model_ties, tokenizer, ties_path, save_dtype=args.save_dtype)
    reloaded_ties = load_plain(ties_path, "cpu")
    conflict = ties_stats["sign_conflict_fraction_before_trim"]
    manifest["merged_ties"] = {
        "path": os.path.abspath(ties_path),
        "sign_conflict_fraction_before_trim": conflict,
        "sign_conflict_fraction_after_trim_on_active": ties_stats["sign_conflict_fraction_after_trim_on_active"],
        "active_union_fraction_after_trim": ties_stats["active_union_fraction_after_trim"],
        "tied_head": tied(reloaded_ties),
        "params": sum(p.numel() for p in reloaded_ties.parameters()),
    }
    del model_ties, reloaded_ties

    manifest["diagnostics_summary"] = {
        "mean_pairwise_cosine_global": diagnostics["mean_pairwise_cosine_global"],
        "expert_rel_norms": diagnostics["expert_rel_norms"],
        "merged_avg_rel_norm": diagnostics["merged_avg_rel_norm"],
        "merged_ties_rel_norm": diagnostics["merged_ties_rel_norm"],
        "cos_ties_vs_experts": diagnostics["cos_ties_vs_experts"],
        "cos_ties_vs_avg": diagnostics["cos_ties_vs_avg"],
    }

    print(
        f"[merge] merged_ties: sign_conflict={100 * conflict:.1f}% (before trim), "
        f"{100 * ties_stats['sign_conflict_fraction_after_trim_on_active']:.1f}% (after trim active) | "
        f"mean_expert_cos={diagnostics['mean_pairwise_cosine_global']:.4f} | "
        f"rel_norms={diagnostics['expert_rel_norms']} -> avg={diagnostics['merged_avg_rel_norm']:.4f}, "
        f"ties={diagnostics['merged_ties_rel_norm']:.4f}",
        flush=True,
    )

    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    with open(os.path.join(args.out, "bridge_diagnostics.json"), "w", encoding="utf-8") as handle:
        json.dump(diagnostics, handle, indent=2)
        handle.write("\n")
    print(f"[merge] wrote {args.out}/manifest.json and bridge_diagnostics.json", flush=True)


if __name__ == "__main__":
    main()
