import argparse
import gzip
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# Ngưỡng 3 bin entropy: 0=low (<0.5), 1=mid [0.5, 1.5), 2=high (>=1.5)
BIN_QUOTAS = {
    0: (0.25, 0.40, 0.35),  # Math_Cot
    1: (0.20, 0.40, 0.40),  # Logic
}


def load_and_tokenize_rollouts(path: str, tokenizer):
    """Quy ước tokenize thống nhất dùng chung cho Bước 2, Bước 3 (FD) và lúc Train."""
    opener = gzip.open if path.endswith(".gz") else open
    seqs, prompt_lens, domain_ids = [], [], []
    with opener(path, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            rec = json.loads(line)
            assert rec["sample_id"] == idx, f"sample_id mismatch at line {idx}"
            p_ids = tokenizer.encode(rec["prompt"], add_special_tokens=False)
            r_ids = tokenizer.encode(rec["response"], add_special_tokens=False)
            seqs.append(np.asarray(p_ids + r_ids, dtype=np.int32))
            prompt_lens.append(len(p_ids))
            domain_ids.append(int(rec["domain_id"]))
    return seqs, prompt_lens, domain_ids


def pack_topk_ids(topk_ids_i32: torch.Tensor):
    """Ánh xạ về chỉ số cục bộ uint16 (~giảm 2x dung lượng so với int32)."""
    vocab_map, inv = torch.unique(topk_ids_i32, return_inverse=True)
    if vocab_map.numel() <= 65535:
        return vocab_map.to(torch.int32), inv.to(torch.uint16)
    return torch.empty(0, dtype=torch.int32), topk_ids_i32.to(torch.int32)


def sample_unique_keys(n: int, low: int, high: int, rng: random.Random) -> torch.Tensor:
    """Sinh n khóa int64 duy nhất (1 khóa riêng cho mỗi vị trí token)."""
    seen, keys = set(), []
    while len(keys) < n:
        k = rng.randrange(low, high)
        if k not in seen:
            seen.add(k)
            keys.append(k)
    return torch.tensor(keys, dtype=torch.int64)


def stratified_sample(
    candidates,
    target_n: int,
    key_range: tuple[int, int],
    rng: random.Random,
):
    by_dom_bin = {(d, b): [] for d in (0, 1) for b in (0, 1, 2)}
    for c in candidates:
        by_dom_bin[(c["domain_id"], c["bin_id"])].append(c)
    for lst in by_dom_bin.values():
        rng.shuffle(lst)

    avail = {d: sum(len(by_dom_bin[(d, b)]) for b in (0, 1, 2)) for d in (0, 1)}
    half = target_n // 2
    n1 = min(avail[1], half)
    n0 = min(avail[0], target_n - n1)
    if n0 + n1 < target_n:
        n1 = min(avail[1], target_n - n0)
    dom_targets = {0: n0, 1: n1}

    chosen = []
    for d in (0, 1):
        d_target = dom_targets[d]
        r0, r1, _ = BIN_QUOTAS[d]
        b0 = int(round(d_target * r0))
        b1 = int(round(d_target * r1))
        bin_targets = [b0, b1, max(0, d_target - b0 - b1)]

        taken, leftovers = [], []
        for b in (0, 1, 2):
            pool = by_dom_bin[(d, b)]
            take = min(len(pool), bin_targets[b])
            taken.extend(pool[:take])
            leftovers.extend(pool[take:])
        if len(taken) < d_target and leftovers:
            rng.shuffle(leftovers)
            taken.extend(leftovers[: d_target - len(taken)])
        chosen.extend(taken)

    rng.shuffle(chosen)
    N = len(chosen)
    assert N > 0, "No positions selected; check rollout lengths or thresholds."

    max_pos = max(c["pos_t"] for c in chosen)
    assert max_pos < 65535, f"pos_t={max_pos} exceeds uint16 limit"

    vocab_map, topk_ids_local = pack_topk_ids(
        torch.stack([c["topk_ids"] for c in chosen], dim=0)
    )

    return {
        "vocab_map": vocab_map,
        "topk_ids_local": topk_ids_local,
        "meta": {
            "sample_id": torch.tensor([c["sample_id"] for c in chosen], dtype=torch.int32),
            "pos_t": torch.tensor([c["pos_t"] for c in chosen], dtype=torch.uint16),
            "domain_id": torch.tensor([c["domain_id"] for c in chosen], dtype=torch.uint8),
            "secret_key": sample_unique_keys(N, key_range[0], key_range[1], rng),
            "teacher_entropy": torch.tensor(
                [c["entropy"] for c in chosen], dtype=torch.float16
            ),
        },
        "stats": {
            "count": N,
            "by_dom_bin": {
                f"d{d}_b{b}": sum(
                    1 for c in chosen if c["domain_id"] == d and c["bin_id"] == b
                )
                for d in (0, 1)
                for b in (0, 1, 2)
            },
        },
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts_path", type=str, required=True)
    parser.add_argument("--teacher_model", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="cache")
    parser.add_argument("--k_cache", type=int, default=128)
    parser.add_argument("--window_w", type=int, default=2)
    parser.add_argument("--num_train_pos", type=int, default=1_000_000)
    parser.add_argument("--num_val_pos", type=int, default=20_000)
    parser.add_argument("--val_seq_ratio", type=float, default=0.1)
    parser.add_argument("--max_per_bin_per_seq", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lm_head_chunk", type=int, default=256)
    parser.add_argument(
        "--attn_impl", type=str, default="sdpa", choices=["sdpa", "eager"]
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model)
    seqs, prompt_lens, domain_ids = load_and_tokenize_rollouts(
        args.rollouts_path, tokenizer
    )
    num_seqs = len(seqs)

    # Tách train/val nghiêm ngặt theo sample_id (0% rò rỉ giữa câu)
    all_sids = list(range(num_seqs))
    rng.shuffle(all_sids)
    n_val_seqs = max(1, int(round(num_seqs * args.val_seq_ratio)))
    val_seq_set = set(all_sids[:n_val_seqs])

    # Sort giảm dần theo độ dài chuỗi để giảm padding
    order = np.argsort([len(s) for s in seqs])[::-1].tolist()

    print(
        f"[Model] Loading {args.teacher_model} "
        f"(bf16, attn_impl={args.attn_impl}, no FlashAttention)..."
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.teacher_model,
        torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_impl,
        device_map="cuda",
    ).eval()

    backbone = getattr(model, model.base_model_prefix)
    lm_head = model.get_output_embeddings()
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else (tokenizer.eos_token_id or 0)
    )

    train_cands, val_cands = [], []
    for start in tqdm(range(0, num_seqs, args.batch_size), desc="Teacher forward"):
        batch_sids = order[start : start + args.batch_size]
        batch_seqs = [seqs[sid] for sid in batch_sids]
        max_len = max(len(s) for s in batch_seqs)

        input_ids = torch.full((len(batch_seqs), max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(batch_seqs), max_len), dtype=torch.long)
        for i, s in enumerate(batch_seqs):
            input_ids[i, : len(s)] = torch.from_numpy(s)
            attn_mask[i, : len(s)] = 1

        hidden = backbone(
            input_ids=input_ids.cuda(non_blocking=True),
            attention_mask=attn_mask.cuda(non_blocking=True),
            use_cache=False,
        ).last_hidden_state

        for i, sid in enumerate(batch_sids):
            L = len(seqs[sid])
            t_start = max(prompt_lens[sid], args.window_w)
            if L <= t_start:
                continue

            # hidden[i, t_start - 1 : L - 1] dự đoán seqs[sid][t_start : L]
            h_resp = hidden[i, t_start - 1 : L - 1]
            ent_chunks = []
            for c0 in range(0, h_resp.shape[0], args.lm_head_chunk):
                logits_c = lm_head(h_resp[c0 : c0 + args.lm_head_chunk]).float()
                log_p = F.log_softmax(logits_c, dim=-1)
                ent_chunks.append(-(log_p.exp() * log_p).sum(dim=-1).cpu())
            ent = torch.cat(ent_chunks, dim=0).numpy()

            bin_ids = np.where(ent < 0.5, 0, np.where(ent < 1.5, 1, 2))
            picked = []
            for b in (0, 1, 2):
                idxs = np.where(bin_ids == b)[0].tolist()
                if not idxs:
                    continue
                rng.shuffle(idxs)
                picked.extend(idxs[: args.max_per_bin_per_seq])
            if not picked:
                continue

            idx_t = torch.tensor(picked, dtype=torch.long, device=h_resp.device)
            sel_logits = lm_head(h_resp[idx_t]).float()
            sel_topk = (
                torch.topk(sel_logits, k=args.k_cache, dim=-1, largest=True, sorted=True)
                .indices.to(torch.int32)
                .cpu()
            )

            bucket = val_cands if sid in val_seq_set else train_cands
            dom = domain_ids[sid]
            for j, loc in enumerate(picked):
                bucket.append(
                    {
                        "sample_id": int(sid),
                        "pos_t": int(t_start + loc),
                        "domain_id": dom,
                        "bin_id": int(bin_ids[loc]),
                        "entropy": float(ent[loc]),
                        "topk_ids": sel_topk[j],
                    }
                )

    print(f"[Candidates] train_pool={len(train_cands)}, val_pool={len(val_cands)}")

    header_base = {
        "teacher_model": args.teacher_model,
        "rollouts_path": os.path.abspath(args.rollouts_path),
        "k_cache": args.k_cache,
        "window_w": args.window_w,
        "tokenize_rule": "encode(prompt, add_special_tokens=False) + encode(response, add_special_tokens=False)",
        "indexing_convention": "pos_t=target idx t; prefix=tokens[:t]; wgram=tokens[t-w:t]; logit=logits[t-1]",
        "domain_map": {0: "Math_Cot", 1: "Logic"},
    }

    # Miền khóa train [1, 2^62) và val [2^62, 2^63 - 1) tách biệt tuyệt đối
    for name, cands, target_n, key_range in [
        ("train", train_cands, args.num_train_pos, (1, 1 << 62)),
        ("val", val_cands, args.num_val_pos, (1 << 62, (1 << 63) - 1)),
    ]:
        pack = stratified_sample(cands, target_n, key_range, rng)
        pack["header"] = {**header_base, "split": name, "key_range": key_range}
        out_file = os.path.join(args.out_dir, f"meta_topk_{name}.pt")
        torch.save(pack, out_file)
        mb = os.path.getsize(out_file) / (1024**2)
        print(f"[Saved] {out_file} ({mb:.2f} MB) | {pack['stats']}")


if __name__ == "__main__":
    main()