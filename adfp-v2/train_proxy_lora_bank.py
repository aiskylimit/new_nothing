import argparse
import gzip
import json
import math
import os
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.distributed as dist
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)


def init_distributed() -> Tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world_size, local_rank
    torch.cuda.set_device(0)
    return 0, 1, 0


def parse_int_schedule(spec: str) -> List[int]:
    vals = [int(x.strip()) for x in spec.split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Schedule rỗng: {spec!r}")
    return vals


def load_and_prepare_samples(
    data_path: str, tokenizer, max_seq_len: int
) -> Dict[int, Tuple[List[int], List[int]]]:
    """Đọc file .jsonl/.jsonl.gz và tokenize thành (input_ids, labels) chỉ tính loss trên response."""
    opener = gzip.open if data_path.endswith(".gz") else open
    eos_id = tokenizer.eos_token_id
    samples: Dict[int, Tuple[List[int], List[int]]] = {}
    skipped = 0

    with opener(data_path, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            sid = int(rec.get("sample_id", idx))
            prompt_text = rec.get("prompt") or rec.get("instruction") or ""
            resp_text = rec.get("response") or rec.get("generated_text") or ""
            if not prompt_text or not resp_text:
                skipped += 1
                continue

            p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            r_ids = tokenizer.encode(resp_text, add_special_tokens=False)
            if eos_id is not None and (not r_ids or r_ids[-1] != eos_id):
                r_ids = r_ids + [eos_id]

            # Đảm bảo giữ lại ít nhất phần response khi cắt theo max_seq_len
            if len(p_ids) >= max_seq_len - 1:
                skipped += 1
                continue
            max_resp = max_seq_len - len(p_ids)
            r_ids = r_ids[:max_resp]
            if not r_ids:
                skipped += 1
                continue

            input_ids = p_ids + r_ids
            labels = [-100] * len(p_ids) + r_ids
            samples[sid] = (input_ids, labels)

    if not samples:
        raise ValueError(f"Không đọc được mẫu hợp lệ nào từ {data_path!r} (skipped={skipped}).")
    return samples


def build_oob_safe_splits(
    all_sids: List[int],
    num_adapters: int,
    samples_per_lora: int,
    seed: int,
) -> List[List[int]]:
    """
    Chọn ngẫu nhiên samples_per_lora sample_id cho từng LoRA (xác định theo seed),
    đồng thời đảm bảo KHÔNG có sample_id nào xuất hiện trong cả M LoRA (an toàn OOB 100%).
    """
    n_avail = len(all_sids)
    k = min(samples_per_lora, n_avail)
    if num_adapters > 1:
        max_k = (n_avail * (num_adapters - 1)) // num_adapters
        if k > max_k:
            raise ValueError(
                f"samples_per_lora={k} vượt quá giới hạn OOB ({max_k}) với {n_avail} mẫu "
                f"và M={num_adapters} LoRA (step3_build_fd_cache.py cần mỗi mẫu vắng mặt ở ít nhất 1 LoRA)."
            )

    rng = random.Random(seed)
    split_sets: List[set[int]] = []
    for _ in range(num_adapters):
        sub_rng = random.Random(rng.randrange(1 << 62))
        split_sets.append(set(sub_rng.sample(all_sids, k)))

    # Nếu có sid rơi vào tất cả M adapter, hoán đổi lấy sid đang xuất hiện <= M - 2 adapter
    if num_adapters > 1:
        counts = {sid: 0 for sid in all_sids}
        for s in split_sets:
            for sid in s:
                counts[sid] += 1

        bad_sids = [sid for sid in all_sids if counts[sid] == num_adapters]
        rng.shuffle(bad_sids)
        adapter_swaps = [0] * num_adapters

        for bad_sid in bad_sids:
            good_sids = [sid for sid in all_sids if counts[sid] <= num_adapters - 2]
            min_c = min(counts[sid] for sid in good_sids)
            good_sid = rng.choice([sid for sid in good_sids if counts[sid] == min_c])

            elig_m = [m for m in range(num_adapters) if good_sid not in split_sets[m]]
            min_swaps = min(adapter_swaps[m] for m in elig_m)
            m = rng.choice([idx for idx in elig_m if adapter_swaps[idx] == min_swaps])

            split_sets[m].remove(bad_sid)
            split_sets[m].add(good_sid)
            counts[bad_sid] -= 1
            counts[good_sid] += 1
            adapter_swaps[m] += 1

        assert max(counts.values()) < num_adapters, "Phát hiện sample_id xuất hiện trong tất cả M LoRA!"

    splits = [sorted(s) for s in split_sets]
    assert all(len(s) == k for s in splits)
    if num_adapters > 1:
        check_common = set(splits[0])
        for s in splits[1:]:
            check_common &= set(s)
        assert not check_common, "Phát hiện sample_id xuất hiện trong tất cả M LoRA!"

    return splits


class SFTDataset(Dataset):
    def __init__(self, items: List[Tuple[List[int], List[int]]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        return self.items[idx]


def make_collate_fn(pad_id: int):
    def _collate(batch: List[Tuple[List[int], List[int]]]):
        max_len = max(len(inp) for inp, _ in batch)
        bs = len(batch)
        input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
        labels = torch.full((bs, max_len), -100, dtype=torch.long)
        for i, (inp, lab) in enumerate(batch):
            L = len(inp)
            input_ids[i, :L] = torch.tensor(inp, dtype=torch.long)
            attention_mask[i, :L] = 1
            labels[i, :L] = torch.tensor(lab, dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return _collate


def train_single_adapter(
    base_model,
    train_items: List[Tuple[List[int], List[int]]],
    pad_id: int,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    target_modules: List[str],
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    weight_decay: float,
    warmup_ratio: float,
    seed: int,
    device: torch.device,
    desc: str,
    disable_pbar: bool,
):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.train()

    # Giữ tham số LoRA ở fp32 để tối ưu ổn định khi base ở bf16
    trainable_params = []
    for p in peft_model.parameters():
        if p.requires_grad:
            p.data = p.data.to(dtype=torch.float32)
            trainable_params.append(p)

    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = DataLoader(
        SFTDataset(train_items),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        collate_fn=make_collate_fn(pad_id),
        generator=gen,
        num_workers=0,
        pin_memory=True,
    )

    steps_per_epoch = math.ceil(len(loader) / grad_accum)
    total_opt_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = int(round(total_opt_steps * warmup_ratio))

    optimizer = torch.optim.AdamW(
        trainable_params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95)
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps
    )

    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    loss_steps = 0
    opt_step = 0

    pbar = tqdm(total=total_opt_steps, desc=desc, disable=disable_pbar)
    for ep in range(epochs):
        num_batches = len(loader)
        for b_idx, batch in enumerate(loader):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            # Chia đúng số micro-batch thực tế ở cuối epoch
            rem_in_epoch = num_batches - (b_idx // grad_accum) * grad_accum
            denom = min(grad_accum, rem_in_epoch)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = peft_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    use_cache=False,
                )
                loss = out.loss / denom

            loss.backward()
            running_loss += float(out.loss.detach().item())
            loss_steps += 1

            is_step = ((b_idx + 1) % grad_accum == 0) or (b_idx + 1 == num_batches)
            if is_step:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                pbar.update(1)
                if opt_step % 5 == 0 or opt_step == total_opt_steps:
                    pbar.set_postfix(
                        ep=f"{ep + 1}/{epochs}",
                        loss=f"{running_loss / max(1, loss_steps):.4f}",
                        lr=f"{scheduler.get_last_lr()[0]:.2e}",
                    )

    pbar.close()
    final_loss = running_loss / max(1, loss_steps)
    return peft_model, final_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--proxy_model", type=str, required=True, help="VD: Qwen/Qwen2.5-3B")
    parser.add_argument("--data_path", type=str, required=True, help="VD: ./cache/distill_deepseek.jsonl.gz")
    parser.add_argument("--out_dir", type=str, required=True, help="VD: checkpoints/qwen2.5-3b_bank")
    parser.add_argument("--samples_per_lora", type=int, default=1000)
    parser.add_argument("--epochs_schedule", type=str, default="1,1,1,1,3,3,3,3")
    parser.add_argument("--ranks_schedule", type=str, default="64,64,128,128,64,64,128,128")
    parser.add_argument("--lora_alpha", type=int, default=None, help="Nếu bỏ trống sẽ dùng int(r * lora_alpha_ratio).")
    parser.add_argument("--lora_alpha_ratio", type=float, default=2.0)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--target_modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--max_seq_len", type=int, default=2048)
    parser.add_argument("--attn_impl", type=str, default="sdpa", choices=["sdpa", "eager"])
    parser.add_argument("--no_grad_ckpt", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Bỏ qua LoRA đã có đủ checkpoint + bank_meta.json.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rank, world_size, local_rank = init_distributed()
    device = torch.device(f"cuda:{local_rank}")

    epochs_list = parse_int_schedule(args.epochs_schedule)
    ranks_list = parse_int_schedule(args.ranks_schedule)
    if len(epochs_list) != len(ranks_list):
        raise ValueError(
            f"Độ dài epochs_schedule ({len(epochs_list)}) != ranks_schedule ({len(ranks_list)})."
        )
    M = len(epochs_list)
    target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]

    os.makedirs(args.out_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.proxy_model)
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else (tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
    )

    samples_by_sid = load_and_prepare_samples(args.data_path, tokenizer, args.max_seq_len)
    all_sids = sorted(samples_by_sid.keys())
    splits = build_oob_safe_splits(all_sids, M, args.samples_per_lora, seed=args.seed)

    if rank == 0:
        print(
            f"[Proxy Bank] proxy_model={args.proxy_model} | M={M} LoRAs | "
            f"data_avail={len(all_sids)} | samples_per_lora={len(splits[0])} | "
            f"eff_bs={args.batch_size * args.grad_accum} | world_size={world_size}"
        )

    adapter_dirs = [
        os.path.join(args.out_dir, f"lora_m{m}_r{ranks_list[m]}_e{epochs_list[m]}")
        for m in range(M)
    ]

    # Chỉ load base_model nếu rank này thực sự có adapter cần train
    my_indices = [m for m in range(rank, M, world_size)]
    todo_indices = []
    for m in my_indices:
        adir = adapter_dirs[m]
        done = (
            args.resume
            and os.path.exists(os.path.join(adir, "bank_meta.json"))
            and os.path.exists(os.path.join(adir, "adapter_config.json"))
        )
        if done:
            print(f"[Rank {rank}] Skip existing adapter m={m} ({adir})")
        else:
            todo_indices.append(m)

    if todo_indices:
        print(f"[Rank {rank}] Loading base model {args.proxy_model} (bf16, attn={args.attn_impl})...")
        base_model = AutoModelForCausalLM.from_pretrained(
            args.proxy_model,
            torch_dtype=torch.bfloat16,
            attn_implementation=args.attn_impl,
        ).to(device)
        base_model.config.use_cache = False
        if not args.no_grad_ckpt:
            base_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            base_model.enable_input_require_grads()

        for m in todo_indices:
            r = ranks_list[m]
            ep = epochs_list[m]
            alpha = args.lora_alpha if args.lora_alpha is not None else int(round(r * args.lora_alpha_ratio))
            adapter_seed = args.seed + 1000 * m
            train_sids = splits[m]
            train_items = [samples_by_sid[sid] for sid in train_sids]
            adir = adapter_dirs[m]
            os.makedirs(adir, exist_ok=True)

            t0 = time.time()
            peft_model, final_loss = train_single_adapter(
                base_model=base_model,
                train_items=train_items,
                pad_id=pad_id,
                lora_r=r,
                lora_alpha=alpha,
                lora_dropout=args.lora_dropout,
                target_modules=target_modules,
                epochs=ep,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                lr=args.lr,
                weight_decay=args.weight_decay,
                warmup_ratio=args.warmup_ratio,
                seed=adapter_seed,
                device=device,
                desc=f"R{rank} m={m} (r={r}, e={ep})",
                disable_pbar=(rank != 0 and world_size > 1),
            )
            elapsed = time.time() - t0

            peft_model.save_pretrained(adir)
            meta = {
                "adapter_id": m,
                "path": os.path.abspath(adir),
                "proxy_model": args.proxy_model,
                "data_path": os.path.abspath(args.data_path),
                "epochs": ep,
                "lora_r": r,
                "lora_alpha": alpha,
                "lora_dropout": args.lora_dropout,
                "target_modules": target_modules,
                "seed": adapter_seed,
                "num_train_samples": len(train_sids),
                "train_sample_ids": train_sids,
                "final_loss": final_loss,
                "train_seconds": round(elapsed, 2),
            }
            with open(os.path.join(adir, "bank_meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)

            print(
                f"[Rank {rank}] Saved m={m} -> {adir} | r={r}, alpha={alpha}, ep={ep}, "
                f"n={len(train_sids)}, loss={final_loss:.4f} ({elapsed:.1f}s)"
            )

            # Gỡ LoRA khỏi base_model để tái sử dụng base weights sạch cho adapter tiếp theo
            base_model = peft_model.unload()
            for attr in ("peft_config", "_hf_peft_config_loaded"):
                base_model.__dict__.pop(attr, None)
            del peft_model
            torch.cuda.empty_cache()

        del base_model
        torch.cuda.empty_cache()

    if world_size > 1:
        dist.barrier()

    if rank == 0:
        adapters_summary = []
        for m in range(M):
            meta_file = os.path.join(adapter_dirs[m], "bank_meta.json")
            with open(meta_file, "r", encoding="utf-8") as f:
                m_meta = json.load(f)
            adapters_summary.append(
                {
                    "adapter_id": m,
                    "path": m_meta["path"],
                    "epochs": m_meta["epochs"],
                    "lora_r": m_meta["lora_r"],
                    "lora_alpha": m_meta["lora_alpha"],
                    "seed": m_meta["seed"],
                    "num_train_samples": m_meta["num_train_samples"],
                    "final_loss": m_meta.get("final_loss"),
                }
            )
        manifest = {
            "proxy_model": args.proxy_model,
            "data_path": os.path.abspath(args.data_path),
            "num_adapters": M,
            "samples_per_lora": len(splits[0]),
            "seed": args.seed,
            "adapters": adapters_summary,
        }
        manifest_path = os.path.join(args.out_dir, "bank_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        print(f"[Saved Manifest] {manifest_path} ({M} adapters)")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
