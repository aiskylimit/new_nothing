"""Offline multi-GPU Teacher response generator for prompt-only distillation datasets.

Matches the DistiLLM-2 / WASD Table 8 data protocol for Qwen2.5-Coder:
- Reads prompts from local WizardCoder train.jsonl / valid.jsonl (ignoring the weak
  GPT-3.5-turbo output column).
- Generates one response per prompt using the local Teacher model
  (Qwen2.5-Coder-7B-Instruct) in bfloat16 with length-sorted high-batch decoding.
- Multi-GPU via ``torchrun --standalone --nproc_per_node N`` (or single GPU).
- Strictly offline and fully resumable per prompt index via per-rank shard JSONL files.

Usage:
  torchrun --standalone --nproc_per_node 2 tools/generate_teacher_data.py \
      --teacher-model /mnt/local/.../models/Qwen2.5-Coder-7B-Instruct \
      --in-dir /mnt/local/.../processed_data/wizardcoder \
      --out-dir /mnt/local/.../processed_data/wizardcoder_teacher7b \
      --batch-size 128 --max-new-tokens 512 --temperature 0.8 --top-p 0.95
"""

import argparse
import json
import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def init_dist():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl", timeout=timedelta(minutes=300))
        else:
            dist.init_process_group(backend="gloo", timeout=timedelta(minutes=300))
        return rank, world_size, local_rank
    return 0, 1, 0


def read_jsonl(path, max_samples=0):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_samples > 0 and len(rows) >= max_samples:
                break
    return rows


def format_prompt(tokenizer, prompt_text):
    messages = [{"role": "user", "content": prompt_text}]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt_text


def load_done_shard(shard_path):
    done = {}
    if os.path.isfile(shard_path):
        with open(shard_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done[int(rec["idx"])] = rec["output"]
                except Exception:
                    continue
    return done


def generate_split(split_name, rows, model, tokenizer, out_dir, args, rank, world_size, device):
    final_path = os.path.join(out_dir, f"{split_name}.jsonl")
    done_marker = os.path.join(out_dir, f".{split_name}.done")
    if os.path.isfile(done_marker) and os.path.isfile(final_path):
        if rank == 0:
            print(f"[teacher-gen] {split_name} already cached at {final_path}", flush=True)
        return {"split": split_name, "count": len(rows), "cached": True}

    shards_dir = os.path.join(out_dir, "shards")
    os.makedirs(shards_dir, exist_ok=True)
    shard_path = os.path.join(shards_dir, f"{split_name}_rank{rank}.jsonl")
    done = load_done_shard(shard_path)

    my_indices = [i for i in range(len(rows)) if i % world_size == rank and i not in done]
    # Sort by prompt length descending so batches have minimal padding waste
    my_indices.sort(key=lambda i: len(rows[i].get("prompt", "")), reverse=True)

    if rank == 0:
        print(
            f"[teacher-gen] {split_name}: total={len(rows)} | rank0 pending={len(my_indices)} "
            f"| batch_size={args.batch_size}/GPU x {world_size} GPUs | T={args.temperature} top_p={args.top_p}",
            flush=True,
        )

    t0 = time.time()
    prev_pad = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    do_sample = args.temperature > 0.0
    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": do_sample,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = args.temperature
        gen_kwargs["top_p"] = args.top_p
    else:
        gen_kwargs["temperature"] = None
        gen_kwargs["top_p"] = None
        gen_kwargs["top_k"] = None

    try:
        pbar = tqdm(
            range(0, len(my_indices), args.batch_size),
            desc=f"TeacherGen {split_name} (r{rank})",
            disable=(rank != 0),
        )
        with open(shard_path, "a", encoding="utf-8") as sf:
            for start in pbar:
                batch_idx = my_indices[start:start + args.batch_size]
                prompts = [format_prompt(tokenizer, str(rows[i]["prompt"])) for i in batch_idx]
                enc = tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=args.max_prompt_length,
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                prompt_len = enc["input_ids"].size(1)
                with torch.no_grad():
                    out_ids = model.generate(**enc, **gen_kwargs)
                gen_ids = out_ids[:, prompt_len:]
                texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
                for i, text in zip(batch_idx, texts):
                    cleaned = text.strip()
                    if not cleaned:
                        cleaned = str(rows[i].get("output", "")).strip()
                    done[i] = cleaned
                    sf.write(json.dumps({"idx": i, "output": cleaned}, ensure_ascii=False) + "\n")
                sf.flush()
    finally:
        tokenizer.padding_side = prev_pad

    if world_size > 1:
        dist.barrier()

    elapsed = time.time() - t0
    stats = {"split": split_name, "count": len(rows), "cached": False, "wall_seconds": round(elapsed, 1)}
    if rank == 0:
        merged = {}
        for r in range(world_size):
            r_path = os.path.join(shards_dir, f"{split_name}_rank{r}.jsonl")
            merged.update(load_done_shard(r_path))
        if len(merged) != len(rows):
            raise RuntimeError(f"Expected {len(rows)} generated outputs for {split_name}, got {len(merged)}")
        tmp_path = final_path + ".tmp"
        char_lens = []
        with open(tmp_path, "w", encoding="utf-8") as out_f:
            for i, row in enumerate(rows):
                out_text = merged[i]
                char_lens.append(len(out_text))
                out_f.write(
                    json.dumps({"prompt": str(row["prompt"]), "output": out_text}, ensure_ascii=False) + "\n"
                )
        os.replace(tmp_path, final_path)
        with open(done_marker, "w", encoding="utf-8") as mf:
            mf.write(f"done {len(rows)} at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        stats["avg_output_chars"] = round(sum(char_lens) / max(1, len(char_lens)), 1)
        print(
            f"[teacher-gen] wrote {final_path} ({len(rows)} rows, avg {stats['avg_output_chars']} chars, {elapsed:.1f}s)",
            flush=True,
        )

    if world_size > 1:
        dist.barrier()
    return stats


def main():
    parser = argparse.ArgumentParser(description="Offline multi-GPU Teacher response generator")
    parser.add_argument("--teacher-model", required=True)
    parser.add_argument("--in-dir", required=True, help="dir with train.jsonl and valid.jsonl")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-prompt-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=0, help="0 = full split; >0 for smoke test")
    args = parser.parse_args()

    rank, world_size, local_rank = init_dist()
    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed + rank)
    os.makedirs(args.out_dir, exist_ok=True)

    train_done = os.path.isfile(os.path.join(args.out_dir, ".train.done"))
    valid_done = os.path.isfile(os.path.join(args.out_dir, ".valid.done"))
    if train_done and valid_done:
        if rank == 0:
            print(f"[teacher-gen] train.jsonl and valid.jsonl already complete in {args.out_dir}", flush=True)
        if world_size > 1:
            dist.destroy_process_group()
        return

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    if rank == 0:
        print(f"[teacher-gen] loading teacher {args.teacher_model} ({dtype}) on {world_size} ranks", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model)
    model = AutoModelForCausalLM.from_pretrained(
        args.teacher_model, torch_dtype=dtype, low_cpu_mem_usage=False
    ).to(device)
    model.eval()

    train_rows = read_jsonl(os.path.join(args.in_dir, "train.jsonl"), max_samples=args.max_samples)
    valid_rows = read_jsonl(os.path.join(args.in_dir, "valid.jsonl"), max_samples=args.max_samples)

    train_stats = generate_split("train", train_rows, model, tokenizer, args.out_dir, args, rank, world_size, device)
    valid_stats = generate_split("valid", valid_rows, model, tokenizer, args.out_dir, args, rank, world_size, device)

    if rank == 0:
        meta = {
            "teacher_model": os.path.abspath(args.teacher_model),
            "source_dir": os.path.abspath(args.in_dir),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_prompt_length": args.max_prompt_length,
            "max_new_tokens": args.max_new_tokens,
            "seed": args.seed,
            "train": train_stats,
            "valid": valid_stats,
        }
        with open(os.path.join(args.out_dir, "teacher_gen_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
            f.write("\n")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
