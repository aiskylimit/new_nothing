"""Dumps what one LoRA teacher does on the train rows of its own dataset, for data selection and difficulty
analysis (teacher entropy, teacher-correct rows, ...). Run by dump_teachers.sh:
    python tools/dump_teacher.py --lora <step dir> --data-dir processed_data/<domain>/<folder>/qwen \
        --dataset phee --label-map data/<domain>/label_map.tsv --out teacher_train_outputs/<domain>/phee/best_epoch2

Per row, with the teacher of the row's dataset (one adapter on the base, as in training):
  1. the teacher's own answer: greedy decode with the evaluation settings (eval_loop.eval_generation_config,
     answer cap --max-length - --max-prompt-length), in vLLM when there is a vLLM environment, else HF generate;
     scored against gold by the evaluation scorer of the row's task (ed_eval), row by row;
  2. teacher-forced passes over the gold answer (the tokens KD reads) and over the teacher's own answer:
     per answer token the full-vocabulary entropy, the log-probability of the token, and the top-k tokens with
     their log-probabilities (top-1 = the teacher's guess at that position).
The tokens are those of the training .bin (row i of train.jsonl is row i of train_0.bin: prompt, -1, answer + eos).

Output: <out>/part_000/, part_001/, ... each under --part-mb (rows are added until the next one would pass it):
  rows.jsonl  one line per row: row (index in train.jsonl), dataset, task, response (teacher's answer text),
              finished (ended with eos), exact (same text as gold), counts ({metric: tp/fp/fn} of the row from the
              scorer), correct (no fp and no fn on the main metric: trigger, triple or entity), and per side
              (gold = teacher-forced on the gold answer, gen = on the teacher's answer), over the answer tokens only
              (the prompt is never counted; the closing eos is, as KD reads it):
                <side>_tokens            number of answer tokens
                <side>_entropy_norm_sum  sum over them of entropy / ln(vocab size), each term in [0, 1]
                                         (mean normalized entropy = <side>_entropy_norm_sum / <side>_tokens)
  gold.npz    teacher-forced on the gold answer; gen.npz on the teacher's answer. Arrays over the answer tokens
              of the part's rows, row r = [offsets[r], offsets[r + 1]): token (int32), entropy (float16, nats),
              logp (float16, log-probability of token), topk_ids (int32, [n, k]), topk_logp (float16, [n, k])
<out>/meta.json is written last (a dir with meta.json is complete): settings, row count, train F1 of the teacher."""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_utils.distributed_indexed import DistributedMMapIndexedDataset  # noqa: E402
from ed_eval import (compute_f1, ed_evaluate_by_dataset, load_label_map, ner_evaluate_by_dataset,  # noqa: E402
                     re_evaluate_by_dataset)

SEP = 4294967295                 # the -1 between prompt and answer in the uint32 .bin
EOS = (151645, 151643)           # <|im_end|>, <|endoftext|>: the evaluation's eos_token_id
MAIN_METRIC = {"ee": "trigger", "re": "triple", "ner": "entity"}


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--lora", required=True, help="the teacher's LoRA step dir (tools/best_lora.py)")
    ap.add_argument("--data-dir", required=True, help="processed_data/<domain>/<folder>/qwen")
    ap.add_argument("--dataset", required=True, help="the teacher's source dataset: only its rows")
    ap.add_argument("--label-map", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-length", type=int, default=768)
    ap.add_argument("--max-prompt-length", type=int, default=480)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--part-mb", type=float, default=20.0)
    ap.add_argument("--batch-size", type=int, default=16, help="rows per teacher-forced forward")
    ap.add_argument("--gen-batch-size", type=int, default=64, help="rows per HF generate call")
    ap.add_argument("--gen-backend", choices=["auto", "vllm", "hf"], default="auto")
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows (smoke)")
    return ap.parse_args()


def load_rows(a):
    """[(row index in train.jsonl, row, prompt ids, gold answer ids)] of --dataset."""
    with open(os.path.join(a.data_dir, "train.jsonl"), encoding="utf-8") as f:
        raw = [json.loads(line) for line in f]
    ctx = DistributedMMapIndexedDataset(os.path.join(a.data_dir, ""), "train", 0, 1)   # it appends the name
    assert len(ctx) == len(raw), f"{a.data_dir}: {len(ctx)} rows in train_0.bin, {len(raw)} in train.jsonl"
    out = []
    for i, row in enumerate(raw):
        if row.get("dataset") != a.dataset:
            continue
        ids = ctx[i].astype(np.int64)
        s = int(np.where(ids == SEP)[0][0])
        prompt, answer = ids[:s].tolist(), ids[s + 1:].tolist()
        answer = answer[:a.max_length - len(prompt)]          # what training reads (input_ids[:max_length])
        out.append((i, row, prompt, answer))
        if a.limit is not None and len(out) == a.limit:
            break
    assert out, f"no train rows of {a.dataset} in {a.data_dir}"
    return out


def load_teacher(a, device):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.base, padding_side="right")
    tokenizer.eos_token_id = EOS[0]                          # utils.get_tokenizer
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.base, device_map={"": device}, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, a.lora)         # unmerged, as span_finetune.get_teacher_model
    model.eval()
    return tokenizer, model


def generation_config(a, tokenizer):
    """The evaluation's settings (eval_loop.eval_generation_config with arguments.py's defaults: greedy)."""
    from transformers import GenerationConfig
    return GenerationConfig(do_sample=False, top_p=1.0, top_k=0, temperature=1, repetition_penalty=None,
                            max_length=a.max_length, min_length=None, eos_token_id=[tokenizer.eos_token_id, EOS[1]],
                            pad_token_id=tokenizer.eos_token_id, return_dict_in_generate=True, output_scores=False)


def cut_answer(ids):
    """Generated ids up to and including the first eos; (ids, ended with eos)."""
    for k, t in enumerate(ids):
        if t in EOS:
            return ids[:k + 1], True
    return ids, False


def decode_vllm(a, model, config, rows, work_dir):
    from gen_backend import find_vllm_python, resolve_generation_config, run_vllm, vllm_params
    params = vllm_params(resolve_generation_config(model, config, do_sample=False))
    rank = json.load(open(os.path.join(a.lora, "adapter_config.json")))["r"]
    cap = a.max_length - a.max_prompt_length                # eval: max_length - width of the padded prompts
    requests = [{"prompt_token_ids": p, "max_tokens": cap, "seed": 0} for _, _, p, _ in rows]
    outputs = run_vllm(work_dir, a.base, requests, params, lora_dir=a.lora, max_lora_rank=rank,
                       max_model_len=a.max_length, vllm_py=find_vllm_python()[0])
    return [o["token_ids"] for o in outputs]


@torch.no_grad()
def decode_hf(a, model, config, rows, pad_id, device):
    cap = a.max_length - a.max_prompt_length
    out = []
    for b in range(0, len(rows), a.gen_batch_size):
        batch = [p for _, _, p, _ in rows[b:b + a.gen_batch_size]]
        ids = torch.full((len(batch), a.max_prompt_length), pad_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, p in enumerate(batch):                        # left padded, as LMTrainDataset's gen_data
            ids[i, -len(p):] = torch.tensor(p)
            mask[i, -len(p):] = 1
        seq = model.generate(input_ids=ids.to(device), attention_mask=mask.to(device), generation_config=config,
                             max_new_tokens=cap, do_sample=False).sequences
        out += seq[:, a.max_prompt_length:].tolist()
        print(f"generate {min(b + a.gen_batch_size, len(rows))}/{len(rows)}", flush=True)
    return out


def score_row(task, response, row, label_map):
    """{metric: {tp, fp, fn}} of one row from the evaluation scorer of its task."""
    if task == "re":
        res = re_evaluate_by_dataset([response], [row])
    elif task == "ner":
        res = ner_evaluate_by_dataset([response], [row], label_map)
    else:
        res = ed_evaluate_by_dataset([response], [row], label_map)
    return {k: v["counts"] for k, v in res[row["dataset"]].items()}


def entropy_norm_sum(entropy, vocab):
    """Sum of the entropies of the answer tokens, each divided by ln(vocab) (the entropy of a uniform guess)."""
    return float(entropy.double().sum() / np.log(vocab))


def token_stats(logits, targets, k):
    """Per position of logits [n, V] (fp32 inside) and targets [n]: entropy, logp of target, top-k ids / logp."""
    logp = torch.log_softmax(logits.float(), dim=-1)
    entropy = -(logp.exp() * logp).sum(-1)
    tgt = logp.gather(-1, targets[:, None]).squeeze(-1)
    top = logp.topk(k, dim=-1)
    return entropy, tgt, top.indices, top.values


@torch.no_grad()
def forced_pass(a, model, seqs, pad_id, device):
    """Teacher-forced stats over the answer of each (prompt, answer) in seqs, in input order:
    per row a dict of numpy arrays over its answer tokens."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]) + len(seqs[i][1]))
    out = [None] * len(seqs)
    for b in range(0, len(order), a.batch_size):
        idx = order[b:b + a.batch_size]
        full = [(seqs[i][0] + seqs[i][1])[:a.max_length] for i in idx]
        width = max(len(f) for f in full) - 1
        ids = torch.full((len(idx), width), pad_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for r, f in enumerate(full):                         # right padded; causal, so padding changes nothing
            ids[r, :len(f) - 1] = torch.tensor(f[:-1])
            mask[r, :len(f) - 1] = 1
        start = min(len(seqs[i][0]) for i in idx) - 1        # first position that predicts an answer token
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False,
                       logits_to_keep=torch.arange(start, width, device=device)).logits
        for r, i in enumerate(idx):
            p, f = len(seqs[i][0]), full[r]
            n = len(f) - p                                   # answer tokens that fit in max_length
            if n <= 0:
                out[i] = empty_stats(a.topk)
                continue
            rows = logits[r, p - 1 - start:p - 1 - start + n]
            targets = torch.tensor(f[p:], device=device)
            ent, lp, tk_ids, tk_lp = token_stats(rows, targets, a.topk)
            out[i] = {"token": np.asarray(f[p:], dtype=np.int32), "entropy": ent.cpu().numpy().astype(np.float16),
                      "logp": lp.cpu().numpy().astype(np.float16), "topk_ids": tk_ids.cpu().numpy().astype(np.int32),
                      "topk_logp": tk_lp.cpu().numpy().astype(np.float16),
                      "_entropy_norm_sum": entropy_norm_sum(ent, logits.shape[-1])}   # from fp32, not the fp16 copy
        print(f"forward {min(b + a.batch_size, len(order))}/{len(order)}", flush=True)
    return out


def empty_stats(k):
    return {"token": np.zeros(0, np.int32), "entropy": np.zeros(0, np.float16), "logp": np.zeros(0, np.float16),
            "topk_ids": np.zeros((0, k), np.int32), "topk_logp": np.zeros((0, k), np.float16), "_entropy_norm_sum": 0.0}


def arrays(s):
    """The per-token arrays of a row's stats (keys starting with _ are per-row numbers for rows.jsonl)."""
    return {key: v for key, v in s.items() if not key.startswith("_")}


def stats_bytes(s):
    return sum(v.nbytes for v in arrays(s).values())


def save_side(path, stats):
    sizes = [len(s["token"]) for s in stats]
    cat = {key: np.concatenate([s[key] for s in stats]) for key in arrays(stats[0])}
    np.savez_compressed(path, offsets=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64), **cat)


def write_parts(a, records, gold, gen):
    """Splits the rows into part_XXX dirs of at most --part-mb (uncompressed estimate)."""
    limit = a.part_mb * 1e6
    parts, cur, size = [], [], 0
    for i, rec in enumerate(records):
        b = stats_bytes(gold[i]) + stats_bytes(gen[i]) + len(json.dumps(rec, ensure_ascii=False)) + 1
        if cur and size + b > limit:
            parts.append(cur)
            cur, size = [], 0
        cur.append(i)
        size += b
    parts.append(cur)
    for n, idx in enumerate(parts):
        d = os.path.join(a.out, f"part_{n:03d}")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "rows.jsonl"), "w", encoding="utf-8") as f:
            for i in idx:
                f.write(json.dumps(records[i], ensure_ascii=False) + "\n")
        save_side(os.path.join(d, "gold.npz"), [gold[i] for i in idx])
        save_side(os.path.join(d, "gen.npz"), [gen[i] for i in idx])
    return len(parts)


def main():
    a = get_args()
    t0 = time.time()
    if os.path.exists(a.out):                               # a dir without meta.json is an unfinished run
        shutil.rmtree(a.out)
    os.makedirs(a.out)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_rows(a)
    tasks = {r.get("task", "ee") for _, r, _, _ in rows}
    assert len(tasks) == 1, f"{a.dataset}: several tasks {tasks}"
    task = tasks.pop()
    print(f"{a.dataset} ({task}): {len(rows)} train rows, teacher {a.lora}", flush=True)
    tokenizer, model = load_teacher(a, device)
    config = generation_config(a, tokenizer)

    backend = a.gen_backend
    if backend == "auto":
        try:
            from gen_backend import find_vllm_python
            find_vllm_python()
            backend = "vllm"
        except RuntimeError as e:
            print(f"no vLLM ({str(e).splitlines()[0]}): HF generate", flush=True)
            backend = "hf"
    t1 = time.time()
    if backend == "vllm":
        gen_ids = decode_vllm(a, model, config, rows, os.path.join(a.out, "vllm_tmp"))
        shutil.rmtree(os.path.join(a.out, "vllm_tmp"), ignore_errors=True)
    else:
        gen_ids = decode_hf(a, model, config, rows, tokenizer.pad_token_id, device)
    gen_ids, finished = zip(*(cut_answer(list(g)) for g in gen_ids))
    responses = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
    t2 = time.time()
    print(f"decoded {len(rows)} rows with {backend} in {t2 - t1:.0f} s", flush=True)

    label_map = load_label_map(a.label_map)
    main_metric = MAIN_METRIC[task]
    records, total = [], {}
    for (i, row, _, answer), resp, g, fin in zip(rows, responses, gen_ids, finished):
        counts = score_row(task, resp, row, label_map)
        for m, c in counts.items():
            t = total.setdefault(m, {"tp": 0, "fp": 0, "fn": 0})
            for key in t:
                t[key] += c[key]
        main = counts[main_metric]
        records.append({"row": i, "dataset": row["dataset"], "task": task, "response": resp, "finished": fin, "exact": resp.strip() == row["response"].strip(), "counts": counts,
                        "correct": main["fp"] == 0 and main["fn"] == 0})

    gold = forced_pass(a, model, [(p, ans) for _, _, p, ans in rows], tokenizer.pad_token_id, device)
    gen = forced_pass(a, model, [(p, list(g)) for (_, _, p, _), g in zip(rows, gen_ids)], tokenizer.pad_token_id, device)
    for rec, g_stats, s_stats in zip(records, gold, gen):
        for side, st in (("gold", g_stats), ("gen", s_stats)):
            rec[f"{side}_tokens"] = len(st["token"])
            rec[f"{side}_entropy_norm_sum"] = round(st["_entropy_norm_sum"], 6)
    t3 = time.time()
    n_parts = write_parts(a, records, gold, gen)

    f1 = {m: round(100 * compute_f1(c)[2], 2) for m, c in total.items()}
    meta = {"lora": a.lora, "base": a.base, "data_dir": a.data_dir, "dataset": a.dataset, "task": task,
            "rows": len(rows), "limit": a.limit, "parts": n_parts, "topk": a.topk, "gen_backend": backend,
            "max_length": a.max_length, "max_prompt_length": a.max_prompt_length, "train_f1": f1,
            "rows_correct": sum(r["correct"] for r in records), "rows_exact": sum(r["exact"] for r in records),
            "rows_unfinished": sum(not r["finished"] for r in records),
            "gold_tokens": int(sum(len(s["token"]) for s in gold)), "gen_tokens": int(sum(len(s["token"]) for s in gen)),
            "seconds": {"decode": round(t2 - t1), "forward": round(t3 - t2), "total": round(time.time() - t0)}}
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("DONE " + json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
