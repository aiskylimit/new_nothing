"""Offline HumanEval and MBPP pass@1 evaluator + WASD Table 8 comparison report.

Strictly offline, zero API cost, zero external execution packages required:
- Loads HumanEval (164 problems) and MBPP (sanitized 257 & full test 500) from
  local parquet files downloaded via OS_VDKL/download_qwen_coder.txt.
- Generates Python solutions with greedy decoding (resumable per task_id via
  samples.jsonl).
- Executes each generated solution against official unit tests inside an
  isolated Python subprocess with a strict timeout.
- Writes metrics.json, results.jsonl, and a Markdown/JSON comparison table
  against WASD Table 8 (Qwen2.5-Coder-Instruct 7B -> 1.5B).

Usage:
  python tools/eval_code_pass1.py \
      --model-path <ckpt_dir> \
      --label "OS-VDKL (Qwen2.5-Coder-1.5B)" \
      --data-root /mnt/local/aiskylimit_new_nothing/os_vdkl_qwen_coder/data \
      --out-dir <eval_output_dir>
"""

import argparse
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import tempfile
import time

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


WASD_TABLE8 = {
    "Teacher (7B, paper)": {"humaneval": 91.5, "mbpp": 82.3, "avg": 86.9},
    "Student (1.5B, paper)": {"humaneval": 69.5, "mbpp": 68.8, "avg": 69.2},
    "DistiLLM-2 (paper)": {"humaneval": 72.6, "mbpp": 72.5, "avg": 72.6},
    "CSD (paper)": {"humaneval": 73.2, "mbpp": 73.0, "avg": 73.1},
    "AMiD (paper)": {"humaneval": 73.8, "mbpp": 74.3, "avg": 74.1},
    "WASD (paper)": {"humaneval": 74.4, "mbpp": 75.4, "avg": 74.9},
}

FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(text):
    """Extract the first fenced Python code block, or clean raw output."""
    match = FENCE_RE.search(text)
    if match:
        return match.group(1).strip("\n")
    # Handle truncated response that opened a ```python fence without closing it
    open_match = re.search(r"```(?:python|py)?\s*\n(.*)", text, re.DOTALL | re.IGNORECASE)
    if open_match:
        return open_match.group(1).strip("\n")
    return text.strip("\n")


def assemble_humaneval_program(prompt, completion, entry_point, test_code):
    code = extract_python_code(completion)
    if f"def {entry_point}" in code:
        # Keep imports from prompt in case the model omitted typing imports
        solution = prompt.split(f"def {entry_point}")[0] + "\n" + code
    else:
        # Body-only completion
        if code and not code[0].isspace():
            code = "\n".join("    " + line if line.strip() else line for line in code.splitlines())
        solution = prompt + code
    return f"{solution}\n\n{test_code}\n\ncheck({entry_point})\n"


def assemble_mbpp_program(completion, test_imports, test_setup_code, test_list):
    code = extract_python_code(completion)
    parts = []
    if test_imports:
        parts.extend(list(test_imports))
    if test_setup_code:
        parts.append(str(test_setup_code))
    parts.append(code)
    parts.extend(list(test_list))
    return "\n".join(parts) + "\n"


def _run_one_program(args):
    task_id, program, timeout = args
    with tempfile.TemporaryDirectory(prefix="osvdkl_eval_") as tmp:
        script = os.path.join(tmp, "check.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(program)
        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", script],
                cwd=tmp,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=timeout,
                text=True,
            )
            passed = proc.returncode == 0
            err = "" if passed else (proc.stderr or f"exit {proc.returncode}")[-400:]
        except subprocess.TimeoutExpired:
            passed = False
            err = f"timeout ({timeout}s)"
        except Exception as exc:
            passed = False
            err = str(exc)[:400]
    return {"task_id": task_id, "passed": passed, "error": err}


def load_humaneval(data_root):
    path = os.path.join(data_root, "humaneval", "openai_humaneval", "test-00000-of-00001.parquet")
    df = pd.read_parquet(path)
    items = []
    for row in df.to_dict("records"):
        user_prompt = (
            "Complete the following Python function. Provide the complete implementation "
            "inside a single ```python``` code block.\n\n"
            f"```python\n{row['prompt']}```"
        )
        items.append({
            "task_id": str(row["task_id"]),
            "user_prompt": user_prompt,
            "prompt": str(row["prompt"]),
            "entry_point": str(row["entry_point"]),
            "test": str(row["test"]),
        })
    return items


def load_mbpp(data_root, split_name="sanitized"):
    path = os.path.join(data_root, "mbpp", split_name, "test-00000-of-00001.parquet")
    df = pd.read_parquet(path)
    items = []
    for row in df.to_dict("records"):
        desc = str(row.get("prompt") or row.get("text") or "").strip()
        tests = list(row["test_list"])
        test_imports = list(row["test_imports"]) if "test_imports" in row and row["test_imports"] is not None else []
        setup_code = str(row.get("test_setup_code") or "")
        example_tests = "\n".join(tests[:3])
        user_prompt = (
            "Write a Python function to solve the following problem. "
            "Your code must pass these test cases:\n"
            f"```python\n{example_tests}\n```\n\n"
            f"Problem: {desc}\n\n"
            "Provide only the Python solution inside a single ```python``` code block."
        )
        items.append({
            "task_id": f"MBPP/{row['task_id']}",
            "user_prompt": user_prompt,
            "test_imports": test_imports,
            "test_setup_code": setup_code,
            "test_list": tests,
        })
    return items


def format_chat_prompt(tokenizer, user_prompt):
    messages = [
        {"role": "system", "content": "You are an expert Python programmer. Write clean, correct Python code."},
        {"role": "user", "content": user_prompt},
    ]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return user_prompt


def generate_samples(model, tokenizer, items, samples_path, batch_size=16, max_new_tokens=512, device="cuda"):
    done = {}
    if os.path.isfile(samples_path):
        with open(samples_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                done[rec["task_id"]] = rec["completion"]

    todo = [item for item in items if item["task_id"] not in done]
    if not todo:
        print(f"[eval] all {len(items)} generations cached in {samples_path}", flush=True)
        return done

    os.makedirs(os.path.dirname(samples_path), exist_ok=True)
    prev_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    try:
        with open(samples_path, "a", encoding="utf-8") as out_f:
            for start in tqdm(range(0, len(todo), batch_size), desc=f"Generating ({os.path.basename(os.path.dirname(samples_path))})"):
                chunk = todo[start:start + batch_size]
                prompts = [format_chat_prompt(tokenizer, item["user_prompt"]) for item in chunk]
                enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536)
                enc = {k: v.to(device) for k, v in enc.items()}
                prompt_len = enc["input_ids"].size(1)
                with torch.no_grad():
                    out_ids = model.generate(
                        **enc,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                        max_new_tokens=max_new_tokens,
                        eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                gen_ids = out_ids[:, prompt_len:]
                texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
                for item, text in zip(chunk, texts):
                    done[item["task_id"]] = text
                    out_f.write(json.dumps({"task_id": item["task_id"], "completion": text}, ensure_ascii=False) + "\n")
                out_f.flush()
    finally:
        tokenizer.padding_side = prev_padding_side
    return done


def evaluate_benchmark(name, items, completions, out_dir, timeout=5.0, workers=8):
    jobs = []
    for item in items:
        comp = completions[item["task_id"]]
        if name == "humaneval":
            prog = assemble_humaneval_program(item["prompt"], comp, item["entry_point"], item["test"])
        else:
            prog = assemble_mbpp_program(comp, item["test_imports"], item["test_setup_code"], item["test_list"])
        jobs.append((item["task_id"], prog, timeout))

    if workers > 1:
        with mp.Pool(processes=workers) as pool:
            results = list(tqdm(pool.imap(_run_one_program, jobs), total=len(jobs), desc=f"Testing {name}"))
    else:
        results = [_run_one_program(j) for j in tqdm(jobs, desc=f"Testing {name}")]

    results_path = os.path.join(out_dir, "results.jsonl")
    with open(results_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    passed = sum(1 for r in results if r["passed"])
    total = len(results)
    pass1 = 100.0 * passed / max(1, total)
    summary = {"benchmark": name, "passed": passed, "total": total, "pass@1": round(pass1, 2)}
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(f"[eval] {name:<16} pass@1 = {pass1:.2f}% ({passed}/{total})", flush=True)
    return summary


def write_comparison_report(report_base, run_entries):
    lines = [
        "# Code Generation pass@1 vs WASD Table 8 (Qwen2.5-Coder-7B-Instruct -> Qwen2.5-Coder-1.5B-Instruct)",
        "",
        "Reference rows copied from WASD (arXiv:2610.07706, Table 8). MBPP (full 500) and MBPP (sanitized 257) are both reported.",
        "",
        "| Method | HumanEval | MBPP (full 500) | Avg (HE + MBPP-full) | MBPP (sanitized 257) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, vals in WASD_TABLE8.items():
        lines.append(f"| {name} | {vals['humaneval']:.1f} | {vals['mbpp']:.1f} | {vals['avg']:.1f} | - |")
    for entry in run_entries:
        he = entry["humaneval"]["pass@1"]
        mb_full = entry["mbpp_full"]["pass@1"]
        mb_san = entry["mbpp_sanitized"]["pass@1"]
        avg_full = 0.5 * (he + mb_full)
        lines.append(
            f"| **{entry['label']}** | **{he:.2f}** | **{mb_full:.2f}** | **{avg_full:.2f}** | {mb_san:.2f} |"
        )
    text = "\n".join(lines) + "\n"
    with open(report_base + ".md", "w", encoding="utf-8") as f:
        f.write(text)
    with open(report_base + ".json", "w", encoding="utf-8") as f:
        json.dump({"reference": "WASD Table 8", "paper": WASD_TABLE8, "runs": run_entries}, f, indent=2)
        f.write("\n")
    print("\n" + text, flush=True)


def eval_one_model(model_path, label, data_root, out_dir, batch_size, max_new_tokens, timeout, workers, max_samples):
    metrics_file = os.path.join(out_dir, "all_metrics.json")
    if os.path.isfile(metrics_file):
        cached = json.load(open(metrics_file, encoding="utf-8"))
        if cached.get("label") == label:
            print(f"[eval] cached all benchmarks for {label}: {metrics_file}", flush=True)
            return cached

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    print(f"[eval] loading {label} from {model_path} ({dtype} on {device})", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, low_cpu_mem_usage=False).to(device)
    model.eval()

    benchmarks = {
        "humaneval": load_humaneval(data_root),
        "mbpp_full": load_mbpp(data_root, "full"),
        "mbpp_sanitized": load_mbpp(data_root, "sanitized"),
    }
    if max_samples and max_samples > 0:
        benchmarks = {k: v[:max_samples] for k, v in benchmarks.items()}

    entry = {"label": label, "model_path": os.path.abspath(model_path)}
    for bname, items in benchmarks.items():
        bdir = os.path.join(out_dir, bname)
        os.makedirs(bdir, exist_ok=True)
        comps = generate_samples(
            model, tokenizer, items, os.path.join(bdir, "samples.jsonl"),
            batch_size=batch_size, max_new_tokens=max_new_tokens, device=device,
        )
        entry[bname] = evaluate_benchmark(bname, items, comps, bdir, timeout=timeout, workers=workers)

    entry["wall_seconds"] = round(time.time() - t0, 1)
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(entry, f, indent=2)
        f.write("\n")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return entry


def main():
    parser = argparse.ArgumentParser(description="Offline HumanEval + MBPP pass@1 evaluator")
    parser.add_argument("--run", action="append", required=True, help="label=model_dir (repeatable)")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--report-out", required=True, help="output path without extension (.md/.json)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=0, help="0 = full benchmarks; >0 for smoke test")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.report_out)), exist_ok=True)

    entries = []
    for idx, spec in enumerate(args.run):
        label, path = spec.split("=", 1)
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", label).strip("_") or f"run_{idx}"
        entry = eval_one_model(
            model_path=path,
            label=label,
            data_root=args.data_root,
            out_dir=os.path.join(args.out_dir, safe),
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            timeout=args.timeout,
            workers=args.workers,
            max_samples=args.max_samples,
        )
        entries.append(entry)

    write_comparison_report(args.report_out, entries)


if __name__ == "__main__":
    main()
