"""Offline HumanEval and MBPP pass@1 evaluator + multi-candidate OS-VDKL analysis report.

Strictly offline, zero API cost, zero external execution packages required:
- Loads HumanEval (164 problems) and MBPP (full test 500 & sanitized 257) from
  local parquet files downloaded via OS_VDKL/download_qwen_coder.txt.
- Generates Python solutions with fair greedy decoding (do_sample=False, left-padding,
  high batch size for B200, resumable per task_id via samples.jsonl).
- Evaluates Base Student, every folded Phase-1 Expert (expert0..K-1), Merged Avg,
  Merged TIES, and Phase-2 Final in one unified comparison table vs WASD Table 8.
- Logs detailed diagnostics for method analysis:
  * Error taxonomy per benchmark (passed / assertion / syntax / name_type / runtime / timeout)
  * Generation length & throughput stats
  * Expert Oracle (Union pass@1) & Pairwise Expert Complementarity Matrix
  * Stage-by-stage Gain Breakdown (Phase 1, TIES vs Avg merge, Phase 2 refinement)
  * Bridge geometric diagnostics (if --bridge-diagnostics is supplied)

Usage:
  python tools/eval_code_pass1.py \
      --run "Base Student=<dir>" \
      --run "Phase-1 Expert 0=<dir>" \
      --run "Phase-1 Merged (Avg)=<dir>" \
      --run "Phase-1 Merged (TIES)=<dir>" \
      --run "Phase-2 Final=<dir>" \
      --data-root /mnt/local/.../data \
      --out-dir <eval_output_dir> \
      --report-out <results/report> \
      --batch-size 128 --workers 16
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
    open_match = re.search(r"```(?:python|py)?\s*\n(.*)", text, re.DOTALL | re.IGNORECASE)
    if open_match:
        return open_match.group(1).strip("\n")
    return text.strip("\n")


def assemble_humaneval_program(prompt, completion, entry_point, test_code):
    code = extract_python_code(completion)
    if f"def {entry_point}" in code:
        solution = prompt.split(f"def {entry_point}")[0] + "\n" + code
    else:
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


def classify_error(passed, err_text):
    if passed:
        return "passed"
    low = (err_text or "").lower()
    if "timeout" in low:
        return "timeout"
    if "syntaxerror" in low or "indentationerror" in low or "taberror" in low:
        return "syntax_error"
    if "assertionerror" in low:
        return "assertion_error"
    if any(k in low for k in ("nameerror", "typeerror", "attributeerror", "valueerror", "indexerror", "keyerror", "zerodivisionerror")):
        return "name_type_value_error"
    return "runtime_other"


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
    return {
        "task_id": task_id,
        "passed": passed,
        "error_type": classify_error(passed, err),
        "error": err,
    }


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


def generate_samples(model, tokenizer, items, samples_path, batch_size=128, max_new_tokens=512, device="cuda"):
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
    t0 = time.time()
    if not todo:
        print(f"[eval] all {len(items)} generations cached in {samples_path}", flush=True)
        return done, {"gen_seconds": 0.0, "generated_now": 0, "batch_size": batch_size}

    os.makedirs(os.path.dirname(samples_path), exist_ok=True)
    prev_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Sort pending prompts by length descending to reduce padding waste inside large batches
    todo_sorted = sorted(todo, key=lambda it: len(it["user_prompt"]), reverse=True)

    try:
        with open(samples_path, "a", encoding="utf-8") as out_f:
            for start in tqdm(
                range(0, len(todo_sorted), batch_size),
                desc=f"Generating ({os.path.basename(os.path.dirname(samples_path))}, bs={batch_size})",
            ):
                chunk = todo_sorted[start:start + batch_size]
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

    gen_sec = max(1e-6, time.time() - t0)
    return done, {
        "gen_seconds": round(gen_sec, 2),
        "generated_now": len(todo_sorted),
        "throughput_samples_per_sec": round(len(todo_sorted) / gen_sec, 2),
        "batch_size": batch_size,
    }


def evaluate_benchmark(name, items, completions, out_dir, gen_stats, timeout=5.0, workers=16):
    jobs = []
    char_lens, line_lens = [], []
    fenced_cnt, empty_cnt = 0, 0
    for item in items:
        comp = completions[item["task_id"]]
        char_lens.append(len(comp))
        line_lens.append(len(comp.splitlines()))
        if FENCE_RE.search(comp):
            fenced_cnt += 1
        if not comp.strip():
            empty_cnt += 1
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

    taxonomy = {}
    for r in results:
        et = r["error_type"]
        taxonomy[et] = taxonomy.get(et, 0) + 1

    summary = {
        "benchmark": name,
        "passed": passed,
        "total": total,
        "pass@1": round(pass1, 2),
        "error_taxonomy": taxonomy,
        "avg_chars": round(sum(char_lens) / max(1, total), 1),
        "avg_lines": round(sum(line_lens) / max(1, total), 1),
        "has_code_fence_pct": round(100.0 * fenced_cnt / max(1, total), 1),
        "empty_count": empty_cnt,
        "gen_stats": gen_stats,
        "results_path": os.path.abspath(results_path),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(
        f"[eval] {name:<16} pass@1 = {pass1:.2f}% ({passed}/{total}) | "
        f"errors={taxonomy} | avg_chars={summary['avg_chars']}",
        flush=True,
    )
    return summary


def _classify_run(label):
    low = label.lower()
    if "base" in low:
        return "base"
    if "expert" in low:
        return "expert"
    if "merged" in low and "avg" in low:
        return "merged_avg"
    if "merged" in low and "ties" in low:
        return "merged_ties"
    if "phase-2" in low or "phase 2" in low or "final" in low or "os-vdkl" in low:
        return "final"
    return "other"


def _load_passed_set(results_path):
    solved = set()
    total = 0
    if results_path and os.path.isfile(results_path):
        with open(results_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                total += 1
                if rec.get("passed"):
                    solved.add(rec["task_id"])
    return solved, total


def compute_method_analysis(run_entries):
    """Compute stage-by-stage gain breakdown + Expert Oracle (union pass@1) + complementarity."""
    by_role = {"base": None, "experts": [], "merged_avg": None, "merged_ties": None, "final": None}
    for e in run_entries:
        role = e.get("role") or _classify_run(e["label"])
        if role == "expert":
            by_role["experts"].append(e)
        elif role in by_role and by_role[role] is None:
            by_role[role] = e

    def _avg(entry):
        return 0.5 * (entry["humaneval"]["pass@1"] + entry["mbpp_full"]["pass@1"])

    gains = {}
    base = by_role["base"]
    experts = by_role["experts"]
    m_avg = by_role["merged_avg"]
    m_ties = by_role["merged_ties"]
    final = by_role["final"]

    if experts:
        exp_avgs = [_avg(e) for e in experts]
        mean_exp = sum(exp_avgs) / len(exp_avgs)
        best_exp = max(experts, key=_avg)
        gains["experts_mean_avg_pass1"] = round(mean_exp, 2)
        gains["experts_best_label"] = best_exp["label"]
        gains["experts_best_avg_pass1"] = round(_avg(best_exp), 2)
        gains["experts_spread_avg_pass1"] = round(max(exp_avgs) - min(exp_avgs), 2)
        if base is not None:
            gains["delta_phase1_mean_vs_base"] = round(mean_exp - _avg(base), 2)
            gains["delta_phase1_best_vs_base"] = round(_avg(best_exp) - _avg(base), 2)
        if m_ties is not None:
            gains["delta_ties_vs_mean_expert"] = round(_avg(m_ties) - mean_exp, 2)
            gains["delta_ties_vs_best_expert"] = round(_avg(m_ties) - _avg(best_exp), 2)
    if m_ties is not None and m_avg is not None:
        gains["delta_ties_vs_avg_merge"] = round(_avg(m_ties) - _avg(m_avg), 2)
    if final is not None and m_ties is not None:
        gains["delta_phase2_refine_vs_ties"] = round(_avg(final) - _avg(m_ties), 2)
    if final is not None and base is not None:
        gains["delta_total_final_vs_base"] = round(_avg(final) - _avg(base), 2)

    # Expert Oracle (Union pass@1) & pairwise complementarity
    oracle = {}
    if len(experts) >= 2:
        for bname in ("humaneval", "mbpp_full", "mbpp_sanitized"):
            sets = []
            total = 0
            for e in experts:
                rpath = e.get(bname, {}).get("results_path")
                if not rpath and e.get("eval_dir"):
                    rpath = os.path.join(e["eval_dir"], bname, "results.jsonl")
                s, tot = _load_passed_set(rpath)
                sets.append(s)
                total = max(total, tot)
            if total > 0:
                union = set().union(*sets)
                inter = set.intersection(*sets) if sets else set()
                comp_matrix = [
                    [len(sets[i] - sets[j]) for j in range(len(sets))]
                    for i in range(len(sets))
                ]
                best_single = max(len(s) for s in sets)
                oracle[bname] = {
                    "union_passed": len(union),
                    "total": total,
                    "union_pass@1": round(100.0 * len(union) / total, 2),
                    "intersection_passed": len(inter),
                    "intersection_pass@1": round(100.0 * len(inter) / total, 2),
                    "oracle_headroom_over_best_expert_pct": round(100.0 * (len(union) - best_single) / total, 2),
                    "pairwise_exclusive_solved": comp_matrix,
                }
        if "humaneval" in oracle and "mbpp_full" in oracle:
            oracle["avg_union_pass@1"] = round(
                0.5 * (oracle["humaneval"]["union_pass@1"] + oracle["mbpp_full"]["union_pass@1"]), 2
            )

    return {"gain_breakdown": gains, "expert_oracle": oracle}


def write_comparison_report(report_base, run_entries, bridge=None, analysis_out=None):
    analysis = compute_method_analysis(run_entries)
    gains = analysis["gain_breakdown"]
    oracle = analysis["expert_oracle"]

    lines = [
        "# Code Generation pass@1 vs WASD Table 8 (Qwen2.5-Coder-7B-Instruct -> Qwen2.5-Coder-1.5B-Instruct)",
        "",
        "Reference rows copied from WASD (arXiv:2610.07706, Table 8). Greedy decoding (`do_sample=False`), fair pass@1 evaluation. Both MBPP (full 500) and MBPP (sanitized 257) are reported.",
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
    if "humaneval" in oracle and "mbpp_full" in oracle:
        he_u = oracle["humaneval"]["union_pass@1"]
        mb_u = oracle["mbpp_full"]["union_pass@1"]
        san_u = oracle.get("mbpp_sanitized", {}).get("union_pass@1", 0.0)
        lines.append(
            f"| *Phase-1 Experts Oracle (Union)* | *{he_u:.2f}* | *{mb_u:.2f}* | *{oracle['avg_union_pass@1']:.2f}* | *{san_u:.2f}* |"
        )

    if gains:
        lines += ["", "## OS-VDKL Stage-by-Stage Gain Breakdown (Avg HE + MBPP-full)", ""]
        lines.append("| Metric | Value |")
        lines.append("|---|---:|")
        for k, v in gains.items():
            val_str = f"{v:+.2f}" if isinstance(v, float) and k.startswith("delta_") else (f"{v:.2f}" if isinstance(v, float) else str(v))
            lines.append(f"| `{k}` | {val_str} |")

    if oracle:
        lines += ["", "## Expert Complementarity & Specialization (Oracle Analysis)", ""]
        for bname in ("humaneval", "mbpp_full", "mbpp_sanitized"):
            if bname not in oracle:
                continue
            o = oracle[bname]
            lines.append(
                f"- **{bname}**: union=`{o['union_pass@1']:.2f}%` ({o['union_passed']}/{o['total']}), "
                f"intersection=`{o['intersection_pass@1']:.2f}%` ({o['intersection_passed']}/{o['total']}), "
                f"oracle headroom over best single expert=`+{o['oracle_headroom_over_best_expert_pct']:.2f}%`, "
                f"exclusive matrix=`{o['pairwise_exclusive_solved']}`"
            )

    lines += ["", "## Error Taxonomy & Generation Stats (HumanEval / MBPP-full)", ""]
    lines.append("| Method | HE Errors | MBPP-full Errors | Avg Chars (HE / MBPP) |")
    lines.append("|---|---|---|---|")
    for entry in run_entries:
        he_e = entry["humaneval"].get("error_taxonomy", {})
        mb_e = entry["mbpp_full"].get("error_taxonomy", {})
        he_c = entry["humaneval"].get("avg_chars", "-")
        mb_c = entry["mbpp_full"].get("avg_chars", "-")
        lines.append(f"| {entry['label']} | `{he_e}` | `{mb_e}` | {he_c} / {mb_c} |")

    if bridge is not None:
        ts = bridge.get("ties_stats", {})
        lines += [
            "",
            "## Phase-1 Bridge & TIES Merge Diagnostics",
            "",
            f"- Mean pairwise expert cosine (global): `{bridge.get('mean_pairwise_cosine_global')}`",
            f"- Expert relative Frobenius norms `||dW_k||/||W_0||`: `{bridge.get('expert_rel_norms')}`",
            f"- Merged relative norms: `avg={bridge.get('merged_avg_rel_norm')}`, `ties={bridge.get('merged_ties_rel_norm')}` (ratio `ties/avg = {bridge.get('ties_to_avg_norm_ratio')}`)",
            f"- TIES sign conflict: `{100.0 * ts.get('sign_conflict_fraction_before_trim', 0.0):.1f}%` before trim, `{100.0 * ts.get('sign_conflict_fraction_after_trim_on_active', 0.0):.1f}%` on active entries after trim",
            f"- Cosine(TIES, experts): `{bridge.get('cos_ties_vs_experts')}` | Cosine(TIES, avg): `{bridge.get('cos_ties_vs_avg')}`",
        ]

    text = "\n".join(lines) + "\n"
    with open(report_base + ".md", "w", encoding="utf-8") as f:
        f.write(text)

    payload = {
        "reference": "WASD Table 8",
        "paper": WASD_TABLE8,
        "runs": run_entries,
        "gain_breakdown": gains,
        "expert_oracle": oracle,
        "bridge_diagnostics": bridge,
    }
    with open(report_base + ".json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")

    if analysis_out:
        os.makedirs(os.path.dirname(os.path.abspath(analysis_out)), exist_ok=True)
        with open(analysis_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")

    print("\n" + text, flush=True)


def eval_one_model(model_path, label, data_root, out_dir, batch_size, max_new_tokens, timeout, workers, max_samples):
    metrics_file = os.path.join(out_dir, "all_metrics.json")
    if os.path.isfile(metrics_file):
        cached = json.load(open(metrics_file, encoding="utf-8"))
        if (
            cached.get("label") == label
            and "error_taxonomy" in cached.get("humaneval", {})
            and cached.get("model_path") == os.path.abspath(model_path)
        ):
            print(f"[eval] cached all benchmarks for {label}: {metrics_file}", flush=True)
            return cached

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    print(f"[eval] loading {label} from {model_path} ({dtype} on {device}, bs={batch_size})", flush=True)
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

    entry = {
        "label": label,
        "role": _classify_run(label),
        "model_path": os.path.abspath(model_path),
        "eval_dir": os.path.abspath(out_dir),
    }
    for bname, items in benchmarks.items():
        bdir = os.path.join(out_dir, bname)
        os.makedirs(bdir, exist_ok=True)
        comps, gen_stats = generate_samples(
            model, tokenizer, items, os.path.join(bdir, "samples.jsonl"),
            batch_size=batch_size, max_new_tokens=max_new_tokens, device=device,
        )
        entry[bname] = evaluate_benchmark(bname, items, comps, bdir, gen_stats, timeout=timeout, workers=workers)

    entry["avg_he_mbpp_full"] = round(
        0.5 * (entry["humaneval"]["pass@1"] + entry["mbpp_full"]["pass@1"]), 2
    )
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
    parser.add_argument("--bridge-diagnostics", default=None, help="optional path to cache/bridge_diagnostics.json")
    parser.add_argument("--analysis-out", default=None, help="optional path to write analysis_metrics.json")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=0, help="0 = full benchmarks; >0 for smoke test")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.report_out)), exist_ok=True)

    bridge = None
    if args.bridge_diagnostics and os.path.isfile(args.bridge_diagnostics):
        with open(args.bridge_diagnostics, encoding="utf-8") as bf:
            bridge = json.load(bf)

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

    write_comparison_report(args.report_out, entries, bridge=bridge, analysis_out=args.analysis_out)


if __name__ == "__main__":
    main()
