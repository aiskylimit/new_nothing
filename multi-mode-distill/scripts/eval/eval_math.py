#!/usr/bin/env python3
"""Offline vLLM evaluator for MATH-500, AMC23, AIME24, AIME25, and AIME26."""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import os
import re
import sys
import tempfile
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

DEFAULT_MATH_TASKS = ("math500", "amc23", "aime24", "aime25", "aime26")
TASK_DIRECTORIES = {task: task for task in DEFAULT_MATH_TASKS}
DATA_EXTENSIONS = (".parquet", ".jsonl", ".json", ".csv", ".arrow")
METADATA_FILENAMES = {"dataset_info.json", "dataset_infos.json", "dataset_dict.json", "state.json"}
PROBLEM_KEYS = ("problem", "question", "Problem", "prompt")
ANSWER_KEYS = ("answer", "Answer", "final_answer", "solution", "target")

MATH_PROMPT_PREFIX = (
    "Solve the following math problem step-by-step.\n"
    "Simplify your answer as much as possible. "
    "Present your final answer as \\boxed{Your Answer}.\n"
)

FRAC_PATTERN = re.compile(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}")
TEXT_WRAPPER_PATTERN = re.compile(r"\\(?:text|mathrm|mathbf|operatorname)\{([^{}]*)\}")
NUMBER_FALLBACK_PATTERN = re.compile(
    r"\\(?:d|t)?frac\{[^{}]+\}\{[^{}]+\}|-?\d[\d,]*(?:\.\d+)?(?:/\d+)?"
)


def eval_data_root() -> Path:
    configured = os.environ.get("EVAL_DATA_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[2] / "data" / "eval"


def parse_tasks(raw: str) -> list[str]:
    tasks = [task.strip() for task in raw.split(",") if task.strip()]
    if not tasks:
        raise ValueError("--tasks must contain at least one task")
    unknown = [task for task in tasks if task not in TASK_DIRECTORIES]
    if unknown:
        supported = ", ".join(DEFAULT_MATH_TASKS)
        raise ValueError(f"Unsupported math tasks: {', '.join(unknown)} (supported: {supported})")
    return tasks


def find_data_files(task_dir: Path) -> tuple[str, list[Path]]:
    search_root = task_dir / "data" if (task_dir / "data").is_dir() else task_dir
    for ext in DATA_EXTENSIONS:
        files = sorted(
            path
            for path in search_root.rglob(f"*{ext}")
            if path.is_file()
            and path.name.lower() not in METADATA_FILENAMES
            and not any(part.startswith(".") for part in path.relative_to(search_root).parts)
        )
        if files:
            return ext, files
    raise FileNotFoundError(
        f"No data files ({', '.join(DATA_EXTENSIONS)}) found under {task_dir}.\n"
        "Download the assets declared in download.txt before running math eval."
    )


def local_task_dir(task_name: str, data_root: Path | None = None) -> Path:
    root = data_root or eval_data_root()
    task_dir = root / TASK_DIRECTORIES[task_name]
    if not task_dir.is_dir():
        raise FileNotFoundError(
            f"Missing math dataset mirror for '{task_name}': {task_dir}\n"
            "Download the assets declared in download.txt before running math eval."
        )
    return task_dir


def _pick_split_files(files: list[Path]) -> list[Path]:
    for split in ("test", "validation", "val", "train"):
        matched = [path for path in files if split in path.stem.lower()]
        if matched:
            return matched
    return files


def _extract_row_fields(row: dict[str, Any], task_name: str, index: int) -> dict[str, str]:
    problem = next(
        (str(row[key]).strip() for key in PROBLEM_KEYS if row.get(key) is not None and str(row[key]).strip()),
        None,
    )
    if problem is None:
        raise ValueError(f"Task '{task_name}' row {index} is missing a problem/question field")

    answer_key = next(
        (key for key in ANSWER_KEYS if row.get(key) is not None and str(row[key]).strip()),
        None,
    )
    if answer_key is None:
        raise ValueError(f"Task '{task_name}' row {index} is missing an answer field")

    gold = str(row[answer_key]).strip()
    if answer_key == "solution":
        boxed = extract_boxed(gold)
        if boxed is not None:
            gold = boxed

    row_id = str(row.get("id", row.get("unique_id", index)))
    return {"id": row_id, "problem": problem, "answer": gold}


def _load_rows_python_fallback(ext: str, files: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in files:
        if ext == ".jsonl":
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        rows.append(json.loads(line))
        elif ext == ".json":
            with open(path, "r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            if isinstance(loaded, list):
                rows.extend(loaded)
            elif isinstance(loaded, dict):
                rows.append(loaded)
        elif ext == ".csv":
            with open(path, "r", encoding="utf-8", newline="") as handle:
                rows.extend(csv.DictReader(handle))
        else:
            raise RuntimeError(f"Cannot load {ext} without HuggingFace 'datasets' installed")
    return rows


def load_local_math_dataset(task_name: str, data_root: Path | None = None) -> list[dict[str, str]]:
    task_dir = local_task_dir(task_name, data_root=data_root)
    ext, all_files = find_data_files(task_dir)
    selected_files = _pick_split_files(all_files)

    rows: list[dict[str, Any]]
    if ext in {".jsonl", ".json", ".csv"}:
        try:
            import datasets

            loader = "json" if ext in {".jsonl", ".json"} else "csv"
            ds = datasets.load_dataset(loader, data_files={"test": [str(p) for p in selected_files]}, split="test")
            rows = [dict(row) for row in ds]
        except ImportError:
            rows = _load_rows_python_fallback(ext, selected_files)
    elif ext == ".parquet":
        import datasets

        ds = datasets.load_dataset("parquet", data_files={"test": [str(p) for p in selected_files]}, split="test")
        rows = [dict(row) for row in ds]
    else:  # .arrow
        import datasets

        ds = datasets.load_from_disk(str(selected_files[0].parent))
        if isinstance(ds, datasets.DatasetDict):
            split_name = next((s for s in ("test", "validation", "train") if s in ds), next(iter(ds)))
            ds = ds[split_name]
        rows = [dict(row) for row in ds]

    return [_extract_row_fields(row, task_name, idx) for idx, row in enumerate(rows)]


def extract_boxed(text: str) -> str | None:
    """Return the content inside the last balanced \\boxed{...} or \\fbox{...}."""
    last_match: str | None = None
    idx = 0
    length = len(text)
    while idx < length:
        found = -1
        prefix_len = 0
        for marker in ("\\boxed{", "\\fbox{"):
            pos = text.find(marker, idx)
            if pos != -1 and (found == -1 or pos < found):
                found = pos
                prefix_len = len(marker)
        if found == -1:
            break
        start = found + prefix_len
        depth = 1
        cursor = start
        while cursor < length and depth > 0:
            char = text[cursor]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
            cursor += 1
        if depth == 0:
            last_match = text[start : cursor - 1].strip()
            idx = cursor
        else:
            break
    return last_match


def extract_prediction(text: str) -> str:
    boxed = extract_boxed(text)
    if boxed is not None:
        return boxed
    matches = NUMBER_FALLBACK_PATTERN.findall(text)
    return matches[-1].strip() if matches else ""


def normalize_answer(ans: str | None) -> str:
    if ans is None:
        return ""
    s = str(ans).strip()
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("\\$", "").replace("\\%", "%")
    s = re.sub(r"\\(?:d|t)?frac\s*([^{}\s])\s*([^{}\s])", r"\\frac{\1}{\2}", s)
    while TEXT_WRAPPER_PATTERN.search(s):
        s = TEXT_WRAPPER_PATTERN.sub(r"\1", s)
    s = s.strip().rstrip(".")
    # Remove thousands-separator commas inside numbers (e.g. 1,000 -> 1000).
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"\s+", "", s)
    if re.fullmatch(r"[+-]?\d+", s):
        s = str(int(s))
    return s


def _to_fraction(expr: str) -> Fraction | None:
    if not expr:
        return None
    converted = FRAC_PATTERN.sub(r"(\1)/(\2)", expr)
    if re.fullmatch(r"[+-]?\d+", converted):
        return Fraction(int(converted), 1)
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", converted):
        return Fraction(converted)
    simple_frac = re.fullmatch(r"\(?([+-]?\d+)\)?/\(?([+-]?\d+)\)?", converted)
    if simple_frac:
        denom = int(simple_frac.group(2))
        if denom != 0:
            return Fraction(int(simple_frac.group(1)), denom)
    return None


def _sympy_equivalent(pred_norm: str, gold_norm: str) -> bool:
    try:
        from math_verify import parse, verify

        return bool(verify(parse(gold_norm), parse(pred_norm)))
    except Exception:
        pass
    try:
        import sympy
        from sympy.parsing.latex import parse_latex

        p_expr = parse_latex(pred_norm)
        g_expr = parse_latex(gold_norm)
        return bool(sympy.simplify(p_expr - g_expr) == 0)
    except Exception:
        return False


def is_equivalent(pred: str | None, gold: str | None) -> bool:
    pred_norm = normalize_answer(pred)
    gold_norm = normalize_answer(gold)
    if not pred_norm or not gold_norm:
        return False
    if pred_norm == gold_norm:
        return True

    pred_frac = _to_fraction(pred_norm)
    gold_frac = _to_fraction(gold_norm)
    if pred_frac is not None and gold_frac is not None:
        if pred_frac == gold_frac:
            return True
        if math.isclose(float(pred_frac), float(gold_frac), rel_tol=1e-6, abs_tol=1e-6):
            return True

    return _sympy_equivalent(pred_norm, gold_norm)


def compute_task_metrics(
    records: list[dict[str, Any]],
    responses_per_problem: list[list[str]],
    k: int,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    total_problems = len(records)
    if total_problems == 0:
        raise ValueError("Cannot compute metrics for an empty dataset")

    total_correct_samples = 0
    pass_count = 0
    maj_count = 0
    sample_logs: list[dict[str, Any]] = []

    for record, generations in zip(records, responses_per_problem):
        gold = record["answer"]
        preds = [extract_prediction(text) for text in generations]
        norms = [normalize_answer(pred) for pred in preds]
        corrects = [is_equivalent(pred, gold) for pred in preds]

        total_correct_samples += sum(1 for flag in corrects if flag)
        if any(corrects):
            pass_count += 1

        non_empty_norms = [norm for norm in norms if norm]
        maj_pred = Counter(non_empty_norms).most_common(1)[0][0] if non_empty_norms else ""
        maj_correct = is_equivalent(maj_pred, gold) if maj_pred else False
        if maj_correct:
            maj_count += 1

        sample_logs.append(
            {
                "id": record["id"],
                "problem": record["problem"],
                "gold": gold,
                "predictions": preds,
                "normalized_predictions": norms,
                "correct": corrects,
                "pass": any(corrects),
                "maj_prediction": maj_pred,
                "maj_correct": maj_correct,
                "responses": generations,
            }
        )

    metrics = {
        "num_problems": total_problems,
        "k": k,
        f"avg@{k}": total_correct_samples / (total_problems * k),
        f"pass@{k}": pass_count / total_problems,
        f"maj@{k}": maj_count / total_problems,
    }
    return metrics, sample_logs


def format_prompts(problems: list[str], tokenizer: Any, use_chat_template: bool) -> list[str]:
    prompts: list[str] = []
    has_chat_template = use_chat_template and bool(getattr(tokenizer, "chat_template", None))
    for problem in problems:
        content = f"{MATH_PROMPT_PREFIX}{problem}"
        if has_chat_template:
            prompts.append(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        else:
            prompts.append(content)
    return prompts


def _visible_gpu_ids() -> list[str]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw:
        return [gpu.strip() for gpu in raw.split(",") if gpu.strip()]
    import torch

    count = torch.cuda.device_count()
    return [str(idx) for idx in range(count)] if count > 0 else [""]


def _generate_on_single_gpu(
    gpu_id: str,
    prompts: list[str],
    config: dict[str, Any],
) -> list[list[str]]:
    if gpu_id:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id

    from vllm import LLM, SamplingParams

    lora_path = config["lora_path"]
    llm_kwargs: dict[str, Any] = {
        "model": config["model_path"],
        "dtype": config["dtype"],
        "max_model_len": config["max_model_len"],
        "tensor_parallel_size": 1,
        "enable_prefix_caching": True,
        "enable_chunked_prefill": True,
        "seed": config["seed"],
    }
    lora_request = None
    if lora_path:
        from vllm.lora.request import LoRARequest

        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = config["max_lora_rank"]
        lora_request = LoRARequest("eval_adapter", 1, lora_path)

    llm = LLM(**llm_kwargs)
    sampling_params = SamplingParams(
        n=config["k"],
        temperature=config["temperature"],
        top_p=config["top_p"],
        max_tokens=config["max_gen_toks"],
        seed=config["seed"],
    )
    outputs = llm.generate(prompts, sampling_params, lora_request=lora_request)
    return [[candidate.text for candidate in item.outputs] for item in outputs]


def _gpu_worker(
    gpu_id: str,
    indexed_prompts: list[tuple[int, str]],
    config: dict[str, Any],
    out_path: str,
) -> None:
    indices = [idx for idx, _ in indexed_prompts]
    prompts = [prompt for _, prompt in indexed_prompts]
    generations = _generate_on_single_gpu(gpu_id, prompts, config)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(list(zip(indices, generations)), handle, ensure_ascii=False)


def generate_all(prompts: list[str], config: dict[str, Any]) -> list[list[str]]:
    if not prompts:
        return []
    gpu_ids = _visible_gpu_ids()
    if len(gpu_ids) <= 1:
        return _generate_on_single_gpu(gpu_ids[0], prompts, config)

    shards: list[list[tuple[int, str]]] = [[] for _ in gpu_ids]
    for idx, prompt in enumerate(prompts):
        shards[idx % len(gpu_ids)].append((idx, prompt))

    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="eval_math_") as tmpdir:
        jobs: list[tuple[multiprocessing.Process, Path]] = []
        for worker_idx, (gpu_id, shard) in enumerate(zip(gpu_ids, shards)):
            if not shard:
                continue
            out_path = Path(tmpdir) / f"worker_{worker_idx}.json"
            proc = ctx.Process(target=_gpu_worker, args=(gpu_id, shard, config, str(out_path)))
            proc.start()
            jobs.append((proc, out_path))

        for proc, _ in jobs:
            proc.join()

        failed = [proc.exitcode for proc, _ in jobs if proc.exitcode != 0]
        if failed:
            raise RuntimeError(f"vLLM worker exited with status {failed[0]}")

        merged: list[list[str]] = [[] for _ in prompts]
        for _, out_path in jobs:
            with open(out_path, "r", encoding="utf-8") as handle:
                for idx, generations in json.load(handle):
                    merged[idx] = generations
    return merged


def cmd_check(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Validate local math benchmark mirrors.")
    parser.add_argument("--tasks", default=",".join(DEFAULT_MATH_TASKS))
    args = parser.parse_args(argv)
    tasks = parse_tasks(args.tasks)

    root = eval_data_root()
    counts: list[str] = []
    for task in tasks:
        rows = load_local_math_dataset(task, data_root=root)
        if not rows:
            raise ValueError(f"Math dataset '{task}' under {root / task} is empty")
        counts.append(f"{task}={len(rows)}")
    print(f"Validated {len(tasks)} math benchmarks from {root}: {', '.join(counts)}")


def cmd_run(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a model on math benchmarks via vLLM.")
    parser.add_argument("--tasks", default=",".join(DEFAULT_MATH_TASKS))
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--lora-path", default="")
    parser.add_argument("--max-lora-rank", type=int, default=16)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-gen-toks", type=int, default=5120)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-chat-template", action="store_true")
    args = parser.parse_args(argv)

    tasks = parse_tasks(args.tasks)
    if args.k < 1:
        parser.error("--k must be >= 1")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_root = eval_data_root()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    all_records: dict[str, list[dict[str, str]]] = {}
    flat_prompts: list[str] = []
    task_slices: dict[str, slice] = {}
    for task in tasks:
        records = load_local_math_dataset(task, data_root=data_root)
        all_records[task] = records
        prompts = format_prompts(
            [row["problem"] for row in records],
            tokenizer,
            use_chat_template=not args.no_chat_template,
        )
        start = len(flat_prompts)
        flat_prompts.extend(prompts)
        task_slices[task] = slice(start, len(flat_prompts))

    config = {
        "model_path": args.model_path,
        "lora_path": args.lora_path.strip(),
        "max_lora_rank": args.max_lora_rank,
        "dtype": args.dtype,
        "max_model_len": args.max_model_len,
        "max_gen_toks": args.max_gen_toks,
        "k": args.k,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
    }
    all_generations = generate_all(flat_prompts, config)

    k = args.k
    task_results: dict[str, dict[str, float]] = {}
    print(f"\nMath Evaluation Summary (k={k}, temp={args.temperature}, top_p={args.top_p}):")
    print(f"{'Task':<12} {'N':>6} {f'avg@{k}':>10} {f'pass@{k}':>10} {f'maj@{k}':>10}")
    print("-" * 52)
    for task in tasks:
        records = all_records[task]
        generations = all_generations[task_slices[task]]
        metrics, sample_logs = compute_task_metrics(records, generations, k=k)
        task_results[task] = metrics

        samples_path = output_dir / f"{task}_samples.jsonl"
        with open(samples_path, "w", encoding="utf-8") as handle:
            for row in sample_logs:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(
            f"{task:<12} {metrics['num_problems']:>6} "
            f"{metrics[f'avg@{k}']*100:>9.2f}% "
            f"{metrics[f'pass@{k}']*100:>9.2f}% "
            f"{metrics[f'maj@{k}']*100:>9.2f}%"
        )

    macro_avg = sum(m[f"avg@{k}"] for m in task_results.values()) / len(task_results)
    macro_pass = sum(m[f"pass@{k}"] for m in task_results.values()) / len(task_results)
    macro_maj = sum(m[f"maj@{k}"] for m in task_results.values()) / len(task_results)
    print("-" * 52)
    print(
        f"{'macro_avg':<12} {sum(m['num_problems'] for m in task_results.values()):>6} "
        f"{macro_avg*100:>9.2f}% {macro_pass*100:>9.2f}% {macro_maj*100:>9.2f}%"
    )

    summary = {
        "config": {**config, "tasks": tasks, "use_chat_template": not args.no_chat_template},
        "results": task_results,
        "macro_average": {
            f"avg@{k}": macro_avg,
            f"pass@{k}": macro_pass,
            f"maj@{k}": macro_maj,
        },
    }
    with open(output_dir / "results.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in {"check", "run"}:
        raise SystemExit("Usage: eval_math.py {check|run} [options]")
    command, rest = sys.argv[1], sys.argv[2:]
    if command == "check":
        cmd_check(rest)
    else:
        cmd_run(rest)


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from None
