#!/usr/bin/env python3
"""Offline vLLM evaluator and math-verify grader for MATH-500, AMC23, AIME24/25/26."""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from latex2sympy2_extended import NormalizationConfig
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

DEFAULT_MATH_TASKS = ("math500", "aime24")
SUPPORTED_MATH_TASKS = ("math500", "amc23", "aime24", "aime25", "aime26")
DEFAULT_PASS_KS = (1, 3, 5)
TASK_DIRECTORIES = {task: task for task in SUPPORTED_MATH_TASKS}
DATA_EXTENSIONS = (".parquet", ".jsonl", ".json", ".csv", ".arrow")
METADATA_FILENAMES = {"dataset_info.json", "dataset_infos.json", "dataset_dict.json", "state.json"}
PROBLEM_KEYS = ("problem", "question", "Problem", "prompt")
ANSWER_KEYS = ("answer", "Answer", "final_answer", "solution", "target")

MATH_PROMPT_PREFIX = (
    "Solve the following math problem step-by-step.\n"
    "Simplify your answer as much as possible. "
    "Present your final answer as \\boxed{Your Answer}.\n"
)
QWEN_MATH_SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."

GOLD_EXTRACTION_CONFIG = [
    LatexExtractionConfig(),
    ExprExtractionConfig(),
]
PRED_EXTRACTION_CONFIG = [
    LatexExtractionConfig(
        normalization_config=NormalizationConfig(
            nits=False,
            malformed_operators=False,
            basic_latex=True,
            equations=True,
            boxed="all",
            units=True,
        ),
        boxed_match_priority=0,
        try_extract_without_anchor=False,
    ),
    ExprExtractionConfig(),
]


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
        supported = ", ".join(SUPPORTED_MATH_TASKS)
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


def _wrap_gold_for_latex(gold: str) -> str:
    stripped = gold.strip()
    if not stripped:
        return ""
    if "$" in stripped or "\\boxed{" in stripped or "\\[" in stripped:
        return stripped
    return f"${stripped}$"


def parse_gold(gold: str, timeout: int = 3) -> list[Any]:
    wrapped = _wrap_gold_for_latex(gold)
    if not wrapped:
        return []
    try:
        return list(parse(wrapped, extraction_config=GOLD_EXTRACTION_CONFIG, parsing_timeout=timeout))
    except TypeError:
        try:
            return list(parse(wrapped, extraction_config=GOLD_EXTRACTION_CONFIG))
        except Exception:
            return []
    except Exception:
        return []


def parse_prediction(response: str, timeout: int = 3) -> list[Any]:
    if not response:
        return []
    try:
        return list(
            parse(
                response,
                extraction_config=PRED_EXTRACTION_CONFIG,
                extraction_mode="first_match",
                parsing_timeout=timeout,
            )
        )
    except TypeError:
        try:
            return list(parse(response, extraction_config=PRED_EXTRACTION_CONFIG))
        except Exception:
            return []
    except Exception:
        return []


def verify_parsed(gold_parsed: list[Any], pred_parsed: list[Any], timeout: int = 3) -> bool:
    if not gold_parsed or not pred_parsed:
        return False
    try:
        return bool(verify(gold_parsed, pred_parsed, timeout_seconds=timeout))
    except TypeError:
        try:
            return bool(verify(gold_parsed, pred_parsed))
        except Exception:
            return False
    except Exception:
        return False


def format_parsed(parsed: list[Any]) -> str:
    return str(parsed[-1]) if parsed else ""


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    if n < k:
        raise ValueError(f"Cannot compute pass@{k} with only n={n} samples")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def resolve_pass_ks(n: int, extra_ks: tuple[int, ...] = DEFAULT_PASS_KS) -> list[int]:
    return sorted({pk for pk in (*extra_ks, n) if 1 <= pk <= n})


def compute_task_metrics(
    records: list[dict[str, Any]],
    responses_per_problem: list[list[str]],
    k: int,
    timeout: int = 3,
    pass_ks: tuple[int, ...] | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    total_problems = len(records)
    if total_problems == 0:
        raise ValueError("Cannot compute metrics for an empty dataset")

    ks = resolve_pass_ks(k, pass_ks if pass_ks is not None else DEFAULT_PASS_KS)
    total_correct_samples = 0
    pass_sums = {pk: 0.0 for pk in ks}
    maj_count = 0
    sample_logs: list[dict[str, Any]] = []

    for record, generations in zip(records, responses_per_problem):
        gold = record["answer"]
        gold_parsed = parse_gold(gold, timeout=timeout)

        parsed_preds: list[list[Any]] = []
        pred_strings: list[str] = []
        corrects: list[bool] = []

        for text in generations:
            pred_parsed = parse_prediction(text, timeout=timeout)
            ok = verify_parsed(gold_parsed, pred_parsed, timeout=timeout)
            parsed_preds.append(pred_parsed)
            pred_strings.append(format_parsed(pred_parsed))
            corrects.append(ok)

        c = sum(1 for flag in corrects if flag)
        n = len(generations)
        total_correct_samples += c
        for pk in ks:
            pass_sums[pk] += unbiased_pass_at_k(n, c, pk)

        # Cluster non-empty parsed predictions into math-verify equivalence classes for maj@k.
        clusters: list[dict[str, Any]] = []
        for pred_parsed, pred_str in zip(parsed_preds, pred_strings):
            if not pred_parsed:
                continue
            matched = next(
                (cluster for cluster in clusters if verify_parsed(cluster["parsed"], pred_parsed, timeout=timeout)),
                None,
            )
            if matched is not None:
                matched["count"] += 1
            else:
                clusters.append({"parsed": pred_parsed, "str": pred_str, "count": 1})

        if clusters:
            best = max(clusters, key=lambda item: item["count"])
            maj_pred = best["str"]
            maj_correct = verify_parsed(gold_parsed, best["parsed"], timeout=timeout)
        else:
            maj_pred = ""
            maj_correct = False

        if maj_correct:
            maj_count += 1

        sample_logs.append(
            {
                "id": record["id"],
                "problem": record["problem"],
                "gold": gold,
                "predictions": pred_strings,
                "correct": corrects,
                "num_correct": c,
                "pass": c > 0,
                "maj_prediction": maj_pred,
                "maj_correct": maj_correct,
                "responses": generations,
            }
        )

    metrics: dict[str, float] = {
        "num_problems": total_problems,
        "k": k,
        f"avg@{k}": total_correct_samples / (total_problems * k),
    }
    for pk in ks:
        metrics[f"pass@{pk}"] = pass_sums[pk] / total_problems
    metrics[f"maj@{k}"] = maj_count / total_problems
    return metrics, sample_logs


def format_prompts(
    problems: list[str],
    tokenizer: Any,
    use_chat_template: bool,
    prompt_style: str = "ultrainteract",
) -> list[str]:
    prompts: list[str] = []
    has_chat_template = use_chat_template and bool(getattr(tokenizer, "chat_template", None))
    for problem in problems:
        if prompt_style == "qwen-math":
            messages = [
                {"role": "system", "content": QWEN_MATH_SYSTEM_PROMPT},
                {"role": "user", "content": problem},
            ]
            plain = f"{QWEN_MATH_SYSTEM_PROMPT}\n\n{problem}"
        elif prompt_style == "ultrainteract":
            content = f"{MATH_PROMPT_PREFIX}{problem}"
            messages = [{"role": "user", "content": content}]
            plain = content
        else:
            raise ValueError(f"Unsupported prompt_style: {prompt_style!r}")

        if has_chat_template:
            prompts.append(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        else:
            prompts.append(plain)
    return prompts


def _visible_gpu_ids() -> list[str]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw:
        return [gpu.strip() for gpu in raw.split(",") if gpu.strip()]
    import torch

    count = torch.cuda.device_count()
    return [str(idx) for idx in range(count)] if count > 0 else [""]


_TRANSIENT_VLLM_INIT_MARKERS = (
    "engine core initialization failed",
    "eaddrinuse",
    "address already in use",
    "distnetworkerror",
    "tcpstore",
)


def _is_transient_vllm_init_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in _TRANSIENT_VLLM_INIT_MARKERS)


def _generate_on_single_gpu(
    gpu_id: str,
    prompts: list[str],
    config: dict[str, Any],
    worker_idx: int = 0,
) -> list[list[str]]:
    if gpu_id:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id

    if worker_idx > 0:
        time.sleep(worker_idx * 1.0)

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

    max_attempts = 4
    llm = None
    for attempt in range(1, max_attempts + 1):
        try:
            llm = LLM(**llm_kwargs)
            break
        except (RuntimeError, OSError) as exc:
            if not _is_transient_vllm_init_error(exc) or attempt >= max_attempts:
                raise
            delay = 1.5 * attempt + random.uniform(0.2, 1.2)
            print(
                f"[eval_math] Transient vLLM init error on GPU {gpu_id} "
                f"(attempt {attempt}/{max_attempts}): {exc}. Retrying in {delay:.1f}s...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
    assert llm is not None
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
    worker_idx: int = 0,
) -> None:
    indices = [idx for idx, _ in indexed_prompts]
    prompts = [prompt for _, prompt in indexed_prompts]
    generations = _generate_on_single_gpu(gpu_id, prompts, config, worker_idx=worker_idx)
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
            proc = ctx.Process(
                target=_gpu_worker,
                args=(gpu_id, shard, config, str(out_path), worker_idx),
            )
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


def save_raw_generations(
    output_dir: Path,
    task: str,
    records: list[dict[str, str]],
    generations: list[list[str]],
) -> None:
    path = output_dir / f"{task}_generations.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        for record, responses in zip(records, generations):
            handle.write(
                json.dumps(
                    {
                        "id": record["id"],
                        "problem": record["problem"],
                        "answer": record["answer"],
                        "responses": responses,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def grade_and_report(
    output_dir: Path,
    tasks: list[str],
    all_records: dict[str, list[dict[str, str]]],
    all_generations: dict[str, list[list[str]]],
    config_meta: dict[str, Any],
) -> dict[str, Any]:
    k = len(next(iter(all_generations.values()))[0])
    ks = resolve_pass_ks(k)
    metric_keys = [f"avg@{k}", *[f"pass@{pk}" for pk in ks], f"maj@{k}"]
    task_results: dict[str, dict[str, float]] = {}

    header = f"{'Task':<12} {'N':>6}" + "".join(f" {key:>9}" for key in metric_keys)
    sep = "-" * len(header)
    print(f"\nMath Evaluation Summary (k={k}, grader=math_verify):")
    print(header)
    print(sep)
    for task in tasks:
        records = all_records[task]
        generations = all_generations[task]
        metrics, sample_logs = compute_task_metrics(records, generations, k=k)
        task_results[task] = metrics

        samples_path = output_dir / f"{task}_samples.jsonl"
        with open(samples_path, "w", encoding="utf-8") as handle:
            for row in sample_logs:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        row_str = f"{task:<12} {metrics['num_problems']:>6}" + "".join(
            f" {metrics[key] * 100:>8.2f}%" for key in metric_keys
        )
        print(row_str)

    macro_average = {
        key: sum(m[key] for m in task_results.values()) / len(task_results)
        for key in metric_keys
    }
    total_n = sum(m["num_problems"] for m in task_results.values())
    print(sep)
    print(
        f"{'macro_avg':<12} {total_n:>6}"
        + "".join(f" {macro_average[key] * 100:>8.2f}%" for key in metric_keys)
    )

    summary = {
        "config": {**config_meta, "tasks": tasks, "pass_ks": ks, "grader": "math_verify"},
        "results": task_results,
        "macro_average": macro_average,
    }
    with open(output_dir / "results.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    return summary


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
    parser.add_argument("--prompt-style", default="ultrainteract", choices=["ultrainteract", "qwen-math"])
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
            prompt_style=args.prompt_style,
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
    raw_generations = generate_all(flat_prompts, config)

    all_generations: dict[str, list[list[str]]] = {}
    for task in tasks:
        task_gens = raw_generations[task_slices[task]]
        all_generations[task] = task_gens
        # Persist raw vLLM generations before grading so scoring never loses GPU work.
        save_raw_generations(output_dir, task, all_records[task], task_gens)

    grade_and_report(
        output_dir,
        tasks,
        all_records,
        all_generations,
        {**config, "prompt_style": args.prompt_style, "use_chat_template": not args.no_chat_template},
    )


def cmd_grade(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Re-grade saved math generations on CPU.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tasks", default="")
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    if args.tasks.strip():
        tasks = parse_tasks(args.tasks)
    else:
        tasks = [
            task
            for task in DEFAULT_MATH_TASKS
            if (output_dir / f"{task}_generations.jsonl").is_file()
            or (output_dir / f"{task}_samples.jsonl").is_file()
        ]
        if not tasks:
            raise FileNotFoundError(f"No *_generations.jsonl or *_samples.jsonl files found under {output_dir}")

    all_records: dict[str, list[dict[str, str]]] = {}
    all_generations: dict[str, list[list[str]]] = {}
    for task in tasks:
        source_path = output_dir / f"{task}_generations.jsonl"
        if not source_path.is_file():
            source_path = output_dir / f"{task}_samples.jsonl"
        if not source_path.is_file():
            raise FileNotFoundError(f"Missing saved generations for '{task}' under {output_dir}")

        records: list[dict[str, str]] = []
        generations: list[list[str]] = []
        with open(source_path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                gold = row.get("answer") if row.get("answer") is not None else row.get("gold", "")
                records.append({"id": str(row["id"]), "problem": row["problem"], "answer": str(gold)})
                generations.append(list(row["responses"]))
        all_records[task] = records
        all_generations[task] = generations

    existing_config: dict[str, Any] = {}
    results_path = output_dir / "results.json"
    if results_path.is_file():
        existing_config = json.loads(results_path.read_text(encoding="utf-8")).get("config", {})

    grade_and_report(output_dir, tasks, all_records, all_generations, existing_config)


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in {"check", "run", "grade"}:
        raise SystemExit("Usage: eval_math.py {check|run|grade} [options]")
    command, rest = sys.argv[1], sys.argv[2:]
    if command == "check":
        cmd_check(rest)
    elif command == "grade":
        cmd_grade(rest)
    else:
        cmd_run(rest)


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from None
