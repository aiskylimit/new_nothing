"""Stage 6 – evaluate final student checkpoints on GSM8K train and test splits."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from utils.offline import enable_offline_mode, resolve_local_model_path

enable_offline_mode()

import torch
from accelerate import Accelerator
from math_verify import parse, verify
from peft import PeftModel
from tqdm.auto import tqdm
from transformers import AutoConfig

from config import ExperimentLayout, ModelSpec, StudentGSM8KEvalConfig
from data.gsm8k import GSM8KProvider
from models.loader import load_causal_lm
from models.prompts import PromptBuilder
from utils.env import set_global_seed
from utils.tokenization import load_tokenizer

ANSWER_FORCE_STRING = "\n\n**Final Answer**\n\\[\\boxed{"
RESERVED_EXP_DIRS = frozenset({"final", "trace_collect"})
_LORA_WEIGHT_FILES = (
    "adapter_model.safetensors",
    "adapter_model.bin",
    "model.safetensors",
    "pytorch_model.bin",
)
_CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")
_GSM8K_NUM_PATTERN = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")


@dataclass(slots=True)
class StudentCheckpoint:
    """Resolved final LoRA checkpoint for a student training run."""

    exp_dir: Path
    run_dir: Path
    lora_dir: Path
    base_model: str
    student_tag: str
    method_label: str
    lr: str
    epochs: str
    lora_rank: int
    has_modules_to_save: bool


def _extract_gsm8k_solution(solution_text: str) -> str:
    """Extract the numeric answer from a GSM8K solution string."""
    if "####" not in solution_text:
        raise ValueError("GSM8K solution missing '####' delimiter")
    tail = solution_text.split("####")[-1]
    match = _GSM8K_NUM_PATTERN.search(tail)
    if not match:
        raise ValueError("Unable to extract numeric solution from GSM8K answer")
    numeric = match.group(0).replace(",", "").strip()
    if not numeric:
        raise ValueError("Extracted GSM8K solution is empty after cleaning")
    return numeric


def _is_correct(candidate: str, solution: str) -> bool:
    """Check equivalence between a candidate and solution using math_verify."""
    try:
        sol = parse(solution)
        cand = parse(candidate)
        return bool(verify(sol, cand))
    except Exception:
        return False


def _batch(seq: Sequence, size: int) -> List[Sequence]:
    """Split a sequence into fixed-size batches."""
    return [seq[i : i + size] for i in range(0, len(seq), size)]


def _maybe_resize_embeddings(model, target_vocab_size: int) -> None:
    """Resize model embeddings only if vocabulary size actually differs."""
    emb = model.get_input_embeddings()
    if emb is None or emb.weight.shape[0] != target_vocab_size:
        model.resize_token_embeddings(target_vocab_size)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via a temporary file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _is_valid_lora_dir(path: Path) -> bool:
    """Return True if path contains adapter_config.json and at least one weight file."""
    if not path.is_dir() or not (path / "adapter_config.json").is_file():
        return False
    return any((path / fname).is_file() for fname in _LORA_WEIGHT_FILES)


def _latest_step_checkpoint(parent: Path) -> Path | None:
    """Return the highest-step valid checkpoint-<N> subdirectory under parent."""
    if not parent.is_dir():
        return None
    candidates: List[Tuple[int, Path]] = []
    for child in parent.iterdir():
        if not child.is_dir():
            continue
        match = _CHECKPOINT_RE.match(child.name)
        if not match:
            continue
        candidates.append((int(match.group(1)), child))
    candidates.sort(key=lambda item: item[0], reverse=True)
    for _, ckpt_dir in candidates:
        if _is_valid_lora_dir(ckpt_dir):
            return ckpt_dir
    return None


def resolve_final_checkpoint(run_dir: Path) -> Path | None:
    """Resolve the final LoRA checkpoint directory inside a student run directory."""
    student_lora = run_dir / "student_lora"
    if _is_valid_lora_dir(student_lora):
        return student_lora
    ckpt = _latest_step_checkpoint(student_lora)
    if ckpt is not None:
        return ckpt
    if _is_valid_lora_dir(run_dir):
        return run_dir
    return _latest_step_checkpoint(run_dir)


def _parse_run_dir_name(name: str) -> Tuple[str, str, str, str] | None:
    """Parse '{student_tag}_{method_label}_lr{lr}_e{epochs}' into its components."""
    if "_lr" not in name or "_e" not in name:
        return None
    left, right = name.rsplit("_lr", 1)
    lr_str, epoch_part = right.split("_e", 1)
    if "_" not in left:
        return None
    student_tag, method_label = left.split("_", 1)
    return student_tag, method_label, lr_str, epoch_part


def _read_adapter_config(lora_dir: Path) -> dict[str, Any]:
    """Read adapter_config.json safely."""
    cfg_path = lora_dir / "adapter_config.json"
    try:
        with cfg_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _resolve_base_model(
    lora_dir: Path,
    student_tag: str,
    model_map: dict[str, str],
    models_dir: Path | None,
) -> str:
    """Resolve the base model path or cache ID for a student LoRA checkpoint."""
    if student_tag and student_tag in model_map:
        return model_map[student_tag]

    adapter_cfg = _read_adapter_config(lora_dir)
    raw_base = str(adapter_cfg.get("base_model_name_or_path") or "").strip()
    if raw_base:
        expanded = Path(os.path.expandvars(os.path.expanduser(raw_base)))
        if expanded.is_dir():
            return str(expanded)

    if models_dir is not None and models_dir.is_dir() and student_tag:
        for child in sorted(models_dir.iterdir()):
            if child.is_dir() and ExperimentLayout._abbrev(child.name) == student_tag:
                return str(child)

    if raw_base:
        return raw_base

    raise FileNotFoundError(
        f"Unable to determine base model for {lora_dir} (student_tag='{student_tag}'). "
        "Pass --student-model-map tag=path or --models-dir."
    )


def _iter_experiment_dirs(
    exp_root: Path,
    exp_dir: Path | None,
    exp_filter: str,
) -> List[Path]:
    """Return sorted experiment directories matching filters."""
    if exp_dir is not None:
        return [exp_dir] if exp_dir.is_dir() else []
    if not exp_root.is_dir():
        return []
    dirs: List[Path] = []
    for child in sorted(exp_root.iterdir()):
        if not child.is_dir():
            continue
        if child.name in RESERVED_EXP_DIRS:
            continue
        if exp_filter and exp_filter not in child.name:
            continue
        dirs.append(child)
    return dirs


def discover_student_checkpoints(
    *,
    exp_root: Path,
    exp_dir: Path | None = None,
    exp_filter: str = "gsm8k",
    student_tag: str | None = None,
    epochs: str | None = None,
    lr: str | None = None,
    method_filter: str | None = None,
    model_map: dict[str, str] | None = None,
    models_dir: Path | None = Path("models"),
) -> List[StudentCheckpoint]:
    """Discover final student checkpoints under experiment models directories."""
    resolved_map = model_map or {}
    exp_dirs = _iter_experiment_dirs(exp_root, exp_dir, exp_filter)
    checkpoints: List[StudentCheckpoint] = []

    for exp in exp_dirs:
        models_root = exp / "models"
        if not models_root.is_dir():
            continue
        for run_dir in sorted(p for p in models_root.iterdir() if p.is_dir()):
            parsed = _parse_run_dir_name(run_dir.name)
            if parsed is not None:
                s_tag, method_label, lr_str, epochs_str = parsed
            else:
                s_tag, method_label, lr_str, epochs_str = "", run_dir.name, "", ""

            if student_tag and s_tag != student_tag:
                continue
            if epochs is not None and epochs_str != str(epochs):
                continue
            if lr is not None and lr_str != str(lr):
                continue
            if method_filter and method_filter not in method_label:
                continue

            lora_dir = resolve_final_checkpoint(run_dir)
            if lora_dir is None:
                print(
                    f"[Stage 6] Warning: no valid final LoRA checkpoint in {run_dir}; skipping.",
                    flush=True,
                )
                continue

            adapter_cfg = _read_adapter_config(lora_dir)
            try:
                rank_val = int(adapter_cfg.get("r") or 16)
            except (TypeError, ValueError):
                rank_val = 16
            modules_to_save = adapter_cfg.get("modules_to_save")
            has_modules_to_save = bool(modules_to_save)

            base_model = _resolve_base_model(lora_dir, s_tag, resolved_map, models_dir)
            checkpoints.append(
                StudentCheckpoint(
                    exp_dir=exp,
                    run_dir=run_dir,
                    lora_dir=lora_dir,
                    base_model=base_model,
                    student_tag=s_tag,
                    method_label=method_label,
                    lr=lr_str,
                    epochs=epochs_str,
                    lora_rank=rank_val,
                    has_modules_to_save=has_modules_to_save,
                )
            )
    return checkpoints


def _output_path(ckpt: StudentCheckpoint, split: str) -> Path:
    """Return the Stage 6 metric output JSON path for a checkpoint and split."""
    return ckpt.exp_dir / "metrics" / ckpt.run_dir.name / f"student_gsm8k_{split}.json"


def _sentinel_path(ckpt: StudentCheckpoint, split: str) -> Path:
    """Return the Stage 6 sentinel path for a checkpoint and split."""
    return ckpt.exp_dir / ".sentinels" / f"stage6_gsm8k_{split}_{ckpt.run_dir.name}.done"


def _pending_splits(
    ckpt: StudentCheckpoint,
    splits: Sequence[str],
    force: bool,
) -> List[str]:
    """Return splits that still need evaluation for ckpt."""
    if force:
        return list(splits)
    pending: List[str] = []
    for split in splits:
        if _sentinel_path(ckpt, split).is_file() and _output_path(ckpt, split).is_file():
            continue
        pending.append(split)
    return pending


def _load_gsm8k_split_rows(
    dataset_path: Path | None,
    split: str,
    limit: int | None,
) -> List[Tuple[str, str]]:
    """Load (raw_question, numeric_solution) pairs for a GSM8K split."""
    provider = GSM8KProvider(data_path=dataset_path)
    examples = list(provider.load(split, limit))
    rows: List[Tuple[str, str]] = []
    for ex in examples:
        if ex.prompt is None or ex.solution is None:
            continue
        rows.append((ex.prompt, _extract_gsm8k_solution(ex.solution)))
    if not rows:
        raise RuntimeError(f"No GSM8K examples loaded for split='{split}'")
    return rows


def _build_split_prompts(
    raw_rows: Sequence[Tuple[str, str]],
    prompt_tokenizer,
) -> List[Dict[str, str]]:
    """Render prompts once for a GSM8K split using PromptBuilder."""
    builder = PromptBuilder()
    items: List[Dict[str, str]] = []
    for question, solution in raw_rows:
        rendered = builder.build(prompt_tokenizer, question)
        items.append({"prompt": rendered, "solution": solution})
    return items


def _all_ranks_ok(accelerator: Accelerator, ok: bool) -> bool:
    """Return True iff every rank passed True into this collective check."""
    if accelerator.num_processes <= 1:
        return ok
    flag = torch.tensor(
        [1 if ok else 0], dtype=torch.int64, device=accelerator.device
    )
    reduced = accelerator.reduce(flag, reduction="sum")
    return int(reduced.item()) == accelerator.num_processes


def _check_vllm_lora_keys(lora_dir: Path) -> str | None:
    """Validate safetensors LoRA keys against vLLM's name parser without loading weights."""
    weight_path = lora_dir / "adapter_model.safetensors"
    if not weight_path.is_file():
        return None
    try:
        from safetensors import safe_open
        from vllm.lora.utils import parse_fine_tuned_lora_name
    except ImportError:
        return None
    try:
        with safe_open(str(weight_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                try:
                    parse_fine_tuned_lora_name(key, None)
                except ValueError as exc:
                    return f"{type(exc).__name__}: {exc}"
                except (TypeError, AttributeError):
                    return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def _isolate_gpu_for_vllm_worker(local_rank: int) -> str | None:
    """Restrict CUDA_VISIBLE_DEVICES to the single GPU of local_rank for vLLM workers."""
    prev = os.environ.get("CUDA_VISIBLE_DEVICES")
    if prev:
        gpus = [g.strip() for g in prev.split(",") if g.strip()]
        target = gpus[local_rank] if local_rank < len(gpus) else str(local_rank)
    else:
        target = str(local_rank)
    os.environ["CUDA_VISIBLE_DEVICES"] = target
    return prev


def _resolve_backend(
    requested_backend: str,
    base_model: str,
    student_tokenizer,
    group_ckpts: Sequence[StudentCheckpoint],
) -> str:
    """Decide whether to evaluate a base-model group with 'vllm' or 'hf'."""
    if requested_backend == "hf":
        return "hf"

    try:
        import vllm  # noqa: F401
        from vllm.lora.request import LoRARequest  # noqa: F401
    except ImportError as exc:
        if requested_backend == "vllm":
            raise RuntimeError(
                "--backend vllm requested, but vllm with LoRARequest is not installed."
            ) from exc
        return "hf"

    if any(ckpt.has_modules_to_save for ckpt in group_ckpts):
        msg = "LoRA adapter uses modules_to_save; vLLM LoRA does not support it cleanly."
        if requested_backend == "vllm":
            raise RuntimeError(msg + " Re-run with --backend hf.")
        print(f"[Stage 6] {msg} Falling back to HF.", flush=True)
        return "hf"

    try:
        resolved_base = resolve_local_model_path(base_model, label="model")
        model_cfg = AutoConfig.from_pretrained(resolved_base, local_files_only=True)
        model_vocab = getattr(model_cfg, "vocab_size", None)
        if model_vocab is not None and len(student_tokenizer) > int(model_vocab):
            msg = (
                f"Tokenizer vocab ({len(student_tokenizer)}) > model vocab ({model_vocab})."
            )
            if requested_backend == "vllm":
                raise RuntimeError(msg + " Re-run with --backend hf.")
            print(f"[Stage 6] {msg} Falling back to HF.", flush=True)
            return "hf"
    except RuntimeError:
        raise
    except Exception:
        pass

    return "vllm"


def _save_split_result(
    accelerator: Accelerator,
    ckpt: StudentCheckpoint,
    split: str,
    *,
    raw_correct: int,
    forced_correct: int,
    total: int,
    backend: str,
    cfg: StudentGSM8KEvalConfig,
) -> Path:
    """Reduce counts across ranks and write output JSON + sentinel on main process."""
    counts = torch.tensor(
        [float(raw_correct), float(forced_correct), float(total)],
        dtype=torch.float64,
        device=accelerator.device,
    )
    reduced = accelerator.reduce(counts, reduction="sum")
    out_path = _output_path(ckpt, split)
    if accelerator.is_main_process:
        raw_val, forced_val, denom = reduced.tolist()
        if denom <= 0:
            raise RuntimeError(f"No evaluable GSM8K examples for {ckpt.run_dir.name} ({split})")
        try:
            rel_ckpt = str(ckpt.lora_dir.relative_to(ckpt.exp_dir))
        except ValueError:
            rel_ckpt = str(ckpt.lora_dir)
        payload: dict[str, Any] = {
            "dataset": "gsm8k",
            "split": split,
            "num_examples": int(denom),
            "raw_correct": int(raw_val),
            "answer_forced_correct": int(forced_val) if cfg.answer_forcing else None,
            "raw_accuracy": float(raw_val / denom),
            "answer_forced_accuracy": float(forced_val / denom) if cfg.answer_forcing else None,
            "checkpoint": rel_ckpt,
            "base_model": ckpt.base_model,
            "student_tag": ckpt.student_tag,
            "method_label": ckpt.method_label,
            "lr": ckpt.lr,
            "epochs": ckpt.epochs,
            "backend": backend,
            "answer_forcing": cfg.answer_forcing,
            "max_new_tokens": cfg.max_new_tokens,
            "max_answer_tokens": cfg.max_answer_tokens,
            "temperature": cfg.temperature,
            "seed": cfg.seed,
        }
        _atomic_write_json(out_path, payload)
        sentinel = _sentinel_path(ckpt, split)
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.touch()
        forced_msg = (
            f"forced={payload['answer_forced_accuracy']:.4f}"
            if cfg.answer_forcing
            else "forced=disabled"
        )
        print(
            f"[Stage 6] {ckpt.exp_dir.name} | {ckpt.run_dir.name} | split={split} "
            f"| n={int(denom)} | raw={payload['raw_accuracy']:.4f} | {forced_msg} -> {out_path}",
            flush=True,
        )
    accelerator.wait_for_everyone()
    return out_path


def _eval_group_vllm(
    base_model: str,
    group_tasks: Sequence[Tuple[StudentCheckpoint, List[str]]],
    split_prompts: Dict[str, List[Dict[str, str]]],
    student_tokenizer,
    accelerator: Accelerator,
    cfg: StudentGSM8KEvalConfig,
    *,
    vllm_tp_size: int,
    vllm_gpu_memory_utilization: float,
    vllm_max_model_len: int | None,
    vllm_enforce_eager: bool,
    vllm_chunk_size: int,
) -> Tuple[List[Path], List[Tuple[StudentCheckpoint, str]]]:
    """Evaluate all checkpoints sharing a base model using vLLM LoRA, skipping failing ones."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest

    if accelerator.num_processes > 1 and vllm_tp_size != 1:
        raise ValueError(
            "Do not combine accelerate multi-process launch with --vllm-tp-size > 1."
        )

    max_lora_rank = max(16, max((ckpt.lora_rank for ckpt, _ in group_tasks), default=16))
    resolved_base = resolve_local_model_path(base_model, label="model")

    def _create_llm():
        prev_cuda_visible = None
        prev_v1_mp = None
        tp_size = vllm_tp_size
        if accelerator.num_processes > 1:
            tp_size = 1
            prev_cuda_visible = _isolate_gpu_for_vllm_worker(
                accelerator.local_process_index
            )
            prev_v1_mp = os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING")
            os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"

        llm_kwargs: dict[str, Any] = dict(
            model=resolved_base,
            dtype=cfg.student_dtype,
            tensor_parallel_size=tp_size,
            gpu_memory_utilization=vllm_gpu_memory_utilization,
            enforce_eager=vllm_enforce_eager,
            enable_prefix_caching=False,
            enable_lora=True,
            max_lora_rank=max_lora_rank,
            seed=cfg.seed,
            trust_remote_code=False,
        )
        if vllm_max_model_len is not None and vllm_max_model_len > 0:
            llm_kwargs["max_model_len"] = vllm_max_model_len
        try:
            from vllm.engine.arg_utils import EngineArgs

            if "async_scheduling" in inspect.signature(EngineArgs.__init__).parameters:
                llm_kwargs["async_scheduling"] = False
        except Exception:
            pass

        try:
            return LLM(**llm_kwargs)
        finally:
            if accelerator.num_processes > 1:
                if prev_cuda_visible is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = prev_cuda_visible
                if prev_v1_mp is None:
                    os.environ.pop("VLLM_ENABLE_V1_MULTIPROCESSING", None)
                else:
                    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = prev_v1_mp

    def _destroy_llm(engine) -> None:
        del engine
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    stop_ids = (
        [int(student_tokenizer.eos_token_id)]
        if student_tokenizer.eos_token_id is not None
        else None
    )
    gen_kwargs: dict[str, Any] = dict(
        max_tokens=cfg.max_new_tokens,
        temperature=cfg.temperature if cfg.temperature > 0 else 0.0,
        top_p=cfg.top_p if cfg.temperature > 0 else 1.0,
        seed=cfg.seed,
    )
    if stop_ids is not None:
        gen_kwargs["stop_token_ids"] = stop_ids
    gen_params = SamplingParams(**gen_kwargs)

    force_kwargs: dict[str, Any] = dict(
        max_tokens=cfg.max_answer_tokens,
        temperature=0.0,
        top_p=1.0,
        seed=cfg.seed,
    )
    if stop_ids is not None:
        force_kwargs["stop_token_ids"] = stop_ids
    force_params = SamplingParams(**force_kwargs)

    # Pre-tokenize local shard per split once per student base model.
    local_split_inputs: Dict[str, Tuple[List[Dict[str, str]], List[TokensPrompt]]] = {}
    for split, items in split_prompts.items():
        local_items = items[accelerator.process_index :: accelerator.num_processes]
        tok_inputs = [
            TokensPrompt(
                prompt_token_ids=student_tokenizer.encode(
                    item["prompt"], add_special_tokens=False
                )
            )
            for item in local_items
        ]
        local_split_inputs[split] = (local_items, tok_inputs)

    def _run_vllm_generate(
        engine,
        inputs: List[TokensPrompt],
        sampling_params: SamplingParams,
        lora_req: LoRARequest,
        desc: str,
    ):
        if not inputs:
            return []
        if vllm_chunk_size <= 0 or vllm_chunk_size >= len(inputs):
            return engine.generate(
                inputs,
                sampling_params,
                lora_request=lora_req,
                use_tqdm=accelerator.is_local_main_process,
            )
        chunks = _batch(inputs, vllm_chunk_size)
        iterator = (
            tqdm(chunks, total=len(chunks), desc=desc)
            if accelerator.is_local_main_process
            else chunks
        )
        outs = []
        for chunk in iterator:
            outs.extend(
                engine.generate(
                    chunk,
                    sampling_params,
                    lora_request=lora_req,
                    use_tqdm=False,
                )
            )
        return outs

    llm = None
    engine_dirty = False
    written: List[Path] = []
    failed: List[Tuple[StudentCheckpoint, str]] = []

    try:
        for lora_idx, (ckpt, splits) in enumerate(group_tasks, start=1):
            precheck_err = _check_vllm_lora_keys(ckpt.lora_dir)
            if precheck_err is not None:
                if accelerator.is_local_main_process:
                    print(
                        f"[Stage 6] ERROR: {ckpt.exp_dir.name}/{ckpt.run_dir.name} "
                        f"failed vLLM LoRA check ({precheck_err}). Skipping checkpoint.",
                        file=sys.stderr,
                        flush=True,
                    )
                failed.append((ckpt, precheck_err))
                continue

            if llm is None or engine_dirty:
                if llm is not None:
                    _destroy_llm(llm)
                    llm = None
                llm = _create_llm()
                engine_dirty = False

            lora_req = LoRARequest(
                lora_name=f"ckpt_{lora_idx}",
                lora_int_id=lora_idx,
                lora_path=str(ckpt.lora_dir),
            )
            for split in splits:
                local_items, tok_inputs = local_split_inputs[split]
                if accelerator.is_local_main_process:
                    print(
                        f"[Stage 6 vLLM] {ckpt.run_dir.name} | split={split} "
                        f"| local_n={len(local_items)}",
                        flush=True,
                    )

                local_ok = True
                err_msg = ""
                raw_correct = 0
                forced_correct = 0
                total = len(local_items)

                try:
                    gen_outputs = _run_vllm_generate(
                        llm,
                        tok_inputs,
                        gen_params,
                        lora_req,
                        f"Stage 6 (vLLM): {ckpt.run_dir.name} [{split}]",
                    )
                    responses: List[str] = []
                    for req_out in gen_outputs:
                        gen_ids = req_out.outputs[0].token_ids if req_out.outputs else []
                        responses.append(
                            student_tokenizer.decode(
                                gen_ids,
                                skip_special_tokens=True,
                                clean_up_tokenization_spaces=True,
                            )
                        )

                    forced_texts: List[str] = []
                    if cfg.answer_forcing:
                        forced_prompt_ids_list: List[List[int]] = []
                        forced_inputs: List[TokensPrompt] = []
                        for item, resp in zip(local_items, responses):
                            full_prompt = item["prompt"] + resp + ANSWER_FORCE_STRING
                            pids = student_tokenizer.encode(
                                full_prompt, add_special_tokens=False
                            )
                            forced_prompt_ids_list.append(pids)
                            forced_inputs.append(TokensPrompt(prompt_token_ids=pids))
                        forced_outputs = _run_vllm_generate(
                            llm,
                            forced_inputs,
                            force_params,
                            lora_req,
                            f"Stage 6 (vLLM force): {ckpt.run_dir.name} [{split}]",
                        )
                        for pids, req_out in zip(forced_prompt_ids_list, forced_outputs):
                            f_ids = list(req_out.outputs[0].token_ids) if req_out.outputs else []
                            forced_texts.append(
                                student_tokenizer.decode(
                                    pids + f_ids, skip_special_tokens=False
                                )
                            )

                    for idx, (item, resp) in enumerate(zip(local_items, responses)):
                        sol = item["solution"]
                        if _is_correct(resp, sol):
                            raw_correct += 1
                        if cfg.answer_forcing and _is_correct(forced_texts[idx], sol):
                            forced_correct += 1
                except Exception as exc:
                    local_ok = False
                    err_msg = f"{type(exc).__name__}: {exc}"

                if not _all_ranks_ok(accelerator, local_ok):
                    if accelerator.is_local_main_process:
                        print(
                            f"[Stage 6] ERROR: {ckpt.exp_dir.name}/{ckpt.run_dir.name} "
                            f"(split={split}) failed: {err_msg or 'worker error'}. Skipping checkpoint.",
                            file=sys.stderr,
                            flush=True,
                        )
                    failed.append((ckpt, err_msg or "worker error"))
                    engine_dirty = True
                    break

                out_path = _save_split_result(
                    accelerator,
                    ckpt,
                    split,
                    raw_correct=raw_correct,
                    forced_correct=forced_correct,
                    total=total,
                    backend="vllm",
                    cfg=cfg,
                )
                written.append(out_path)
    finally:
        if llm is not None:
            _destroy_llm(llm)

    return written, failed


def _eval_group_hf(
    base_model_name: str,
    group_tasks: Sequence[Tuple[StudentCheckpoint, List[str]]],
    split_prompts: Dict[str, List[Dict[str, str]]],
    student_tokenizer,
    accelerator: Accelerator,
    cfg: StudentGSM8KEvalConfig,
) -> Tuple[List[Path], List[Tuple[StudentCheckpoint, str]]]:
    """Evaluate all checkpoints sharing a base model using Hugging Face + PeftModel, skipping failing ones."""
    student_spec = ModelSpec(
        name=base_model_name,
        dtype=cfg.student_dtype,
        pad_token=cfg.student_pad_token,
    )

    def _load_fresh_base():
        model = load_causal_lm(student_spec)
        _maybe_resize_embeddings(model, len(student_tokenizer))
        if hasattr(model, "generation_config"):
            model.generation_config.pad_token_id = student_tokenizer.pad_token_id
            model.generation_config.eos_token_id = student_tokenizer.eos_token_id
        model.eval()
        model.to(accelerator.device)
        return model

    base_model = _load_fresh_base()
    batch_size = max(1, cfg.batch_size)
    written: List[Path] = []
    failed: List[Tuple[StudentCheckpoint, str]] = []

    try:
        for ckpt, splits in group_tasks:
            student_model = None
            load_ok = True
            load_err = ""
            try:
                student_model = PeftModel.from_pretrained(
                    base_model, ckpt.lora_dir, local_files_only=True
                )
                if hasattr(student_model, "config"):
                    student_model.config.use_cache = True
                student_model.eval()
                student_model.to(accelerator.device)
            except Exception as exc:
                load_ok = False
                load_err = f"{type(exc).__name__}: {exc}"

            if not _all_ranks_ok(accelerator, load_ok):
                if accelerator.is_local_main_process:
                    print(
                        f"[Stage 6] ERROR: {ckpt.exp_dir.name}/{ckpt.run_dir.name} "
                        f"failed HF LoRA load: {load_err or 'worker error'}. Skipping checkpoint.",
                        file=sys.stderr,
                        flush=True,
                    )
                failed.append((ckpt, load_err or "worker error"))
                if student_model is not None:
                    try:
                        base_model = student_model.unload()
                    except Exception:
                        del student_model
                        del base_model
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        base_model = _load_fresh_base()
                    else:
                        del student_model
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                else:
                    del base_model
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    base_model = _load_fresh_base()
                continue

            try:
                for split in splits:
                    items = split_prompts[split]
                    local_items = items[
                        accelerator.process_index :: accelerator.num_processes
                    ]
                    sorted_items = sorted(
                        local_items, key=lambda row: len(row["prompt"]), reverse=True
                    )
                    chunks = _batch(sorted_items, batch_size)
                    iterator = (
                        tqdm(
                            chunks,
                            total=len(chunks),
                            desc=f"Stage 6 (HF): {ckpt.run_dir.name} [{split}]",
                        )
                        if accelerator.is_local_main_process
                        else chunks
                    )

                    split_ok = True
                    split_err = ""
                    raw_correct = 0
                    forced_correct = 0
                    total = len(local_items)

                    try:
                        gen_pairs: List[Tuple[Dict[str, str], str]] = []
                        gen_kwargs: dict[str, Any] = dict(
                            max_new_tokens=cfg.max_new_tokens,
                            do_sample=cfg.temperature > 0,
                            use_cache=True,
                            eos_token_id=student_tokenizer.eos_token_id,
                            pad_token_id=student_tokenizer.pad_token_id,
                        )
                        if cfg.temperature > 0:
                            gen_kwargs.update(temperature=cfg.temperature, top_p=cfg.top_p)
                        else:
                            gen_kwargs.update(temperature=None, top_p=None)

                        for chunk in iterator:
                            prompts = [row["prompt"] for row in chunk]
                            enc = student_tokenizer(
                                prompts,
                                padding=True,
                                return_tensors="pt",
                                add_special_tokens=False,
                            )
                            enc = {
                                k: v.to(accelerator.device, non_blocking=True)
                                for k, v in enc.items()
                            }
                            prompt_window = enc["input_ids"].shape[-1]
                            with torch.inference_mode():
                                outputs = student_model.generate(**enc, **gen_kwargs)
                            responses = student_tokenizer.batch_decode(
                                outputs[:, prompt_window:],
                                skip_special_tokens=True,
                                clean_up_tokenization_spaces=True,
                            )
                            for row, resp in zip(chunk, responses):
                                gen_pairs.append((row, resp))

                        total = len(gen_pairs)

                        if cfg.answer_forcing:
                            sorted_pairs = sorted(
                                gen_pairs,
                                key=lambda pair: len(pair[0]["prompt"]) + len(pair[1]),
                                reverse=True,
                            )
                            f_chunks = _batch(sorted_pairs, batch_size)
                            f_iter = (
                                tqdm(
                                    f_chunks,
                                    total=len(f_chunks),
                                    desc=f"Stage 6 (HF force): {ckpt.run_dir.name} [{split}]",
                                )
                                if accelerator.is_local_main_process
                                else f_chunks
                            )
                            for chunk in f_iter:
                                f_prompts = [
                                    row["prompt"] + resp + ANSWER_FORCE_STRING
                                    for row, resp in chunk
                                ]
                                enc = student_tokenizer(
                                    f_prompts,
                                    padding=True,
                                    return_tensors="pt",
                                    add_special_tokens=False,
                                )
                                enc = {
                                    k: v.to(accelerator.device, non_blocking=True)
                                    for k, v in enc.items()
                                }
                                with torch.inference_mode():
                                    outputs = student_model.generate(
                                        **enc,
                                        max_new_tokens=cfg.max_answer_tokens,
                                        do_sample=False,
                                        temperature=None,
                                        top_p=None,
                                        use_cache=True,
                                        eos_token_id=student_tokenizer.eos_token_id,
                                        pad_token_id=student_tokenizer.pad_token_id,
                                    )
                                forced_decoded = student_tokenizer.batch_decode(
                                    outputs, skip_special_tokens=False
                                )
                                for (row, resp), forced_txt in zip(chunk, forced_decoded):
                                    sol = row["solution"]
                                    if _is_correct(resp, sol):
                                        raw_correct += 1
                                    if _is_correct(forced_txt, sol):
                                        forced_correct += 1
                        else:
                            for row, resp in gen_pairs:
                                if _is_correct(resp, row["solution"]):
                                    raw_correct += 1
                    except Exception as exc:
                        split_ok = False
                        split_err = f"{type(exc).__name__}: {exc}"

                    if not _all_ranks_ok(accelerator, split_ok):
                        if accelerator.is_local_main_process:
                            print(
                                f"[Stage 6] ERROR: {ckpt.exp_dir.name}/{ckpt.run_dir.name} "
                                f"(split={split}) failed: {split_err or 'worker error'}. Skipping checkpoint.",
                                file=sys.stderr,
                                flush=True,
                            )
                        failed.append((ckpt, split_err or "worker error"))
                        break

                    out_path = _save_split_result(
                        accelerator,
                        ckpt,
                        split,
                        raw_correct=raw_correct,
                        forced_correct=forced_correct,
                        total=total,
                        backend="hf",
                        cfg=cfg,
                    )
                    written.append(out_path)
            finally:
                try:
                    base_model = student_model.unload()
                except Exception:
                    del student_model
                    del base_model
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    base_model = _load_fresh_base()
                else:
                    del student_model
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
    finally:
        del base_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return written, failed


def _parse_model_map(entries: Sequence[str] | None) -> dict[str, str]:
    """Parse ['tag=path', ...] CLI entries into a dictionary."""
    mapping: dict[str, str] = {}
    for entry in entries or ():
        if "=" not in entry:
            raise ValueError(f"Invalid --student-model-map entry '{entry}'; expected tag=path.")
        tag, path = entry.split("=", 1)
        mapping[tag.strip()] = path.strip()
    return mapping


def run_stage6(
    cfg: StudentGSM8KEvalConfig,
    *,
    student_tag: str | None = None,
    epochs: str | None = None,
    lr: str | None = None,
    method_filter: str | None = None,
    model_map: dict[str, str] | None = None,
    max_train_examples: int | None = None,
    max_test_examples: int | None = None,
    shard_index: int = 0,
    num_shards: int = 1,
    backend: str = "auto",
    vllm_tp_size: int = 1,
    vllm_gpu_memory_utilization: float = 0.85,
    vllm_max_model_len: int | None = 4096,
    vllm_enforce_eager: bool = True,
    vllm_chunk_size: int = 0,
) -> List[Path]:
    """Scan student checkpoints and evaluate pending ones on GSM8K splits."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"shard_index must be in [0, {num_shards - 1}], got {shard_index}")

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    accelerator = Accelerator()
    set_global_seed(cfg.seed)

    if vllm_tp_size == 1 and accelerator.num_processes == 1:
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    checkpoints = discover_student_checkpoints(
        exp_root=cfg.exp_root,
        exp_dir=cfg.exp_dir,
        exp_filter=cfg.exp_filter,
        student_tag=student_tag,
        epochs=epochs,
        lr=lr,
        method_filter=method_filter,
        model_map=model_map,
        models_dir=cfg.models_dir,
    )
    if not checkpoints:
        if accelerator.is_local_main_process:
            print("[Stage 6] No student checkpoints found matching filters.")
        return []

    pending_tasks: List[Tuple[StudentCheckpoint, List[str]]] = []
    for ckpt in checkpoints:
        splits_todo = _pending_splits(ckpt, cfg.splits, cfg.force)
        if splits_todo:
            pending_tasks.append((ckpt, splits_todo))
        elif accelerator.is_local_main_process:
            print(f"[Stage 6] Skipping {ckpt.exp_dir.name}/{ckpt.run_dir.name}: outputs present.")

    if num_shards > 1:
        total_pending = len(pending_tasks)
        pending_tasks = pending_tasks[shard_index::num_shards]
        if accelerator.is_local_main_process:
            print(
                f"[Stage 6] Shard {shard_index}/{num_shards}: assigned {len(pending_tasks)}/{total_pending} checkpoint(s).",
                flush=True,
            )

    if not pending_tasks:
        if accelerator.is_local_main_process:
            print("[Stage 6] All discovered checkpoints already evaluated.")
        return []

    needed_splits: set[str] = {s for _, splits_todo in pending_tasks for s in splits_todo}

    raw_splits: Dict[str, List[Tuple[str, str]]] = {}
    for split in sorted(needed_splits):
        limit = max_train_examples if split == "train" else max_test_examples
        raw_splits[split] = _load_gsm8k_split_rows(cfg.dataset_path, split, limit)
        if accelerator.is_local_main_process:
            print(f"[Stage 6] Loaded GSM8K split='{split}' ({len(raw_splits[split])} examples).", flush=True)

    prompt_tokenizer = None
    if cfg.teacher_model and cfg.teacher_model.strip():
        try:
            prompt_tokenizer = load_tokenizer(
                ModelSpec(name=cfg.teacher_model.strip()), padding_side="left"
            )
        except Exception as exc:
            if accelerator.is_local_main_process:
                print(
                    f"[Stage 6] Warning: could not load --teacher-model '{cfg.teacher_model}' "
                    f"for prompt formatting ({exc}); falling back to student tokenizer.",
                    flush=True,
                )

    grouped: Dict[Tuple[str, str], List[Tuple[StudentCheckpoint, List[str]]]] = defaultdict(list)
    for ckpt, splits_todo in pending_tasks:
        grouped[(ckpt.base_model, ckpt.student_tag)].append((ckpt, splits_todo))

    written_paths: List[Path] = []
    failed_ckpts: List[Tuple[StudentCheckpoint, str]] = []
    for (base_model, s_tag), group_tasks in grouped.items():
        student_tokenizer = load_tokenizer(
            ModelSpec(
                name=base_model,
                dtype=cfg.student_dtype,
                pad_token=cfg.student_pad_token,
            ),
            padding_side="left",
        )
        active_prompt_tok = prompt_tokenizer or student_tokenizer
        group_splits = sorted({s for _, sp in group_tasks for s in sp})
        split_prompts = {
            split: _build_split_prompts(raw_splits[split], active_prompt_tok)
            for split in group_splits
        }

        group_ckpts = [ckpt for ckpt, _ in group_tasks]
        active_backend = _resolve_backend(backend, base_model, student_tokenizer, group_ckpts)
        if accelerator.is_local_main_process:
            print(
                f"[Stage 6] Group base={base_model} (tag={s_tag}) | checkpoints={len(group_tasks)} "
                f"| backend={active_backend}",
                flush=True,
            )

        if active_backend == "vllm":
            group_written, group_failed = _eval_group_vllm(
                base_model,
                group_tasks,
                split_prompts,
                student_tokenizer,
                accelerator,
                cfg,
                vllm_tp_size=vllm_tp_size,
                vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
                vllm_max_model_len=vllm_max_model_len,
                vllm_enforce_eager=vllm_enforce_eager,
                vllm_chunk_size=vllm_chunk_size,
            )
        else:
            group_written, group_failed = _eval_group_hf(
                base_model,
                group_tasks,
                split_prompts,
                student_tokenizer,
                accelerator,
                cfg,
            )

        written_paths.extend(group_written)
        failed_ckpts.extend(group_failed)

    if failed_ckpts and accelerator.is_local_main_process:
        print(
            f"[Stage 6] Skipped {len(failed_ckpts)} checkpoint(s) due to errors:",
            file=sys.stderr,
            flush=True,
        )
        for ckpt, reason in failed_ckpts:
            print(
                f"  - {ckpt.exp_dir.name}/{ckpt.run_dir.name}: {reason}",
                file=sys.stderr,
                flush=True,
            )

    return written_paths


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for Stage 6."""
    parser = argparse.ArgumentParser(
        description="Stage 6 – evaluate final student checkpoints on GSM8K train/test."
    )
    parser.add_argument("--exp-root", type=Path, default=Path("experiments"))
    parser.add_argument("--exp-dir", type=Path, default=None)
    parser.add_argument(
        "--exp-filter",
        type=str,
        default="gsm8k",
        help="Substring filter on experiment directory names (empty string = all).",
    )
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "test"],
        choices=["train", "test"],
    )
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-test-examples", type=int, default=None)
    parser.add_argument("--teacher-model", type=str, default="")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--student-model-map",
        nargs="*",
        default=None,
        help="Optional overrides in tag=path format (e.g. llama-3.2-3b=models/Llama-3.2-3B).",
    )
    parser.add_argument("--student-tag", type=str, default=None)
    parser.add_argument("--epochs", type=str, default=None)
    parser.add_argument("--lr", type=str, default=None)
    parser.add_argument("--method-filter", type=str, default=None)
    parser.add_argument("--student-dtype", type=str, default="bfloat16")
    parser.add_argument("--student-pad-token", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-answer-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--answer-forcing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "vllm", "hf"],
        default="auto",
    )
    parser.add_argument("--vllm-tp-size", type=int, default=1)
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--vllm-max-model-len", type=int, default=4096)
    parser.add_argument("--vllm-chunk-size", type=int, default=0)
    parser.add_argument(
        "--vllm-enforce-eager",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for Stage 6."""
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = StudentGSM8KEvalConfig(
        exp_root=args.exp_root,
        exp_dir=args.exp_dir,
        exp_filter=args.exp_filter,
        dataset_path=args.dataset_path,
        splits=tuple(args.splits),
        teacher_model=args.teacher_model,
        models_dir=args.models_dir,
        student_dtype=args.student_dtype,
        student_pad_token=args.student_pad_token,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        max_answer_tokens=args.max_answer_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        answer_forcing=args.answer_forcing,
        force=args.force,
    )
    run_stage6(
        cfg,
        student_tag=args.student_tag,
        epochs=args.epochs,
        lr=args.lr,
        method_filter=args.method_filter,
        model_map=_parse_model_map(args.student_model_map),
        max_train_examples=args.max_train_examples,
        max_test_examples=args.max_test_examples,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        backend=args.backend,
        vllm_tp_size=args.vllm_tp_size,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        vllm_max_model_len=args.vllm_max_model_len,
        vllm_enforce_eager=args.vllm_enforce_eager,
        vllm_chunk_size=args.vllm_chunk_size,
    )


if __name__ == "__main__":
    main()
