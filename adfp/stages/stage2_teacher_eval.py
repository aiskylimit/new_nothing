"""Stage 2 – teacher evaluation (vLLM for GSM8K answer forcing, optimized HF/vLLM for OASST1 NLL)."""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from utils.offline import enable_offline_mode

enable_offline_mode()

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from math_verify import parse, verify
from tqdm.auto import tqdm
from transformers import AutoConfig

from config import ModelSpec, TeacherEvalConfig
from models.loader import load_causal_lm
from models.prompts import OASST1_SYSTEM_PROMPT, PromptBuilder
from utils.env import set_global_seed
from utils.io import read_jsonl_rows, write_json
from utils.tokenization import load_tokenizer

ANSWER_FORCE_STRING = "\n\n**Final Answer**\n\\[\\boxed{"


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
    dataset: str,
    model_name: str,
    tokenizer,
) -> str:
    """Resolve execution backend ('vllm' or 'hf')."""
    if requested_backend in ("hf", "auto"):
        return "hf"

    try:
        import vllm  # noqa: F401
    except ImportError:
        raise RuntimeError("--backend vllm requested, but vllm is not installed.")

    try:
        model_cfg = AutoConfig.from_pretrained(model_name, local_files_only=True)
        model_vocab = getattr(model_cfg, "vocab_size", None)
        if model_vocab is not None and len(tokenizer) > int(model_vocab):
            raise RuntimeError(
                f"Tokenizer vocab ({len(tokenizer)}) > model vocab ({model_vocab}). "
                "Save the resized model to disk first or use --backend hf."
            )
    except RuntimeError:
        raise
    except Exception:
        pass

    return "vllm"


def _create_vllm_engine(
    cfg: TeacherEvalConfig,
    accelerator: Accelerator,
    *,
    vllm_tp_size: int,
    vllm_gpu_memory_utilization: float,
    vllm_max_model_len: int | None,
    vllm_enforce_eager: bool = True,
):
    """Instantiate vLLM LLM safely under both plain Python (TP) and accelerate (DP)."""
    from vllm import LLM

    prev_cuda_visible = None
    tp_size = vllm_tp_size
    if accelerator.num_processes > 1:
        if vllm_tp_size != 1:
            raise ValueError(
                "Do not combine accelerate multi-process launch with --vllm-tp-size > 1. "
                "Use either `python stage2.py --vllm-tp-size N` (TP) or "
                "`accelerate launch --num_processes N stage2.py --vllm-tp-size 1` (DP)."
            )
        tp_size = 1
        prev_cuda_visible = _isolate_gpu_for_vllm_worker(accelerator.local_process_index)

    llm_kwargs = dict(
        model=cfg.teacher.name,
        dtype=cfg.teacher.dtype,
        tensor_parallel_size=tp_size,
        gpu_memory_utilization=vllm_gpu_memory_utilization,
        enforce_eager=vllm_enforce_eager,
        seed=cfg.seed,
        trust_remote_code=False,
    )
    if vllm_max_model_len is not None and vllm_max_model_len > 0:
        llm_kwargs["max_model_len"] = vllm_max_model_len

    try:
        return LLM(**llm_kwargs)
    finally:
        if accelerator.num_processes > 1:
            if prev_cuda_visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = prev_cuda_visible


def _split_think_prefix(response: str) -> tuple[str, str]:
    """Split a <think> prefix from a response string."""
    if response.startswith("<think>"):
        return "<think>", response[len("<think>") :]
    return "", response


def _build_nll_features(
    traces: List[Dict],
    tokenizer,
    max_length: int | None,
) -> List[Tuple[List[int], int]]:
    """Tokenize OASST1 traces into (input_ids, prompt_len) pairs."""
    builder = PromptBuilder(system_prompt=OASST1_SYSTEM_PROMPT)
    features: List[Tuple[List[int], int]] = []

    for row in traces:
        response = row.get("response") or ""
        if not response:
            continue
        think_prefix, response = _split_think_prefix(response)
        if not response:
            continue
        if "messages" in row:
            messages = row.get("messages") or []
            prompt_text = builder.build_from_messages(tokenizer, messages, add_system=True)
        else:
            prompt_text = row.get("prompt")
            if not prompt_text:
                continue
        if think_prefix:
            prompt_text = prompt_text + think_prefix

        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        response_ids = tokenizer(response, add_special_tokens=False)["input_ids"]
        input_ids = prompt_ids + response_ids
        if max_length is not None and max_length > 0:
            input_ids = input_ids[:max_length]
        prompt_len = min(len(prompt_ids), len(input_ids))
        # Need at least 1 shifted response token (index >= max(1, prompt_len))
        if len(input_ids) <= max(1, prompt_len):
            continue
        features.append((input_ids, prompt_len))

    return features


def _right_pad_nll_batch(
    chunk: Sequence[Tuple[List[int], int]],
    pad_token_id: int,
    device: torch.device,
) -> Tuple[torch.LongTensor, torch.LongTensor, torch.LongTensor]:
    """Fast right-padding for NLL (causal attention ignores right-pad; exact labels without pad collisions)."""
    batch_size = len(chunk)
    max_len = max(len(ids) for ids, _ in chunk)

    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    labels = torch.full((batch_size, max_len), -100, dtype=torch.long)

    for i, (ids, prompt_len) in enumerate(chunk):
        seq_len = len(ids)
        seq_t = torch.tensor(ids, dtype=torch.long)
        input_ids[i, :seq_len] = seq_t
        attention_mask[i, :seq_len] = 1
        labels[i, prompt_len:seq_len] = seq_t[prompt_len:]

    return (
        input_ids.to(device, non_blocking=True),
        attention_mask.to(device, non_blocking=True),
        labels.to(device, non_blocking=True),
    )


def _run_oasst1_nll_hf(
    cfg: TeacherEvalConfig,
    traces: List[Dict],
    tokenizer,
    accelerator: Accelerator,
    *,
    lm_head_chunk_size: int = 2048,
) -> Tuple[float, int, int]:
    """Compute exact OASST1 mean NLL with length sorting + masked chunked lm_head."""
    max_length = tokenizer.model_max_length
    if not isinstance(max_length, int) or max_length > 100000:
        max_length = None

    all_features = _build_nll_features(traces, tokenizer, max_length)
    # Sort descending by length before round-robin sharding -> minimal padding + balanced ranks
    all_features.sort(key=lambda item: len(item[0]), reverse=True)
    local_features = all_features[accelerator.process_index :: accelerator.num_processes]

    teacher = load_causal_lm(cfg.teacher)
    _maybe_resize_embeddings(teacher, len(tokenizer))
    teacher.eval()
    teacher.to(accelerator.device)

    pad_token_id = (
        int(tokenizer.pad_token_id)
        if tokenizer.pad_token_id is not None
        else int(tokenizer.eos_token_id or 0)
    )

    # Use masked lm_head fast path when architecture is standard (Qwen/Llama/Mistral)
    base_prefix = getattr(teacher, "base_model_prefix", "")
    base_model = getattr(teacher, base_prefix, None) if base_prefix else None
    lm_head = teacher.get_output_embeddings()
    use_masked_lm_head = (
        base_model is not None
        and lm_head is not None
        and getattr(teacher.config, "final_logit_softcapping", None) is None
    )

    batch_size = max(1, cfg.batch_size)
    iterator = _batch(local_features, batch_size)
    if accelerator.is_local_main_process:
        iterator = tqdm(
            iterator,
            total=(len(local_features) + batch_size - 1) // batch_size,
            desc="Stage 2 (HF): OASST1 NLL",
        )

    total_nll = 0.0
    total_tokens = 0
    total_examples = 0

    with torch.inference_mode():
        for chunk in iterator:
            input_ids, attention_mask, labels = _right_pad_nll_batch(
                chunk, pad_token_id, accelerator.device
            )
            shift_labels = labels[:, 1:]
            mask = shift_labels.ne(-100)
            n_valid = int(mask.sum().item())
            if n_valid == 0:
                continue

            if use_masked_lm_head:
                hidden = base_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    return_dict=True,
                ).last_hidden_state
                valid_hidden = hidden[:, :-1, :][mask]
                valid_targets = shift_labels[mask]

                batch_nll = 0.0
                for start in range(0, n_valid, lm_head_chunk_size):
                    end = min(start + lm_head_chunk_size, n_valid)
                    chunk_logits = lm_head(valid_hidden[start:end]).float()
                    batch_nll += float(
                        F.cross_entropy(
                            chunk_logits, valid_targets[start:end], reduction="sum"
                        ).item()
                    )
            else:
                logits = teacher(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    return_dict=True,
                ).logits
                valid_logits = logits[:, :-1, :][mask].float()
                valid_targets = shift_labels[mask]
                batch_nll = float(
                    F.cross_entropy(valid_logits, valid_targets, reduction="sum").item()
                )

            total_nll += batch_nll
            total_tokens += n_valid
            total_examples += len(chunk)

    return total_nll, total_tokens, total_examples


def _run_oasst1_nll_vllm(
    cfg: TeacherEvalConfig,
    traces: List[Dict],
    tokenizer,
    accelerator: Accelerator,
    *,
    vllm_tp_size: int,
    vllm_gpu_memory_utilization: float,
    vllm_max_model_len: int | None,
    vllm_enforce_eager: bool = True,
) -> Tuple[float, int, int]:
    """Compute OASST1 mean NLL using vLLM prompt_logprobs (in chunks to bound host RAM)."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    llm = _create_vllm_engine(
        cfg,
        accelerator,
        vllm_tp_size=vllm_tp_size,
        vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
        vllm_max_model_len=vllm_max_model_len,
        vllm_enforce_eager=vllm_enforce_eager,
    )

    max_length = tokenizer.model_max_length
    if not isinstance(max_length, int) or max_length > 100000:
        max_length = None
    if vllm_max_model_len is not None and vllm_max_model_len > 0:
        cap = max(2, vllm_max_model_len - 1)
        max_length = cap if max_length is None else min(max_length, cap)

    all_features = _build_nll_features(traces, tokenizer, max_length)
    local_features = all_features[accelerator.process_index :: accelerator.num_processes]

    sampling_params = SamplingParams(
        max_tokens=1,
        temperature=0.0,
        prompt_logprobs=1,
        seed=cfg.seed,
    )

    total_nll = 0.0
    total_tokens = 0
    total_examples = 0

    # Chunk submissions to avoid holding millions of Python Logprob objects in RAM at once
    chunk_size = max(256, cfg.batch_size)
    chunks = _batch(local_features, chunk_size)
    iterator = chunks
    if accelerator.is_local_main_process:
        iterator = tqdm(chunks, total=len(chunks), desc="Stage 2 (vLLM): OASST1 NLL")

    for chunk in iterator:
        vllm_inputs = [TokensPrompt(prompt_token_ids=ids) for ids, _ in chunk]
        outputs = llm.generate(vllm_inputs, sampling_params, use_tqdm=False)

        for (ids, prompt_len), req_out in zip(chunk, outputs):
            prompt_lps = req_out.prompt_logprobs
            if not prompt_lps:
                continue
            start_idx = max(1, prompt_len)
            seq_nll = 0.0
            seq_toks = 0
            for pos in range(start_idx, len(ids)):
                lp_dict = prompt_lps[pos]
                if not lp_dict:
                    continue
                tok_id = ids[pos]
                entry = lp_dict.get(tok_id)
                if entry is None:
                    continue
                lp_val = entry.logprob if hasattr(entry, "logprob") else float(entry)
                seq_nll -= float(lp_val)
                seq_toks += 1
            if seq_toks > 0:
                total_nll += seq_nll
                total_tokens += seq_toks
                total_examples += 1

    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return total_nll, total_tokens, total_examples


def _run_gsm8k_vllm(
    cfg: TeacherEvalConfig,
    local_traces: List[Dict],
    tokenizer,
    accelerator: Accelerator,
    *,
    vllm_tp_size: int,
    vllm_gpu_memory_utilization: float,
    vllm_max_model_len: int | None,
    vllm_enforce_eager: bool = True,
    vllm_chunk_size: int = 256,
) -> Tuple[int, int, int]:
    """Run GSM8K answer forcing using vLLM greedy generation."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    llm = _create_vllm_engine(
        cfg,
        accelerator,
        vllm_tp_size=vllm_tp_size,
        vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
        vllm_max_model_len=vllm_max_model_len,
        vllm_enforce_eager=vllm_enforce_eager,
    )

    vllm_inputs = []
    prompt_ids_list: List[List[int]] = []
    solutions: List[str] = []
    raw_predictions: List[str] = []

    for trace_row in local_traces:
        prompt = trace_row["prompt"]
        response = trace_row["response"]
        full_prompt = prompt + response + ANSWER_FORCE_STRING
        prompt_ids = tokenizer.encode(full_prompt, add_special_tokens=False)
        vllm_inputs.append(TokensPrompt(prompt_token_ids=prompt_ids))
        prompt_ids_list.append(prompt_ids)
        solutions.append(trace_row.get("solution"))
        raw_predictions.append(response)

    sp_kwargs = dict(
        max_tokens=cfg.max_answer_tokens,
        temperature=0.0,
        top_p=1.0,
        seed=cfg.seed,
    )
    if tokenizer.eos_token_id is not None:
        sp_kwargs["stop_token_ids"] = [int(tokenizer.eos_token_id)]

    sampling_params = SamplingParams(**sp_kwargs)
    if vllm_chunk_size <= 0 or vllm_chunk_size >= len(vllm_inputs):
        outputs = llm.generate(
            vllm_inputs,
            sampling_params,
            use_tqdm=accelerator.is_local_main_process,
        )
    else:
        chunks = _batch(vllm_inputs, vllm_chunk_size)
        iterator = (
            tqdm(chunks, total=len(chunks), desc="Stage 2 (vLLM): GSM8K eval")
            if accelerator.is_local_main_process
            else chunks
        )
        outputs = []
        for chunk in iterator:
            outputs.extend(llm.generate(chunk, sampling_params, use_tqdm=False))

    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    raw_correct = 0
    forced_correct = 0
    total = 0

    for prompt_ids, raw_pred, req_out, solution in zip(
        prompt_ids_list, raw_predictions, outputs, solutions
    ):
        if not solution:
            continue
        gen_ids = list(req_out.outputs[0].token_ids) if req_out.outputs else []
        forced_text = tokenizer.decode(
            prompt_ids + gen_ids, skip_special_tokens=False
        )
        total += 1
        if _is_correct(raw_pred, solution):
            raw_correct += 1
        if _is_correct(forced_text, solution):
            forced_correct += 1

    return raw_correct, forced_correct, total


def _run_gsm8k_hf(
    cfg: TeacherEvalConfig,
    local_traces: List[Dict],
    tokenizer,
    accelerator: Accelerator,
) -> Tuple[int, int, int]:
    """Run GSM8K answer forcing using optimized HF generate() (fallback)."""
    teacher = load_causal_lm(cfg.teacher)
    _maybe_resize_embeddings(teacher, len(tokenizer))
    teacher.eval()
    teacher.to(accelerator.device)

    # Sort descending by prompt+response length to reduce left-padding waste
    sorted_traces = sorted(
        local_traces,
        key=lambda row: len(row["prompt"]) + len(row["response"]),
        reverse=True,
    )

    raw_correct = 0
    forced_correct = 0
    total = 0

    batch_size = max(1, cfg.batch_size)
    iterator = _batch(sorted_traces, batch_size)
    if accelerator.is_local_main_process:
        iterator = tqdm(
            iterator,
            total=(len(sorted_traces) + batch_size - 1) // batch_size,
            desc="Stage 2 (HF): teacher eval",
        )

    for chunk in iterator:
        prompts: List[str] = []
        solutions: List[str] = []
        raw_predictions: List[str] = []
        for trace_row in chunk:
            prompt = trace_row["prompt"]
            response = trace_row["response"]
            prompts.append(prompt + response + ANSWER_FORCE_STRING)
            solutions.append(trace_row.get("solution"))
            raw_predictions.append(response)

        inputs = tokenizer(
            prompts,
            padding=True,
            return_tensors="pt",
            add_special_tokens=False,
        )
        inputs = {k: v.to(accelerator.device, non_blocking=True) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = teacher.generate(
                **inputs,
                max_new_tokens=cfg.max_answer_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                use_cache=True,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=False)
        for raw_pred, forced_text, solution in zip(raw_predictions, decoded, solutions):
            if not solution:
                continue
            total += 1
            if _is_correct(raw_pred, solution):
                raw_correct += 1
            if _is_correct(forced_text, solution):
                forced_correct += 1

    return raw_correct, forced_correct, total


def run_stage2(
    cfg: TeacherEvalConfig,
    *,
    backend: str = "auto",
    vllm_tp_size: int = 1,
    vllm_gpu_memory_utilization: float = 0.90,
    vllm_max_model_len: int | None = 4096,
    vllm_enforce_eager: bool = True,
    vllm_chunk_size: int = 256,
    lm_head_chunk_size: int = 2048,
) -> Path:
    """Run Stage 2 teacher evaluation for GSM8K or OASST1."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    accelerator = Accelerator()
    set_global_seed(cfg.seed)

    traces = read_jsonl_rows(cfg.traces_jsonl)
    if not traces:
        raise RuntimeError("Trace file is empty")

    padding_side = "right" if cfg.dataset == "oasst1" else "left"
    tokenizer = load_tokenizer(cfg.teacher, padding_side=padding_side)
    active_backend = _resolve_backend(backend, cfg.dataset, cfg.teacher.name, tokenizer)
    if accelerator.is_local_main_process:
        print(f"[Stage 2] dataset={cfg.dataset} | backend={active_backend}")

    if cfg.dataset == "oasst1":
        if active_backend == "vllm":
            total_nll, total_tokens, total_examples = _run_oasst1_nll_vllm(
                cfg,
                traces,
                tokenizer,
                accelerator,
                vllm_tp_size=vllm_tp_size,
                vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
                vllm_max_model_len=vllm_max_model_len,
                vllm_enforce_eager=vllm_enforce_eager,
            )
        else:
            total_nll, total_tokens, total_examples = _run_oasst1_nll_hf(
                cfg,
                traces,
                tokenizer,
                accelerator,
                lm_head_chunk_size=lm_head_chunk_size,
            )

        counts = torch.tensor(
            [total_nll, float(total_tokens), float(total_examples)],
            dtype=torch.float64,
            device=accelerator.device,
        )
        reduced = accelerator.reduce(counts, reduction="sum")
        if accelerator.is_main_process:
            total_nll_val, token_count, example_count = reduced.tolist()
            mean_nll = float(total_nll_val / token_count) if token_count > 0 else None
            payload = {
                "num_examples": int(example_count),
                "num_tokens": int(token_count),
                "total_nll": float(total_nll_val),
                "mean_nll": mean_nll,
            }
            write_json(cfg.output_path, payload)
        accelerator.wait_for_everyone()
        return cfg.output_path

    # GSM8K answer forcing
    missing = sum(1 for row in traces if not row.get("solution"))
    if missing > 0:
        raise RuntimeError(
            f"{missing} trace rows are missing solutions; regenerate Stage 1 traces."
        )

    # Sort descending before round-robin sharding to balance GPU load across ranks
    sorted_traces = sorted(
        traces,
        key=lambda row: len(row["prompt"]) + len(row["response"]),
        reverse=True,
    )
    local_traces = sorted_traces[accelerator.process_index :: accelerator.num_processes]

    if active_backend == "vllm":
        raw_correct, forced_correct, total = _run_gsm8k_vllm(
            cfg,
            local_traces,
            tokenizer,
            accelerator,
            vllm_tp_size=vllm_tp_size,
            vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
            vllm_max_model_len=vllm_max_model_len,
            vllm_enforce_eager=vllm_enforce_eager,
            vllm_chunk_size=vllm_chunk_size,
        )
    else:
        raw_correct, forced_correct, total = _run_gsm8k_hf(
            cfg,
            local_traces,
            tokenizer,
            accelerator,
        )

    counts = torch.tensor(
        [float(raw_correct), float(forced_correct), float(total)],
        dtype=torch.float64,
        device=accelerator.device,
    )
    reduced = accelerator.reduce(counts, reduction="sum")
    if accelerator.is_main_process:
        raw, forced, denom = reduced.tolist()
        if denom == 0:
            raise RuntimeError("No evaluable references found")
        payload = {
            "num_examples": int(denom),
            "raw_correct": int(raw),
            "answer_forced_correct": int(forced),
            "raw_accuracy": float(raw / denom),
            "answer_forced_accuracy": float(forced / denom),
        }
        write_json(cfg.output_path, payload)
    accelerator.wait_for_everyone()
    return cfg.output_path


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for Stage 2."""
    parser = argparse.ArgumentParser(description="Stage 2 – teacher evaluation")
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--teacher-model", type=str, required=True)
    parser.add_argument("--teacher-dtype", type=str, default="bfloat16")
    parser.add_argument("--teacher-pad-token", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-answer-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=str, default="gsm8k")
    # Backend & optimization options
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "vllm", "hf"],
        default="auto",
        help="auto defaults to HF for both gsm8k and oasst1; pass --backend vllm to use vLLM explicitly.",
    )
    parser.add_argument("--vllm-tp-size", type=int, default=1)
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--vllm-max-model-len", type=int, default=4096)
    parser.add_argument(
        "--vllm-chunk-size",
        type=int,
        default=256,
        help="Number of prompts passed per vLLM llm.generate() call.",
    )
    parser.add_argument(
        "--vllm-enforce-eager",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable CUDA graph capture in vLLM to prevent EngineCore stalls.",
    )
    parser.add_argument(
        "--nll-lm-head-chunk-size",
        type=int,
        default=2048,
        help="Token chunk size for masked lm_head cross-entropy in HF OASST1 NLL.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for Stage 2."""
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = TeacherEvalConfig(
        dataset=args.dataset,
        teacher=ModelSpec(
            name=args.teacher_model,
            dtype=args.teacher_dtype,
            pad_token=args.teacher_pad_token,
        ),
        traces_jsonl=args.traces,
        output_path=args.output,
        batch_size=args.batch_size,
        max_answer_tokens=args.max_answer_tokens,
        seed=args.seed,
    )
    run_stage2(
        cfg,
        backend=args.backend,
        vllm_tp_size=args.vllm_tp_size,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        vllm_max_model_len=args.vllm_max_model_len,
        vllm_enforce_eager=args.vllm_enforce_eager,
        vllm_chunk_size=args.vllm_chunk_size,
        lm_head_chunk_size=args.nll_lm_head_chunk_size,
    )


if __name__ == "__main__":
    main()