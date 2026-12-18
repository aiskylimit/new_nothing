"""Stage 1 – teacher trace generation (vLLM for control/radioactive/keo_adfp, optimized HF for ADS)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
from pathlib import Path
from typing import Iterable, List

from utils.offline import enable_offline_mode

enable_offline_mode()

import torch
from accelerate import Accelerator
from tqdm.auto import tqdm
from transformers import AutoConfig, LogitsProcessorList, RepetitionPenaltyLogitsProcessor

from config import GenerationConfig, ModelSpec
from data.gsm8k import GSM8KProvider
from data.oasst1 import OASST1Provider
from hashing import BigramHash, HashConfig, load_hash_config
from models.keo_operator import KEOADFPProcessor, KEOOperator, TeacherGeometry
from models.loader import load_causal_lm
from models.logits import (
    ADSLogitsProcessor,
    LoRAADSLogitsProcessor,
    RadioactiveLogitsProcessor,
)
from models.prompts import OASST1_SYSTEM_PROMPT, PromptBuilder
from models.vllm_keo import (
    detect_keo_vllm_mode,
    ensure_teacher_geometry_file_offline,
    make_v0_keo_logits_processor,
)
from utils.env import set_global_seed
from utils.io import write_json
from utils.tokenization import load_tokenizer


DATASET_PROVIDERS = {
    "gsm8k": GSM8KProvider,
    "oasst1": OASST1Provider,
}

_GSM8K_NUM_PATTERN = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")


def _get_provider(name: str, data_path: Path | None = None):
    """Return a dataset provider by name."""
    if name not in DATASET_PROVIDERS:
        raise ValueError(f"Unsupported dataset: {name}")
    return DATASET_PROVIDERS[name](data_path=data_path)


def _batched(seq: List, batch_size: int) -> Iterable[List]:
    """Yield list slices of length batch_size."""
    for start in range(0, len(seq), batch_size):
        yield seq[start : start + batch_size]


def _prepare_prompt(
    builder: PromptBuilder,
    tokenizer,
    example,
    *,
    add_system: bool,
) -> tuple[str, dict]:
    """Render a prompt and extract trace metadata from a dataset example."""
    if getattr(example, "messages", None):
        rendered = builder.build_from_messages(
            tokenizer, example.messages, add_system=add_system
        )
        return rendered, {"messages": example.messages}
    if example.prompt is None:
        raise ValueError("Dataset example missing prompt/messages")
    rendered = builder.build(tokenizer, example.prompt)
    return rendered, {"prompt": rendered}


def _needs_think_prefix(model_name: str) -> bool:
    """Return True if the model expects a <think> prefix."""
    lowered = model_name.lower()
    return "r1" in lowered and "qwen" in lowered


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


def _maybe_resize_embeddings(model, target_vocab_size: int) -> None:
    """Resize model token embeddings only if size actually differs."""
    emb = model.get_input_embeddings()
    if emb is None or emb.weight.shape[0] != target_vocab_size:
        model.resize_token_embeddings(target_vocab_size)


def _build_output_row(
    cfg: GenerationConfig,
    global_idx: int,
    example,
    response_text: str,
    trace_payload: dict,
    *,
    add_think_prefix: bool,
) -> dict:
    """Format a single generated example into the output trace dict."""
    solution_val = None
    if cfg.dataset == "gsm8k":
        if example.solution is None:
            raise ValueError("GSM8K example missing solution text")
        solution_val = _extract_gsm8k_solution(example.solution)
    elif example.solution is not None:
        solution_val = example.solution

    response_value = response_text.strip()
    if add_think_prefix:
        response_value = "<think>" + response_value

    row = {
        "index": int(global_idx),
        "response": response_value,
        "solution": solution_val,
    }
    row.update(trace_payload)
    return row


def _resolve_backend(
    requested_backend: str,
    cfg: GenerationConfig,
    teacher_tokenizer,
) -> str:
    """Decide whether to use 'vllm' or 'hf'."""
    if requested_backend == "hf":
        return "hf"

    if cfg.method in ("ads", "lora_ads"):
        if requested_backend == "vllm":
            raise ValueError(
                f"{cfg.method.upper()} requires proxy-model per-step KV cache and is only supported on --backend hf (or auto)."
            )
        return "hf"

    try:
        import vllm  # noqa: F401
    except ImportError:
        if requested_backend == "vllm":
            raise RuntimeError("--backend vllm requested, but vllm is not installed.")
        return "hf"

    try:
        model_cfg = AutoConfig.from_pretrained(cfg.teacher.name, local_files_only=True)
        model_vocab = getattr(model_cfg, "vocab_size", None)
        if model_vocab is not None and len(teacher_tokenizer) > int(model_vocab):
            if requested_backend == "vllm":
                raise RuntimeError(
                    f"Tokenizer vocab ({len(teacher_tokenizer)}) > model vocab ({model_vocab}). "
                    "Save the resized model to disk first or use --backend hf."
                )
            return "hf"
    except Exception:
        pass

    return "vllm"


def _isolate_gpu_for_vllm_worker(local_rank: int) -> str | None:
    """Restrict CUDA_VISIBLE_DEVICES to the single GPU of local_rank for child vLLM workers."""
    prev = os.environ.get("CUDA_VISIBLE_DEVICES")
    if prev:
        gpus = [g.strip() for g in prev.split(",") if g.strip()]
        target = gpus[local_rank] if local_rank < len(gpus) else str(local_rank)
    else:
        target = str(local_rank)
    os.environ["CUDA_VISIBLE_DEVICES"] = target
    return prev


def _ensure_project_root_in_pythonpath() -> None:
    """Ensure spawned vLLM worker processes can import `models.vllm_logits` / `models.vllm_keo`."""
    project_root = str(Path(__file__).resolve().parent.parent)
    existing = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if project_root not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([project_root, *parts])


def _resolve_keo_runtime_params(
    cfg: GenerationConfig,
    hash_cfg: HashConfig,
    teacher_tokenizer,
    accelerator: Accelerator,
) -> dict:
    """Validate KEO checkpoint and materialize static TeacherGeometry once across ranks."""
    if cfg.keo_ckpt is None or not Path(cfg.keo_ckpt).is_file():
        raise FileNotFoundError(
            f"--keo-ckpt must point to a valid KEO checkpoint (got: {cfg.keo_ckpt})"
        )
    ckpt_path = Path(cfg.keo_ckpt).resolve()
    ckpt_blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    k_val = int(cfg.keo_topk if cfg.keo_topk is not None else ckpt_blob.get("k_train", 64))
    delta_scale = float(cfg.delta if cfg.delta is not None else 1.0)

    geom_target = (
        Path(cfg.keo_geom_path)
        if cfg.keo_geom_path is not None
        else ckpt_path.parent / "teacher_geom.pt"
    )
    if accelerator.is_local_main_process:
        ensure_teacher_geometry_file_offline(cfg.teacher.name, geom_target)
    accelerator.wait_for_everyone()

    # Khớp 100% với Stage 4: luôn loại trừ all_special_ids của Teacher tokenizer
    excluded_ids = sorted(
        {int(i) for i in (getattr(teacher_tokenizer, "all_special_ids", None) or [])}
    )
    return {
        "keo_ckpt": str(ckpt_path),
        "geom_path": str(geom_target.resolve()),
        "k": k_val,
        "delta_scale": delta_scale,
        "hash_seed": int(hash_cfg.seed),
        "gamma": float(hash_cfg.gamma),
        "top_k_fluency_guard": bool(cfg.keo_fluency_guard),
        "excluded_token_ids": excluded_ids,
    }


def _generate_with_vllm(
    cfg: GenerationConfig,
    hash_cfg: HashConfig,
    teacher_tokenizer,
    local_examples: List[tuple],
    accelerator: Accelerator,
    *,
    add_think_prefix: bool,
    vllm_tp_size: int,
    vllm_gpu_memory_utilization: float,
    vllm_max_model_len: int | None,
    vllm_enforce_eager: bool = True,
    vllm_chunk_size: int = 0,
) -> List[dict]:
    """Run generation for control / radioactive / keo_adfp using vLLM."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    from models.vllm_logits import (
        detect_vllm_logits_processor_mode,
        make_v0_radioactive_logits_processor,
    )

    if cfg.method == "radioactive" and cfg.delta is None:
        raise ValueError("delta must be specified for radioactive watermarking")

    _ensure_project_root_in_pythonpath()

    lp_mode = detect_vllm_logits_processor_mode()
    if cfg.method == "radioactive" and lp_mode == "none":
        raise RuntimeError(
            "Installed vLLM does not expose a recognized custom LogitsProcessor API. "
            "Re-run with --backend hf."
        )

    keo_cfg = None
    keo_lp_mode = "none"
    if cfg.method == "keo_adfp":
        keo_lp_mode = detect_keo_vllm_mode()
        if keo_lp_mode == "none":
            raise RuntimeError(
                "Installed vLLM does not expose a recognized LogitsProcessor API for KEO-ADFP. "
                "Re-run with --backend hf."
            )
        keo_cfg = _resolve_keo_runtime_params(cfg, hash_cfg, teacher_tokenizer, accelerator)

    # Under accelerate multi-process DP, each rank gets 1 isolated GPU with tp=1.
    prev_cuda_visible = None
    prev_v1_mp = None
    prev_keo_env = None
    tp_size = vllm_tp_size
    if accelerator.num_processes > 1:
        if vllm_tp_size != 1:
            raise ValueError(
                "Do not combine accelerate multi-process launch with --vllm-tp-size > 1. "
                "Either launch with `python stages/stage1_generate.py --vllm-tp-size N` (TP) or "
                "`accelerate launch --num_processes N stages/stage1_generate.py --vllm-tp-size 1` (DP)."
            )
        tp_size = 1
        prev_cuda_visible = _isolate_gpu_for_vllm_worker(accelerator.local_process_index)
        prev_v1_mp = os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING")
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"

    if keo_cfg is not None:
        prev_keo_env = os.environ.get("KEO_ADFP_VLLM_CONFIG")
        os.environ["KEO_ADFP_VLLM_CONFIG"] = json.dumps(keo_cfg)

    llm_kwargs = dict(
        model=cfg.teacher.name,
        dtype=cfg.teacher.dtype,
        tensor_parallel_size=tp_size,
        gpu_memory_utilization=vllm_gpu_memory_utilization,
        enforce_eager=vllm_enforce_eager,
        enable_prefix_caching=False,
        seed=cfg.seed,
        trust_remote_code=False,
    )
    if vllm_max_model_len is not None and vllm_max_model_len > 0:
        llm_kwargs["max_model_len"] = vllm_max_model_len

    try:
        import inspect
        from vllm.engine.arg_utils import EngineArgs

        if "async_scheduling" in inspect.signature(EngineArgs.__init__).parameters:
            llm_kwargs["async_scheduling"] = False
    except Exception:
        pass

    if cfg.method == "radioactive":
        if lp_mode == "v2":
            llm_kwargs["logits_processors"] = [
                "models.vllm_logits:VLLMRadioactiveLogitsProcessorV2"
            ]
        elif lp_mode == "v1":
            llm_kwargs["logits_processors"] = [
                "models.vllm_logits:VLLMRadioactiveLogitsProcessorV1"
            ]
    elif cfg.method == "keo_adfp":
        if keo_lp_mode == "logits_context":
            llm_kwargs["logits_processors"] = [
                "models.vllm_keo:VLLMKEOLogitsProcessorContext"
            ]
        elif keo_lp_mode == "batch_update":
            llm_kwargs["logits_processors"] = [
                "models.vllm_keo:VLLMKEOLogitsProcessorBatchUpdate"
            ]

    try:
        llm = LLM(**llm_kwargs)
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
        if keo_cfg is not None:
            if prev_keo_env is None:
                os.environ.pop("KEO_ADFP_VLLM_CONFIG", None)
            else:
                os.environ["KEO_ADFP_VLLM_CONFIG"] = prev_keo_env

    # Tokenize locally with add_special_tokens=False to match HF prompt exactness.
    vllm_inputs = []
    max_prompt_tokens = 0
    for _, _, full_prompt, _ in local_examples:
        prompt_ids = teacher_tokenizer.encode(full_prompt, add_special_tokens=False)
        if len(prompt_ids) > max_prompt_tokens:
            max_prompt_tokens = len(prompt_ids)
        vllm_inputs.append(TokensPrompt(prompt_token_ids=prompt_ids))

    sp_kwargs = dict(
        max_tokens=cfg.max_new_tokens,
        temperature=cfg.temperature if cfg.temperature > 0 else 0.0,
        top_p=cfg.top_p if cfg.temperature > 0 else 1.0,
        repetition_penalty=cfg.repetition_penalty,
        seed=cfg.seed,
    )
    if teacher_tokenizer.eos_token_id is not None:
        sp_kwargs["stop_token_ids"] = [int(teacher_tokenizer.eos_token_id)]

    if cfg.method == "radioactive":
        excluded_ids = sorted(
            {int(i) for i in (getattr(teacher_tokenizer, "all_special_ids", None) or [])}
        )
        if lp_mode in ("v2", "v1"):
            sp_kwargs["extra_args"] = {
                "radioactive_enabled": True,
                "radioactive_delta": float(cfg.delta),
                "radioactive_seed": int(hash_cfg.seed),
                "radioactive_gamma": float(hash_cfg.gamma),
                "radioactive_vocab_size": int(len(teacher_tokenizer)),
                "radioactive_excluded": excluded_ids,
                "radioactive_eos_token_id": None,
            }
        else:
            hash_fn = BigramHash(
                hash_cfg,
                vocab_size=len(teacher_tokenizer),
                excluded_token_ids=excluded_ids,
            )
            sp_kwargs["logits_processors"] = [
                make_v0_radioactive_logits_processor(hash_fn, float(cfg.delta))
            ]
    elif cfg.method == "keo_adfp" and keo_cfg is not None:
        if keo_lp_mode in ("logits_context", "batch_update"):
            sp_kwargs["extra_args"] = {
                "keo_enabled": True,
                "keo_ckpt": keo_cfg["keo_ckpt"],
                "keo_geom_path": keo_cfg["geom_path"],
                "keo_delta_scale": float(keo_cfg["delta_scale"]),
                "keo_seed": int(keo_cfg["hash_seed"]),
                "keo_gamma": float(keo_cfg["gamma"]),
                "keo_k": int(keo_cfg["k"]),
                "keo_fluency_guard": bool(keo_cfg["top_k_fluency_guard"]),
                "keo_excluded": keo_cfg["excluded_token_ids"],
            }
        else:
            sp_kwargs["logits_processors"] = [
                make_v0_keo_logits_processor(
                    keo_cfg["keo_ckpt"],
                    keo_cfg["geom_path"],
                    hash_seed=int(keo_cfg["hash_seed"]),
                    gamma=float(keo_cfg["gamma"]),
                    k=int(keo_cfg["k"]),
                    delta_scale=float(keo_cfg["delta_scale"]),
                    fluency_guard=bool(keo_cfg["top_k_fluency_guard"]),
                    excluded_token_ids=keo_cfg["excluded_token_ids"],
                )
            ]

    sampling_params = SamplingParams(**sp_kwargs)
    use_single_batch = vllm_chunk_size <= 0 or vllm_chunk_size >= len(vllm_inputs)
    if accelerator.is_local_main_process:
        chunk_desc = "all" if use_single_batch else str(vllm_chunk_size)
        extra_msg = (
            f" keo_mode={keo_lp_mode} k={keo_cfg['k']} delta={keo_cfg['delta_scale']}"
            if keo_cfg is not None
            else ""
        )
        print(
            f"[Stage 1 vLLM] num_prompts={len(vllm_inputs)} "
            f"max_prompt_tokens={max_prompt_tokens} "
            f"chunk_size={chunk_desc}{extra_msg} "
            f"async_scheduling={llm_kwargs.get('async_scheduling', 'default')} "
            f"enable_prefix_caching={llm_kwargs.get('enable_prefix_caching')}",
            flush=True,
        )

    if use_single_batch:
        outputs = llm.generate(
            vllm_inputs,
            sampling_params,
            use_tqdm=accelerator.is_local_main_process,
        )
    else:
        chunk_size = vllm_chunk_size
        total_chunks = (len(vllm_inputs) + chunk_size - 1) // chunk_size
        iterator = _batched(vllm_inputs, chunk_size)
        if accelerator.is_local_main_process:
            iterator = tqdm(
                iterator,
                total=total_chunks,
                desc=f"Stage 1 (vLLM / {cfg.method}): teacher generation",
            )
        outputs = []
        for chunk in iterator:
            outputs.extend(llm.generate(chunk, sampling_params, use_tqdm=False))

    rows: List[dict] = []
    for (global_idx, example, _, trace_payload), req_out in zip(local_examples, outputs):
        gen_ids = req_out.outputs[0].token_ids if req_out.outputs else []
        response_text = teacher_tokenizer.decode(
            gen_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        rows.append(
            _build_output_row(
                cfg,
                global_idx,
                example,
                response_text,
                trace_payload,
                add_think_prefix=add_think_prefix,
            )
        )

    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


def _generate_with_hf(
    cfg: GenerationConfig,
    hash_cfg: HashConfig,
    teacher_tokenizer,
    local_examples: List[tuple],
    accelerator: Accelerator,
    *,
    add_think_prefix: bool,
) -> List[dict]:
    """Run generation using optimized Hugging Face generate()."""
    teacher_model = load_causal_lm(cfg.teacher)
    _maybe_resize_embeddings(teacher_model, len(teacher_tokenizer))
    if hasattr(teacher_model, "generation_config"):
        teacher_model.generation_config.pad_token_id = teacher_tokenizer.pad_token_id
        teacher_model.generation_config.eos_token_id = teacher_tokenizer.eos_token_id
    teacher_model.eval()
    teacher_model.to(accelerator.device)

    proxy_model = None
    if cfg.method in ("ads", "lora_ads"):
        if not cfg.proxy.name or not cfg.proxy.name.strip():
            raise ValueError(f"--proxy-model must be specified for {cfg.method.upper()} watermarking")
        proxy_tokenizer = load_tokenizer(cfg.proxy, padding_side="left")
        proxy_model = load_causal_lm(cfg.proxy)
        _maybe_resize_embeddings(proxy_model, len(proxy_tokenizer))
        proxy_model.eval()
        proxy_model.to(accelerator.device)

    hash_fn = BigramHash(
        hash_cfg,
        vocab_size=len(teacher_tokenizer),
        excluded_token_ids=getattr(teacher_tokenizer, "all_special_ids", None),
    )

    logits_processor = None
    if cfg.method == "radioactive":
        if cfg.delta is None:
            raise ValueError("delta must be specified for radioactive watermarking")
        logits_processor = RadioactiveLogitsProcessor(hash_fn, cfg.delta)
    elif cfg.method == "keo_adfp":
        if cfg.keo_ckpt is None or not Path(cfg.keo_ckpt).is_file():
            raise FileNotFoundError(
                f"--keo-ckpt must point to a valid KEO checkpoint (got: {cfg.keo_ckpt})"
            )
        operator, ckpt_blob = KEOOperator.from_checkpoint(
            str(cfg.keo_ckpt), device=accelerator.device
        )
        geometry = TeacherGeometry.extract_from_model(
            teacher_model, unit_dtype=torch.bfloat16, device=accelerator.device
        )
        k_val = int(
            cfg.keo_topk if cfg.keo_topk is not None else ckpt_blob.get("k_train", 64)
        )
        delta_scale = float(cfg.delta if cfg.delta is not None else 1.0)
        logits_processor = KEOADFPProcessor(
            operator=operator,
            geometry=geometry,
            bigram_hash=hash_fn,
            k=k_val,
            delta_scale=delta_scale,
            top_k_fluency_guard=bool(cfg.keo_fluency_guard),
        )
    elif cfg.method == "ads":
        if cfg.lam is None:
            raise ValueError("lambda must be specified for ADS watermarking")
        if proxy_model is None:
            raise RuntimeError("ADS method requires a proxy model")
        logits_processor = ADSLogitsProcessor(
            hash_fn,
            cfg.lam,
            proxy_model=proxy_model,
            pad_token_id=teacher_tokenizer.pad_token_id,
            eos_token_id=teacher_tokenizer.eos_token_id,
        )
    elif cfg.method == "lora_ads":
        if cfg.lam is None:
            raise ValueError("lambda must be specified for LoRA-ADS watermarking")
        if proxy_model is None:
            raise RuntimeError("LoRA-ADS method requires a proxy model")
        unembed_model = (
            teacher_model if cfg.lora_ads_weight_source == "teacher" else proxy_model
        )
        unembed_emb = unembed_model.get_output_embeddings()
        if unembed_emb is None:
            raise RuntimeError("Selected weight source model has no output embeddings.")
        logits_processor = LoRAADSLogitsProcessor(
            hash_fn,
            cfg.lam,
            proxy_model=proxy_model,
            unembed_weight=unembed_emb.weight,
            pad_token_id=teacher_tokenizer.pad_token_id,
            eos_token_id=teacher_tokenizer.eos_token_id,
            topk=cfg.lora_ads_topk,
            alpha=cfg.lora_ads_alpha,
            normalize=cfg.lora_ads_normalize,
            topk_mode=cfg.lora_ads_topk_mode,
        )
    elif cfg.method != "control":
        raise ValueError(f"Unsupported method: {cfg.method}")

    if cfg.method == "keo_adfp" and logits_processor is not None:
        # KEOADFPProcessor kỳ vọng logit thô của Teacher; nếu có repetition_penalty != 1.0,
        # chèn RepetitionPenaltyLogitsProcessor chạy SAU KEO thay vì để generate() chạy trước.
        lp_items = [logits_processor]
        rep_penalty = cfg.repetition_penalty
        if rep_penalty is not None and rep_penalty != 1.0:
            lp_items.append(RepetitionPenaltyLogitsProcessor(penalty=float(rep_penalty)))
            rep_penalty = 1.0
        logits_processor_list = LogitsProcessorList(lp_items)
    else:
        rep_penalty = cfg.repetition_penalty
        logits_processor_list = (
            LogitsProcessorList([logits_processor]) if logits_processor is not None else None
        )

    base_gen_kwargs = dict(
        max_new_tokens=cfg.max_new_tokens,
        eos_token_id=teacher_tokenizer.eos_token_id,
        pad_token_id=teacher_tokenizer.pad_token_id,
        repetition_penalty=rep_penalty,
        do_sample=cfg.temperature > 0,
        use_cache=True,
    )
    if logits_processor_list is not None:
        base_gen_kwargs["logits_processor"] = logits_processor_list
    if cfg.temperature > 0:
        base_gen_kwargs.update(temperature=cfg.temperature, top_p=cfg.top_p)

    rows: List[dict] = []
    total_batches = (len(local_examples) + cfg.batch_size - 1) // cfg.batch_size
    iterator = _batched(local_examples, cfg.batch_size)
    if accelerator.is_local_main_process:
        iterator = tqdm(
            iterator,
            total=total_batches,
            desc=f"Stage 1 (HF / {cfg.method}): teacher generation",
        )

    for batch in iterator:
        gen_prompts = [item[2] for item in batch]
        trace_payloads = [item[3] for item in batch]

        enc = teacher_tokenizer(
            gen_prompts,
            padding=True,
            return_tensors="pt",
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"].to(accelerator.device, non_blocking=True)
        attention_mask = enc["attention_mask"].to(accelerator.device, non_blocking=True)

        if logits_processor is not None and hasattr(logits_processor, "reset"):
            logits_processor.reset(attention_mask=attention_mask)

        with torch.inference_mode():
            outputs = teacher_model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **base_gen_kwargs,
            )

        if logits_processor is not None and hasattr(logits_processor, "reset"):
            logits_processor.reset()

        prompt_window = input_ids.shape[-1]
        responses = outputs[:, prompt_window:]
        decoded_responses = teacher_tokenizer.batch_decode(
            responses,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        for (global_idx, example, _, _), response_text, trace_payload in zip(
            batch, decoded_responses, trace_payloads
        ):
            rows.append(
                _build_output_row(
                    cfg,
                    global_idx,
                    example,
                    response_text,
                    trace_payload,
                    add_think_prefix=add_think_prefix,
                )
            )

    return rows


def run_stage1(
    cfg: GenerationConfig,
    hash_cfg: HashConfig,
    *,
    backend: str = "auto",
    vllm_tp_size: int = 1,
    vllm_gpu_memory_utilization: float = 0.90,
    vllm_max_model_len: int | None = 4096,
    vllm_enforce_eager: bool = True,
    vllm_chunk_size: int = 0,
) -> Path:
    """Run Stage 1 to generate teacher traces with optional watermarking."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    accelerator = Accelerator()
    set_global_seed(cfg.seed)

    provider = _get_provider(cfg.dataset, cfg.dataset_path)
    dataset_rows = list(provider.load(cfg.split, cfg.max_examples))
    total_examples = len(dataset_rows)
    if total_examples == 0:
        raise RuntimeError("No dataset examples loaded")

    teacher_tokenizer = load_tokenizer(cfg.teacher, padding_side="left")

    builder = PromptBuilder()
    add_system_for_messages = False
    if cfg.dataset == "oasst1":
        builder.system_prompt = OASST1_SYSTEM_PROMPT
        add_system_for_messages = True
    add_think_prefix = _needs_think_prefix(cfg.teacher.name)

    prepared_examples = []
    for global_idx, example in enumerate(dataset_rows):
        rendered, payload = _prepare_prompt(
            builder,
            teacher_tokenizer,
            example,
            add_system=add_system_for_messages,
        )
        full_prompt = rendered + ("<think>" if add_think_prefix else "")
        prepared_examples.append((global_idx, example, full_prompt, payload))

    prepared_examples.sort(key=lambda item: (-len(item[2]), item[0]))
    local_examples = prepared_examples[
        accelerator.process_index :: accelerator.num_processes
    ]

    if vllm_tp_size == 1 and accelerator.num_processes == 1:
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    active_backend = _resolve_backend(backend, cfg, teacher_tokenizer)
    if accelerator.is_local_main_process:
        print(f"[Stage 1] method={cfg.method} | backend={active_backend}", flush=True)

    if active_backend == "vllm":
        rows = _generate_with_vllm(
            cfg,
            hash_cfg,
            teacher_tokenizer,
            local_examples,
            accelerator,
            add_think_prefix=add_think_prefix,
            vllm_tp_size=vllm_tp_size,
            vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
            vllm_max_model_len=vllm_max_model_len,
            vllm_enforce_eager=vllm_enforce_eager,
            vllm_chunk_size=vllm_chunk_size,
        )
    else:
        rows = _generate_with_hf(
            cfg,
            hash_cfg,
            teacher_tokenizer,
            local_examples,
            accelerator,
            add_think_prefix=add_think_prefix,
        )

    tmp_dir = cfg.output_jsonl.parent / "_tmp_stage1"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rank_path = tmp_dir / f"rank_{accelerator.process_index:03d}.json"
    with rank_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle)
    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        merged: List[dict] = []
        for idx in range(accelerator.num_processes):
            shard = tmp_dir / f"rank_{idx:03d}.json"
            if not shard.exists():
                continue
            with shard.open("r", encoding="utf-8") as handle:
                merged.extend(json.load(handle))
        merged = merged[:total_examples]
        merged.sort(key=lambda row: row["index"])

        cfg.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with cfg.output_jsonl.open("w", encoding="utf-8") as handle:
            for row in merged:
                payload = {
                    "response": row["response"],
                    "solution": row["solution"],
                }
                if "prompt" in row:
                    payload["prompt"] = row["prompt"]
                else:
                    payload["messages"] = row["messages"]
                json.dump(payload, handle, ensure_ascii=False)
                handle.write("\n")

        meta_payload = {
            "dataset": cfg.dataset,
            "split": cfg.split,
            "method": cfg.method,
            "backend": active_backend,
            "delta": cfg.delta,
            "lambda": cfg.lam,
            "num_examples": len(merged),
        }
        if cfg.method == "lora_ads":
            meta_payload.update(
                {
                    "lora_ads_topk": cfg.lora_ads_topk,
                    "lora_ads_alpha": cfg.lora_ads_alpha,
                    "lora_ads_normalize": cfg.lora_ads_normalize,
                    "lora_ads_weight_source": cfg.lora_ads_weight_source,
                    "lora_ads_topk_mode": cfg.lora_ads_topk_mode,
                }
            )
        elif cfg.method == "keo_adfp":
            meta_payload.update(
                {
                    "keo_ckpt": str(cfg.keo_ckpt) if cfg.keo_ckpt else None,
                    "keo_geom_path": str(cfg.keo_geom_path) if cfg.keo_geom_path else None,
                    "keo_topk": cfg.keo_topk,
                    "keo_delta_scale": float(cfg.delta if cfg.delta is not None else 1.0),
                    "keo_fluency_guard": bool(cfg.keo_fluency_guard),
                }
            )
        write_json(cfg.metadata_path, meta_payload)

        for shard in tmp_dir.glob("rank_*.json"):
            shard.unlink()
        tmp_dir.rmdir()
    accelerator.wait_for_everyone()
    return cfg.output_jsonl


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for Stage 1."""
    parser = argparse.ArgumentParser(description="Stage 1 – teacher generation")
    parser.add_argument("--dataset", type=str, default="gsm8k")
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=None,
        help="Optional local path to dataset file or directory.",
    )
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--max-examples", type=int, default=16)
    parser.add_argument("--teacher-model", type=str, required=True)
    parser.add_argument("--teacher-dtype", type=str, default="bfloat16")
    parser.add_argument("--teacher-pad-token", type=str, default=None)
    parser.add_argument("--proxy-model", type=str, default="")
    parser.add_argument("--proxy-dtype", type=str, default="bfloat16")
    parser.add_argument("--proxy-pad-token", type=str, default=None)
    parser.add_argument(
        "--method",
        type=str,
        choices=["radioactive", "ads", "lora_ads", "keo_adfp", "control"],
        required=True,
    )
    parser.add_argument("--delta", type=float, default=None)
    parser.add_argument("--lam", type=float, default=None)
    parser.add_argument("--lora-ads-topk", type=int, default=64)
    parser.add_argument("--lora-ads-alpha", type=float, default=0.8)
    parser.add_argument(
        "--lora-ads-normalize",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--lora-ads-weight-source",
        type=str,
        choices=["proxy", "teacher"],
        default="proxy",
    )
    parser.add_argument(
        "--lora-ads-topk-mode",
        type=str,
        choices=["split", "teacher", "proxy"],
        default="split",
    )
    # KEO-ADFP options
    parser.add_argument("--keo-ckpt", type=Path, default=None)
    parser.add_argument("--keo-geom-path", type=Path, default=None)
    parser.add_argument("--keo-topk", type=int, default=None)
    parser.add_argument(
        "--keo-fluency-guard",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--hash-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "vllm", "hf"],
        default="auto",
        help="auto uses vLLM for control/radioactive/keo_adfp and optimized HF for ads/lora_ads.",
    )
    parser.add_argument("--vllm-tp-size", type=int, default=1)
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--vllm-max-model-len", type=int, default=4096)
    parser.add_argument("--vllm-chunk-size", type=int, default=0)
    parser.add_argument(
        "--vllm-enforce-eager",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for Stage 1."""
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = GenerationConfig(
        dataset=args.dataset,
        split=args.split,
        max_examples=args.max_examples,
        teacher=ModelSpec(
            name=args.teacher_model,
            dtype=args.teacher_dtype,
            pad_token=args.teacher_pad_token,
        ),
        proxy=ModelSpec(
            name=args.proxy_model,
            dtype=args.proxy_dtype,
            pad_token=args.proxy_pad_token,
        ),
        method=args.method,  # type: ignore[arg-type]
        delta=args.delta,
        lam=args.lam,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        batch_size=args.batch_size,
        seed=args.seed,
        output_jsonl=args.output,
        metadata_path=args.metadata,
        dataset_path=args.dataset_path,
        lora_ads_topk=args.lora_ads_topk,
        lora_ads_alpha=args.lora_ads_alpha,
        lora_ads_normalize=args.lora_ads_normalize,
        lora_ads_weight_source=args.lora_ads_weight_source,  # type: ignore[arg-type]
        lora_ads_topk_mode=args.lora_ads_topk_mode,  # type: ignore[arg-type]
        keo_ckpt=args.keo_ckpt,
        keo_geom_path=args.keo_geom_path,
        keo_topk=args.keo_topk,
        keo_fluency_guard=args.keo_fluency_guard,
    )
    hash_cfg = load_hash_config(args.hash_config)
    run_stage1(
        cfg,
        hash_cfg,
        backend=args.backend,
        vllm_tp_size=args.vllm_tp_size,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        vllm_max_model_len=args.vllm_max_model_len,
        vllm_enforce_eager=args.vllm_enforce_eager,
        vllm_chunk_size=args.vllm_chunk_size,
    )


if __name__ == "__main__":
    main()
