import atexit
import os
import shutil
import tempfile

import torch
import torch.distributed as dist
from transformers import GenerationConfig

from .batching import pack_trajectories

_SUPPORTED_VLLM_LORA_RANKS = (8, 16, 32, 64, 128, 256, 512)


def _unwrap_model(model):
    current = model
    while hasattr(current, "module"):
        current = current.module
    return current


def _is_peft_lora_model(unwrapped_model):
    if not (hasattr(unwrapped_model, "peft_config") and hasattr(unwrapped_model, "save_pretrained")):
        return False
    peft_config = getattr(unwrapped_model, "peft_config", None)
    if not isinstance(peft_config, dict) or not peft_config:
        return False
    active = getattr(unwrapped_model, "active_adapter", None)
    if isinstance(active, str) and active in peft_config:
        configs = [peft_config[active]]
    else:
        configs = list(peft_config.values())
    for cfg in configs:
        peft_type = getattr(cfg, "peft_type", None)
        if peft_type is not None and not str(peft_type).upper().endswith("LORA"):
            return False
    return True


def _valid_vllm_lora_rank(rank):
    target = max(8, int(rank))
    for candidate in _SUPPORTED_VLLM_LORA_RANKS:
        if target <= candidate:
            return candidate
    return target


def _collect_stop_token_ids(tokenizer):
    """Collect EOS token IDs and Gemma's `<end_of_turn>` token ID when present."""
    stop_ids = []
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        stop_ids.append(int(eos))
    elif isinstance(eos, (list, tuple)):
        for tok_id in eos:
            if isinstance(tok_id, int) and int(tok_id) not in stop_ids:
                stop_ids.append(int(tok_id))
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    if "<end_of_turn>" in vocab:
        eot_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if isinstance(eot_id, int) and eot_id != unk_id and int(eot_id) not in stop_ids:
            stop_ids.append(int(eot_id))
    return stop_ids or None


def _resolve_vllm_dtype(args):
    if getattr(args, "bf16", False):
        return "bfloat16"
    if getattr(args, "fp32", False):
        return "float32"
    return "auto"


def _load_weights_into_vllm(llm, named_params):
    if hasattr(llm, "apply_model"):
        llm.apply_model(lambda m: m.load_weights(named_params))
        return
    engine = getattr(llm, "llm_engine", None)
    candidates = [
        ("model_executor", "driver_worker", "model_runner", "model"),
        ("engine_core", "engine_core", "model_executor", "driver_worker", "model_runner", "model"),
    ]
    for path in candidates:
        obj = engine
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None and hasattr(obj, "load_weights"):
            obj.load_weights(named_params)
            return
    raise RuntimeError("Could not locate vLLM model loader for full-weight synchronization")


class SampleGenerator:
    def __init__(self, args, tokenizer, do_sample=None):
        self.args = args
        self.tokenizer = tokenizer
        self.max_new_token = args.max_length - args.max_prompt_length
        self.pad_id = (
            tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        )
        self.do_sample = args.do_sample if do_sample is None else do_sample
        self.use_vllm = bool(getattr(args, "use_vllm", False))
        self.generation_config = self._build_hf_generation_config(self.do_sample)

        # Lazy colocated vLLM state.
        self._vllm_engine = None
        self._vllm_uses_lora = False
        self._weights_dirty = True
        self._lora_version = 0
        self._lora_request = None
        self._lora_root = None
        self._lora_dirs = []
        self._atexit_registered = False
        self._closed = False

    def _build_hf_generation_config(self, effective_do_sample):
        stop_token_ids = _collect_stop_token_ids(self.tokenizer)
        if stop_token_ids is None:
            eos_token_id = None
        elif len(stop_token_ids) == 1:
            eos_token_id = stop_token_ids[0]
        else:
            eos_token_id = stop_token_ids
        return GenerationConfig(
            do_sample=effective_do_sample,
            top_p=(
                (getattr(self.args, "gen_top_p", None) or self.args.top_p)
                if effective_do_sample
                else 1.0
            ),
            top_k=self.args.top_k if effective_do_sample else 50,
            temperature=self.args.temperature if effective_do_sample else 1.0,
            repetition_penalty=self.args.repetition_penalty or 1.0,
            eos_token_id=eos_token_id,
            pad_token_id=self.pad_id,
            return_dict_in_generate=True,
            output_scores=False,
        )

    def _build_sampling_params(self, effective_do_sample, num_samples=1):
        from vllm import SamplingParams

        rep_pen = float(getattr(self.args, "repetition_penalty", None) or 1.0)
        stop_token_ids = _collect_stop_token_ids(self.tokenizer)
        n = max(1, int(num_samples))
        if not effective_do_sample:
            temperature = 0.0
            top_p = 1.0
            top_k = -1
        else:
            temperature = float(getattr(self.args, "temperature", 1.0))
            top_p = float(
                getattr(self.args, "gen_top_p", None)
                or getattr(self.args, "top_p", 1.0)
                or 1.0
            )
            raw_top_k = getattr(self.args, "top_k", 0)
            # HuggingFace uses top_k=0 to disable top-k filtering; vLLM requires -1.
            top_k = -1 if (raw_top_k is None or int(raw_top_k) <= 0) else int(raw_top_k)
            if temperature <= 0.0:
                temperature = 0.0
                top_p = 1.0
                top_k = -1

        return SamplingParams(
            n=n,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=rep_pen,
            max_tokens=self.max_new_token,
            stop_token_ids=stop_token_ids,
            skip_special_tokens=False,
            detokenize=False,
        )

    def mark_weights_dirty(self):
        self._weights_dirty = True

    def close(self):
        if self._lora_root is not None:
            shutil.rmtree(self._lora_root, ignore_errors=True)
            self._lora_root = None
        self._lora_dirs.clear()
        self._lora_request = None
        self._vllm_engine = None
        self._weights_dirty = True
        self._closed = True

    def _ensure_vllm_engine(self, unwrapped_model):
        if self._vllm_engine is not None:
            return
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

        distributed = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if distributed else 0
        world_size = dist.get_world_size() if distributed else 1
        local_rank = int(os.environ.get("LOCAL_RANK", getattr(self.args, "local_rank", 0) or 0))
        if distributed:
            os.environ.setdefault("RANK", str(rank))
            os.environ.setdefault("LOCAL_RANK", str(local_rank))
            os.environ.setdefault("WORLD_SIZE", str(world_size))
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")

        self._vllm_uses_lora = _is_peft_lora_model(unwrapped_model)

        from vllm import LLM

        llm_kwargs = {
            "model": self.args.model_path,
            "dtype": _resolve_vllm_dtype(self.args),
            "max_model_len": int(self.args.max_length),
            "tensor_parallel_size": 1,
            "gpu_memory_utilization": float(getattr(self.args, "vllm_gpu_memory_utilization", 0.20)),
            "enable_prefix_caching": False,
            "enable_chunked_prefill": True,
            "enforce_eager": bool(getattr(self.args, "vllm_enforce_eager", False)),
            "enable_sleep_mode": bool(getattr(self.args, "vllm_enable_sleep_mode", False)),
            "seed": int(getattr(self.args, "seed", 42)) + rank,
        }
        if distributed:
            llm_kwargs["distributed_executor_backend"] = "external_launcher"
        if self._vllm_uses_lora:
            lora_r = getattr(self.args, "peft_lora_r", 16)
            peft_config = getattr(unwrapped_model, "peft_config", None)
            if isinstance(peft_config, dict) and peft_config:
                ranks = [getattr(cfg, "r", None) for cfg in peft_config.values()]
                valid_ranks = [int(r) for r in ranks if r is not None]
                if valid_ranks:
                    lora_r = max(valid_ranks)
            llm_kwargs.update(
                enable_lora=True,
                max_loras=2,
                max_cpu_loras=2,
                max_lora_rank=_valid_vllm_lora_rank(lora_r),
            )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._vllm_engine = LLM(**llm_kwargs)
        self._closed = False
        if getattr(self.args, "vllm_enable_sleep_mode", False):
            self._vllm_engine.sleep(level=1)
        if distributed:
            dist.barrier()

    def _sync_vllm_weights(self, unwrapped_model):
        if not self._weights_dirty:
            return
        if self._vllm_uses_lora:
            from vllm.lora.request import LoRARequest

            if self._lora_root is None:
                distributed = dist.is_available() and dist.is_initialized()
                rank = dist.get_rank() if distributed else 0
                base_dir = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else tempfile.gettempdir()
                self._lora_root = tempfile.mkdtemp(
                    prefix=f"vllm_lora_p{os.getpid()}_r{rank}_",
                    dir=base_dir,
                )
                if not self._atexit_registered:
                    atexit.register(self.close)
                    self._atexit_registered = True

            self._lora_version += 1
            adapter_dir = os.path.join(self._lora_root, f"v{self._lora_version}")
            unwrapped_model.save_pretrained(adapter_dir, safe_serialization=True)
            self._lora_request = LoRARequest(
                f"student_v{self._lora_version}",
                self._lora_version,
                adapter_dir,
            )
            self._lora_dirs.append(adapter_dir)
            while len(self._lora_dirs) > 2:
                shutil.rmtree(self._lora_dirs.pop(0), ignore_errors=True)
        else:
            named_params = [(name, param.detach()) for name, param in unwrapped_model.named_parameters()]
            _load_weights_into_vllm(self._vllm_engine, named_params)
            if hasattr(self._vllm_engine, "reset_prefix_cache"):
                self._vllm_engine.reset_prefix_cache()
        self._weights_dirty = False

    def _run_sample_vllm(self, model, gen_data, effective_do_sample):
        unwrapped = _unwrap_model(model)
        was_training = model.training
        model.eval()
        try:
            self._ensure_vllm_engine(unwrapped)
            use_sleep = bool(getattr(self.args, "vllm_enable_sleep_mode", False))
            if use_sleep:
                self._vllm_engine.wake_up()
            try:
                self._sync_vllm_weights(unwrapped)
                sampling_params = self._build_sampling_params(effective_do_sample)
                prompts = [
                    row[mask.bool()] for row, mask in zip(gen_data["input_ids"], gen_data["attention_mask"])
                ]
                prompt_inputs = [{"prompt_token_ids": p.tolist()} for p in prompts]
                if self._lora_request is not None:
                    outputs = self._vllm_engine.generate(
                        prompt_inputs,
                        sampling_params,
                        lora_request=self._lora_request,
                        use_tqdm=False,
                    )
                else:
                    outputs = self._vllm_engine.generate(
                        prompt_inputs,
                        sampling_params,
                        use_tqdm=False,
                    )
            finally:
                if use_sleep:
                    self._vllm_engine.sleep(level=1)
        finally:
            model.train(was_training)

        eos_id = self.tokenizer.eos_token_id
        device = gen_data["input_ids"].device
        dtype = gen_data["input_ids"].dtype
        responses = []
        for item in outputs:
            token_ids = list(item.outputs[0].token_ids)
            if eos_id is not None and eos_id in token_ids:
                token_ids = token_ids[:token_ids.index(eos_id) + 1]
            if not token_ids and eos_id is not None:
                token_ids = [eos_id]
            responses.append(torch.tensor(token_ids, dtype=dtype, device=device))

        batch, metadata = pack_trajectories(
            prompts,
            responses,
            self.pad_id,
            self.args.model_type,
            self.args.max_length,
            device,
        )
        batch["no_model_batch"] = metadata["label"]
        return batch

    @torch.no_grad()
    def run_sample_prompts(self, model, prompt_id_lists, device, do_sample=None):
        """Generate responses for a list of raw prompt token-ID lists.

        Returns a list of ``(prompt_ids, response_ids)`` pairs of plain Python
        ``list[int]`` on CPU, preserving input order.
        """
        if not prompt_id_lists:
            raise ValueError("prompt_id_lists must be non-empty")

        max_prompt_len = int(getattr(self.args, "max_prompt_length", 0) or 0)
        norm_prompts = []
        for raw in prompt_id_lists:
            ids = raw.tolist() if isinstance(raw, torch.Tensor) else list(raw)
            if max_prompt_len > 0 and len(ids) > max_prompt_len:
                ids = ids[-max_prompt_len:]
            if not ids:
                raise ValueError("Every prompt must contain at least one token")
            norm_prompts.append(ids)

        effective_do_sample = self.do_sample if do_sample is None else do_sample
        eos_id = self.tokenizer.eos_token_id

        if self.use_vllm:
            unwrapped = _unwrap_model(model)
            was_training = model.training
            model.eval()
            try:
                self._ensure_vllm_engine(unwrapped)
                use_sleep = bool(getattr(self.args, "vllm_enable_sleep_mode", False))
                if use_sleep:
                    self._vllm_engine.wake_up()
                try:
                    self._sync_vllm_weights(unwrapped)
                    sampling_params = self._build_sampling_params(effective_do_sample)
                    prompt_inputs = [{"prompt_token_ids": p} for p in norm_prompts]
                    if self._lora_request is not None:
                        outputs = self._vllm_engine.generate(
                            prompt_inputs,
                            sampling_params,
                            lora_request=self._lora_request,
                            use_tqdm=False,
                        )
                    else:
                        outputs = self._vllm_engine.generate(
                            prompt_inputs,
                            sampling_params,
                            use_tqdm=False,
                        )
                finally:
                    if use_sleep:
                        self._vllm_engine.sleep(level=1)
            finally:
                model.train(was_training)

            pairs = []
            for prompt_ids, item in zip(norm_prompts, outputs):
                token_ids = list(item.outputs[0].token_ids)
                if eos_id is not None and eos_id in token_ids:
                    token_ids = token_ids[:token_ids.index(eos_id) + 1]
                if not token_ids and eos_id is not None:
                    token_ids = [eos_id]
                pairs.append((prompt_ids, token_ids))
            return pairs

        generation_model = model
        while not callable(getattr(generation_model, "generate", None)):
            generation_model = generation_model.module
        gen_config = (
            self.generation_config
            if effective_do_sample == self.do_sample
            else self._build_hf_generation_config(effective_do_sample)
        )
        chunk_size = max(1, int(getattr(self.args, "batch_size", 8)))
        synced = dist.is_initialized() and dist.get_world_size() > 1
        was_training = model.training
        model.eval()
        pairs = []
        try:
            for start in range(0, len(norm_prompts), chunk_size):
                chunk = norm_prompts[start:start + chunk_size]
                width = max(len(p) for p in chunk)
                input_ids = torch.full(
                    (len(chunk), width), self.pad_id, dtype=torch.long, device=device
                )
                attention_mask = torch.zeros(
                    (len(chunk), width), dtype=torch.long, device=device
                )
                for row_idx, prompt_ids in enumerate(chunk):
                    input_ids[row_idx, -len(prompt_ids):] = torch.tensor(
                        prompt_ids, dtype=torch.long, device=device
                    )
                    attention_mask[row_idx, -len(prompt_ids):] = 1
                output = generation_model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    generation_config=gen_config,
                    max_new_tokens=self.max_new_token,
                    synced_gpus=synced,
                )
                for prompt_ids, row in zip(chunk, output.sequences[:, width:]):
                    token_ids = row.tolist()
                    if eos_id is not None and eos_id in token_ids:
                        token_ids = token_ids[:token_ids.index(eos_id) + 1]
                    if not token_ids and eos_id is not None:
                        token_ids = [eos_id]
                    pairs.append((prompt_ids, token_ids))
        finally:
            model.train(was_training)
        return pairs

    @torch.no_grad()
    def run_sample_prompts_k(
        self, model, prompt_id_lists, device, num_samples=1, do_sample=None
    ):
        """Generate `num_samples` candidates per prompt in one batched call.

        Returns a list of ``(prompt_ids, [cand_0, ..., cand_{K-1}])`` tuples of
        plain Python ``list[int]`` on CPU, preserving input order.
        """
        if not prompt_id_lists:
            raise ValueError("prompt_id_lists must be non-empty")
        k = max(1, int(num_samples))
        if not self.use_vllm:
            collected = [[] for _ in prompt_id_lists]
            norm_prompts = None
            for _ in range(k):
                single_pairs = self.run_sample_prompts(
                    model, prompt_id_lists, device, do_sample=do_sample
                )
                if norm_prompts is None:
                    norm_prompts = [p for p, _ in single_pairs]
                for idx, (_, r_ids) in enumerate(single_pairs):
                    collected[idx].append(r_ids)
            return list(zip(norm_prompts, collected))

        max_prompt_len = int(getattr(self.args, "max_prompt_length", 0) or 0)
        norm_prompts = []
        for raw in prompt_id_lists:
            ids = raw.tolist() if isinstance(raw, torch.Tensor) else list(raw)
            if max_prompt_len > 0 and len(ids) > max_prompt_len:
                ids = ids[-max_prompt_len:]
            if not ids:
                raise ValueError("Every prompt must contain at least one token")
            norm_prompts.append(ids)

        effective_do_sample = self.do_sample if do_sample is None else do_sample
        eos_id = self.tokenizer.eos_token_id

        unwrapped = _unwrap_model(model)
        was_training = model.training
        model.eval()
        try:
            self._ensure_vllm_engine(unwrapped)
            use_sleep = bool(getattr(self.args, "vllm_enable_sleep_mode", False))
            if use_sleep:
                self._vllm_engine.wake_up()
            try:
                self._sync_vllm_weights(unwrapped)
                sampling_params = self._build_sampling_params(
                    effective_do_sample, num_samples=k
                )
                prompt_inputs = [{"prompt_token_ids": p} for p in norm_prompts]
                if self._lora_request is not None:
                    outputs = self._vllm_engine.generate(
                        prompt_inputs,
                        sampling_params,
                        lora_request=self._lora_request,
                        use_tqdm=False,
                    )
                else:
                    outputs = self._vllm_engine.generate(
                        prompt_inputs,
                        sampling_params,
                        use_tqdm=False,
                    )
            finally:
                if use_sleep:
                    self._vllm_engine.sleep(level=1)
        finally:
            model.train(was_training)

        results = []
        for prompt_ids, item in zip(norm_prompts, outputs):
            cands = []
            for cand in item.outputs:
                token_ids = list(cand.token_ids)
                if eos_id is not None and eos_id in token_ids:
                    token_ids = token_ids[:token_ids.index(eos_id) + 1]
                if not token_ids and eos_id is not None:
                    token_ids = [eos_id]
                cands.append(token_ids)
            if not cands and eos_id is not None:
                cands.append([eos_id])
            results.append((prompt_ids, cands))
        return results

    @torch.no_grad()
    def run_sample(self, model, gen_data, do_sample=None):
        effective_do_sample = self.do_sample if do_sample is None else do_sample
        if self.use_vllm:
            return self._run_sample_vllm(model, gen_data, effective_do_sample)

        generation_model = model
        while not callable(getattr(generation_model, "generate", None)):
            generation_model = generation_model.module
        gen_config = (
            self.generation_config
            if effective_do_sample == self.do_sample
            else self._build_hf_generation_config(effective_do_sample)
        )
        was_training = model.training
        model.eval()
        try:
            output = generation_model.generate(
                input_ids=gen_data["input_ids"],
                attention_mask=gen_data["attention_mask"],
                generation_config=gen_config,
                max_new_tokens=self.max_new_token,
                synced_gpus=dist.is_initialized() and dist.get_world_size() > 1,
            )
        finally:
            model.train(was_training)
        width = gen_data["input_ids"].shape[1]
        responses = []
        for row in output.sequences[:, width:]:
            eos = (row == self.tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
            responses.append(row[:int(eos[0]) + 1] if eos.numel() else row)
        prompts = [
            row[mask.bool()] for row, mask in zip(gen_data["input_ids"], gen_data["attention_mask"])
        ]
        batch, metadata = pack_trajectories(
            prompts,
            responses,
            self.pad_id,
            self.args.model_type,
            self.args.max_length,
            gen_data["input_ids"].device,
        )
        batch["no_model_batch"] = metadata["label"]
        return batch
