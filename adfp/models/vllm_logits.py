"""vLLM custom LogitsProcessor for radioactive watermarking (V2 GPU-native + V1/V0 fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch

from hashing import BigramHash, HashConfig


def _last_bigram_from_lists(
    prompt_ids: Sequence[int],
    output_ids: Sequence[int],
) -> Tuple[int, int]:
    """Match HF _extract_bigram(prompt_ids + output_ids) exactly."""
    n_out = len(output_ids)
    if n_out >= 2:
        return int(output_ids[-2]), int(output_ids[-1])
    if n_out == 1:
        prev = int(prompt_ids[-1]) if len(prompt_ids) >= 1 else -1
        return prev, int(output_ids[-1])
    n_p = len(prompt_ids)
    if n_p >= 2:
        return int(prompt_ids[-2]), int(prompt_ids[-1])
    if n_p == 1:
        return -1, int(prompt_ids[-1])
    return -1, -1


# ---------------------------------------------------------------------------
# Detect which vLLM custom LogitsProcessor API is installed
# ---------------------------------------------------------------------------
try:
    from vllm.v1.worker.gpu.sample.logits_processor.interface import (
        LogitsContext as _V2LogitsContext,
        LogitsProcessor as _V2BaseLogitsProcessor,
        LogitsProcRequestState as _V2LogitsProcRequestState,
    )

    _V2_AVAILABLE = True
except ImportError:
    _V2BaseLogitsProcessor = object  # type: ignore[assignment,misc]
    _V2LogitsContext = Any  # type: ignore[assignment,misc]
    _V2LogitsProcRequestState = Any  # type: ignore[assignment,misc]
    _V2_AVAILABLE = False

try:
    from vllm.v1.sample.logits_processor import (
        BatchUpdate as _V1BatchUpdate,
        LogitsProcessor as _V1BaseLogitsProcessor,
        MoveDirectionality as _V1MoveDirectionality,
    )

    _V1_AVAILABLE = True
except ImportError:
    _V1BaseLogitsProcessor = object  # type: ignore[assignment,misc]
    _V1BatchUpdate = Any  # type: ignore[assignment,misc]
    _V1MoveDirectionality = None  # type: ignore[assignment]
    _V1_AVAILABLE = False


def detect_vllm_logits_processor_mode() -> str:
    """Return 'v2', 'v1', 'v0', or 'none' matching the installed vLLM engine."""
    if _V2_AVAILABLE:
        return "v2"
    if _V1_AVAILABLE:
        return "v1"
    try:
        import inspect
        from vllm import SamplingParams

        if "logits_processors" in inspect.signature(SamplingParams).parameters:
            return "v0"
    except Exception:
        pass
    return "none"


# ---------------------------------------------------------------------------
# Model Runner V2 (vLLM >= 0.32): 100% GPU, zero CPU-GPU sync
# ---------------------------------------------------------------------------
_HashKey = Tuple[int, float, int, Tuple[int, ...]]
_ReqCfg = Tuple[_HashKey, float, int | None]


def _parse_extra_args(sampling_params: Any) -> _ReqCfg | None:
    extra = getattr(sampling_params, "extra_args", None) or {}
    if not extra.get("radioactive_enabled", False):
        return None
    delta = float(extra["radioactive_delta"])
    if delta == 0.0:
        return None
    excluded = tuple(int(x) for x in extra.get("radioactive_excluded", ()))
    hash_key: _HashKey = (
        int(extra["radioactive_seed"]),
        float(extra["radioactive_gamma"]),
        int(extra["radioactive_vocab_size"]),
        excluded,
    )
    eos_raw = extra.get("radioactive_eos_token_id", None)
    eos_id = int(eos_raw) if eos_raw is not None else None
    return (hash_key, delta, eos_id)


class VLLMRadioactiveLogitsProcessorV2(_V2BaseLogitsProcessor):
    """GPU-native radioactive bigram LogitsProcessor for vLLM Model Runner V2."""

    def __init__(
        self,
        vllm_config: Any,
        req_states: _V2LogitsProcRequestState,
    ) -> None:
        if not _V2_AVAILABLE:
            raise RuntimeError("vLLM Model Runner V2 LogitsProcessor API not available.")
        self.req_states = req_states
        self.device = req_states.device
        max_num_reqs = int(req_states.max_num_reqs)
        self._enabled = np.zeros(max_num_reqs, dtype=bool)
        self._req_cfgs: List[_ReqCfg | None] = [None] * max_num_reqs
        self._hash_cache: Dict[_HashKey, BigramHash] = {}

    @classmethod
    def validate_params(cls, sampling_params: Any) -> None:
        extra = getattr(sampling_params, "extra_args", None) or {}
        if not extra.get("radioactive_enabled", False):
            return
        for key in (
            "radioactive_delta",
            "radioactive_seed",
            "radioactive_gamma",
            "radioactive_vocab_size",
        ):
            if key not in extra:
                raise ValueError(f"Missing required extra_args key: {key}")

    def _get_hash_fn(self, key: _HashKey) -> BigramHash:
        hash_fn = self._hash_cache.get(key)
        if hash_fn is None:
            seed, gamma, vocab_size, excluded = key
            hash_fn = BigramHash(
                HashConfig(seed=seed, gamma=gamma),
                vocab_size=vocab_size,
                excluded_token_ids=excluded,
            )
            self._hash_cache[key] = hash_fn
        return hash_fn

    def add_request(self, req_idx: int, sampling_params: Any) -> bool:
        # Slots are recycled via free list -> always overwrite slot state.
        cfg = _parse_extra_args(sampling_params)
        if cfg is None:
            self._enabled[req_idx] = False
            self._req_cfgs[req_idx] = None
            return False
        self._enabled[req_idx] = True
        self._req_cfgs[req_idx] = cfg
        return True

    def _extract_bigrams_gpu(
        self,
        slots: torch.Tensor,
        pos: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Build [R, 2] (prev_id, curr_id) directly from on-device token history."""
        all_tokens = getattr(
            self.req_states.all_token_ids, "gpu", self.req_states.all_token_ids
        )
        slots_l = slots.to(torch.long)
        pos_l = pos.to(torch.long)
        prev_pos = (pos_l - 1).clamp(min=0)
        neg_one = torch.tensor(-1, device=pos_l.device, dtype=torch.int64)
        prev_ids = torch.where(
            pos_l > 0, all_tokens[slots_l, prev_pos].to(torch.int64), neg_one
        )
        curr_ids = input_ids.to(torch.int64)
        return torch.stack((prev_ids, curr_ids), dim=1)

    @torch.inference_mode()
    def apply(self, logits: torch.Tensor, ctx: _V2LogitsContext) -> torch.Tensor:
        req_slots_np = ctx.idx_mapping_np
        if req_slots_np.size == 0:
            return logits

        enabled_mask = self._enabled[req_slots_np]
        if not np.any(enabled_mask):
            return logits

        logits_vocab = logits.shape[-1]

        # Fast path (Stage 1 common case): all active requests enabled with identical config.
        if np.all(enabled_mask):
            first_cfg = self._req_cfgs[int(req_slots_np[0])]
            if first_cfg is not None and all(
                self._req_cfgs[int(s)] == first_cfg for s in req_slots_np
            ):
                hash_key, delta, eos_id = first_cfg
                hash_fn = self._get_hash_fn(hash_key)
                bigrams = self._extract_bigrams_gpu(
                    ctx.expanded_idx_mapping, ctx.pos, ctx.input_ids
                )
                masks = hash_fn.mask_batch(
                    bigrams, device=logits.device, dtype=torch.bool
                )
                vocab = min(logits_vocab, masks.shape[-1])
                if masks.shape[-1] != vocab:
                    masks = masks[:, :vocab]
                if eos_id is not None and eos_id < logits_vocab:
                    active_eos = logits.argmax(dim=-1).ne(eos_id)
                    masks.logical_and_(active_eos.unsqueeze(-1))
                logits[:, :vocab].add_(masks.to(logits.dtype), alpha=delta)
                return logits

        # General mixed-batch path (requests with different configs or disabled mixed in).
        if logits.shape[0] == req_slots_np.size:
            row_slots_list = req_slots_np.tolist()
        else:
            row_slots_list = ctx.expanded_idx_mapping.tolist()

        groups: Dict[_ReqCfg, List[int]] = {}
        for row_idx, slot in enumerate(row_slots_list):
            if not self._enabled[slot]:
                continue
            cfg = self._req_cfgs[slot]
            if cfg is None:
                continue
            groups.setdefault(cfg, []).append(row_idx)

        for (hash_key, delta, eos_id), row_list in groups.items():
            hash_fn = self._get_hash_fn(hash_key)
            row_idx_t = torch.tensor(row_list, device=logits.device, dtype=torch.long)
            bigrams = self._extract_bigrams_gpu(
                ctx.expanded_idx_mapping.index_select(0, row_idx_t),
                ctx.pos.index_select(0, row_idx_t),
                ctx.input_ids.index_select(0, row_idx_t),
            )
            masks = hash_fn.mask_batch(bigrams, device=logits.device, dtype=torch.bool)
            vocab = min(logits_vocab, masks.shape[-1])
            if masks.shape[-1] != vocab:
                masks = masks[:, :vocab]
            sub_logits = logits.index_select(0, row_idx_t)
            if eos_id is not None and eos_id < logits_vocab:
                active_eos = sub_logits.argmax(dim=-1).ne(eos_id)
                masks.logical_and_(active_eos.unsqueeze(-1))
            sub_logits[:, :vocab].add_(masks.to(logits.dtype), alpha=delta)
            logits.index_copy_(0, row_idx_t, sub_logits)

        return logits


# ---------------------------------------------------------------------------
# Legacy V1 (vLLM 0.8 - 0.31)
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class _V1ReqState:
    prompt_ids: Sequence[int]
    output_ids: Sequence[int]
    cfg: _ReqCfg


class VLLMRadioactiveLogitsProcessorV1(_V1BaseLogitsProcessor):
    """Batch-level radioactive LogitsProcessor for legacy vLLM V1 (BatchUpdate API)."""

    def __init__(self, vllm_config: Any, device: torch.device, is_pin_memory: bool) -> None:
        if not _V1_AVAILABLE:
            raise RuntimeError("Legacy vLLM V1 LogitsProcessor API not available.")
        self.device = device
        self.is_pin_memory = is_pin_memory
        self._req_states: Dict[int, _V1ReqState] = {}
        self._hash_cache: Dict[_HashKey, BigramHash] = {}

    def is_argmax_invariant(self) -> bool:
        return False

    def _get_hash_fn(self, key: _HashKey) -> BigramHash:
        hash_fn = self._hash_cache.get(key)
        if hash_fn is None:
            seed, gamma, vocab_size, excluded = key
            hash_fn = BigramHash(
                HashConfig(seed=seed, gamma=gamma),
                vocab_size=vocab_size,
                excluded_token_ids=excluded,
            )
            self._hash_cache[key] = hash_fn
        return hash_fn

    def update_state(self, batch_update: _V1BatchUpdate | None) -> None:
        if batch_update is None:
            return
        for idx in batch_update.removed:
            self._req_states.pop(idx, None)
        for idx, params, prompt_ids, output_ids in batch_update.added:
            cfg = _parse_extra_args(params)
            if cfg is not None:
                self._req_states[idx] = _V1ReqState(prompt_ids, output_ids, cfg)
            else:
                self._req_states.pop(idx, None)
        for src, dst, direction in batch_update.moved:
            if direction == _V1MoveDirectionality.SWAP:
                s_val = self._req_states.pop(src, None)
                d_val = self._req_states.pop(dst, None)
                if s_val is not None:
                    self._req_states[dst] = s_val
                if d_val is not None:
                    self._req_states[src] = d_val
            else:
                s_val = self._req_states.pop(src, None)
                if s_val is not None:
                    self._req_states[dst] = s_val
                else:
                    self._req_states.pop(dst, None)

    @torch.inference_mode()
    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if not self._req_states:
            return logits
        num_rows, logits_vocab = logits.shape
        groups: Dict[_ReqCfg, Tuple[List[int], List[Tuple[int, int]]]] = {}
        for row_idx, st in self._req_states.items():
            if row_idx >= num_rows:
                continue
            bucket = groups.setdefault(st.cfg, ([], []))
            bucket[0].append(row_idx)
            bucket[1].append(_last_bigram_from_lists(st.prompt_ids, st.output_ids))

        for (hash_key, delta, eos_id), (row_list, bigram_list) in groups.items():
            hash_fn = self._get_hash_fn(hash_key)
            bigrams = torch.tensor(bigram_list, device=logits.device, dtype=torch.int64)
            masks = hash_fn.mask_batch(bigrams, device=logits.device, dtype=torch.bool)
            vocab = min(logits_vocab, masks.shape[-1])
            if masks.shape[-1] != vocab:
                masks = masks[:, :vocab]
            row_idx_t = torch.tensor(row_list, device=logits.device, dtype=torch.long)
            sub_logits = logits.index_select(0, row_idx_t)
            if eos_id is not None and eos_id < logits_vocab:
                active = sub_logits.argmax(dim=-1).ne(eos_id)
                masks.logical_and_(active.unsqueeze(-1))
            sub_logits[:, :vocab].add_(masks.to(logits.dtype), alpha=delta)
            logits.index_copy_(0, row_idx_t, sub_logits)
        return logits


# ---------------------------------------------------------------------------
# Legacy V0 fallback
# ---------------------------------------------------------------------------
def make_v0_radioactive_logits_processor(
    hash_fn: BigramHash,
    delta: float,
    eos_token_id: int | None = None,
) -> Callable[[Sequence[int], Sequence[int], torch.Tensor], torch.Tensor]:
    """Per-request logits processor for legacy vLLM V0."""
    delta_f = float(delta)

    def _processor(
        prompt_token_ids: Sequence[int],
        output_token_ids: Sequence[int],
        logits: torch.Tensor,
    ) -> torch.Tensor:
        if delta_f == 0.0:
            return logits
        if eos_token_id is not None and eos_token_id < logits.shape[-1]:
            if int(torch.argmax(logits).item()) == eos_token_id:
                return logits
        bigram = _last_bigram_from_lists(prompt_token_ids, output_token_ids)
        mask = hash_fn.mask(bigram, device=logits.device, dtype=torch.bool)
        vocab = min(logits.shape[-1], mask.shape[-1])
        logits[:vocab].add_(mask[:vocab].to(logits.dtype), alpha=delta_f)
        return logits

    return _processor


__all__ = [
    "VLLMRadioactiveLogitsProcessorV2",
    "VLLMRadioactiveLogitsProcessorV1",
    "detect_vllm_logits_processor_mode",
    "make_v0_radioactive_logits_processor",
]