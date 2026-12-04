"""vLLM custom LogitsProcessor for radioactive watermarking (V1 batch-level + V0 fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence, Tuple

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


def has_vllm_v1_logits_processor() -> bool:
    """Return True if the installed vLLM exposes the V1 BatchUpdate LogitsProcessor API."""
    try:
        from vllm.v1.sample.logits_processor import (  # noqa: F401
            BatchUpdate,
            LogitsProcessor,
            MoveDirectionality,
        )
        return True
    except ImportError:
        return False


def make_v0_radioactive_logits_processor(
    hash_fn: BigramHash,
    delta: float,
    eos_token_id: int | None = None,
) -> Callable[[Sequence[int], Sequence[int], torch.Tensor], torch.Tensor]:
    """Per-request logits processor for legacy vLLM V0 (SamplingParams.logits_processors)."""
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


try:
    from vllm.v1.sample.logits_processor import (
        BatchUpdate,
        LogitsProcessor as _VLLMV1BaseLogitsProcessor,
        MoveDirectionality,
    )
    _V1_AVAILABLE = True
except ImportError:
    _VLLMV1BaseLogitsProcessor = object  # type: ignore[assignment,misc]
    BatchUpdate = Any  # type: ignore[assignment,misc]
    MoveDirectionality = None  # type: ignore[assignment]
    _V1_AVAILABLE = False


@dataclass(slots=True)
class _ReqState:
    prompt_ids: Sequence[int]
    output_ids: Sequence[int]
    delta: float
    hash_key: Tuple[int, float, int, Tuple[int, ...]]
    eos_token_id: int | None


class VLLMRadioactiveLogitsProcessor(_VLLMV1BaseLogitsProcessor):
    """Batch-level vLLM V1 LogitsProcessor applying radioactive bigram watermark."""

    def __init__(self, vllm_config: Any, device: torch.device, is_pin_memory: bool) -> None:
        if not _V1_AVAILABLE:
            raise RuntimeError(
                "vLLM V1 LogitsProcessor API is not available in this vLLM installation."
            )
        self.device = device
        self.is_pin_memory = is_pin_memory
        self._req_states: Dict[int, _ReqState] = {}
        self._hash_cache: Dict[Tuple[int, float, int, Tuple[int, ...]], BigramHash] = {}

    def is_argmax_invariant(self) -> bool:
        # Must be False so greedy decoding (temperature == 0) still runs apply().
        return False

    def _get_hash_fn(
        self, key: Tuple[int, float, int, Tuple[int, ...]]
    ) -> BigramHash:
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

    @staticmethod
    def _parse_req_state(
        sampling_params: Any,
        prompt_ids: Sequence[int],
        output_ids: Sequence[int],
    ) -> _ReqState | None:
        extra = getattr(sampling_params, "extra_args", None) or {}
        if not extra.get("radioactive_enabled", False):
            return None
        delta = float(extra["radioactive_delta"])
        if delta == 0.0:
            return None
        excluded = tuple(int(x) for x in extra.get("radioactive_excluded", ()))
        hash_key = (
            int(extra["radioactive_seed"]),
            float(extra["radioactive_gamma"]),
            int(extra["radioactive_vocab_size"]),
            excluded,
        )
        eos_raw = extra.get("radioactive_eos_token_id", None)
        eos_id = int(eos_raw) if eos_raw is not None else None
        return _ReqState(
            prompt_ids=prompt_ids,
            output_ids=output_ids,
            delta=delta,
            hash_key=hash_key,
            eos_token_id=eos_id,
        )

    def update_state(self, batch_update: BatchUpdate | None) -> None:
        if batch_update is None:
            return

        # vLLM contract: apply removed -> added -> moved in order.
        for idx in batch_update.removed:
            self._req_states.pop(idx, None)

        for idx, params, prompt_ids, output_ids in batch_update.added:
            state = self._parse_req_state(params, prompt_ids, output_ids)
            if state is not None:
                self._req_states[idx] = state
            else:
                self._req_states.pop(idx, None)

        for src, dst, direction in batch_update.moved:
            if direction == MoveDirectionality.SWAP:
                s_val = self._req_states.pop(src, None)
                d_val = self._req_states.pop(dst, None)
                if s_val is not None:
                    self._req_states[dst] = s_val
                if d_val is not None:
                    self._req_states[src] = d_val
            else:
                # UNIDIRECTIONAL: move src -> dst (overwriting dst), clear src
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
        # Group active rows by (hash_key, delta, eos_token_id).
        # In Stage 1 all active requests share 1 group -> single vectorized GPU pass.
        groups: Dict[
            Tuple[Tuple[int, float, int, Tuple[int, ...]], float, int | None],
            Tuple[List[int], List[Tuple[int, int]]],
        ] = {}

        for row_idx, st in self._req_states.items():
            if row_idx >= num_rows:
                continue
            gkey = (st.hash_key, st.delta, st.eos_token_id)
            bucket = groups.get(gkey)
            if bucket is None:
                bucket = ([], [])
                groups[gkey] = bucket
            bucket[0].append(row_idx)
            bucket[1].append(_last_bigram_from_lists(st.prompt_ids, st.output_ids))

        for (hash_key, delta, eos_id), (row_list, bigram_list) in groups.items():
            hash_fn = self._get_hash_fn(hash_key)
            bigrams = torch.tensor(bigram_list, device=logits.device, dtype=torch.int64)
            masks = hash_fn.mask_batch(bigrams, device=logits.device, dtype=torch.bool)
            vocab = min(logits_vocab, masks.shape[-1])
            if masks.shape[-1] != vocab:
                masks = masks[:, :vocab]

            is_full_contiguous = (
                len(row_list) == num_rows
                and row_list[0] == 0
                and row_list[-1] == num_rows - 1
                and all(row_list[i] == i for i in range(num_rows))
            )

            if is_full_contiguous:
                if eos_id is not None and eos_id < logits_vocab:
                    active = logits.argmax(dim=-1).ne(eos_id)
                    masks.logical_and_(active.unsqueeze(-1))
                logits[:, :vocab].add_(masks.to(logits.dtype), alpha=delta)
            else:
                row_idx_t = torch.tensor(row_list, device=logits.device, dtype=torch.long)
                sub_logits = logits.index_select(0, row_idx_t)
                if eos_id is not None and eos_id < logits_vocab:
                    active = sub_logits.argmax(dim=-1).ne(eos_id)
                    masks.logical_and_(active.unsqueeze(-1))
                sub_logits[:, :vocab].add_(masks.to(logits.dtype), alpha=delta)
                logits.index_copy_(0, row_idx_t, sub_logits)

        return logits


__all__ = [
    "VLLMRadioactiveLogitsProcessor",
    "has_vllm_v1_logits_processor",
    "make_v0_radioactive_logits_processor",
]