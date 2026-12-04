"""Hash configuration + deterministic Bernoulli mask generation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import torch

from utils.io import read_json, write_json

Bigram = Tuple[int, int]

_MASK63 = (1 << 63) - 1
_MUL1 = 6364136223846793005
_MUL2 = 1442695040888963407
_MUL3 = 22695477


def _normalize_device(device: torch.device | str) -> torch.device:
    """Normalize device keys (e.g. 'cuda' -> 'cuda:<current_index>')."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _exact_int64_threshold(gamma: float) -> int:
    """Find exact int64 T such that (float64(x) / 2**63 < gamma) <=> (x < T)
    for all x in [0, 2**63 - 1], accounting for IEEE 754 round-to-even."""
    lo, hi = 0, 1 << 63
    denom = float(1 << 63)
    target = float(gamma)
    while lo < hi:
        mid = (lo + hi) // 2
        if (float(mid) / denom) < target:
            lo = mid + 1
        else:
            hi = mid
    return min(lo, _MASK63)


@dataclass(slots=True)
class HashConfig:
    seed: int
    gamma: float

    def __post_init__(self) -> None:
        """Normalize seed and validate gamma bounds."""
        object.__setattr__(self, "seed", int(self.seed) % (2**63))
        if not (0.0 < self.gamma < 1.0):
            raise ValueError("gamma must lie in (0, 1)")


def load_hash_config(path: Path) -> HashConfig:
    """Load a hash configuration from JSON."""
    data = read_json(path)
    return HashConfig(seed=int(data["seed"]), gamma=float(data["gamma"]))


def write_hash_config(path: Path, config: HashConfig) -> None:
    """Write a hash configuration to JSON."""
    write_json(path, {"seed": config.seed, "gamma": config.gamma})


class BigramHash:
    """Deterministic bigram -> mask mapping (GPU-cached, zero-sync batch API)."""

    def __init__(
        self,
        config: HashConfig,
        vocab_size: int,
        *,
        excluded_token_ids: Iterable[int] | None = None,
    ) -> None:
        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        self.config = config
        self.vocab_size = vocab_size
        self.excluded = torch.tensor(
            sorted({int(i) for i in (excluded_token_ids or [])}),
            dtype=torch.long,
        )
        self._safe_seed = int(self.config.seed) & _MASK63
        self._threshold_int = _exact_int64_threshold(float(self.config.gamma))
        self._dev_cache: Dict[torch.device, Tuple[torch.Tensor, ...]] = {}

    def _get_device_state(self, device: torch.device) -> Tuple[torch.Tensor, ...]:
        state = self._dev_cache.get(device)
        if state is None:
            mul1 = torch.tensor(_MUL1, device=device, dtype=torch.int64)
            mul2 = torch.tensor(_MUL2, device=device, dtype=torch.int64)
            mul3 = torch.tensor(_MUL3, device=device, dtype=torch.int64)
            mask63 = torch.tensor(_MASK63, device=device, dtype=torch.int64)
            seed = torch.tensor(self._safe_seed, device=device, dtype=torch.int64)
            threshold = torch.tensor(self._threshold_int, device=device, dtype=torch.int64)
            base_vocab = (
                torch.arange(self.vocab_size, device=device, dtype=torch.int64) * mul1
            ).unsqueeze(0)
            excluded_dev = self.excluded.to(device=device)
            state = (base_vocab, mul2, mul3, mask63, seed, threshold, excluded_dev)
            self._dev_cache[device] = state
        return state

    def _derive_seed(self, bigram: Bigram) -> int:
        """Derive a deterministic seed from a bigram."""
        hasher = hashlib.sha256()
        hasher.update(str(self.config.seed).encode("utf-8"))
        hasher.update(b"::")
        hasher.update(str(int(bigram[0])).encode("utf-8"))
        hasher.update(b"::")
        hasher.update(str(int(bigram[1])).encode("utf-8"))
        return int.from_bytes(hasher.digest()[:8], "big")

    def _sample_mask_vec(
        self,
        bigrams: torch.Tensor,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Vectorized deterministic Bernoulli masks for a batch of bigrams [B, 2]."""
        dev = _normalize_device(device if device is not None else bigrams.device)
        base_vocab, mul2, mul3, mask63, seed, threshold, excluded_dev = (
            self._get_device_state(dev)
        )

        bigrams_i64 = bigrams.to(device=dev, dtype=torch.int64)
        bigram_mix = (bigrams_i64[:, :1] * mul2) ^ (bigrams_i64[:, 1:] * mul3) ^ seed

        # Allocate [B, V] once via broadcast XOR, then mutate in-place on int64
        x = base_vocab ^ bigram_mix
        x ^= x >> 30
        x *= mul2
        x ^= x >> 27
        x *= mul3
        x ^= x >> 31
        x &= mask63

        mask = x < threshold
        if excluded_dev.numel() > 0:
            mask.index_fill_(1, excluded_dev, False)
        if dtype is not None and dtype != torch.bool:
            mask = mask.to(dtype)
        return mask

    def mask(
        self,
        bigram: Bigram,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Compute a mask vector of shape [vocab_size] for a single bigram."""
        dev = _normalize_device(device if device is not None else "cpu")
        bigrams = torch.tensor(
            [[int(bigram[0]), int(bigram[1])]], device=dev, dtype=torch.int64
        )
        return self._sample_mask_vec(bigrams, device=dev, dtype=dtype)[0]

    def mask_batch(
        self,
        bigrams: Iterable[Bigram] | torch.Tensor,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Compute mask vectors [B, vocab_size] for a batch of bigrams.

        Accepts either a [B, 2] torch.Tensor (zero-sync GPU path) or an Iterable of pairs.
        """
        out_dtype = dtype or torch.bool
        if isinstance(bigrams, torch.Tensor):
            dev = _normalize_device(device if device is not None else bigrams.device)
            if bigrams.numel() == 0:
                return torch.empty(0, self.vocab_size, device=dev, dtype=out_dtype)
            return self._sample_mask_vec(bigrams, device=dev, dtype=out_dtype)

        dev = _normalize_device(device if device is not None else "cpu")
        bigram_list = list(bigrams)
        if not bigram_list:
            return torch.empty(0, self.vocab_size, device=dev, dtype=out_dtype)
        tensor = torch.tensor(bigram_list, device=dev, dtype=torch.int64)
        return self._sample_mask_vec(tensor, device=dev, dtype=out_dtype)