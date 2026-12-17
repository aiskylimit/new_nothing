"""Hash configuration + deterministic Bernoulli mask generation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import torch

from utils.io import read_json, write_json

Bigram = Tuple[int, int]

HASH_VERSION = "bigram_hash_v1"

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


def _to_excluded_tensor(
    excluded_token_ids: Iterable[int] | torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor | None:
    if excluded_token_ids is None:
        return None
    if isinstance(excluded_token_ids, torch.Tensor):
        if excluded_token_ids.numel() == 0:
            return None
        return excluded_token_ids.to(device=device, dtype=torch.int64)
    ids = sorted({int(i) for i in excluded_token_ids})
    if not ids:
        return None
    return torch.tensor(ids, device=device, dtype=torch.int64)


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


def bigram_mask_for_ids(
    bigrams: torch.Tensor,
    seeds: torch.Tensor | int,
    cand_ids: torch.Tensor,
    gamma: float = 0.5,
    *,
    excluded_token_ids: Iterable[int] | torch.Tensor | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Bit-exact with BigramHash._sample_mask_vec, supporting per-position seeds
    and arbitrary candidate sets (full-vocab [V] or top-k [B, K]) without
    allocating [B, V].

    Shapes:
        bigrams:  [2] or [B, 2]
        seeds:    int, scalar Tensor, or [B] Tensor
        cand_ids: [K] or [B, K]
    Returns:
        [K] if bigrams is 1D, else [B, K].
    """
    if not (0.0 < float(gamma) < 1.0):
        raise ValueError("gamma must lie in (0, 1)")

    dev = _normalize_device(device if device is not None else cand_ids.device)
    squeeze_out = bigrams.ndim == 1

    bg = bigrams.to(device=dev, dtype=torch.int64)
    if squeeze_out:
        bg = bg.unsqueeze(0)

    cids = cand_ids.to(device=dev, dtype=torch.int64)
    if cids.ndim == 1:
        cids = cids.unsqueeze(0)

    mul1 = torch.tensor(_MUL1, device=dev, dtype=torch.int64)
    mul2 = torch.tensor(_MUL2, device=dev, dtype=torch.int64)
    mul3 = torch.tensor(_MUL3, device=dev, dtype=torch.int64)
    mask63 = torch.tensor(_MASK63, device=dev, dtype=torch.int64)
    threshold = torch.tensor(
        _exact_int64_threshold(float(gamma)), device=dev, dtype=torch.int64
    )

    if isinstance(seeds, int):
        sd = torch.tensor([[int(seeds) & _MASK63]], device=dev, dtype=torch.int64)
    else:
        sd = (seeds.to(device=dev, dtype=torch.int64) & mask63).reshape(-1, 1)

    bigram_mix = (bg[:, :1] * mul2) ^ (bg[:, 1:] * mul3) ^ sd
    x = (cids * mul1) ^ bigram_mix
    x ^= x >> 30
    x *= mul2
    x ^= x >> 27
    x *= mul3
    x ^= x >> 31
    x &= mask63

    mask = x < threshold
    excl = _to_excluded_tensor(excluded_token_ids, dev)
    if excl is not None:
        mask &= ~torch.isin(cids, excl)
    if dtype is not None and dtype != torch.bool:
        mask = mask.to(dtype)
    return mask[0] if squeeze_out else mask


def green_mask_for_ids(
    wgrams: torch.Tensor,
    seeds: torch.Tensor | int,
    cand_ids: torch.Tensor,
    gamma: float = 0.5,
    *,
    excluded_token_ids: Iterable[int] | torch.Tensor | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Deterministic Bernoulli green-list mask for arbitrary w-grams ([w] or [B, w])
    and candidate token sets ([K] or [B, K]) without allocating [B, V].

    Bit-exact with bigram_mask_for_ids when w == 2, and bit-exact between full-vocab
    [V] and top-k [B, K] lookups on both CPU and CUDA for any w >= 1.
    """
    if wgrams.ndim == 1 and wgrams.shape[0] == 2:
        return bigram_mask_for_ids(
            wgrams,
            seeds,
            cand_ids,
            gamma=gamma,
            excluded_token_ids=excluded_token_ids,
            device=device,
            dtype=dtype,
        )
    if wgrams.ndim == 2 and wgrams.shape[1] == 2:
        return bigram_mask_for_ids(
            wgrams,
            seeds,
            cand_ids,
            gamma=gamma,
            excluded_token_ids=excluded_token_ids,
            device=device,
            dtype=dtype,
        )

    if not (0.0 < float(gamma) < 1.0):
        raise ValueError("gamma must lie in (0, 1)")
    if wgrams.ndim not in (1, 2) or wgrams.shape[-1] < 1:
        raise ValueError(f"wgrams must have shape [w] or [B, w] with w >= 1, got {tuple(wgrams.shape)}")

    dev = _normalize_device(device if device is not None else cand_ids.device)
    squeeze_out = wgrams.ndim == 1

    wg = wgrams.to(device=dev, dtype=torch.int64)
    if squeeze_out:
        wg = wg.unsqueeze(0)

    cids = cand_ids.to(device=dev, dtype=torch.int64)
    if cids.ndim == 1:
        cids = cids.unsqueeze(0)

    mul1 = torch.tensor(_MUL1, device=dev, dtype=torch.int64)
    mul2 = torch.tensor(_MUL2, device=dev, dtype=torch.int64)
    mul3 = torch.tensor(_MUL3, device=dev, dtype=torch.int64)
    mask63 = torch.tensor(_MASK63, device=dev, dtype=torch.int64)
    threshold = torch.tensor(
        _exact_int64_threshold(float(gamma)), device=dev, dtype=torch.int64
    )

    if isinstance(seeds, int):
        sd = torch.tensor([[int(seeds) & _MASK63]], device=dev, dtype=torch.int64)
    else:
        sd = (seeds.to(device=dev, dtype=torch.int64) & mask63).reshape(-1, 1)

    h = sd.clone()
    w = wg.shape[1]
    for j in range(w):
        h = (h * mul2) ^ (wg[:, j : j + 1] * mul3) ^ (j + 1)
        h ^= h >> 30
        h *= mul1
        h ^= h >> 27

    x = (cids * mul1) ^ h
    x ^= x >> 30
    x *= mul2
    x ^= x >> 27
    x *= mul3
    x ^= x >> 31
    x &= mask63

    mask = x < threshold
    excl = _to_excluded_tensor(excluded_token_ids, dev)
    if excl is not None:
        mask &= ~torch.isin(cids, excl)
    if dtype is not None and dtype != torch.bool:
        mask = mask.to(dtype)
    return mask[0] if squeeze_out else mask


def compute_mask_sha256(mask: torch.Tensor) -> str:
    """Compute a deterministic SHA-256 digest over a boolean/uint8 mask tensor."""
    arr = mask.to(torch.uint8).cpu().contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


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
            threshold = torch.tensor(
                self._threshold_int, device=device, dtype=torch.int64
            )
            base_vocab = (
                torch.arange(self.vocab_size, device=device, dtype=torch.int64) * mul1
            ).unsqueeze(0)
            excluded_dev = self.excluded.to(device=device)
            state = (
                base_vocab,
                mul1,
                mul2,
                mul3,
                mask63,
                seed,
                threshold,
                excluded_dev,
            )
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
        base_vocab, _, mul2, mul3, mask63, seed, threshold, excluded_dev = (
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

    def mask_for_ids(
        self,
        bigrams: torch.Tensor,
        cand_ids: torch.Tensor,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Compute mask only on cand_ids ([K] or [B, K]), bit-exact with
        mask_batch(bigrams).gather(1, cand_ids) without allocating [B, V].
        Uses cached GPU constants for zero-sync decode in LogitsProcessor."""
        dev = _normalize_device(device if device is not None else cand_ids.device)
        _, mul1, mul2, mul3, mask63, seed, threshold, excluded_dev = (
            self._get_device_state(dev)
        )

        squeeze_out = bigrams.ndim == 1
        bg = bigrams.to(device=dev, dtype=torch.int64)
        if squeeze_out:
            bg = bg.unsqueeze(0)

        cids = cand_ids.to(device=dev, dtype=torch.int64)
        if cids.ndim == 1:
            cids = cids.unsqueeze(0)

        bigram_mix = (bg[:, :1] * mul2) ^ (bg[:, 1:] * mul3) ^ seed
        x = (cids * mul1) ^ bigram_mix
        x ^= x >> 30
        x *= mul2
        x ^= x >> 27
        x *= mul3
        x ^= x >> 31
        x &= mask63

        mask = x < threshold
        if excluded_dev.numel() > 0:
            mask &= ~torch.isin(cids, excluded_dev)
        if dtype is not None and dtype != torch.bool:
            mask = mask.to(dtype)
        return mask[0] if squeeze_out else mask