"""Periodic bulk on-policy rollout pool for RIVAD."""

import random

import torch

from common.batching import pack_trajectories


class OnPolicyRolloutPool:
    """CPU-backed bulk rollout pool refreshed in large vLLM batches.

    Trajectories are stored unpadded on CPU as plain Python token-ID lists and
    packed only to the active microbatch width on pop to avoid wasted padding
    and keep GPU memory bounded.
    """

    def __init__(
        self,
        dataset,
        rank,
        world_size,
        pad_id,
        model_type,
        max_length,
        pool_size=128,
        max_age=50,
        seed=42,
    ):
        if pool_size < 1:
            raise ValueError(f"pool_size must be >= 1, got {pool_size}")
        if max_age < 0:
            raise ValueError(f"max_age must be >= 0, got {max_age}")
        if len(dataset) < 1:
            raise ValueError("dataset must be non-empty")

        self.dataset = dataset
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.pad_id = pad_id
        self.model_type = model_type
        self.max_length = max_length
        self.pool_size = int(pool_size)
        self.max_age = int(max_age)

        self._rng = random.Random(int(seed) + 10007 + self.rank)
        indices = list(range(self.rank, len(dataset), self.world_size))
        if not indices:
            indices = list(range(len(dataset)))
        self._base_indices = indices
        self._prompt_order = []
        self._cursor = 0

        # Single-use (prompt_ids, response_ids) entries stored unpadded on CPU.
        self._entries = []
        self.refill_step = None

        self.total_refills = 0
        self.total_generated = 0
        self.total_popped = 0

    def __len__(self):
        return len(self._entries)

    def flush(self):
        self._entries.clear()
        self.refill_step = None

    def is_stale(self, global_step):
        return (
            self.refill_step is not None
            and self.max_age > 0
            and (global_step - self.refill_step) >= self.max_age
        )

    def needs_refill(self, batch_size, global_step):
        return len(self._entries) < batch_size or self.is_stale(global_step)

    def _next_prompt_ids(self, count):
        samples = getattr(self.dataset, "samples", None)
        prompts = []
        while len(prompts) < count:
            if self._cursor >= len(self._prompt_order):
                self._prompt_order = list(self._base_indices)
                self._rng.shuffle(self._prompt_order)
                self._cursor = 0
            idx = self._prompt_order[self._cursor]
            self._cursor += 1
            if samples is not None:
                prompt_ids = list(samples[idx][0]["prompt_ids"])
            else:
                prompt_ids = list(self.dataset[idx][0]["prompt_ids"])
            prompts.append(prompt_ids)
        return prompts

    def refill(self, model, generator, device, global_step, batch_size):
        self.flush()
        target = max(self.pool_size, int(batch_size))
        prompt_id_lists = self._next_prompt_ids(target)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        pairs = generator.run_sample_prompts(model, prompt_id_lists, device)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._entries = list(pairs)
        self._rng.shuffle(self._entries)
        self.refill_step = global_step
        self.total_refills += 1
        self.total_generated += len(pairs)
        return len(pairs)

    def pop_batch(self, batch_size, device):
        if len(self._entries) < batch_size:
            raise RuntimeError(
                f"Rollout pool has {len(self._entries)} entries, fewer than batch_size={batch_size}"
            )

        picked = self._entries[-batch_size:]
        del self._entries[-batch_size:]
        self.total_popped += batch_size

        prompts = [p for p, _ in picked]
        responses = [r for _, r in picked]
        return pack_trajectories(
            prompts, responses, self.pad_id, self.model_type, self.max_length, device
        )
