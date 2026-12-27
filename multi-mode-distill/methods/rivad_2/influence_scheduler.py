"""Symmetric-KD Online Adam-Preconditioned Influence Short-Block Scheduler (RIVAD-2)."""

from __future__ import annotations

import json
import math
import os
import random
import time
from contextlib import contextmanager, nullcontext
import functools
from typing import Any, Callable

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.utils.checkpoint as torch_checkpoint

from common.checkpoints import append_json
from common.utils import print_rank, save_rank
from data_utils.lm_datasets import _pack_example
from methods.distillm.loss import skewed_reverse_kl_loss
from methods.rivad.losses import align_response_logits
from methods.rivad.on_policy import PromptCursor, StudentGenBlockDataset, _extract_base_sample
from methods.rivad.scheduler import teacher_batch_for_response
from methods.rivad.self_distill import prepare_self_distill_batches
from methods.rivad_2.arguments import MODES


def _normalize_device(device: torch.device | int | str) -> torch.device:
    if isinstance(device, int):
        return torch.device(f"cuda:{device}")
    return torch.device(device)


def _unwrap_module(model: nn.Module) -> nn.Module:
    current = model
    while hasattr(current, "module"):
        current = current.module
    return current


def _is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def _get_trainable_named_params(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    raw = _unwrap_module(model)
    return [(name, p) for name, p in raw.named_parameters() if p.requires_grad]


@contextmanager
def _deterministic_grad_mode(raw_model: nn.Module, keep_checkpointing: bool = False):
    """Disable Dropout deterministically; use non-reentrant checkpointing if keeping checkpointing.

    PyTorch's reentrant checkpoint (`use_reentrant=True`, HF default) does NOT return weight
    gradients to `torch.autograd.grad(..., inputs=params)`, silently returning `None` when
    `allow_unused=True`. Temporarily swapping `_gradient_checkpointing_func` to
    `use_reentrant=False` makes `torch.autograd.grad` exact while preserving VRAM savings.
    """
    was_training = raw_model.training
    dropout_states: list[tuple[nn.Module, bool]] = []
    ckpt_funcs: list[tuple[nn.Module, Any]] = []
    if keep_checkpointing:
        raw_model.train(True)
        non_reentrant_ckpt = functools.partial(torch_checkpoint.checkpoint, use_reentrant=False)
        for module in raw_model.modules():
            if isinstance(
                module, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)
            ):
                dropout_states.append((module, module.training))
                module.eval()
            if hasattr(module, "_gradient_checkpointing_func"):
                ckpt_funcs.append((module, module._gradient_checkpointing_func))
                module._gradient_checkpointing_func = non_reentrant_ckpt
    else:
        raw_model.eval()
    try:
        yield
    finally:
        for module, orig_fn in ckpt_funcs:
            module._gradient_checkpointing_func = orig_fn
        for module, state in dropout_states:
            module.train(state)
        raw_model.train(was_training)


class SecondMomentTracker:
    """Tracks AdamW second moment v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2.

    Uses lightweight autograd tensor hooks during training `model.backward(loss)` to
    accumulate exact micro-batch gradients before DeepSpeed clears `p.grad`, then
    all-reduces across DP ranks at optimizer boundaries. This avoids any reliance on
    DeepSpeed ZeRO-1/2 internal flat optimizer buffers and guarantees identical v_hat
    on every rank.
    """

    def __init__(
        self,
        model: nn.Module,
        beta2: float = 0.999,
        eps: float = 1e-8,
        clip_grad: float = 1.0,
        gpu_param_limit: int = 100_000_000,
    ):
        if not (0.0 < beta2 < 1.0):
            raise ValueError("beta2 must be in (0, 1)")
        if eps <= 0.0:
            raise ValueError("eps must be > 0")
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.clip_grad = float(clip_grad)
        self.step = 0
        self._capture_enabled = False
        self._handles: list[Any] = []
        self._warned_missing_grad = False

        named_params = _get_trainable_named_params(model)
        total_elems = sum(p.numel() for _, p in named_params)
        self.offload_to_cpu = total_elems > gpu_param_limit
        self.exp_avg_sq: dict[str, torch.Tensor] = {}
        self._grad_accum: dict[str, torch.Tensor] = {}
        self._has_accum: dict[str, bool] = {}

        for name, p in named_params:
            storage_device = torch.device("cpu") if self.offload_to_cpu else p.device
            self.exp_avg_sq[name] = torch.zeros(p.shape, dtype=torch.float32, device=storage_device)
            self._grad_accum[name] = torch.zeros(p.shape, dtype=torch.float32, device=storage_device)
            self._has_accum[name] = False
            self._register_param_hook(name, p)

    def _register_param_hook(self, name: str, param: nn.Parameter) -> None:
        def _hook(grad: torch.Tensor):
            if self._capture_enabled and grad is not None:
                buf = self._grad_accum[name]
                buf.add_(grad.detach().to(device=buf.device, dtype=torch.float32))
                self._has_accum[name] = True
            return None

        self._handles.append(param.register_hook(_hook))

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    @contextmanager
    def capture_training_backward(self):
        """Enable gradient capture strictly around training `model.backward(loss)`."""
        prev = self._capture_enabled
        self._capture_enabled = True
        try:
            yield
        finally:
            self._capture_enabled = prev

    @torch.no_grad()
    def reset_accum(self) -> None:
        for name, buf in self._grad_accum.items():
            buf.zero_()
            self._has_accum[name] = False

    @torch.no_grad()
    def update_from_grads(self, named_grads: dict[str, torch.Tensor]) -> bool:
        """Update v_t from a mapping {param_name: grad_tensor} (already DP-averaged)."""
        if not named_grads:
            return False

        # Match AdamW + clip_grad_norm_ order: clip global L2 norm before squaring.
        total_norm_sq = 0.0
        for name, g in named_grads.items():
            if name in self.exp_avg_sq and g is not None:
                total_norm_sq += float(torch.sum(g.detach().float().square()).item())
        total_norm = math.sqrt(total_norm_sq)
        clip_coef = 1.0
        if self.clip_grad > 0.0 and total_norm > self.clip_grad:
            clip_coef = self.clip_grad / (total_norm + 1e-12)

        self.step += 1
        beta2 = self.beta2
        one_minus_beta2 = 1.0 - beta2
        for name, v in self.exp_avg_sq.items():
            g = named_grads.get(name)
            if g is None:
                v.mul_(beta2)
                continue
            g_f32 = g.detach().to(device=v.device, dtype=torch.float32)
            if clip_coef < 1.0:
                g_f32 = g_f32 * clip_coef
            v.mul_(beta2).addcmul_(g_f32, g_f32, value=one_minus_beta2)
        return True

    @torch.no_grad()
    def finalize_step(
        self,
        device: torch.device | int | str,
        loss_scale: float = 1.0,
        grad_accum_divisor: float = 1.0,
    ) -> bool:
        """All-reduce captured micro-batch gradients at optimizer boundary and update v_t.

        Note: DeepSpeed's `model.backward(loss)` already divides `loss` by
        `gradient_accumulation_steps` before autograd (so `grad_accum_divisor=1.0` for
        DeepSpeed). For plain PyTorch loops that do not pre-divide `loss`, pass
        `grad_accum_divisor=gradient_accumulation_steps`.
        """
        target_device = _normalize_device(device)
        any_captured = any(self._has_accum.values())
        if not any_captured:
            if not self._warned_missing_grad:
                print_rank(
                    "[RIVAD-2 WARNING] SecondMomentTracker captured no training gradients; "
                    "falling back to identity preconditioner P_t = I until gradients appear."
                )
                self._warned_missing_grad = True
            self.reset_accum()
            return False

        world_size = dist.get_world_size() if _is_distributed() else 1
        scale_denom = float(world_size) * max(1e-12, float(loss_scale)) * max(1.0, float(grad_accum_divisor))

        reduced_grads: dict[str, torch.Tensor] = {}
        for name, buf in self._grad_accum.items():
            if _is_distributed():
                if buf.device.type != target_device.type:
                    tmp = buf.to(device=target_device)
                    dist.all_reduce(tmp, op=dist.ReduceOp.SUM)
                    tmp.div_(scale_denom)
                    reduced_grads[name] = tmp.to(device=buf.device)
                else:
                    dist.all_reduce(buf, op=dist.ReduceOp.SUM)
                    buf.div_(scale_denom)
                    reduced_grads[name] = buf
            else:
                buf.div_(scale_denom)
                reduced_grads[name] = buf

        updated = self.update_from_grads(reduced_grads)
        self.reset_accum()
        return updated

    @torch.no_grad()
    def precondition_and_score(
        self,
        g_val: dict[str, torch.Tensor],
        g_mode: dict[str, torch.Tensor],
        clip_grad: float | None = None,
    ) -> dict[str, float]:
        """Compute u_m = P_t * clip_C(g_m) and s = g_val^T u_m strictly in float32.

        Both g_val and g_mode must already be DP-reduced (identical across ranks).
        Coordinates with zero historical second moment (e.g. un-updated parameters)
        fall back to unscaled g_m instead of dividing by eps (avoiding 1e8 blowup).
        """
        max_norm = self.clip_grad if clip_grad is None else float(clip_grad)
        g_norm_sq = 0.0
        for name, g in g_mode.items():
            if g is not None:
                g_norm_sq += float(torch.sum(g.float().square()).item())
        g_norm = math.sqrt(g_norm_sq)
        clip_coef = 1.0
        if max_norm > 0.0 and g_norm > max_norm:
            clip_coef = max_norm / (g_norm + 1e-12)

        bias_correction2 = 1.0 - (self.beta2 ** self.step) if self.step > 0 else 0.0
        use_precond = self.step > 0 and bias_correction2 > 0.0

        dot = 0.0
        u_norm_sq = 0.0
        val_norm_sq = 0.0
        for name, g_m in g_mode.items():
            g_v = g_val.get(name)
            if g_m is None or g_v is None:
                continue
            g_m_f32 = g_m.float()
            if clip_coef < 1.0:
                g_m_f32 = g_m_f32 * clip_coef
            if use_precond and name in self.exp_avg_sq:
                v_hat = (
                    self.exp_avg_sq[name].to(device=g_m_f32.device, dtype=torch.float32)
                    / bias_correction2
                )
                has_v = v_hat > 0.0
                if bool(has_v.all()):
                    u_m = g_m_f32 / (torch.sqrt(v_hat) + self.eps)
                elif bool(has_v.any()):
                    u_m = torch.where(has_v, g_m_f32 / (torch.sqrt(v_hat.clamp_min(0.0)) + self.eps), g_m_f32)
                else:
                    u_m = g_m_f32
            else:
                u_m = g_m_f32

            g_v_f32 = g_v.to(device=u_m.device, dtype=torch.float32)
            dot += float(torch.sum(g_v_f32 * u_m).item())
            u_norm_sq += float(torch.sum(u_m.square()).item())
            val_norm_sq += float(torch.sum(g_v_f32.square()).item())

        u_norm = math.sqrt(u_norm_sq)
        val_norm = math.sqrt(val_norm_sq)
        cosine = dot / (val_norm * u_norm + 1e-12)
        return {
            "score": dot,
            "g_norm": g_norm,
            "g_clipped_norm": g_norm * clip_coef,
            "u_norm": u_norm,
            "val_norm": val_norm,
            "cosine_diag": cosine,
        }


def _autocast_context(args, raw_model: nn.Module, device: torch.device | int | str):
    """Use autocast only when parameters are fp32 while bf16/fp16 is enabled.

    When DeepSpeed has already cast model parameters natively to bf16/fp16, match the
    training loop by running without redundant autocast.
    """
    target_device = _normalize_device(device)
    if target_device.type != "cuda":
        return nullcontext()
    first_param = next(raw_model.parameters(), None)
    if first_param is not None and first_param.dtype in (torch.bfloat16, torch.float16):
        return nullcontext()
    if getattr(args, "bf16", False):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if getattr(args, "fp16", False):
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _collate_canonical_indices(dataset, indices: list[int]):
    if not indices:
        return None
    items = [dataset[idx] for idx in indices]
    return dataset.collate(items)


def _pack_rollout_pairs(
    pairs: list[tuple[list[int], list[int]]],
    base_dataset,
    tokenizer,
    self_distill_metas: list[tuple[Any, Any]] | None = None,
) -> list[dict[str, Any]]:
    eos_id = getattr(tokenizer, "eos_token_id", None)
    packed_samples: list[dict[str, Any]] = []
    for row_idx, (p_ids, r_ids) in enumerate(pairs):
        if not r_ids and eos_id is not None:
            r_ids = [eos_id]
        packed = _pack_example(
            p_ids,
            r_ids,
            base_dataset.max_length,
            base_dataset.max_prompt_length,
            response="",
            marker_count=0,
        )
        if self_distill_metas is not None:
            steps, record = self_distill_metas[row_idx]
            packed["self_distill_steps"] = steps
            packed["self_distill_record"] = record
        packed_samples.append(packed)
    return packed_samples


def _chunk_list(items: list[Any], chunk_size: int) -> list[list[Any]]:
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def _align_count_for_dp(requested: int, available: int, dp_world_size: int, label: str) -> int:
    if available < dp_world_size:
        raise ValueError(
            f"{label} requires at least {dp_world_size} samples (one per GPU rank), got {available}"
        )
    count = min(int(requested), int(available))
    if dp_world_size > 1:
        count = max(dp_world_size, (count // dp_world_size) * dp_world_size)
    return count


def _compute_token_weighted_autograd_grads(
    args,
    model: nn.Module,
    micro_batches: list[Any],
    loss_and_token_count_fn: Callable[[nn.Module, Any], tuple[torch.Tensor, int]],
    device: torch.device,
    offload_to_cpu: bool = False,
) -> tuple[dict[str, torch.Tensor], float]:
    """Compute exact token-weighted global gradient via torch.autograd.grad without touching p.grad.

    Disables Dropout deterministically while keeping HF gradient checkpointing active when
    `--gradient-checkpointing` is enabled, bounding peak VRAM during probing.
    """
    raw_model = _unwrap_module(model)
    named_params = _get_trainable_named_params(raw_model)
    param_names = [name for name, _ in named_params]
    params = [p for _, p in named_params]

    keep_ckpt = bool(getattr(args, "gradient_checkpointing", False))

    def _run_pass(use_ckpt: bool) -> tuple[list[torch.Tensor], float, int, int]:
        acc_grads = [torch.zeros(p.shape, dtype=torch.float32, device=p.device) for p in params]
        local_loss_weighted_sum = 0.0
        local_token_count = 0
        non_none_grad_hits = 0

        with _deterministic_grad_mode(raw_model, keep_checkpointing=use_ckpt):
            for batch in micro_batches:
                with _autocast_context(args, raw_model, device):
                    loss, token_count = loss_and_token_count_fn(raw_model, batch)
                if token_count <= 0:
                    continue
                weighted_loss = loss * float(token_count)
                grads = torch.autograd.grad(
                    weighted_loss,
                    params,
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=True,
                )
                batch_hits = 0
                for idx, grad in enumerate(grads):
                    if grad is not None:
                        acc_grads[idx].add_(grad.detach().float())
                        batch_hits += 1
                non_none_grad_hits += batch_hits
                local_loss_weighted_sum += float(loss.detach().item()) * float(token_count)
                local_token_count += int(token_count)
                if use_ckpt and batch_hits == 0:
                    # Reentrant checkpointing did not populate autograd.grad; abort early to retry.
                    break
        return acc_grads, local_loss_weighted_sum, local_token_count, non_none_grad_hits

    acc_grads, local_loss_weighted_sum, local_token_count, non_none_grad_hits = _run_pass(keep_ckpt)
    if keep_ckpt and local_token_count > 0 and non_none_grad_hits == 0:
        print_rank(
            "[RIVAD-2 WARNING] autograd.grad returned all None with gradient_checkpointing enabled; "
            "retrying probe pass with eval() (checkpointing disabled)."
        )
        acc_grads, local_loss_weighted_sum, local_token_count, non_none_grad_hits = _run_pass(False)

    if local_token_count > 0 and non_none_grad_hits == 0:
        raise RuntimeError(
            "torch.autograd.grad returned all-None gradients for trainable parameters during RIVAD-2 probe"
        )

    stats = torch.tensor(
        [local_loss_weighted_sum, float(local_token_count)], dtype=torch.float64, device=device
    )
    if _is_distributed():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        for grad in acc_grads:
            dist.all_reduce(grad, op=dist.ReduceOp.SUM)

    global_tokens = max(1.0, float(stats[1].item()))
    global_mean_loss = float(stats[0].item()) / global_tokens

    result: dict[str, torch.Tensor] = {}
    for name, grad in zip(param_names, acc_grads):
        grad.div_(global_tokens)
        result[name] = grad.cpu() if offload_to_cpu else grad
    return result, global_mean_loss


def _srkl_on_aligned(
    student_logits: torch.Tensor,
    student_labels: torch.Tensor,
    teacher_logits: torch.Tensor,
    teacher_labels: torch.Tensor,
    skew_alpha: float,
) -> tuple[torch.Tensor, int]:
    s_logits, t_logits, resp_labels = align_response_logits(
        student_logits, student_labels, teacher_logits, teacher_labels
    )
    token_count = int((resp_labels != -100).sum().item())
    if token_count <= 0:
        return student_logits.reshape(-1)[:0].sum().float(), 0
    loss = skewed_reverse_kl_loss(
        s_logits, t_logits, {"label": resp_labels}, skew_alpha=skew_alpha
    )
    return loss, token_count


class SymmetricDevProbe:
    """Maintains D_val^canon and periodically-refreshed greedy D_val^roll for L_val^sym."""

    def __init__(
        self,
        args,
        dev_dataset,
        tokenizer,
        dp_rank: int = 0,
        dp_world_size: int = 1,
    ):
        self.args = args
        self.dev_dataset = dev_dataset
        self.tokenizer = tokenizer
        self.dp_rank = int(dp_rank)
        self.dp_world_size = int(dp_world_size)
        self.pad_id = (
            tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        )

        dev_len = len(dev_dataset)
        rng = random.Random(int(args.self_distill_eval_seed))
        all_indices = list(range(dev_len))
        rng.shuffle(all_indices)

        canon_n = _align_count_for_dp(
            args.influence_val_canon_size, dev_len, self.dp_world_size, "D_val^canon"
        )
        roll_n = _align_count_for_dp(
            args.influence_val_roll_size, dev_len, self.dp_world_size, "D_val^roll"
        )
        self.canon_indices = all_indices[:canon_n]
        self.roll_indices = all_indices[:roll_n]

        self.local_canon_indices = self.canon_indices[self.dp_rank :: self.dp_world_size]
        self.local_roll_indices = self.roll_indices[self.dp_rank :: self.dp_world_size]

        self.refresh_every = int(args.influence_val_roll_refresh_blocks)
        self._last_refresh_block: int | None = None
        self._roll_samples: list[dict[str, Any]] | None = None

    def _probe_micro_bs(self) -> int:
        if int(self.args.influence_probe_batch_size) > 0:
            return int(self.args.influence_probe_batch_size)
        return max(1, min(int(self.args.batch_size), 2))

    def maybe_refresh_rollouts(
        self,
        model: nn.Module,
        student_generator,
        device: torch.device,
        block_idx: int,
    ) -> bool:
        needs_refresh = (
            self._roll_samples is None
            or self._last_refresh_block is None
            or (block_idx - self._last_refresh_block) >= self.refresh_every
        )
        if not needs_refresh:
            return False

        prompt_id_lists = [
            list(_extract_base_sample(self.dev_dataset, idx)["prompt_ids"])
            for idx in self.local_roll_indices
        ]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        pairs = student_generator.run_sample_prompts(
            model, prompt_id_lists, device, do_sample=False
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self._roll_samples = _pack_rollout_pairs(pairs, self.dev_dataset, self.tokenizer)
        self._last_refresh_block = int(block_idx)
        return True

    def compute_val_grad(
        self,
        model: nn.Module,
        teacher_model: nn.Module,
        student_generator,
        device: torch.device,
        block_idx: int,
        offload_to_cpu: bool = False,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        refreshed = self.maybe_refresh_rollouts(model, student_generator, device, block_idx)
        micro_bs = self._probe_micro_bs()
        skew_alpha = float(self.args.probe_skew_alpha)

        # 1. Canonical support D_val^canon
        canon_chunks = _chunk_list(self.local_canon_indices, micro_bs)
        canon_batches = [
            _collate_canonical_indices(self.dev_dataset, chunk) for chunk in canon_chunks
        ]

        def _canon_loss_fn(raw_model, batch):
            model_batch, no_model_batch, gen_data, _, _ = batch
            self.dev_dataset.move_to_device(model_batch, no_model_batch, gen_data, device)
            t_model_batch = teacher_batch_for_response(self.args, model_batch)
            student_out = raw_model(**model_batch, use_cache=False, return_dict=True)
            with torch.no_grad():
                teacher_out = teacher_model(**t_model_batch, use_cache=False, return_dict=True)
            return _srkl_on_aligned(
                student_out.logits,
                no_model_batch["label"],
                teacher_out.logits,
                no_model_batch["label"],
                skew_alpha,
            )

        g_canon, canon_loss = _compute_token_weighted_autograd_grads(
            self.args,
            model,
            canon_batches,
            _canon_loss_fn,
            device,
            offload_to_cpu=offload_to_cpu,
        )

        # 2. On-policy rollout support D_val^roll
        roll_ds = StudentGenBlockDataset(
            self._roll_samples or [], self.pad_id, self.args.model_type, include_self_distill_meta=False
        )
        roll_chunks = _chunk_list(self._roll_samples or [], micro_bs)
        roll_batches = [roll_ds.collate(chunk) for chunk in roll_chunks]

        def _roll_loss_fn(raw_model, batch):
            model_batch, no_model_batch = batch
            StudentGenBlockDataset.move_to_device(model_batch, no_model_batch, device)
            t_model_batch = teacher_batch_for_response(self.args, model_batch)
            student_out = raw_model(**model_batch, use_cache=False, return_dict=True)
            with torch.no_grad():
                teacher_out = teacher_model(**t_model_batch, use_cache=False, return_dict=True)
            return _srkl_on_aligned(
                student_out.logits,
                no_model_batch["label"],
                teacher_out.logits,
                no_model_batch["label"],
                skew_alpha,
            )

        g_roll, roll_loss = _compute_token_weighted_autograd_grads(
            self.args,
            model,
            roll_batches,
            _roll_loss_fn,
            device,
            offload_to_cpu=offload_to_cpu,
        )

        # Equal-weight symmetric combination: g_val = 0.5 * g_canon + 0.5 * g_roll.
        g_val: dict[str, torch.Tensor] = {}
        for name in g_canon:
            g_val[name] = 0.5 * g_canon[name] + 0.5 * g_roll[name]
        del g_canon, g_roll

        info = {
            "val_canon_srkl": float(canon_loss),
            "val_roll_srkl": float(roll_loss),
            "val_sym_srkl": 0.5 * float(canon_loss) + 0.5 * float(roll_loss),
            "val_roll_refreshed": bool(refreshed),
            "val_canon_size": len(self.canon_indices),
            "val_roll_size": len(self.roll_indices),
        }
        return g_val, info


def probe_three_modes(
    args,
    tokenizer,
    model: nn.Module,
    teacher_model: nn.Module,
    student_generator,
    train_dataset,
    probe_cursor: PromptCursor,
    g_val: dict[str, torch.Tensor],
    moment_tracker: SecondMomentTracker,
    device: torch.device,
    block_idx: int,
    dp_rank: int = 0,
    dp_world_size: int = 1,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Shared-rollout paired probing for off_policy, self_distill (Zero-Copy), and on_policy."""
    probe_n = _align_count_for_dp(
        args.influence_probe_size, len(train_dataset), dp_world_size, "X_probe"
    )
    probe_indices = probe_cursor.take(probe_n)
    local_indices = probe_indices[dp_rank::dp_world_size]

    micro_bs = (
        int(args.influence_probe_batch_size)
        if int(args.influence_probe_batch_size) > 0
        else max(1, min(int(args.batch_size), 2))
    )
    skew_alpha = float(args.probe_skew_alpha)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # Extract shared prompts & self-distill metadata once.
    local_prompt_ids: list[list[int]] = []
    local_self_metas: list[tuple[Any, Any]] = []
    for idx in local_indices:
        base_sample = _extract_base_sample(train_dataset, idx)
        local_prompt_ids.append(list(base_sample["prompt_ids"]))
        local_self_metas.append(
            (base_sample["self_distill_steps"], base_sample["self_distill_record"])
        )

    # 1-shot shared rollout used for BOTH self_distill and on_policy (unfiltered).
    gen_started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    rollout_pairs = student_generator.run_sample_prompts(
        model, local_prompt_ids, device, do_sample=True
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    probe_gen_seconds = time.perf_counter() - gen_started

    rollout_samples = _pack_rollout_pairs(
        rollout_pairs, train_dataset, tokenizer, self_distill_metas=local_self_metas
    )
    rollout_ds = StudentGenBlockDataset(
        rollout_samples, pad_id, args.model_type, include_self_distill_meta=True
    )

    raw_scores: dict[str, float] = {}
    mode_diags: dict[str, dict[str, float]] = {}

    # 1) off_policy probe: canonical (x, y+) + Teacher SRKL
    canon_batches = [
        _collate_canonical_indices(train_dataset, chunk)
        for chunk in _chunk_list(local_indices, micro_bs)
    ]

    def _off_loss_fn(raw_model, batch):
        model_batch, no_model_batch, gen_data, _, _ = batch
        train_dataset.move_to_device(model_batch, no_model_batch, gen_data, device)
        t_model_batch = teacher_batch_for_response(args, model_batch)
        student_out = raw_model(**model_batch, use_cache=False, return_dict=True)
        with torch.no_grad():
            teacher_out = teacher_model(**t_model_batch, use_cache=False, return_dict=True)
        return _srkl_on_aligned(
            student_out.logits,
            no_model_batch["label"],
            teacher_out.logits,
            no_model_batch["label"],
            skew_alpha,
        )

    g_off, off_loss = _compute_token_weighted_autograd_grads(
        args,
        model,
        canon_batches,
        _off_loss_fn,
        device,
        offload_to_cpu=moment_tracker.offload_to_cpu,
    )
    off_metrics = moment_tracker.precondition_and_score(g_val, g_off, clip_grad=args.clip_grad)
    off_metrics["probe_srkl"] = float(off_loss)
    raw_scores["off_policy"] = float(off_metrics["score"])
    mode_diags["off_policy"] = off_metrics
    del g_off

    # 2) self_distill probe: shared rollout (x, y_hat) + Zero-Copy privileged student SRKL
    rollout_chunks = _chunk_list(rollout_samples, micro_bs)
    rollout_batches = [rollout_ds.collate(chunk) for chunk in rollout_chunks]
    probe_ctx_rng = random.Random(int(args.self_distill_eval_seed) + 997 * int(block_idx) + dp_rank)

    def _self_loss_fn(raw_model, batch):
        model_batch, no_model_batch = batch
        StudentGenBlockDataset.move_to_device(model_batch, no_model_batch, device)
        s_batch, s_meta, ref_batch, ref_meta = prepare_self_distill_batches(
            args, tokenizer, model_batch, no_model_batch, probe_ctx_rng
        )
        # Zero-Copy: at block boundary theta_ref == theta_t, run no_grad directly on raw_model.
        # Temporarily disable gradient_checkpointing flags during no_grad ref forward to avoid
        # PyTorch checkpoint warnings and unnecessary checkpoint wrapper overhead.
        ckpt_flags: list[tuple[nn.Module, bool]] = []
        for module in raw_model.modules():
            if getattr(module, "gradient_checkpointing", False):
                ckpt_flags.append((module, bool(module.gradient_checkpointing)))
                module.gradient_checkpointing = False
        try:
            with torch.no_grad():
                ref_out = raw_model(**ref_batch, use_cache=False, return_dict=True)
        finally:
            for module, flag in ckpt_flags:
                module.gradient_checkpointing = flag
        student_out = raw_model(**s_batch, use_cache=False, return_dict=True)
        return _srkl_on_aligned(
            student_out.logits,
            s_meta["label"],
            ref_out.logits,
            ref_meta["label"],
            skew_alpha,
        )

    g_self, self_loss = _compute_token_weighted_autograd_grads(
        args,
        model,
        rollout_batches,
        _self_loss_fn,
        device,
        offload_to_cpu=moment_tracker.offload_to_cpu,
    )
    self_metrics = moment_tracker.precondition_and_score(g_val, g_self, clip_grad=args.clip_grad)
    self_metrics["probe_srkl"] = float(self_loss)
    raw_scores["self_distill"] = float(self_metrics["score"])
    mode_diags["self_distill"] = self_metrics
    del g_self

    # 3) on_policy probe: exact same shared rollout (x, y_hat) + Teacher SRKL
    def _on_loss_fn(raw_model, batch):
        model_batch, no_model_batch = batch
        StudentGenBlockDataset.move_to_device(model_batch, no_model_batch, device)
        t_model_batch = teacher_batch_for_response(args, model_batch)
        student_out = raw_model(**model_batch, use_cache=False, return_dict=True)
        with torch.no_grad():
            teacher_out = teacher_model(**t_model_batch, use_cache=False, return_dict=True)
        return _srkl_on_aligned(
            student_out.logits,
            no_model_batch["label"],
            teacher_out.logits,
            no_model_batch["label"],
            skew_alpha,
        )

    g_on, on_loss = _compute_token_weighted_autograd_grads(
        args,
        model,
        rollout_batches,
        _on_loss_fn,
        device,
        offload_to_cpu=moment_tracker.offload_to_cpu,
    )
    on_metrics = moment_tracker.precondition_and_score(g_val, g_on, clip_grad=args.clip_grad)
    on_metrics["probe_srkl"] = float(on_loss)
    raw_scores["on_policy"] = float(on_metrics["score"])
    mode_diags["on_policy"] = on_metrics
    del g_on

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    probe_info = {
        "probe_size": probe_n,
        "probe_gen_seconds": probe_gen_seconds,
        "mode_diagnostics": mode_diags,
    }
    return raw_scores, probe_info


class InfluenceBlockScheduler:
    """Short-block mode scheduler using Shared-Scale Normalization + EMA + Argmax (+ Hysteresis)."""

    MODES = MODES

    def __init__(
        self,
        ema_gamma: float = 0.6,
        hysteresis: float = 0.0,
        eps: float = 1e-12,
    ):
        if not math.isfinite(ema_gamma) or not (0.0 <= ema_gamma < 1.0):
            raise ValueError("ema_gamma must be finite and in [0, 1)")
        if not math.isfinite(hysteresis) or hysteresis < 0.0:
            raise ValueError("hysteresis must be finite and >= 0")
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError("eps must be finite and > 0")

        self.ema_gamma = float(ema_gamma)
        self.hysteresis = float(hysteresis)
        self.eps = float(eps)

        self.ema_scores: dict[str, float] | None = None
        self.last_mode: str | None = None
        self.block_counts = dict.fromkeys(MODES, 0)
        self.step_counts = dict.fromkeys(MODES, 0)

    def decide_next_mode(self, raw_scores: dict[str, float]) -> tuple[str, dict[str, Any]]:
        for mode in MODES:
            if mode not in raw_scores:
                raise ValueError(f"Missing raw influence score for mode {mode!r}")
            if not math.isfinite(raw_scores[mode]):
                raise FloatingPointError(f"Non-finite raw influence score for mode {mode!r}")

        scale = max(abs(float(raw_scores[m])) for m in MODES) + self.eps
        norm_scores = {m: float(raw_scores[m]) / scale for m in MODES}

        if self.ema_scores is None:
            self.ema_scores = dict(norm_scores)
        else:
            g = self.ema_gamma
            self.ema_scores = {
                m: g * self.ema_scores[m] + (1.0 - g) * norm_scores[m] for m in MODES
            }

        best_mode = max(MODES, key=lambda m: self.ema_scores[m])
        if (
            self.hysteresis > 0.0
            and self.last_mode is not None
            and best_mode != self.last_mode
            and (self.ema_scores[best_mode] - self.ema_scores[self.last_mode]) <= self.hysteresis
        ):
            selected_mode = self.last_mode
            reason = "hysteresis_hold"
        else:
            selected_mode = best_mode
            reason = "highest_influence"

        self.block_counts[selected_mode] += 1
        self.last_mode = selected_mode

        info = {
            "selected_mode": selected_mode,
            "best_candidate": best_mode,
            "reason": reason,
            "raw_scores": {m: float(raw_scores[m]) for m in MODES},
            "shared_scale": float(scale),
            "norm_scores": dict(norm_scores),
            "ema_scores": dict(self.ema_scores),
            "ema_gamma": self.ema_gamma,
            "hysteresis": self.hysteresis,
            "block_counts": self.block_counts.copy(),
            "step_counts": self.step_counts.copy(),
        }
        return selected_mode, info

    def record_warmup_block(self):
        self.block_counts["off_policy"] += 1
        self.last_mode = "off_policy"

    def record_step(self, mode: str):
        if mode not in self.step_counts:
            raise ValueError(f"Unknown distillation mode: {mode}")
        self.step_counts[mode] += 1


def _broadcast_mode(mode: str, device: torch.device | int | str) -> str:
    if not _is_distributed():
        return mode
    routing_device = _normalize_device(device) if dist.get_backend() == "nccl" else torch.device("cpu")
    mode_id = MODES.index(mode) if dist.get_rank() == 0 else 0
    decision = torch.tensor(mode_id, dtype=torch.long, device=routing_device)
    dist.broadcast(decision, src=0)
    return MODES[int(decision.item())]


def run_influence_block_decision(
    args,
    tokenizer,
    model: nn.Module,
    teacher_model: nn.Module,
    student_generator,
    train_dataset,
    dev_probe: SymmetricDevProbe,
    probe_cursor: PromptCursor,
    moment_tracker: SecondMomentTracker,
    scheduler: InfluenceBlockScheduler,
    device: torch.device,
    global_step: int,
    block_idx: int,
    dp_rank: int = 0,
    dp_world_size: int = 1,
) -> tuple[str, dict[str, Any]]:
    """Compute g_val on L_val^sym, probe all 3 modes on X_probe, and broadcast next block mode."""
    decision_started = time.perf_counter()

    g_val, val_info = dev_probe.compute_val_grad(
        model=model,
        teacher_model=teacher_model,
        student_generator=student_generator,
        device=device,
        block_idx=block_idx,
        offload_to_cpu=moment_tracker.offload_to_cpu,
    )

    raw_scores, probe_info = probe_three_modes(
        args=args,
        tokenizer=tokenizer,
        model=model,
        teacher_model=teacher_model,
        student_generator=student_generator,
        train_dataset=train_dataset,
        probe_cursor=probe_cursor,
        g_val=g_val,
        moment_tracker=moment_tracker,
        device=device,
        block_idx=block_idx,
        dp_rank=dp_rank,
        dp_world_size=dp_world_size,
    )
    del g_val

    selected_mode, decision_log = scheduler.decide_next_mode(raw_scores)
    selected_mode = _broadcast_mode(selected_mode, device)
    decision_log["selected_mode"] = selected_mode
    decision_log["global_step"] = int(global_step)
    decision_log["block_idx"] = int(block_idx)
    decision_log["moment_tracker_step"] = int(moment_tracker.step)
    decision_log["decision_seconds"] = time.perf_counter() - decision_started
    decision_log.update(val_info)
    decision_log.update(probe_info)

    summary_line = (
        f"influence | block: {block_idx} | step: {global_step} | mode: {selected_mode} ({decision_log['reason']})"
        f" | val_sym: {val_info['val_sym_srkl']:.4f} (canon={val_info['val_canon_srkl']:.4f}, roll={val_info['val_roll_srkl']:.4f})"
        f" | ema: off={decision_log['ema_scores']['off_policy']:+.3f}, "
        f"self={decision_log['ema_scores']['self_distill']:+.3f}, "
        f"on={decision_log['ema_scores']['on_policy']:+.3f}"
        f" | raw: off={raw_scores['off_policy']:+.3e}, "
        f"self={raw_scores['self_distill']:+.3e}, "
        f"on={raw_scores['on_policy']:+.3e}"
        f" | time: {decision_log['decision_seconds']:.2f}s"
    )
    sched_log = "scheduler | " + json.dumps(decision_log, sort_keys=True, allow_nan=False)
    print_rank(summary_line)
    print_rank(sched_log)
    if args.save and (not _is_distributed() or dp_rank == 0):
        save_rank(summary_line, os.path.join(args.save, "log.txt"))
        save_rank(sched_log, os.path.join(args.save, "log.txt"))
        append_json(os.path.join(args.save, "scheduler.jsonl"), decision_log)
    return selected_mode, decision_log
