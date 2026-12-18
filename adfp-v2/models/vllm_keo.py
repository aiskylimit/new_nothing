"""vLLM LogitsProcessor & offline TeacherGeometry helper for KEO-ADFP."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from safetensors import safe_open
from transformers import AutoConfig

from hashing import bigram_mask_for_ids
from models.keo_operator import KEOOperator, TeacherGeometry
from utils.offline import resolve_local_model_path


def detect_keo_vllm_mode() -> str:
    """Detect installed vLLM custom LogitsProcessor interface independently."""
    try:
        from vllm.v1.worker.gpu.sample.logits_processor.interface import (  # noqa: F401
            LogitsContext,
            LogitsProcessor,
            LogitsProcRequestState,
        )

        return "logits_context"
    except ImportError:
        pass

    try:
        from vllm.v1.sample.logits_processor.interface import (  # noqa: F401
            BatchUpdate,
            LogitsProcessor,
            MoveDirectionality,
        )

        return "batch_update"
    except ImportError:
        pass

    try:
        import vllm  # noqa: F401

        return "v0"
    except ImportError:
        return "none"


def _load_tensor_from_local_dir(model_dir: Path, keys: List[str]) -> Optional[torch.Tensor]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        with index_path.open("r", encoding="utf-8") as handle:
            weight_map = json.load(handle)["weight_map"]
        for k in keys:
            if k in weight_map:
                shard = model_dir / weight_map[k]
                with safe_open(str(shard), framework="pt", device="cpu") as sf:
                    return sf.get_tensor(k)
        return None

    single_path = model_dir / "model.safetensors"
    if single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as sf:
            avail = set(sf.keys())
            for k in keys:
                if k in avail:
                    return sf.get_tensor(k)
    return None


def ensure_teacher_geometry_file_offline(
    teacher_model: str,
    geom_path: Path,
) -> Path:
    """Extract static TeacherGeometry (w_tilde_unit bf16, w_tilde_norm fp32) on CPU offline.

    Reuses geom_path if already present (including Step 4 extract_cache).
    Writes atomically so multi-rank launches never read partial files.
    """
    if geom_path.is_file():
        return geom_path.resolve()

    resolved_dir = Path(resolve_local_model_path(teacher_model, label="model"))
    cfg = AutoConfig.from_pretrained(str(resolved_dir), local_files_only=True)

    lm_keys = ["lm_head.weight"]
    if getattr(cfg, "tie_word_embeddings", False):
        lm_keys.extend(["model.embed_tokens.weight", "transformer.wte.weight"])

    W = _load_tensor_from_local_dir(resolved_dir, lm_keys)
    gamma = _load_tensor_from_local_dir(
        resolved_dir, ["model.norm.weight", "transformer.ln_f.weight"]
    )
    bias = _load_tensor_from_local_dir(resolved_dir, ["lm_head.bias"])

    if W is None or gamma is None:
        raise RuntimeError(
            f"Unable to extract lm_head/RMSNorm weights from {resolved_dir}. "
            "Pass --keo-geom-path pointing to cache/teacher_extract_train.pt or use --backend hf."
        )

    model_type = str(getattr(cfg, "model_type", "")).lower()
    gamma_eff = (1.0 + gamma.float()) if ("gemma" in model_type) else gamma.float()
    W_tilde = W.float() * gamma_eff.unsqueeze(0)
    w_norm = W_tilde.norm(dim=-1).clamp_min(1e-12)
    w_unit = (W_tilde / w_norm.unsqueeze(-1)).to(torch.bfloat16)

    geom_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = geom_path.with_name(f".{geom_path.name}.{os.getpid()}.tmp")
    try:
        torch.save(
            {
                "teacher_model": teacher_model,
                "w_tilde_unit": w_unit,
                "w_tilde_norm": w_norm,
                "lm_bias": bias.float() if bias is not None else None,
            },
            tmp_path,
        )
        os.replace(tmp_path, geom_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    return geom_path.resolve()


class _KEOVLLMCore:
    """Shared GPU runtime for KEOOperator + TeacherGeometry inside a vLLM worker."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.operator: Optional[KEOOperator] = None
        self.geometry: Optional[TeacherGeometry] = None
        self._loaded_key: Optional[Tuple[str, str]] = None

        self.default_k = 64
        self.default_gamma = 0.5
        self.default_seed = 42
        self.default_delta = 1.0
        self.default_fluency_guard = True
        self.excluded_t: Optional[torch.Tensor] = None

        cfg_raw = os.environ.get("KEO_ADFP_VLLM_CONFIG")
        if cfg_raw:
            self._load_from_cfg(json.loads(cfg_raw))

    def _load_from_cfg(self, cfg: dict) -> None:
        ckpt_path = str(cfg["keo_ckpt"])
        geom_path = str(cfg["geom_path"])
        key = (ckpt_path, geom_path)
        if self._loaded_key != key:
            self.operator, ckpt = KEOOperator.from_checkpoint(
                ckpt_path, device=self.device
            )
            geom_blob = torch.load(geom_path, map_location="cpu", weights_only=False)
            self.geometry = TeacherGeometry(
                w_tilde_unit=geom_blob["w_tilde_unit"],
                w_tilde_norm=geom_blob["w_tilde_norm"],
                lm_bias=geom_blob.get("lm_bias", None),
            ).to(self.device)
            self.geometry.eval()
            self._loaded_key = key

            hash_info = ckpt.get("hash_info", {})
            self.default_k = int(cfg.get("k") or ckpt.get("k_train", 64))
            self.default_gamma = float(
                cfg.get("gamma", hash_info.get("gamma", 0.5))
            )

        if "hash_seed" in cfg and cfg["hash_seed"] is not None:
            self.default_seed = int(cfg["hash_seed"])
        if "delta_scale" in cfg and cfg["delta_scale"] is not None:
            self.default_delta = float(cfg["delta_scale"])
        if "top_k_fluency_guard" in cfg:
            self.default_fluency_guard = bool(cfg["top_k_fluency_guard"])
        if "excluded_token_ids" in cfg:
            excl = cfg["excluded_token_ids"]
            self.excluded_t = (
                torch.tensor(
                    sorted({int(x) for x in excl}),
                    device=self.device,
                    dtype=torch.int64,
                )
                if excl
                else None
            )

    def ensure_loaded_from_extra(self, extra: dict) -> None:
        if self.operator is None and "keo_ckpt" in extra and "keo_geom_path" in extra:
            self._load_from_cfg(
                {
                    "keo_ckpt": extra["keo_ckpt"],
                    "geom_path": extra["keo_geom_path"],
                    "k": extra.get("keo_k"),
                    "gamma": extra.get("keo_gamma", 0.5),
                    "hash_seed": extra.get("keo_seed", 42),
                    "delta_scale": extra.get("keo_delta_scale", 1.0),
                    "top_k_fluency_guard": extra.get("keo_fluency_guard", True),
                    "excluded_token_ids": extra.get("keo_excluded"),
                }
            )

    @torch.no_grad()
    def apply_on_rows(
        self,
        logits: torch.Tensor,
        row_idx: torch.Tensor,
        bigrams: torch.Tensor,
        seeds: torch.Tensor,
        scales: torch.Tensor,
        k: int,
        gamma: float,
        fluency_guard: bool,
    ) -> torch.Tensor:
        if row_idx.numel() == 0 or self.operator is None or self.geometry is None:
            return logits

        valid_vocab = min(logits.shape[1], self.geometry.vocab_size)
        k_eff = min(int(k), valid_vocab)
        sub_logits = logits.index_select(0, row_idx)

        topk_vals, topk_ids = torch.topk(
            sub_logits[:, :valid_vocab], k=k_eff, dim=-1, sorted=True
        )
        topk_logits_f32 = topk_vals.float()

        mask = bigram_mask_for_ids(
            bigrams,
            seeds,
            topk_ids,
            gamma=gamma,
            excluded_token_ids=self.excluded_t,
            device=self.device,
        )
        a_vec, c_mat, c_perp = self.geometry.compute_geometry(topk_ids, topk_logits_f32)
        delta_k = self.operator(topk_logits_f32, mask, a_vec, c_mat, c_perp)

        new_topk = (topk_logits_f32 + scales.unsqueeze(-1) * delta_k).to(logits.dtype)
        if fluency_guard:
            out_sub = torch.full_like(sub_logits, float("-inf"))
            out_sub.scatter_(1, topk_ids, new_topk)
            logits.index_copy_(0, row_idx, out_sub)
        else:
            sub_logits.scatter_(1, topk_ids, new_topk)
            logits.index_copy_(0, row_idx, sub_logits)
        return logits


def _parse_extra(sampling_params, core: _KEOVLLMCore):
    extra = getattr(sampling_params, "extra_args", None) or {}
    core.ensure_loaded_from_extra(extra)
    enabled = bool(extra.get("keo_enabled", False))
    scale = float(extra.get("keo_delta_scale", core.default_delta))
    seed = int(extra.get("keo_seed", core.default_seed))
    k = int(extra.get("keo_k", core.default_k))
    gamma = float(extra.get("keo_gamma", core.default_gamma))
    fg = bool(extra.get("keo_fluency_guard", core.default_fluency_guard))
    if (not enabled) or scale == 0.0:
        return False, seed, 0.0, k, gamma, fg
    return True, seed, scale, k, gamma, fg


# 1) vLLM V1 BatchUpdate API
try:
    from vllm.v1.sample.logits_processor.interface import (
        BatchUpdate,
        LogitsProcessor as _BatchUpdateBaseLP,
        MoveDirectionality,
    )

    class VLLMKEOLogitsProcessorBatchUpdate(_BatchUpdateBaseLP):
        def __init__(self, vllm_config, device: torch.device, is_pin_memory: bool):
            self.device = device
            self.core = _KEOVLLMCore(device)
            self.slots: Dict[
                int, Tuple[List[int], List[int], int, float, int, float, bool]
            ] = {}

        def is_argmax_invariant(self) -> bool:
            return False

        def update_state(self, batch_update: Optional[BatchUpdate]) -> None:
            if batch_update is None:
                return
            for idx in batch_update.removed:
                self.slots.pop(idx, None)
            for idx, params, prompt_tok_ids, output_tok_ids in batch_update.added:
                active, seed, scale, k, gamma, fg = _parse_extra(params, self.core)
                if active:
                    self.slots[idx] = (
                        prompt_tok_ids or [],
                        output_tok_ids,
                        seed,
                        scale,
                        k,
                        gamma,
                        fg,
                    )
                else:
                    self.slots.pop(idx, None)
            for adx, bdx, direction in batch_update.moved:
                if direction == MoveDirectionality.SWAP:
                    va = self.slots.pop(adx, None)
                    vb = self.slots.pop(bdx, None)
                    if va is not None:
                        self.slots[bdx] = va
                    if vb is not None:
                        self.slots[adx] = vb
                else:
                    va = self.slots.pop(adx, None)
                    if va is not None:
                        self.slots[bdx] = va
                    else:
                        self.slots.pop(bdx, None)

        @torch.no_grad()
        def apply(self, logits: torch.Tensor) -> torch.Tensor:
            if not self.slots:
                return logits
            rows, bgs, seeds, scales = [], [], [], []
            k_active = self.core.default_k
            gamma_active = self.core.default_gamma
            fg_active = self.core.default_fluency_guard
            num_rows = logits.shape[0]

            for idx, (p_ids, o_ids, seed, scale, k, gamma, fg) in self.slots.items():
                if idx >= num_rows:
                    continue
                n_out = len(o_ids)
                if n_out >= 2:
                    bg = (o_ids[-2], o_ids[-1])
                elif n_out == 1:
                    if len(p_ids) < 1:
                        continue
                    bg = (p_ids[-1], o_ids[0])
                else:
                    if len(p_ids) < 2:
                        continue
                    bg = (p_ids[-2], p_ids[-1])
                rows.append(idx)
                bgs.append(bg)
                seeds.append(seed)
                scales.append(scale)
                k_active, gamma_active, fg_active = k, gamma, fg

            if not rows:
                return logits

            return self.core.apply_on_rows(
                logits,
                torch.tensor(rows, device=self.device, dtype=torch.long),
                torch.tensor(bgs, device=self.device, dtype=torch.int64),
                torch.tensor(seeds, device=self.device, dtype=torch.int64),
                torch.tensor(scales, device=self.device, dtype=torch.float32),
                k_active,
                gamma_active,
                fg_active,
            )

except ImportError:
    pass


# 2) vLLM V1 LogitsContext API (v0.35+)
try:
    from vllm.v1.worker.gpu.sample.logits_processor.interface import (
        LogitsContext,
        LogitsProcessor as _ContextBaseLP,
        LogitsProcRequestState,
    )

    class VLLMKEOLogitsProcessorContext(_ContextBaseLP):
        def __init__(self, vllm_config, req_states: LogitsProcRequestState):
            self.req_states = req_states
            self.device = req_states.device
            self.core = _KEOVLLMCore(self.device)
            max_reqs = req_states.max_num_reqs
            self.active = torch.zeros(max_reqs, dtype=torch.bool, device=self.device)
            self.seeds = torch.zeros(max_reqs, dtype=torch.int64, device=self.device)
            self.scales = torch.zeros(max_reqs, dtype=torch.float32, device=self.device)
            self.k_active = self.core.default_k
            self.gamma_active = self.core.default_gamma
            self.fg_active = self.core.default_fluency_guard

        def add_request(self, req_idx: int, sampling_params) -> bool:
            active, seed, scale, k, gamma, fg = _parse_extra(sampling_params, self.core)
            self.active[req_idx] = active
            self.seeds[req_idx] = seed
            self.scales[req_idx] = scale
            self.k_active, self.gamma_active, self.fg_active = k, gamma, fg
            return active

        @torch.no_grad()
        def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
            slot_ids = ctx.req_indices
            is_act = self.active[slot_ids]
            if not bool(is_act.any()):
                return logits
            total_len = self.req_states.total_len[slot_ids]
            keep = is_act & (total_len >= 2)
            row_idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
            if row_idx.numel() == 0:
                return logits

            act_slots = slot_ids[row_idx]
            cur_len = total_len[row_idx]
            all_toks = self.req_states.all_token_ids
            bigrams = torch.stack(
                [all_toks[act_slots, cur_len - 2], all_toks[act_slots, cur_len - 1]],
                dim=-1,
            ).to(torch.int64)

            return self.core.apply_on_rows(
                logits,
                row_idx,
                bigrams,
                self.seeds[act_slots],
                self.scales[act_slots],
                self.k_active,
                self.gamma_active,
                self.fg_active,
            )

except ImportError:
    pass


# 3) vLLM V0 per-request callable fallback
def make_v0_keo_logits_processor(
    keo_ckpt: str,
    geom_path: str,
    *,
    hash_seed: int,
    gamma: float,
    k: int,
    delta_scale: float,
    fluency_guard: bool = True,
    excluded_token_ids: Optional[List[int]] = None,
):
    """Per-request callable (token_ids, logits) for vLLM V0 engine."""
    state: Dict[str, object] = {"core": None}

    @torch.no_grad()
    def _proc(token_ids: List[int], logits: torch.Tensor) -> torch.Tensor:
        if len(token_ids) < 2 or delta_scale == 0.0:
            return logits
        core: Optional[_KEOVLLMCore] = state["core"]  # type: ignore[assignment]
        if core is None:
            core = _KEOVLLMCore(logits.device)
            core._load_from_cfg(
                {
                    "keo_ckpt": keo_ckpt,
                    "geom_path": geom_path,
                    "k": k,
                    "gamma": gamma,
                    "hash_seed": hash_seed,
                    "delta_scale": delta_scale,
                    "top_k_fluency_guard": fluency_guard,
                    "excluded_token_ids": excluded_token_ids,
                }
            )
            state["core"] = core

        bg = torch.tensor([[token_ids[-2], token_ids[-1]]], device=logits.device, dtype=torch.int64)
        row_idx = torch.zeros(1, device=logits.device, dtype=torch.long)
        seeds = torch.tensor([hash_seed], device=logits.device, dtype=torch.int64)
        scales = torch.tensor([delta_scale], device=logits.device, dtype=torch.float32)
        out = core.apply_on_rows(
            logits.unsqueeze(0), row_idx, bg, seeds, scales, k, gamma, fluency_guard
        )
        return out[0]

    return _proc
