"""Radioactive and ADS logits processors (vectorized, GPU-only, KV-cached)."""

from __future__ import annotations

import inspect

import torch
import torch.nn.functional as F
from transformers import LogitsProcessor

from hashing import BigramHash


def _extract_bigrams_tensor(input_ids: torch.LongTensor) -> torch.LongTensor:
    """Return [B, 2] tensor of the last two token ids on GPU without CPU sync."""
    batch_size, seq_len = input_ids.shape
    if seq_len >= 2:
        return input_ids[:, -2:]
    neg_ones = torch.full(
        (batch_size, 1), -1, dtype=input_ids.dtype, device=input_ids.device
    )
    if seq_len == 1:
        return torch.cat((neg_ones, input_ids[:, -1:]), dim=1)
    return torch.cat((neg_ones, neg_ones), dim=1)


def _detect_logits_to_keep_kwargs(model, logits_to_keep: int | None) -> dict:
    """Detect whether model.forward supports logits_to_keep / num_logits_to_keep."""
    if logits_to_keep is None:
        return {}
    target = getattr(model, "_orig_mod", model)
    if hasattr(target, "get_base_model"):
        target = target.get_base_model()
    try:
        params = inspect.signature(target.forward).parameters
    except (TypeError, ValueError):
        return {}
    if "logits_to_keep" in params:
        return {"logits_to_keep": logits_to_keep}
    if "num_logits_to_keep" in params:
        return {"num_logits_to_keep": logits_to_keep}
    return {}


class RadioactiveLogitsProcessor(LogitsProcessor):
    """Increase logits for every token that satisfies the hash predicate."""

    def __init__(self, hash_fn: BigramHash, delta: float):
        super().__init__()
        self.hash_fn = hash_fn
        self.delta = float(delta)
        self.eos_token_id: int | None = None

    @torch.inference_mode()
    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if self.delta == 0:
            return scores

        bigrams = _extract_bigrams_tensor(input_ids)
        masks = self.hash_fn.mask_batch(bigrams, device=scores.device, dtype=torch.bool)

        vocab = min(scores.shape[-1], masks.shape[-1])
        if masks.shape[-1] != vocab:
            masks = masks[:, :vocab]

        if self.eos_token_id is not None and self.eos_token_id < scores.shape[-1]:
            active = scores.argmax(dim=-1).ne(self.eos_token_id)
            masks.logical_and_(active.unsqueeze(-1))

        scores[:, :vocab].add_(masks.to(scores.dtype), alpha=self.delta)
        return scores


class CachedProxyModel:
    """KV-cache helper for proxy forward passes (assumes shared tokenizer)."""

    def __init__(self, model, *, pad_token_id: int, logits_to_keep: int | None = 1):
        self.model = model
        self.pad_token_id = int(pad_token_id)
        self.past_key_values = None
        self.cached_length = 0
        self._batch_size: int | None = None
        self._attention_mask: torch.Tensor | None = None
        self._keep_kwargs = _detect_logits_to_keep_kwargs(model, logits_to_keep)

    def reset(self, attention_mask: torch.Tensor | None = None) -> None:
        """Clear cached KV state and optionally register prompt attention_mask."""
        self.past_key_values = None
        self.cached_length = 0
        self._batch_size = None
        self._attention_mask = attention_mask

    @torch.inference_mode()
    def __call__(self, input_ids: torch.LongTensor) -> torch.FloatTensor:
        batch_size, seq_len = input_ids.shape
        needs_full_pass = (
            self.past_key_values is None
            or seq_len <= self.cached_length
            or self._batch_size != batch_size
        )

        if needs_full_pass:
            if (
                self._attention_mask is not None
                and self._attention_mask.shape == input_ids.shape
            ):
                attention_mask = self._attention_mask.to(device=input_ids.device)
            else:
                attention_mask = input_ids.ne(self.pad_token_id).long()
            self._attention_mask = attention_mask

            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
                return_dict=True,
                **self._keep_kwargs,
            )
            self.cached_length = seq_len
            self._batch_size = batch_size
        else:
            step_delta = seq_len - self.cached_length
            new_tokens = input_ids[:, -step_delta:]
            if self._attention_mask is not None:
                ones = torch.ones(
                    (batch_size, step_delta),
                    dtype=self._attention_mask.dtype,
                    device=self._attention_mask.device,
                )
                self._attention_mask = torch.cat((self._attention_mask, ones), dim=1)
                attention_mask = self._attention_mask
            else:
                attention_mask = input_ids.ne(self.pad_token_id).long()

            outputs = self.model(
                input_ids=new_tokens,
                attention_mask=attention_mask,
                use_cache=True,
                past_key_values=self.past_key_values,
                return_dict=True,
                **self._keep_kwargs,
            )
            self.cached_length = seq_len

        self.past_key_values = outputs.past_key_values
        return outputs.logits


class ADSLogitsProcessor(LogitsProcessor):
    """Apply ADS perturbations using proxy distribution (assumes tokenizer alignment)."""

    def __init__(
        self,
        hash_fn: BigramHash,
        lam: float,
        proxy_model,
        *,
        pad_token_id: int,
        eos_token_id: int | None = None,
    ):
        super().__init__()
        self.hash_fn = hash_fn
        self.lam = float(lam)
        self.proxy = (
            proxy_model
            if isinstance(proxy_model, CachedProxyModel)
            else CachedProxyModel(proxy_model, pad_token_id=pad_token_id)
        )
        self.pad_token_id = int(pad_token_id)
        self.eos_token_id = int(eos_token_id) if eos_token_id is not None else None

    def reset(self, attention_mask: torch.Tensor | None = None) -> None:
        """Reset underlying proxy KV-cache between batches."""
        self.proxy.reset(attention_mask=attention_mask)

    @torch.inference_mode()
    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if self.lam == 0:
            return scores

        proxy_logits = self.proxy(input_ids)[:, -1, :]
        if proxy_logits.device != scores.device:
            proxy_logits = proxy_logits.to(scores.device, non_blocking=True)

        vocab = min(scores.shape[-1], proxy_logits.shape[-1])
        if proxy_logits.shape[-1] != vocab:
            proxy_logits = proxy_logits[:, :vocab]

        proxy_probs = F.softmax(proxy_logits, dim=-1)

        bigrams = _extract_bigrams_tensor(input_ids)
        masks = self.hash_fn.mask_batch(bigrams, device=scores.device, dtype=torch.bool)
        if masks.shape[-1] != vocab:
            masks = masks[:, :vocab]

        # Vectorized ADS: ad_term = p * (mask - E_p[mask])
        mask_prob = proxy_probs.masked_fill(~masks, 0.0).sum(dim=-1, keepdim=True)
        ad_term = proxy_probs * torch.where(masks, 1.0 - mask_prob, -mask_prob)

        if self.eos_token_id is not None and self.eos_token_id < scores.shape[-1]:
            active = scores.argmax(dim=-1).ne(self.eos_token_id).to(ad_term.dtype)
            ad_term.mul_(active.unsqueeze(-1))

        scores[:, :vocab].add_(ad_term.to(scores.dtype), alpha=self.lam)
        return scores


class LoRAADSLogitsProcessor(ADSLogitsProcessor):
    """Apply shrinkage non-isotropic LoRA-ADFP perturbations on top-k candidates."""

    def __init__(
        self,
        hash_fn: BigramHash,
        lam: float,
        proxy_model,
        unembed_weight: torch.Tensor,
        *,
        pad_token_id: int,
        eos_token_id: int | None = None,
        topk: int = 64,
        alpha: float = 0.8,
        normalize: bool = True,
        topk_mode: str = "split",
    ):
        super().__init__(
            hash_fn,
            lam,
            proxy_model,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
        )
        if topk <= 0:
            raise ValueError(f"topk must be positive, got {topk}")
        if topk_mode not in ("split", "teacher", "proxy"):
            raise ValueError(
                f"Unsupported topk_mode='{topk_mode}'; expected 'split', 'teacher', or 'proxy'."
            )
        self.topk = int(topk)
        self.alpha = float(alpha)
        self.normalize = bool(normalize)
        self.topk_mode = topk_mode

        w_fp32 = unembed_weight.detach().float()
        if self.normalize:
            self.W = F.normalize(w_fp32, dim=-1)
            self.inv_scale = 1.0
        else:
            self.W = w_fp32
            mean_norm_sq = float(w_fp32.pow(2).sum(dim=-1).mean().item())
            self.inv_scale = 1.0 / max(mean_norm_sq, 1e-12)

    @torch.inference_mode()
    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if self.lam == 0:
            return scores

        if self.W.device != scores.device:
            self.W = self.W.to(scores.device, non_blocking=True)

        proxy_logits = self.proxy(input_ids)[:, -1, :]
        if proxy_logits.device != scores.device:
            proxy_logits = proxy_logits.to(scores.device, non_blocking=True)

        vocab = min(scores.shape[-1], proxy_logits.shape[-1], self.W.shape[0])
        proxy_logits = proxy_logits[:, :vocab].float()
        proxy_probs = F.softmax(proxy_logits, dim=-1)

        bigrams = _extract_bigrams_tensor(input_ids)
        masks = self.hash_fn.mask_batch(bigrams, device=scores.device, dtype=torch.bool)[:, :vocab]
        L_full = proxy_probs.masked_fill(~masks, 0.0).sum(dim=-1, keepdim=True)

        k = min(self.topk, vocab)
        if self.topk_mode == "split":
            idx_src = proxy_logits.topk(k, dim=-1).indices
            idx_dst = scores[:, :vocab].topk(k, dim=-1).indices
            q_src = proxy_probs.gather(1, idx_src)
            m_src = masks.gather(1, idx_src).to(q_src.dtype)
            L_src = (q_src * m_src).sum(dim=-1, keepdim=True) / q_src.sum(
                dim=-1, keepdim=True
            ).clamp(min=1e-12)
            r_src = q_src * (m_src - L_src)
        elif self.topk_mode == "teacher":
            idx_src = idx_dst = scores[:, :vocab].topk(k, dim=-1).indices
            q_src = proxy_probs.gather(1, idx_src)
            m_src = masks.gather(1, idx_src).to(q_src.dtype)
            r_src = q_src * (m_src - L_full)
        else:
            idx_src = idx_dst = proxy_logits.topk(k, dim=-1).indices
            q_src = proxy_probs.gather(1, idx_src)
            m_src = masks.gather(1, idx_src).to(q_src.dtype)
            r_src = q_src * (m_src - L_full)

        W_src = self.W[idx_src]
        W_dst = W_src if idx_dst is idx_src else self.W[idx_dst]
        v_dir = torch.einsum("bk,bkd->bd", r_src, W_src)
        ww_dst = torch.einsum("bkd,bd->bk", W_dst, v_dir) * self.inv_scale

        if self.alpha != 1.0:
            if idx_dst is idx_src and self.topk_mode != "split":
                r_dst = r_src
            else:
                q_dst = proxy_probs.gather(1, idx_dst)
                m_dst = masks.gather(1, idx_dst).to(q_dst.dtype)
                r_dst = q_dst * (m_dst - L_full)
            delta_dst = (1.0 - self.alpha) * r_dst + self.alpha * ww_dst
        else:
            delta_dst = ww_dst

        if self.eos_token_id is not None and self.eos_token_id < scores.shape[-1]:
            active = scores.argmax(dim=-1).ne(self.eos_token_id).to(delta_dst.dtype)
            delta_dst.mul_(active.unsqueeze(-1))

        scores.scatter_add_(1, idx_dst, (self.lam * delta_dst).to(scores.dtype))
        return scores


__all__ = [
    "RadioactiveLogitsProcessor",
    "ADSLogitsProcessor",
    "LoRAADSLogitsProcessor",
    "CachedProxyModel",
]