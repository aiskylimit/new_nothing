"""KEO-ADFP: Teacher output-geometry extraction, Geometry-Aware Set Attention
operator f_psi (with optional analytical geometry features, zero-drift centering,
pre-RMSNorm residual norm ||x_t||_2, and bottlenecked hidden state h_t),
and hook-free LogitsProcessor for inference."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LogitsProcessor


def _get_final_norm_module(teacher_model: nn.Module) -> nn.Module:
    backbone = getattr(teacher_model, teacher_model.base_model_prefix)
    for attr in ("norm", "final_layernorm", "ln_f"):
        mod = getattr(backbone, attr, None)
        if mod is not None and hasattr(mod, "weight") and mod.weight is not None:
            return mod
    raise AttributeError(
        f"Không tìm thấy lớp RMSNorm/LayerNorm cuối trong {type(backbone).__name__}"
    )


def _get_final_norm_weight(teacher_model: nn.Module) -> torch.Tensor:
    return _get_final_norm_module(teacher_model).weight.detach()


class TeacherGeometry(nn.Module):
    """Lưu hình học tĩnh từ lm_head và RMSNorm cuối của Teacher (0 hook hidden state).

    Tính tức thì trên GPU cho batch Top-k ứng viên:
        a_{t,v} = (z_{t,v} - b_v) / (sqrt(d) * ||w_tilde_v||_2)
        C_t     = W_hat_K @ W_hat_K^T
        C_perp  = C_t - a_t a_t^T
    """

    def __init__(
        self,
        w_tilde_unit: torch.Tensor,              # [V, d] bf16/fp16/fp32
        w_tilde_norm: torch.Tensor,              # [V]    fp32
        lm_bias: Optional[torch.Tensor] = None,  # [V]    fp32 hoặc None
    ) -> None:
        super().__init__()
        self.vocab_size, self.d_model = w_tilde_unit.shape
        self.sqrt_d = math.sqrt(float(self.d_model))
        self.register_buffer("w_tilde_unit", w_tilde_unit, persistent=False)
        self.register_buffer("w_tilde_norm", w_tilde_norm.float(), persistent=False)
        if lm_bias is not None:
            self.register_buffer("lm_bias", lm_bias.float(), persistent=False)
        else:
            self.lm_bias = None

    @classmethod
    @torch.no_grad()
    def extract_from_model(
        cls,
        teacher_model: nn.Module,
        unit_dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> "TeacherGeometry":
        lm_head = teacher_model.get_output_embeddings()
        W = lm_head.weight.detach().float()  # [V, d]
        gamma = _get_final_norm_weight(teacher_model).float().to(W.device)  # [d]
        W_tilde = W * gamma.unsqueeze(0)
        w_norm = W_tilde.norm(dim=-1).clamp_min(1e-12)
        w_unit = (W_tilde / w_norm.unsqueeze(-1)).to(dtype=unit_dtype)

        lm_bias = None
        if getattr(lm_head, "bias", None) is not None:
            lm_bias = lm_head.bias.detach().float()

        geom = cls(w_tilde_unit=w_unit, w_tilde_norm=w_norm, lm_bias=lm_bias)
        if device is not None:
            geom = geom.to(device)
        return geom

    @torch.no_grad()
    def compute_geometry(
        self,
        topk_ids: torch.Tensor,     # [B, K] int64
        topk_logits: torch.Tensor,  # [B, K] fp32
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids = topk_ids.long()
        norms_k = F.embedding(ids, self.w_tilde_norm.unsqueeze(-1)).squeeze(-1)
        z_adj = topk_logits.float()
        if self.lm_bias is not None:
            bias_k = F.embedding(ids, self.lm_bias.unsqueeze(-1)).squeeze(-1)
            z_adj = z_adj - bias_k

        a_vec = z_adj / (self.sqrt_d * norms_k)
        w_k = F.embedding(ids, self.w_tilde_unit)
        c_mat = torch.bmm(w_k, w_k.transpose(1, 2)).float()
        c_perp = c_mat - torch.bmm(a_vec.unsqueeze(-1), a_vec.unsqueeze(-2))
        return a_vec, c_mat, c_perp


class GeoSetAttnBlock(nn.Module):
    """Pre-LN Geometry-Aware Set Attention Block (không positional encoding)."""

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        use_ffn: bool = False,
        use_c_mat: bool = True,
        use_c_perp: bool = True,
        use_ell_bias: bool = True,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_ffn = use_ffn

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.beta1 = (
            nn.Parameter(torch.full((1, n_heads, 1, 1), 0.5)) if use_c_mat else None
        )
        self.beta2 = (
            nn.Parameter(torch.full((1, n_heads, 1, 1), 0.5)) if use_c_perp else None
        )
        self.gamma = (
            nn.Parameter(torch.full((1, n_heads, 1, 1), 0.1)) if use_ell_bias else None
        )

        if use_ffn:
            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, 2 * d_model),
                nn.SiLU(),
                nn.Linear(2 * d_model, d_model),
            )

    def forward(
        self,
        h: torch.Tensor,       # [B, K, D]
        c_mat: torch.Tensor,   # [B, K, K]
        c_perp: torch.Tensor,  # [B, K, K]
        ell: torch.Tensor,     # [B, K]
    ) -> torch.Tensor:
        B, K, D = h.shape
        x = self.norm1(h)
        qkv = self.qkv(x).view(B, K, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        logits = torch.matmul(q, k.transpose(-2, -1)) * (self.d_head ** -0.5)
        if self.beta1 is not None:
            logits = logits + self.beta1 * c_mat.unsqueeze(1)
        if self.beta2 is not None:
            logits = logits + self.beta2 * c_perp.unsqueeze(1)
        if self.gamma is not None:
            logits = logits + self.gamma * ell[:, None, None, :]

        attn = F.softmax(logits, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, K, D)
        h = h + self.out_proj(out)

        if self.use_ffn:
            h = h + self.ffn(self.norm2(h))
        return h


class KEOOperator(nn.Module):
    """Key-Equivariant Operator f_psi (hỗ trợ tùy chọn ablation ||x_t||_2 và h_t).

    - Mặc định (use_x_norm=False, use_hidden_state=False): 0 hook, 40.5K params ở d=64.
    - use_x_norm=True: thêm log(||x_t||_2) chuẩn hóa (tính trên TRAIN) vào đặc trưng nút.
    - use_hidden_state=True: điều kiện hóa mọi ứng viên Top-k qua bottleneck h_t
      (LayerNorm(d_hidden) -> Linear(b) -> SiLU -> Dropout -> Linear zero-init),
      chế độ 'film' (scale+shift) hoặc 'add'; giữ nguyên 100% đẳng biến hoán vị Top-k.
    """

    def __init__(
        self,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        delta_max: float = 4.0,
        use_ffn: bool = False,
        use_c_mat: bool = True,
        use_c_perp: bool = True,
        use_ell_bias: bool = True,
        use_geo_features: bool = True,
        center_output: bool = True,
        use_x_norm: bool = False,
        use_hidden_state: bool = False,
        d_hidden: int = 0,
        hidden_bottleneck: int = 16,
        hidden_cond_mode: str = "film",
        hidden_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if use_hidden_state and d_hidden <= 0:
            raise ValueError("use_hidden_state=True yêu cầu d_hidden > 0.")
        if hidden_cond_mode not in ("add", "film"):
            raise ValueError(f"hidden_cond_mode không hợp lệ: {hidden_cond_mode}")

        self.config = {
            "d_model": int(d_model),
            "n_layers": int(n_layers),
            "n_heads": int(n_heads),
            "delta_max": float(delta_max),
            "use_ffn": bool(use_ffn),
            "use_c_mat": bool(use_c_mat),
            "use_c_perp": bool(use_c_perp),
            "use_ell_bias": bool(use_ell_bias),
            "use_geo_features": bool(use_geo_features),
            "center_output": bool(center_output),
            "use_x_norm": bool(use_x_norm),
            "use_hidden_state": bool(use_hidden_state),
            "d_hidden": int(d_hidden),
            "hidden_bottleneck": int(hidden_bottleneck),
            "hidden_cond_mode": str(hidden_cond_mode),
            "hidden_dropout": float(hidden_dropout),
        }
        self.delta_max = float(delta_max)
        self.use_geo_features = bool(use_geo_features)
        self.center_output = bool(center_output)
        self.use_x_norm = bool(use_x_norm)
        self.use_hidden_state = bool(use_hidden_state)
        self.hidden_cond_mode = str(hidden_cond_mode)

        in_dim = (8 if self.use_geo_features else 4) + (1 if self.use_x_norm else 0)

        # Chỉ đăng ký buffer khi bật use_x_norm để checkpoint cũ load với strict=True
        if self.use_x_norm:
            self.register_buffer(
                "x_norm_mean", torch.tensor(0.0, dtype=torch.float32), persistent=True
            )
            self.register_buffer(
                "x_norm_std", torch.tensor(1.0, dtype=torch.float32), persistent=True
            )

        self.mlp_enc = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        if self.use_hidden_state:
            out_h_dim = 2 * d_model if self.hidden_cond_mode == "film" else d_model
            h_last = nn.Linear(hidden_bottleneck, out_h_dim)
            nn.init.zeros_(h_last.weight)
            nn.init.zeros_(h_last.bias)
            self.h_proj = nn.Sequential(
                nn.LayerNorm(d_hidden),
                nn.Linear(d_hidden, hidden_bottleneck),
                nn.SiLU(),
                nn.Dropout(hidden_dropout) if hidden_dropout > 0.0 else nn.Identity(),
                h_last,
            )
        else:
            self.h_proj = None

        self.blocks = nn.ModuleList(
            [
                GeoSetAttnBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    use_ffn=use_ffn,
                    use_c_mat=use_c_mat,
                    use_c_perp=use_c_perp,
                    use_ell_bias=use_ell_bias,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.dec_fc1 = nn.Linear(d_model, d_model // 2)
        self.dec_act = nn.SiLU()
        self.dec_fc2 = nn.Linear(d_model // 2, 1)

        # Zero-Init Identity: tại bước 0, Delta = 0 => KL = 0
        nn.init.zeros_(self.dec_fc2.weight)
        nn.init.zeros_(self.dec_fc2.bias)

    def set_x_norm_stats(self, mean: float, std: float) -> None:
        if self.use_x_norm:
            self.x_norm_mean.fill_(float(mean))
            self.x_norm_std.fill_(max(float(std), 1e-6))

    def forward(
        self,
        topk_logits: torch.Tensor,                  # [B, K] fp32
        mask_bool: torch.Tensor,                    # [B, K] bool hoặc 0/1
        a_vec: torch.Tensor,                        # [B, K] fp32
        c_mat: torch.Tensor,                        # [B, K, K] fp32
        c_perp: torch.Tensor,                       # [B, K, K] fp32
        h_t: Optional[torch.Tensor] = None,         # [B, d_hidden] (nếu use_hidden_state=True)
        log_x_norm: Optional[torch.Tensor] = None,  # [B] hoặc [B, 1] (nếu use_x_norm=True)
    ) -> torch.Tensor:
        z = topk_logits.float()
        log_p = F.log_softmax(z, dim=-1)
        p = log_p.exp()
        ell = log_p.clamp(-15.0, 0.0)
        m = mask_bool.to(z.dtype)
        m_sym = m * 2.0 - 1.0

        if self.use_geo_features:
            g_bar = (p * m).sum(dim=-1, keepdim=True)
            ent = -(p * log_p).sum(dim=-1, keepdim=True)
            w_sign = p * (m - g_bar)
            g_cos = torch.bmm(c_mat, w_sign.unsqueeze(-1)).squeeze(-1)
            g_perp = torch.bmm(c_perp, w_sign.unsqueeze(-1)).squeeze(-1)
            feats = [
                p,
                ell * 0.1,
                m_sym,
                a_vec,
                g_cos,
                g_perp,
                g_bar.expand_as(p),
                ent.expand_as(p),
            ]
        else:
            feats = [p, ell * 0.1, m_sym, a_vec]

        if self.use_x_norm:
            if log_x_norm is None:
                raise ValueError(
                    "KEOOperator được cấu hình use_x_norm=True nhưng không nhận log_x_norm."
                )
            xn = log_x_norm.float()
            if xn.ndim == 1:
                xn = xn.unsqueeze(-1)
            xn_normed = ((xn - self.x_norm_mean) / self.x_norm_std).clamp(-10.0, 10.0)
            feats.append(xn_normed.expand_as(p))

        u = torch.stack(feats, dim=-1)
        h = self.mlp_enc(u)

        if self.use_hidden_state:
            if h_t is None:
                raise ValueError(
                    "KEOOperator được cấu hình use_hidden_state=True nhưng không nhận h_t."
                )
            cond = self.h_proj(h_t.float())
            if self.hidden_cond_mode == "film":
                gamma_b, beta_b = cond.chunk(2, dim=-1)
                h = h * (1.0 + gamma_b.unsqueeze(1)) + beta_b.unsqueeze(1)
            else:
                h = h + cond.unsqueeze(1)

        for blk in self.blocks:
            h = blk(h, c_mat, c_perp, ell)

        raw = self.dec_fc2(self.dec_act(self.dec_fc1(self.final_norm(h)))).squeeze(-1)
        if self.center_output:
            raw = raw - (p * raw).sum(dim=-1, keepdim=True)
        return self.delta_max * torch.tanh(raw)

    @classmethod
    def from_checkpoint(
        cls, ckpt_path: str, device: torch.device | str = "cuda"
    ) -> Tuple["KEOOperator", dict]:
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = dict(blob["model_config"])
        # Tương thích ngược với các checkpoint v1 (4-dim) và v2 (8-dim, 0-hook)
        cfg.setdefault("use_geo_features", False)
        cfg.setdefault("center_output", False)
        cfg.setdefault("use_x_norm", False)
        cfg.setdefault("use_hidden_state", False)
        cfg.setdefault("d_hidden", 0)
        cfg.setdefault("hidden_bottleneck", 16)
        cfg.setdefault("hidden_cond_mode", "film")
        cfg.setdefault("hidden_dropout", 0.0)
        op = cls(**cfg).to(device)
        op.load_state_dict(blob["state_dict"])
        op.eval()
        return op, blob


class KEOADFPProcessor(LogitsProcessor):
    """Hook-free LogitsProcessor dùng trực tiếp với model.generate(...).

    Không cần Proxy LLM, không KV cache phụ, hỗ trợ xoay khóa zero-shot qua
    bigram_hash và thanh trượt cường độ liên tục delta_scale in [0, 1].
    """

    def __init__(
        self,
        operator: KEOOperator,
        geometry: TeacherGeometry,
        bigram_hash,
        k: int = 64,
        delta_scale: float = 1.0,
        top_k_fluency_guard: bool = True,
    ) -> None:
        self.operator = operator.eval()
        self.geometry = geometry.eval()
        self.bigram_hash = bigram_hash
        self.k = int(k)
        self.delta_scale = float(delta_scale)
        self.top_k_fluency_guard = bool(top_k_fluency_guard)

    @torch.no_grad()
    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if self.operator.use_x_norm or self.operator.use_hidden_state:
            raise ValueError(
                "Checkpoint này yêu cầu h_t hoặc ||x_t||_2; KEOADFPProcessor (0-hook) "
                "chỉ hỗ trợ mô hình thuần Top-k logits."
            )
        if input_ids.shape[1] < 2:
            return scores

        bigrams = input_ids[:, -2:]
        topk_vals, topk_ids = torch.topk(scores, k=self.k, dim=-1, sorted=True)
        topk_logits_f32 = topk_vals.float()

        mask = self.bigram_hash.mask_for_ids(bigrams, topk_ids, device=scores.device)
        a_vec, c_mat, c_perp = self.geometry.compute_geometry(topk_ids, topk_logits_f32)
        delta_k = self.operator(topk_logits_f32, mask, a_vec, c_mat, c_perp)

        new_topk = (topk_logits_f32 + self.delta_scale * delta_k).to(scores.dtype)
        if self.top_k_fluency_guard:
            out_scores = torch.full_like(scores, float("-inf"))
            out_scores.scatter_(1, topk_ids, new_topk)
            return out_scores

        out_scores = scores.clone()
        out_scores.scatter_(1, topk_ids, new_topk)
        return out_scores
