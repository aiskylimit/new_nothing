"""KEO-ADFP: Teacher output-geometry extraction, Geometry-Aware Set Attention
operator f_psi (with analytical geometry features & zero-drift centering),
and hook-free LogitsProcessor for inference."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LogitsProcessor


def _get_final_norm_weight(teacher_model: nn.Module) -> torch.Tensor:
    backbone = getattr(teacher_model, teacher_model.base_model_prefix)
    model_type = str(
        getattr(getattr(teacher_model, "config", None), "model_type", "")
    ).lower()
    for attr in ("norm", "final_layernorm", "ln_f"):
        mod = getattr(backbone, attr, None)
        if mod is not None and hasattr(mod, "weight") and mod.weight is not None:
            w = mod.weight.detach()
            is_gemma = ("gemma" in type(mod).__name__.lower()) or ("gemma" in model_type)
            return (1.0 + w.float()) if is_gemma else w
    raise AttributeError(
        f"Không tìm thấy lớp RMSNorm/LayerNorm cuối trong {type(backbone).__name__}"
    )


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
        W_tilde = W * gamma.unsqueeze(0)  # W @ diag(gamma)
        w_norm = W_tilde.norm(dim=-1).clamp_min(1e-12)  # [V] fp32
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
        norms_k = F.embedding(ids, self.w_tilde_norm.unsqueeze(-1)).squeeze(-1)  # [B, K] fp32
        z_adj = topk_logits.float()
        if self.lm_bias is not None:
            bias_k = F.embedding(ids, self.lm_bias.unsqueeze(-1)).squeeze(-1)
            z_adj = z_adj - bias_k

        a_vec = z_adj / (self.sqrt_d * norms_k)  # [B, K] fp32

        w_k = F.embedding(ids, self.w_tilde_unit).float()  # [B, K, d] fp32
        w_k = F.normalize(w_k, p=2, dim=-1, eps=1e-12)
        c_mat = torch.bmm(w_k, w_k.transpose(1, 2))  # [B, K, K] fp32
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
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, H, K, dh]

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
    """Key-Equivariant Operator f_psi (~40.5K params ở d=64 không FFN, ~165K ở d=96 có FFN).

    Giữ nguyên chữ ký forward(topk_logits, mask_bool, a_vec, c_mat, c_perp) và
    đẳng biến hoán vị tuyệt đối; tương thích ngược với checkpoint 4-dim cũ.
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
        zero_init_output: bool = True,
    ) -> None:
        super().__init__()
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
            "zero_init_output": bool(zero_init_output),
        }
        self.delta_max = float(delta_max)
        self.use_geo_features = bool(use_geo_features)
        self.center_output = bool(center_output)
        self.zero_init_output = bool(zero_init_output)
        in_dim = 8 if self.use_geo_features else 4

        self.register_buffer("feat_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(in_dim, dtype=torch.float32))
        self.register_buffer("output_scale", torch.tensor(1.0, dtype=torch.float32))

        self.mlp_enc = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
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

        if self.zero_init_output:
            # Zero-Init Identity: tại bước 0, Delta = 0 => KL = 0 (primal-dual)
            nn.init.zeros_(self.dec_fc2.weight)
            nn.init.zeros_(self.dec_fc2.bias)
        else:
            # Bỏ zero-init khi dùng exact_kl rescale để tránh gradient triệt tiêu ở step 0
            nn.init.normal_(self.dec_fc2.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.dec_fc2.bias)

    @torch.no_grad()
    def set_feature_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.feat_mean.copy_(mean.to(device=self.feat_mean.device, dtype=torch.float32))
        self.feat_std.copy_(
            std.to(device=self.feat_std.device, dtype=torch.float32).clamp_min(1e-6)
        )

    @torch.no_grad()
    def set_output_scale(self, scale: float) -> None:
        self.output_scale.fill_(float(scale))

    def build_node_features(
        self,
        topk_logits: torch.Tensor,
        mask_bool: torch.Tensor,
        a_vec: torch.Tensor,
        c_mat: torch.Tensor,
        c_perp: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = topk_logits.float()
        log_p = F.log_softmax(z, dim=-1)
        p = log_p.exp()
        ell = log_p.clamp(-15.0, 0.0)
        m = mask_bool.to(z.dtype)
        m_sym = m * 2.0 - 1.0

        if self.use_geo_features:
            g_bar = (p * m).sum(dim=-1, keepdim=True)           # [B, 1] khối lượng xanh Teacher
            ent = -(p * log_p).sum(dim=-1, keepdim=True)        # [B, 1] entropy vị trí
            w_sign = p * (m - g_bar)                            # [B, K] nguồn tuyến tính eNTK
            g_cos = torch.bmm(c_mat, w_sign.unsqueeze(-1)).squeeze(-1)
            g_perp = torch.bmm(c_perp, w_sign.unsqueeze(-1)).squeeze(-1)
            u = torch.stack(
                [
                    p,
                    ell * 0.1,
                    m_sym,
                    a_vec,
                    g_cos,
                    g_perp,
                    g_bar.expand_as(p),
                    ent.expand_as(p),
                ],
                dim=-1,
            )  # [B, K, 8]
        else:
            u = torch.stack([p, ell * 0.1, m_sym, a_vec], dim=-1)  # [B, K, 4]
        return u, p, ell

    def forward(
        self,
        topk_logits: torch.Tensor,  # [B, K] fp32
        mask_bool: torch.Tensor,    # [B, K] bool hoặc 0/1
        a_vec: torch.Tensor,        # [B, K] fp32
        c_mat: torch.Tensor,        # [B, K, K] fp32
        c_perp: torch.Tensor,       # [B, K, K] fp32
    ) -> torch.Tensor:
        u, p, ell = self.build_node_features(topk_logits, mask_bool, a_vec, c_mat, c_perp)
        u = (u - self.feat_mean) / self.feat_std.clamp_min(1e-6)

        h = self.mlp_enc(u)
        for blk in self.blocks:
            h = blk(h, c_mat, c_perp, ell)

        raw = self.dec_fc2(self.dec_act(self.dec_fc1(self.final_norm(h)))).squeeze(-1)
        if self.center_output:
            # Loại bỏ hướng vô hiệu dịch hằng số của softmax trước khi đi qua tanh
            raw = raw - (p * raw).sum(dim=-1, keepdim=True)
        return self.output_scale * (self.delta_max * torch.tanh(raw))

    @classmethod
    def from_checkpoint(
        cls, ckpt_path: str, device: torch.device | str = "cuda"
    ) -> Tuple["KEOOperator", dict]:
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = dict(blob["model_config"])
        # Tương thích ngược với checkpoint cũ (4-dim, không center_output, không feat_mean/std/output_scale)
        cfg.setdefault("use_geo_features", False)
        cfg.setdefault("center_output", False)
        cfg.setdefault("zero_init_output", True)
        op = cls(**cfg).to(device)
        incompatible = op.load_state_dict(blob["state_dict"], strict=False)
        allowed_missing = {"feat_mean", "feat_std", "output_scale"}
        unexpected_missing = set(incompatible.missing_keys) - allowed_missing
        if unexpected_missing or incompatible.unexpected_keys:
            raise RuntimeError(
                f"Incompatible KEOOperator checkpoint {ckpt_path}: "
                f"missing={sorted(unexpected_missing)}, "
                f"unexpected={incompatible.unexpected_keys}"
            )
        op.eval()
        return op, blob


class KEOADFPProcessor(LogitsProcessor):
    """Hook-free LogitsProcessor dùng trực tiếp với model.generate(...).

    Không cần Proxy LLM, không KV cache phụ, hỗ trợ xoay khóa zero-shot qua
    bigram_hash và thanh trượt cường độ liên tục delta_scale in [0, 1].

    Lưu ý quan trọng: toán tử kỳ vọng `scores` là logit thô của Teacher (khớp
    phân phối lúc train), nên phải chạy TRƯỚC repetition_penalty, temperature
    và top_p warpers.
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
        if input_ids.shape[1] < 2:
            return scores

        bigrams = input_ids[:, -2:]  # [B, 2]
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
