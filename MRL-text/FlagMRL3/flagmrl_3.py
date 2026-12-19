"""Orthogonal Flag-Manifold basis manager for FlagMRL-3 (InfoNCE + RSD, Riemannian SGD)."""

from contextlib import contextmanager
import math
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_MATRYOSHKA_DIMS: Tuple[int, ...] = (16, 32, 64, 128, 256, 512)
VALID_U_INITS = ("random", "identity", "pca")
VALID_RETRACTIONS = ("newton_schulz", "eigh")


@contextmanager
def _ieee_fp32_matmul() -> Iterator[None]:
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def resolve_dims(hidden_dim: int, matryoshka_dims: Optional[List[int]] = None) -> List[int]:
    if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
        raise ValueError("hidden_dim must be a positive integer.")
    dims = (
        [d for d in BASE_MATRYOSHKA_DIMS if d < hidden_dim] + [hidden_dim]
        if matryoshka_dims is None
        else list(matryoshka_dims)
    )
    if not dims or any(isinstance(d, bool) or not isinstance(d, int) or not 1 <= d <= hidden_dim for d in dims):
        raise ValueError(f"matryoshka_dims must contain integers in [1, {hidden_dim}].")
    return sorted(set(dims))


@torch.no_grad()
def orthogonality_error(U: torch.Tensor) -> float:
    with _ieee_fp32_matmul(), torch.amp.autocast(device_type=U.device.type, enabled=False):
        U_f = U.detach().float()
        eye = torch.eye(U_f.size(1), device=U_f.device, dtype=torch.float32)
        return float(torch.linalg.matrix_norm(U_f.T @ U_f - eye, ord="fro").item())


@torch.no_grad()
def orthogonal_distance(U: torch.Tensor, reference: Optional[torch.Tensor] = None) -> torch.Tensor:
    U_f = U.detach().float()
    if reference is None:
        diag = torch.diagonal(U_f)
        off_sq = U_f.square().sum() - diag.square().sum()
        return (off_sq + (diag - 1.0).square().sum()).clamp_min(0.0).sqrt()
    return torch.linalg.matrix_norm(U_f - reference.detach().to(device=U_f.device, dtype=torch.float32), ord="fro")


@torch.no_grad()
def polar_retraction(
    M: torch.Tensor,
    *,
    method: str = "newton_schulz",
    step_norm_sq: Optional[torch.Tensor] = None,
    num_iters: int = 4,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Project M = U - eta * G back onto O(d) via Polar Retraction in IEEE FP32."""
    with _ieee_fp32_matmul(), torch.amp.autocast(device_type=M.device.type, enabled=False):
        X = M.float()
        if method == "eigh":
            gram = X.T @ X
            gram = 0.5 * (gram + gram.T)
            eigvals, eigvecs = torch.linalg.eigh(gram)
            inv_sqrt = eigvals.clamp_min(eps).rsqrt()
            return X @ ((eigvecs * inv_sqrt.unsqueeze(0)) @ eigvecs.T)

        if method != "newton_schulz":
            raise ValueError(f"Unsupported retraction '{method}'; expected one of {VALID_RETRACTIONS}.")

        if step_norm_sq is not None:
            X = X * (1.0 + step_norm_sq.float()).rsqrt()
        else:
            X = X / (X.norm(p="fro") / math.sqrt(float(X.size(0)))).clamp_min(1.0)

        for _ in range(num_iters):
            A = X.T @ X
            X = X @ (1.5 * torch.eye(X.size(1), device=X.device, dtype=torch.float32) - 0.5 * A)
        return X


def _sample_haar_orthogonal(dim: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    Q, R = torch.linalg.qr(torch.randn(dim, dim, generator=gen, dtype=torch.float32))
    signs = torch.diag(R).sign()
    signs[signs == 0] = 1.0
    return (Q * signs.unsqueeze(0)).contiguous()


class FlagMRL3Basis(nn.Module):
    """Orthogonal Flag basis U in O(d) updated via Flag-Manifold Riemannian SGD."""

    def __init__(
        self,
        dim: int,
        m_dims: List[int],
        tau: float = 0.05,
        lr_u: float = 0.05,
        lambda_rsd: float = 3.0,
        rsd_temp: float = 0.1,
        eps: float = 1e-8,
        u_init: str = "random",
        retraction: str = "newton_schulz",
        seed: int = 42,
    ) -> None:
        super().__init__()
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError("dim must be a positive integer.")
        if not m_dims or sorted(set(m_dims)) != list(m_dims):
            raise ValueError("m_dims must be a non-empty strictly ascending list.")
        if any(isinstance(m, bool) or not isinstance(m, int) or not 1 <= m <= dim for m in m_dims):
            raise ValueError(f"All m_dims ({m_dims}) must be integers in [1, {dim}].")
        if not math.isfinite(tau) or tau <= 0.0:
            raise ValueError(f"tau must be positive and finite, got {tau}.")
        if not math.isfinite(lr_u) or lr_u < 0.0:
            raise ValueError(f"lr_u must be nonnegative and finite, got {lr_u}.")
        if not math.isfinite(lambda_rsd) or lambda_rsd < 0.0:
            raise ValueError(f"lambda_rsd must be nonnegative and finite, got {lambda_rsd}.")
        if not math.isfinite(rsd_temp) or rsd_temp <= 0.0:
            raise ValueError(f"rsd_temp must be positive and finite, got {rsd_temp}.")
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"eps must be positive and finite, got {eps}.")
        if u_init not in VALID_U_INITS:
            raise ValueError(f"u_init must be one of {VALID_U_INITS}, got '{u_init}'.")
        if retraction not in VALID_RETRACTIONS:
            raise ValueError(f"retraction must be one of {VALID_RETRACTIONS}, got '{retraction}'.")

        self.dim = dim
        self.m_dims = list(m_dims)
        self.prefix_dims = [m for m in self.m_dims if m < dim]
        self.tau = float(tau)
        self.lr_u = float(lr_u)
        self.lambda_rsd = float(lambda_rsd)
        self.rsd_temp = float(rsd_temp)
        self.eps = float(eps)
        self.u_init = u_init
        self.retraction = retraction

        self._flag_blocks: List[Tuple[int, int]] = []
        prev = 0
        for m_k in self.m_dims:
            self._flag_blocks.append((prev, m_k))
            prev = m_k

        init_u = _sample_haar_orthogonal(dim, seed) if u_init == "random" else torch.eye(dim, dtype=torch.float32)
        self.register_buffer("U", init_u, persistent=True)
        self.register_buffer("U_init", init_u.clone(), persistent=False)

    @torch.no_grad()
    def init_from_embeddings(self, embeddings: torch.Tensor) -> None:
        """Initialize U with PCA eigenvectors (descending variance) of calibration embeddings."""
        dev = self.U.device
        with _ieee_fp32_matmul(), torch.amp.autocast(device_type=dev.type, enabled=False):
            X = embeddings.detach().to(device=dev, dtype=torch.float32)
            X = X - X.mean(dim=0, keepdim=True)
            cov = (X.T @ X) / float(max(X.size(0) - 1, 1))
            cov = 0.5 * (cov + cov.T)
            _, eigvecs = torch.linalg.eigh(cov)
            U_pca = eigvecs.flip(dims=[1]).contiguous()
            self.U.copy_(U_pca)
            self.U_init.copy_(U_pca)

    def _project_flag_horizontal(self, H: torch.Tensor) -> torch.Tensor:
        """Horizontal Riemannian gradient on Fl(m_1, ..., m_{K-1}; d): zero intra-block skew entries."""
        ut_h = self.U.T @ H
        omega = 0.5 * (ut_h - ut_h.T)
        for s_beg, s_end in self._flag_blocks:
            omega[s_beg:s_end, s_beg:s_end] = 0.0
        return omega

    def compute_encoder_loss(
        self,
        e_q: torch.Tensor,
        e_p: torch.Tensor,
        pos_idx: Optional[torch.Tensor] = None,
        *,
        require_u_grad: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Optional[torch.Tensor]]:
        """Block-incremental multilevel InfoNCE + Relational Self-Distillation (RSD)."""
        B = e_q.size(0)
        if pos_idx is None:
            pos_idx = torch.arange(B, device=e_q.device, dtype=torch.long)

        with torch.amp.autocast(device_type=e_q.device.type, enabled=False):
            q_f = e_q.float()
            p_f = e_p.float()
            U_base = self.U.detach()
            if U_base.device != q_f.device or U_base.dtype != torch.float32:
                U_base = U_base.to(device=q_f.device, dtype=torch.float32)

            U_leaf = U_base.clone().requires_grad_(True) if require_u_grad else None
            U_use = U_leaf if U_leaf is not None else U_base

            z_q = q_f @ U_use
            z_p = p_f @ U_use

            inv_tau = 1.0 / self.tau
            eps_sq = self.eps * self.eps
            loss_nce_total = torch.zeros((), device=q_f.device, dtype=torch.float32)
            logs: Dict[str, torch.Tensor] = {}

            use_rsd = self.lambda_rsd > 0.0 and len(self.prefix_dims) > 0
            prefix_cos_list: List[torch.Tensor] = []
            cos_full: Optional[torch.Tensor] = None

            prev = 0
            dot = nq_sq = np_sq = None
            for m_k in self.m_dims:
                zq_blk, zp_blk = z_q[:, prev:m_k], z_p[:, prev:m_k]
                blk_dot = zq_blk @ zp_blk.T
                blk_nq = zq_blk.square().sum(dim=-1, keepdim=True)
                blk_np = zp_blk.square().sum(dim=-1, keepdim=True)
                if prev == 0:
                    dot, nq_sq, np_sq = blk_dot, blk_nq, blk_np
                else:
                    dot = dot + blk_dot
                    nq_sq = nq_sq + blk_nq
                    np_sq = np_sq + blk_np

                inv_rq = nq_sq.clamp_min(eps_sq).rsqrt()
                inv_rp = np_sq.clamp_min(eps_sq).rsqrt()
                cos_k = dot * (inv_rq @ inv_rp.T)
                loss_k = F.cross_entropy(cos_k * inv_tau, pos_idx)
                loss_nce_total = loss_nce_total + loss_k
                logs[f"enc/nce_dim_{m_k}"] = loss_k.detach()
                if use_rsd:
                    if m_k < self.dim:
                        prefix_cos_list.append(cos_k)
                    else:
                        cos_full = cos_k
                prev = m_k

            loss_rsd = torch.zeros((), device=q_f.device, dtype=torch.float32)
            loss_total = loss_nce_total

            if use_rsd and prefix_cos_list:
                if cos_full is None:
                    with torch.no_grad():
                        q_hat_full = F.normalize(q_f.detach(), p=2, dim=-1, eps=self.eps)
                        p_hat_full = F.normalize(p_f.detach(), p=2, dim=-1, eps=self.eps)
                        cos_full = q_hat_full @ p_hat_full.T
                inv_td = 1.0 / self.rsd_temp
                with torch.no_grad():
                    p_teacher = F.softmax(cos_full.detach() * inv_td, dim=-1)
                rsd_terms = [
                    F.kl_div(F.log_softmax(cos_m * inv_td, dim=-1), p_teacher, reduction="batchmean")
                    for cos_m in prefix_cos_list
                ]
                loss_rsd = torch.stack(rsd_terms).mean()
                loss_total = loss_nce_total + self.lambda_rsd * loss_rsd

            logs["enc/nce_total"] = loss_nce_total.detach()
            logs["enc/rsd_loss"] = loss_rsd.detach()
            logs["enc/loss_total"] = loss_total.detach()
        return loss_total, logs, U_leaf

    @torch.no_grad()
    def step_basis(self, H_u: Optional[torch.Tensor], *, eta_u: float) -> Dict[str, torch.Tensor]:
        """One Flag-Manifold Riemannian SGD + Polar Retraction step on U."""
        dev = self.U.device
        zero = torch.zeros((), device=dev, dtype=torch.float32)
        eta_tensor = torch.tensor(float(eta_u), device=dev, dtype=torch.float32)

        if not self.prefix_dims or eta_u <= 0.0 or H_u is None:
            return {
                "flag/eta_u": eta_tensor,
                "flag/grad_norm_u": zero,
                "flag/u_delta": zero,
                "flag/u_from_eye": orthogonal_distance(self.U),
                "flag/u_from_init": orthogonal_distance(self.U, self.U_init),
            }

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            H = H_u.detach().to(device=dev, dtype=torch.float32)
            omega = self._project_flag_horizontal(H)
            omega_norm_sq = omega.square().sum()

            G = self.U @ omega
            step_norm_sq = (eta_u * eta_u) * omega_norm_sq
            U_new = polar_retraction(self.U - eta_u * G, method=self.retraction, step_norm_sq=step_norm_sq)

            valid = torch.isfinite(U_new).all()
            U_next = torch.where(valid, U_new, self.U)
            u_delta = (U_next - self.U).norm(p="fro")
            self.U.copy_(U_next)

            return {
                "flag/eta_u": eta_tensor,
                "flag/grad_norm_u": omega_norm_sq.sqrt(),
                "flag/u_delta": u_delta,
                "flag/u_from_eye": orthogonal_distance(self.U),
                "flag/u_from_init": orthogonal_distance(self.U, self.U_init),
            }

    def project(self, embeddings: torch.Tensor, target_dim: Optional[int] = None) -> torch.Tensor:
        if target_dim is None or target_dim == self.dim:
            return F.normalize(embeddings, p=2, dim=-1, eps=self.eps)
        if isinstance(target_dim, bool) or not isinstance(target_dim, int) or not 1 <= target_dim <= self.dim:
            raise ValueError(f"target_dim must be an integer in [1, {self.dim}].")
        V_k = self.U[:, :target_dim].detach().to(device=embeddings.device, dtype=embeddings.dtype)
        return F.normalize(embeddings @ V_k, p=2, dim=-1, eps=self.eps)
