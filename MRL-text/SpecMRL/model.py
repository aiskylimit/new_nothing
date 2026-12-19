"""Projected MRL from Spec-MRL-master/train/modeling.py.

The shared pipeline supplies annotated positive pairs on one GPU. The original
projection initialization, differentiable one-step QR update, descending prefix
dimensions, and weighted InfoNCE are retained. Evaluation recomputes one QR step
from the saved head and last basis, as in run4mteb_SpecMRL-alldims.py.
"""

import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel

from SpecMRL.config import (
    DEFAULT_LEVEL_WEIGHT, POWER_ITERATIONS, PROJECTION_EXPANSION, PROJECTION_INIT_STD, resolve_training_dims,
)
from utils.loss import info_nce
from utils.pooling import mean_pooling


class SpectralProjector(nn.Module):
    def __init__(self, hidden_size, *, initialize=True):
        super().__init__()
        self.proj_head = nn.Parameter(torch.empty(PROJECTION_EXPANSION * hidden_size, hidden_size))
        self.register_buffer("last_Vh", torch.empty(hidden_size, hidden_size))
        self.register_buffer("eval_basis", None, persistent=False)
        if initialize:
            nn.init.normal_(self.proj_head, mean=0.0, std=PROJECTION_INIT_STD)
            with torch.no_grad():
                # The source divides by the row count only for this initial SVD.
                covariance = self.proj_head.T @ self.proj_head / self.proj_head.size(0)
                self.last_Vh.copy_(torch.linalg.svd(covariance.float()).Vh)

    def compute_basis(self):
        # Do not detach the head or QR: the original learns the head through QR.
        with torch.autocast(device_type=self.proj_head.device.type, enabled=False):
            head = self.proj_head.float()
            covariance = head.T @ head
            q = self.last_Vh.T.float()
            for _ in range(POWER_ITERATIONS):
                q, _ = torch.linalg.qr(covariance @ q)
            return q.T.contiguous()

    def training_basis(self):
        basis = self.compute_basis()
        # Rebind rather than copy in-place: QR backward still needs the old basis.
        self.last_Vh = basis.detach()
        self.eval_basis = None
        return basis

    def evaluation_basis(self):
        if self.eval_basis is None:
            with torch.no_grad():
                self.eval_basis = self.compute_basis().detach()
        return self.eval_basis

    def train(self, mode=True):
        if mode:
            self.eval_basis = None
        return super().train(mode)


class SpecTextModel(nn.Module):
    def __init__(self, encoder, training_dims=None, level_weights=None, *, initialize=True):
        super().__init__()
        self.encoder = encoder
        self.embedding_pooling = "mean"
        self.training_dims = resolve_training_dims(encoder.config.hidden_size, training_dims)
        self.level_weights = (
            [DEFAULT_LEVEL_WEIGHT] * len(self.training_dims)
            if level_weights is None
            else list(level_weights)
        )
        if not self.training_dims or any(isinstance(d, bool) or not isinstance(d, int) or d < 1
                                         for d in self.training_dims):
            raise ValueError("training_dims must contain positive integer prefix sizes.")
        if (len(self.training_dims) != len(self.level_weights)
                or any(not math.isfinite(w) or w <= 0 for w in self.level_weights)):
            raise ValueError("Provide one positive finite level weight per training dimension.")
        self.projector = SpectralProjector(encoder.config.hidden_size, initialize=initialize)

    @property
    def config(self):
        return self.encoder.config

    @property
    def device(self):
        return next(self.encoder.parameters()).device

    def forward(self, *args, **kwargs):
        kwargs["return_dict"] = True
        return self.encoder(*args, **kwargs)

    def encode(self, features):
        output = self(**features)
        return mean_pooling(output.last_hidden_state, features["attention_mask"])

    def compute_loss_from_reps(self, q, p, temperature):
        basis = self.projector.training_basis()
        with torch.autocast(device_type=q.device.type, enabled=False):
            projected_q, projected_p = q.float() @ basis.T, p.float() @ basis.T
            total = projected_q.new_zeros(())
            metrics = {}
            for dim, weight in zip(self.training_dims, self.level_weights):
                # Preserve source slicing when a requested prefix exceeds hidden_size.
                loss, _ = info_nce(projected_q[:, :dim], projected_p[:, :dim], temperature)
                total = total + weight * loss
                metrics[f"loss_dim_{dim}"] = loss.detach()
            metrics["spec_mrl_loss"] = total.detach()
        return total, metrics

    def project_sentence_embeddings(self, pooled):
        basis = self.projector.evaluation_basis()
        with torch.autocast(device_type=pooled.device.type, enabled=False):
            return pooled.float() @ basis.T

    def sentence_embeddings(self, input_ids, attention_mask, dim=None, normalize=True, **kwargs):
        pooled = self.encode({"input_ids": input_ids, "attention_mask": attention_mask, **kwargs})
        embeddings = self.project_sentence_embeddings(pooled)
        dim = embeddings.size(-1) if dim is None else dim
        if isinstance(dim, bool) or not isinstance(dim, int) or not 0 < dim <= embeddings.size(-1):
            raise ValueError("dim must be an integer in [1, hidden_size].")
        embeddings = embeddings[:, :dim]
        return F.normalize(embeddings, dim=-1) if normalize else embeddings

    def save_pretrained(self, output_dir, tokenizer=None):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(output_dir / "encoder")
        if tokenizer is not None:
            tokenizer.save_pretrained(output_dir)
        torch.save(self.projector.proj_head.detach().cpu(), output_dir / "proj_head.pt")
        torch.save(self.projector.last_Vh.detach().cpu(), output_dir / "last_Vh.pt")
        metadata = {"format_version": 1, "pooling": self.embedding_pooling,
                    "full_dim": self.config.hidden_size, "training_dims": self.training_dims,
                    "level_weights": self.level_weights, "projection_expansion": PROJECTION_EXPANSION,
                    "projection_init_std": PROJECTION_INIT_STD, "power_iterations": POWER_ITERATIONS}
        (output_dir / "spec_config.json").write_text(json.dumps(metadata, indent=2) + "\n")

    @classmethod
    def from_pretrained(cls, checkpoint_dir, **encoder_kwargs):
        checkpoint_dir = Path(checkpoint_dir)
        metadata = json.loads((checkpoint_dir / "spec_config.json").read_text())
        if (metadata.get("format_version") != 1 or metadata.get("pooling") != "mean"
                or metadata.get("projection_expansion") != PROJECTION_EXPANSION
                or metadata.get("power_iterations") != POWER_ITERATIONS):
            raise ValueError("Unsupported SpecMRL checkpoint configuration.")
        encoder_kwargs.update(local_files_only=True)
        encoder_kwargs.setdefault("trust_remote_code", True)
        encoder_kwargs.setdefault("use_kernels", False)
        if "config" not in encoder_kwargs:
            cfg = AutoConfig.from_pretrained(
                checkpoint_dir / "encoder", local_files_only=True, trust_remote_code=encoder_kwargs["trust_remote_code"]
            )
            if not hasattr(cfg, "rope_theta"):
                rp = getattr(cfg, "rope_parameters", None)
                if isinstance(rp, dict) and "rope_theta" in rp:
                    cfg.rope_theta = rp["rope_theta"]
                else:
                    cf = checkpoint_dir / "encoder" / "config.json"
                    if cf.is_file():
                        raw = json.loads(cf.read_text(encoding="utf-8"))
                        if "rope_theta" in raw:
                            cfg.rope_theta = raw["rope_theta"]
            encoder_kwargs["config"] = cfg
        encoder = AutoModel.from_pretrained(checkpoint_dir / "encoder", **encoder_kwargs)
        if encoder.config.hidden_size != metadata["full_dim"]:
            raise ValueError("Encoder hidden size does not match SpecMRL projection.")
        model = cls(encoder, metadata["training_dims"], metadata["level_weights"], initialize=False)
        head = torch.load(checkpoint_dir / "proj_head.pt", map_location="cpu", weights_only=True)
        basis = torch.load(checkpoint_dir / "last_Vh.pt", map_location="cpu", weights_only=True)
        if (head.shape != model.projector.proj_head.shape or basis.shape != model.projector.last_Vh.shape
                or not torch.isfinite(head).all() or not torch.isfinite(basis).all()):
            raise ValueError("Invalid SpecMRL projection head or last basis in checkpoint.")
        with torch.no_grad():
            model.projector.proj_head.copy_(head)
            model.projector.last_Vh.copy_(basis)
        return model.eval()
