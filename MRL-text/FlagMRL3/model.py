"""Model wrapper and checkpoint I/O for FlagMRL-3."""

import json
import logging
from pathlib import Path
from typing import Optional

import torch
from torch import nn
from transformers import AutoConfig, AutoModel

from FlagMRL3.flagmrl_3 import VALID_U_INITS, FlagMRL3Basis, orthogonality_error
from utils.pooling import mean_pooling

VALID_POOLINGS = ("cls", "mean")
CHECKPOINT_CONFIG_NAME = "flagmrl3_config.json"
CHECKPOINT_BASIS_NAME = "flagmrl3_basis.pt"
MAX_CHECKPOINT_ORTH_ERROR = 1e-3


def _load_compatible_config(model_path, *, trust_remote_code: bool = True):
    config = AutoConfig.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=trust_remote_code
    )
    if not hasattr(config, "rope_theta"):
        rope_params = getattr(config, "rope_parameters", None)
        if isinstance(rope_params, dict) and "rope_theta" in rope_params:
            config.rope_theta = rope_params["rope_theta"]
        else:
            cfg_file = Path(model_path) / "config.json"
            if cfg_file.is_file():
                raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                if "rope_theta" in raw_cfg:
                    config.rope_theta = raw_cfg["rope_theta"]
    return config


def load_pretrained_encoder(model_path, *, fp32: bool = False, **kwargs) -> nn.Module:
    kwargs["local_files_only"] = True
    kwargs.setdefault("trust_remote_code", True)
    kwargs.setdefault("use_kernels", False)
    if "config" not in kwargs:
        kwargs["config"] = _load_compatible_config(
            model_path, trust_remote_code=kwargs["trust_remote_code"]
        )
    if not fp32:
        return AutoModel.from_pretrained(model_path, **kwargs)
    try:
        return AutoModel.from_pretrained(model_path, dtype=torch.float32, **kwargs)
    except TypeError:
        return AutoModel.from_pretrained(model_path, torch_dtype=torch.float32, **kwargs)


def pool_hidden(hidden: torch.Tensor, attention_mask: Optional[torch.Tensor], pooling: str) -> torch.Tensor:
    if pooling == "cls":
        return hidden[:, 0, :].float()
    if pooling == "mean":
        return mean_pooling(hidden, attention_mask)
    raise ValueError(f"pooling must be one of {VALID_POOLINGS}, got '{pooling}'.")


class FlagMRL3TextModel(nn.Module):
    """Text encoder paired with an orthogonal FlagMRL-3 basis."""

    def __init__(self, encoder: nn.Module, basis: FlagMRL3Basis, pooling: str = "mean") -> None:
        super().__init__()
        if pooling not in VALID_POOLINGS:
            raise ValueError(f"pooling must be one of {VALID_POOLINGS}, got '{pooling}'.")
        self.encoder = encoder
        self.basis = basis
        self.embedding_pooling = pooling

    @property
    def device(self) -> torch.device:
        return next(self.encoder.parameters()).device

    @property
    def config(self):
        return self.encoder.config

    def forward(self, *args, **kwargs):
        kwargs["return_dict"] = True
        return self.encoder(*args, **kwargs)

    def encode(self, features: dict) -> torch.Tensor:
        output = self(**features)
        return pool_hidden(output.last_hidden_state, features.get("attention_mask"), self.embedding_pooling)

    def project_embeddings(self, embeddings: torch.Tensor, target_dim: Optional[int] = None) -> torch.Tensor:
        with torch.amp.autocast(device_type=embeddings.device.type, enabled=False):
            return self.basis.project(embeddings.float(), target_dim=target_dim)

    def sentence_embeddings(self, input_ids, attention_mask, dim: Optional[int] = None, **kwargs) -> torch.Tensor:
        pooled = self.encode({"input_ids": input_ids, "attention_mask": attention_mask, **kwargs})
        target_dim = pooled.size(-1) if dim is None else dim
        if isinstance(target_dim, bool) or not isinstance(target_dim, int) or not 1 <= target_dim <= pooled.size(-1):
            raise ValueError("dim must be an integer in [1, hidden_size].")
        return self.project_embeddings(pooled, target_dim=target_dim)

    def save_pretrained(self, output_dir, tokenizer=None, *, logger=None) -> None:
        logger = logger or logging.getLogger(__name__)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        self.encoder.save_pretrained(output_dir / "encoder")
        if tokenizer is not None:
            tokenizer.save_pretrained(output_dir)

        metadata = {
            "format_version": 1,
            "method": "flag_mrl_3",
            "pooling": self.embedding_pooling,
            "dim": self.basis.dim,
            "m_dims": self.basis.m_dims,
            "tau": self.basis.tau,
            "lr_u": self.basis.lr_u,
            "lambda_rsd": self.basis.lambda_rsd,
            "rsd_temp": self.basis.rsd_temp,
            "eps": self.basis.eps,
            "u_init": self.basis.u_init,
            "retraction": self.basis.retraction,
        }
        (output_dir / CHECKPOINT_CONFIG_NAME).write_text(json.dumps(metadata, indent=2) + "\n")
        torch.save(self.basis.state_dict(), output_dir / CHECKPOINT_BASIS_NAME)
        logger.info("Checkpoint: saved encoder, basis, and config to %s", output_dir)

    @classmethod
    def from_pretrained(cls, checkpoint_dir, **encoder_kwargs) -> "FlagMRL3TextModel":
        checkpoint_dir = Path(checkpoint_dir)
        metadata = json.loads((checkpoint_dir / CHECKPOINT_CONFIG_NAME).read_text())
        if metadata.get("format_version") != 1 or metadata.get("pooling") not in VALID_POOLINGS:
            raise ValueError("Unsupported FlagMRL-3 checkpoint format or pooling.")

        encoder = load_pretrained_encoder(checkpoint_dir / "encoder", **encoder_kwargs)
        if encoder.config.hidden_size != metadata["dim"]:
            raise ValueError("Encoder hidden size does not match the saved FlagMRL-3 basis.")

        u_init = metadata.get("u_init", "random")
        if u_init not in VALID_U_INITS:
            u_init = "random"

        basis = FlagMRL3Basis(
            dim=metadata["dim"],
            m_dims=metadata["m_dims"],
            tau=metadata["tau"],
            lr_u=metadata["lr_u"],
            lambda_rsd=metadata.get("lambda_rsd", 0.0),
            rsd_temp=metadata.get("rsd_temp", 0.1),
            eps=metadata["eps"],
            u_init=u_init,
            retraction=metadata.get("retraction", "newton_schulz"),
        )
        state = torch.load(checkpoint_dir / CHECKPOINT_BASIS_NAME, map_location="cpu", weights_only=True)
        U_saved = state.get("U")
        if (
            U_saved is None
            or U_saved.shape != basis.U.shape
            or not torch.isfinite(U_saved).all()
            or orthogonality_error(U_saved) > MAX_CHECKPOINT_ORTH_ERROR
        ):
            raise ValueError("Invalid FlagMRL-3 orthogonal basis in checkpoint.")

        basis.load_state_dict({"U": U_saved}, strict=True)
        basis.U_init.copy_(basis.U)
        return cls(encoder, basis, pooling=metadata["pooling"]).eval()
