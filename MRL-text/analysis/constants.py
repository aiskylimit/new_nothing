"""Shared constants for MRL-text paper analysis & table generation (no plotting deps)."""

from typing import Dict, Tuple

TRAINED_METHOD_ORDER: Tuple[str, ...] = ("flag_mrl", "mrl", "spec_mrl", "mipic", "ese")
MOTIVATION_METHOD_ORDER: Tuple[str, ...] = ("base", "base_rand", "base_pca", "mrl")

METHOD_LABELS: Dict[str, Dict[str, str]] = {
    "flag_mrl": {"label": "FlagMRL (Ours)", "short_label": "FlagMRL"},
    "mrl": {"label": "Vanilla MRL", "short_label": "MRL"},
    "spec_mrl": {"label": "SpecMRL", "short_label": "SpecMRL"},
    "mipic": {"label": "MIPIC", "short_label": "MIPIC"},
    "ese": {"label": "ESE", "short_label": "ESE"},
    "base": {"label": "Base (I_d)", "short_label": "Base"},
    "base_rand": {"label": "Base + U_rand", "short_label": "Base+Rand"},
    "base_pca": {"label": "Base + U_PCA", "short_label": "Base+PCA"},
}

MODEL_ORDER: Tuple[str, ...] = ("bert", "bgem3", "qwen3")

MODEL_DISPLAY_PLAIN: Dict[str, str] = {
    "bert": "BERT-base (d=768)",
    "bgem3": "BGE-M3 (d=1024)",
    "qwen3": "Qwen3-0.6B (d=1024)",
}

MODEL_DIR_NAMES: Dict[str, str] = {
    "bert": "bert-base-uncased",
    "bgem3": "bge-m3",
    "qwen3": "Qwen3-Embedding-0.6B",
}

NATIVE_BASE_POOLING: Dict[str, str] = {
    "bert": "mean",
    "bgem3": "cls",
    "qwen3": "last_token",
}

STS_TASKS: Tuple[str, ...] = (
    "STSBenchmark",
    "SICK-R",
    "STS12",
    "STS13",
    "STS14",
    "STS15",
)

TASK_GROUP_MAP: Dict[str, str] = {
    "STSBenchmark": "STS",
    "SICK-R": "STS",
    "STS12": "STS",
    "STS13": "STS",
    "STS14": "STS",
    "STS15": "STS",
    "QuoraRetrieval": "Retrieval",
    "ArguAna": "Retrieval",
    "TRECCOVID": "Retrieval",
    "Banking77Classification": "Classification",
    "ToxicConversationsClassification": "Classification",
    "EmotionClassification": "Classification",
    "MassiveIntentClassification": "Classification",
}

TASK_ORDER: Tuple[str, ...] = tuple(TASK_GROUP_MAP.keys())

TASK_SHORT_NAMES: Dict[str, str] = {
    "STSBenchmark": "STS-B",
    "SICK-R": "SICK-R",
    "STS12": "STS12",
    "STS13": "STS13",
    "STS14": "STS14",
    "STS15": "STS15",
    "QuoraRetrieval": "Quora (ID)",
    "ArguAna": "ArguAna",
    "TRECCOVID": "TREC-COVID",
    "Banking77Classification": "Banking77",
    "ToxicConversationsClassification": "ToxicConv",
    "EmotionClassification": "Emotion",
    "MassiveIntentClassification": "MassiveIntent",
}
