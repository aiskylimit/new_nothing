"""Offline model and dataset loading helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from utils.io import iter_jsonl

_SUPPORTED_EXTENSIONS = (".parquet", ".jsonl", ".json", ".arrow")
_STANDARD_SPLITS = ("train", "test", "validation", "val", "dev")


def enable_offline_mode() -> None:
    """Set environment flags to enforce offline execution and disable telemetry."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")


def resolve_local_model_path(model_path: str, *, label: str = "model") -> str:
    """Resolve and validate a local model/tokenizer directory or offline HF cache ID.

    Args:
        model_path: Local directory path or cached Hugging Face repo ID.
        label: Descriptive label for error messages (e.g., "model", "tokenizer").

    Returns:
        Resolved local directory path string, or the original repo ID for cache lookup.

    Raises:
        ValueError: If model_path is empty.
        NotADirectoryError: If model_path points to an existing regular file.
        FileNotFoundError: If model_path looks like a local filesystem path that does not exist.
    """
    raw = (model_path or "").strip()
    if not raw:
        raise ValueError(f"Offline {label} path must not be empty.")

    expanded = os.path.expandvars(os.path.expanduser(raw))
    if expanded != "/":
        expanded = expanded.rstrip("/\\") or "/"

    candidate = Path(expanded)
    if candidate.is_dir():
        return str(candidate.resolve())
    if candidate.exists():
        raise NotADirectoryError(
            f"Offline {label} path must be a directory, got file: {candidate}"
        )

    looks_local = (
        raw.startswith(("/", "./", "../", "~"))
        or expanded.count("/") > 1
        or "\\" in raw
    )
    if looks_local:
        raise FileNotFoundError(
            f"Offline {label} directory not found: {candidate}. "
            "Set TEACHER_MODEL / PROXY_MODEL / STUDENT_MODEL to an existing local directory."
        )
    return raw


def _read_data_file(file_path: Path, split: str) -> list[dict[str, Any]]:
    """Read rows from a single local dataset file."""
    suffix = file_path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        return list(iter_jsonl(file_path))

    if suffix == ".json":
        with file_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            return [dict(row) for row in payload]
        if isinstance(payload, dict):
            for key in (split, "data", "rows"):
                value = payload.get(key)
                if isinstance(value, list):
                    return [dict(row) for row in value]
        raise ValueError(
            f"Unsupported JSON structure in {file_path}; expected a list or dict containing '{split}', 'data', or 'rows'."
        )

    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq

            return pq.read_table(file_path).to_pylist()
        except ImportError:
            from datasets import load_dataset

            ds = load_dataset("parquet", data_files=str(file_path), split="train")
            return [dict(row) for row in ds]

    if suffix == ".arrow":
        from datasets import Dataset

        ds = Dataset.from_file(str(file_path))
        return [dict(row) for row in ds]

    raise ValueError(f"Unsupported offline dataset file format: {file_path}")


def _read_files_in_order(files: list[Path], split: str) -> list[dict[str, Any]]:
    """Read and concatenate rows across multiple sorted files."""
    rows: list[dict[str, Any]] = []
    for file_path in sorted(files):
        rows.extend(_read_data_file(file_path, split))
    return rows


def _matches_split(stem: str, split: str) -> bool:
    """Return True if a file stem matches the target split name."""
    lowered_stem = stem.lower()
    lowered_split = split.lower()
    return lowered_stem == lowered_split or lowered_stem.startswith(
        (f"{lowered_split}-", f"{lowered_split}_", f"{lowered_split}.")
    )


def _looks_like_other_split(stem: str, target_split: str) -> bool:
    """Return True if a file stem appears to belong to a different standard split."""
    lowered_target = target_split.lower()
    for other in _STANDARD_SPLITS:
        if other == lowered_target:
            continue
        if _matches_split(stem, other):
            return True
    return False


def _load_from_hf_disk_dir(cand: Path, split: str) -> list[dict[str, Any]] | None:
    """Load rows if cand (or cand/split) is a Hugging Face save_to_disk directory."""
    if (cand / "dataset_dict.json").is_file():
        from datasets import load_from_disk

        ds_dict = load_from_disk(str(cand))
        if split not in ds_dict:
            available = ", ".join(ds_dict.keys())
            raise KeyError(
                f"Split '{split}' not found in dataset directory {cand}. Available splits: [{available}]"
            )
        return [dict(row) for row in ds_dict[split]]

    split_dir = cand / split
    if split_dir.is_dir() and (
        (split_dir / "dataset_info.json").is_file() or (split_dir / "state.json").is_file()
    ):
        from datasets import load_from_disk

        ds = load_from_disk(str(split_dir))
        return [dict(row) for row in ds]

    if (cand / "dataset_info.json").is_file() or (cand / "state.json").is_file():
        from datasets import load_from_disk

        ds = load_from_disk(str(cand))
        return [dict(row) for row in ds]

    return None


def load_local_dataset_rows(
    path: Path | str,
    *,
    split: str,
    subset: str | None = None,
) -> list[dict[str, Any]]:
    """Load dataset rows strictly from a local file or directory.

    Supports single files (.jsonl, .ndjson, .json, .parquet, .arrow), Hugging Face
    ``save_to_disk`` Arrow directories, and cloned dataset repositories containing
    split subdirectories or split-prefixed data files.

    Args:
        path: Local file or directory path.
        split: Split name to load (e.g., "train", "test").
        subset: Optional subset/config subdirectory (e.g., "main" for GSM8K).

    Returns:
        List of row dictionaries.

    Raises:
        FileNotFoundError: If the path does not exist or no matching split data is found.
    """
    expanded = os.path.expandvars(os.path.expanduser(str(path)))
    p = Path(expanded)
    if not p.exists():
        raise FileNotFoundError(f"Offline dataset path not found: {p}")

    if p.is_file():
        return _read_data_file(p, split)

    if not p.is_dir():
        raise FileNotFoundError(f"Offline dataset path is neither file nor directory: {p}")

    raw_candidates: list[Path] = []
    if subset:
        raw_candidates.extend([p / subset, p / subset / "data"])
    raw_candidates.extend([p, p / "data"])

    candidates: list[Path] = []
    seen: set[Path] = set()
    for cand in raw_candidates:
        if cand.is_dir() and cand not in seen:
            seen.add(cand)
            candidates.append(cand)

    for cand in candidates:
        # Priority 1: Hugging Face save_to_disk Arrow layout
        hf_rows = _load_from_hf_disk_dir(cand, split)
        if hf_rows is not None:
            return hf_rows

        # Priority 2: Split subdirectory (e.g., cand/train/*.parquet)
        split_dir = cand / split
        if split_dir.is_dir():
            for ext in _SUPPORTED_EXTENSIONS:
                files = [f for f in split_dir.iterdir() if f.is_file() and f.suffix.lower() == ext]
                if files:
                    return _read_files_in_order(files, split)

        # Priority 3: Files directly in cand matching split name
        for ext in _SUPPORTED_EXTENSIONS:
            files = [
                f
                for f in cand.iterdir()
                if f.is_file() and f.suffix.lower() == ext and _matches_split(f.stem, split)
            ]
            if files:
                return _read_files_in_order(files, split)

        # Priority 4: Fallback if files in cand do not belong to another standard split
        for ext in _SUPPORTED_EXTENSIONS:
            files = [f for f in cand.iterdir() if f.is_file() and f.suffix.lower() == ext]
            if files and not any(_looks_like_other_split(f.stem, split) for f in files):
                return _read_files_in_order(files, split)

    raise FileNotFoundError(f"No offline data files found for split '{split}' under {p}")


def load_cached_hf_dataset(
    repo_id: str,
    config_name: str | None,
    *,
    split: str,
    env_var: str,
) -> list[dict[str, Any]]:
    """Load a dataset strictly from the local Hugging Face cache.

    Args:
        repo_id: Hugging Face dataset repository ID.
        config_name: Optional dataset configuration/subset name.
        split: Dataset split to load.
        env_var: Environment variable name to mention in error messages.

    Returns:
        List of row dictionaries.

    Raises:
        FileNotFoundError: If the dataset is unavailable in the local cache.
    """
    enable_offline_mode()
    from datasets import DownloadConfig, load_dataset

    download_cfg = DownloadConfig(local_files_only=True)
    try:
        if config_name is not None:
            dataset = load_dataset(repo_id, config_name, split=split, download_config=download_cfg)
        else:
            dataset = load_dataset(repo_id, split=split, download_config=download_cfg)
    except Exception as exc:
        raise FileNotFoundError(
            f"Offline dataset '{repo_id}' (split='{split}') not found in local HF cache. "
            f"Set {env_var}=/path/to/local/dataset to load from a local directory or file."
        ) from exc
    return [dict(row) for row in dataset]


__all__ = [
    "enable_offline_mode",
    "resolve_local_model_path",
    "load_local_dataset_rows",
    "load_cached_hf_dataset",
]
