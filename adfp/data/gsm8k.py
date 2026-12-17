"""gsm8k dataset provider."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from utils.offline import (
    enable_offline_mode,
    load_cached_hf_dataset,
    load_local_dataset_rows,
)

enable_offline_mode()

from data.base import DatasetExample, DatasetProvider

_SYSTEM_PROMPT = (
    "You are a careful math tutor who explains reasoning before answering."
)


@dataclass(slots=True)
class GSM8KProvider(DatasetProvider):
    name: str = "gsm8k"
    data_path: Path | None = None

    def load(self, split: str, limit: int | None = None) -> Iterable[DatasetExample]:
        """Load GSM8K question/answer pairs strictly offline.

        Args:
            split: Dataset split name (e.g., "train", "test").
            limit: Optional cap on the number of examples.

        Returns:
            Iterable of DatasetExample with prompt and solution fields.
        """
        env_path = os.environ.get("GSM8K_PATH")
        raw_path = self.data_path or (Path(env_path) if env_path else None)
        if raw_path is not None:
            rows = load_local_dataset_rows(raw_path, split=split, subset="main")
        else:
            rows = load_cached_hf_dataset(
                "gsm8k", "main", split=split, env_var="GSM8K_PATH"
            )

        total = len(rows)
        max_rows = min(total, limit) if limit is not None else total
        for idx in range(max_rows):
            row = rows[idx]
            yield DatasetExample(
                prompt=row["question"].strip(),
                solution=row["answer"].strip(),
            )


__all__ = ["GSM8KProvider", "_SYSTEM_PROMPT"]
