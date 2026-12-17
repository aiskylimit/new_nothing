#!/usr/bin/env python3
"""Collect Stage 1 trace files cumulatively into experiments/trace_collect and archive to a .7z file."""

from __future__ import annotations

import argparse
import lzma
import math
import os
import shutil
from pathlib import Path
from typing import Any

import py7zr

TRACE_GLOBS: tuple[str, ...] = (
    "training_traces/*/traces.jsonl",
    "training_traces/*/metadata.json",
    "alternative_traces/*/traces.jsonl",
    "alternative_traces/*/metadata.json",
)
RESERVED_DIR_NAMES: frozenset[str] = frozenset({"final", "trace_collect"})

# Native LZMA2 header dictionary sizes (2^n and 3 * 2^(n-1)) in MiB.
NATIVE_LZMA2_DICT_SIZES_MIB: tuple[int, ...] = (
    1,
    2,
    3,
    4,
    6,
    8,
    12,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    768,
    1024,
    1536,
)
DEFAULT_MAX_RAM_GB: float = 5.0
BT4_RAM_MULTIPLIER: float = 11.5
PROCESS_OVERHEAD_MIB: int = 300


def _format_bytes(num_bytes: int) -> str:
    """Format a byte count as a human-readable string."""
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(size)} B"
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{num_bytes} B"


def _iter_experiment_dirs(exp_root: Path, dest_dir: Path) -> list[Path]:
    """Return sorted experiment directories under exp_root, excluding collector dirs."""
    if not exp_root.is_dir():
        return []
    resolved_dest = dest_dir.resolve()
    dirs: list[Path] = []
    for child in sorted(exp_root.iterdir()):
        if not child.is_dir():
            continue
        resolved_child = child.resolve()
        if resolved_child == resolved_dest or resolved_child in resolved_dest.parents:
            continue
        if child.name in RESERVED_DIR_NAMES:
            continue
        dirs.append(child)
    return dirs


def _collect_trace_files(exp_dir: Path) -> list[Path]:
    """Collect all trace and metadata files inside one experiment directory."""
    files: list[Path] = []
    for pattern in TRACE_GLOBS:
        files.extend(sorted(p for p in exp_dir.glob(pattern) if p.is_file()))
    return files


def _same_file_metadata(src: Path, dst: Path) -> bool:
    """Return True if dst already exists with matching size and mtime."""
    if not dst.is_file():
        return False
    src_stat = src.stat()
    dst_stat = dst.stat()
    return (
        src_stat.st_size == dst_stat.st_size
        and int(src_stat.st_mtime) == int(dst_stat.st_mtime)
    )


def _dir_stats(root: Path) -> tuple[int, int]:
    """Return (file_count, total_bytes) for all regular files under root."""
    if not root.is_dir():
        return 0, 0
    files = [p for p in root.rglob("*") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in files)
    return len(files), total_bytes


def _estimate_encoder_ram_mib(dict_size_mb: int) -> int:
    """Estimate peak RAM (MiB) for LZMA2 BT4 encoding plus Python/py7zr overhead."""
    return int(math.ceil(dict_size_mb * BT4_RAM_MULTIPLIER + PROCESS_OVERHEAD_MIB))


def _resolve_dict_size_mb(
    *,
    max_ram_gb: float,
    total_bytes: int,
    explicit_dict_mb: int | None = None,
) -> int:
    """Pick the largest native LZMA2 dictionary size fitting within max_ram_gb and needed for total_bytes."""
    if explicit_dict_mb is not None:
        if not (1 <= explicit_dict_mb <= 1536):
            raise ValueError("--dict-size-mb must be between 1 and 1536.")
        return explicit_dict_mb

    if max_ram_gb <= 0:
        raise ValueError("--max-ram-gb must be greater than 0.")

    budget_mib = max_ram_gb * 1024.0
    budget_dict_mb = NATIVE_LZMA2_DICT_SIZES_MIB[0]
    for candidate in NATIVE_LZMA2_DICT_SIZES_MIB:
        if _estimate_encoder_ram_mib(candidate) <= budget_mib:
            budget_dict_mb = candidate
        else:
            break

    if total_bytes <= 0:
        return budget_dict_mb

    # A dictionary larger than the total uncompressed stream cannot find extra matches.
    needed_mib = max(1, math.ceil(total_bytes / (1024 * 1024)))
    data_fit_mb = NATIVE_LZMA2_DICT_SIZES_MIB[-1]
    for candidate in NATIVE_LZMA2_DICT_SIZES_MIB:
        if candidate >= needed_mib:
            data_fit_mb = candidate
            break

    return min(budget_dict_mb, data_fit_mb)


def _build_lzma2_filters(
    compress_level: int,
    *,
    dict_size_mb: int,
    extreme: bool = True,
    nice_len: int = 273,
) -> list[dict[str, Any]]:
    """Build LZMA2 filter chain tuned for maximum compression of JSON/JSONL text."""
    preset = compress_level | py7zr.PRESET_EXTREME if extreme else compress_level
    return [
        {
            "id": py7zr.FILTER_LZMA2,
            "preset": preset,
            "dict_size": dict_size_mb * 1024 * 1024,
            "mf": lzma.MF_BT4,
            "mode": lzma.MODE_NORMAL,
            "nice_len": nice_len,
            "lc": 3,
            "lp": 0,
            "pb": 0,
        }
    ]


def _write_7z_from_dir(
    source_dir: Path,
    archive_path: Path,
    *,
    compress_level: int = 9,
    dict_size_mb: int = 384,
    extreme: bool = True,
    nice_len: int = 273,
) -> int:
    """Compress all files in source_dir into a solid .7z archive atomically, returning archive size in bytes."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_archive = archive_path.with_name(f".{archive_path.name}.tmp")

    # Group files by extension and filename so similar JSON/JSONL structures sit adjacent
    # in the solid LZMA2 stream, maximizing cross-file dictionary matches.
    files = sorted(
        (p for p in source_dir.rglob("*") if p.is_file()),
        key=lambda p: (p.suffix, p.name, p.relative_to(source_dir).as_posix()),
    )
    filters = _build_lzma2_filters(
        compress_level,
        dict_size_mb=dict_size_mb,
        extreme=extreme,
        nice_len=nice_len,
    )

    try:
        with py7zr.SevenZipFile(
            tmp_archive,
            mode="w",
            filters=filters,
        ) as archive:
            archive.set_encoded_header_mode(True)
            for file_path in files:
                arcname = file_path.relative_to(source_dir).as_posix()
                archive.write(file_path, arcname=arcname)
        os.replace(tmp_archive, archive_path)
    finally:
        if tmp_archive.exists():
            tmp_archive.unlink()
    return archive_path.stat().st_size


def collect_traces(
    exp_root: Path,
    dest_dir: Path,
    archive_path: Path,
    *,
    overwrite: bool = False,
    create_archive: bool = True,
    compress_level: int = 9,
    extreme: bool = True,
    max_ram_gb: float = DEFAULT_MAX_RAM_GB,
    dict_size_mb: int | None = None,
    nice_len: int = 273,
    clean: bool = False,
    dry_run: bool = False,
) -> None:
    """Cumulatively collect trace files into dest_dir and create archive_path (.7z)."""
    if not exp_root.is_dir():
        print(f"[collect_traces] Experiment root does not exist: {exp_root}")
        return

    if clean and dest_dir.exists() and not dry_run:
        shutil.rmtree(dest_dir)

    exp_dirs = _iter_experiment_dirs(exp_root, dest_dir)
    copied_new = 0
    updated = 0
    skipped = 0
    copied_bytes = 0

    for exp_dir in exp_dirs:
        for src in _collect_trace_files(exp_dir):
            rel = src.relative_to(exp_root)
            dst = dest_dir / rel
            src_size = src.stat().st_size

            if dst.is_file() and not overwrite and _same_file_metadata(src, dst):
                skipped += 1
                print(f"[SKIP] {rel} ({_format_bytes(src_size)})")
                continue

            status = "UPD" if dst.is_file() else "NEW"
            if dry_run:
                print(f"[dry-run {status}] {rel} ({_format_bytes(src_size)}) -> {dst}")
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                print(f"[{status}] {rel} ({_format_bytes(src_size)})")

            if status == "UPD":
                updated += 1
            else:
                copied_new += 1
            copied_bytes += src_size

    total_files, total_bytes = _dir_stats(dest_dir)
    print(
        f"[collect_traces] Run summary: new={copied_new}, updated={updated}, "
        f"skipped={skipped}, transferred={_format_bytes(copied_bytes)}"
    )
    print(
        f"[collect_traces] Accumulated in {dest_dir}: "
        f"{total_files} file(s), total size={_format_bytes(total_bytes)}"
    )

    if not create_archive:
        return
    if total_files == 0 and not dry_run:
        print(f"[collect_traces] No trace files in {dest_dir}; skipping 7z creation.")
        return

    effective_dict_mb = _resolve_dict_size_mb(
        max_ram_gb=max_ram_gb,
        total_bytes=total_bytes if not dry_run else max(total_bytes, copied_bytes),
        explicit_dict_mb=dict_size_mb,
    )
    est_ram_gb = _estimate_encoder_ram_mib(effective_dict_mb) / 1024.0

    if dry_run:
        print(
            f"[dry-run 7Z] Would compress {dest_dir} -> {archive_path} "
            f"(dict={effective_dict_mb} MiB, nice_len={nice_len}, est_ram~={est_ram_gb:.2f} GiB)"
        )
        return

    print(
        f"[collect_traces] Compressing with LZMA2 "
        f"(level={compress_level}{'e' if extreme else ''}, dict={effective_dict_mb} MiB, "
        f"nice_len={nice_len}, est_ram~={est_ram_gb:.2f} GiB)..."
    )
    archive_bytes = _write_7z_from_dir(
        dest_dir,
        archive_path,
        compress_level=compress_level,
        dict_size_mb=effective_dict_mb,
        extreme=extreme,
        nice_len=nice_len,
    )
    ratio = (archive_bytes / total_bytes * 100.0) if total_bytes > 0 else 0.0
    print(
        f"[collect_traces] Created 7z archive: {archive_path} "
        f"(size={_format_bytes(archive_bytes)}, {ratio:.1f}% of uncompressed)"
    )


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    repo_root = Path(__file__).resolve().parent
    default_exp_root = Path(os.environ.get("EXP_ROOT", repo_root / "experiments"))

    parser = argparse.ArgumentParser(
        description="Cumulatively collect trace files into experiments/trace_collect and compress to .7z.",
    )
    parser.add_argument(
        "--exp-root",
        type=Path,
        default=default_exp_root,
        help="Root experiments directory to scan (default: $EXP_ROOT or ./experiments).",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Destination trace collection directory (default: <exp-root>/trace_collect).",
    )
    parser.add_argument(
        "--archive-path",
        "--7z-path",
        dest="archive_path",
        type=Path,
        default=None,
        help="Output .7z path (default: <exp-root>/trace_collect.7z).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-copy files even when size and mtime match existing files in dest.",
    )
    parser.add_argument(
        "--no-archive",
        "--no-7z",
        dest="no_archive",
        action="store_true",
        help="Only collect files into dest without creating the .7z archive.",
    )
    parser.add_argument(
        "--compress-level",
        type=int,
        default=9,
        choices=range(0, 10),
        metavar="0-9",
        help="LZMA2 compression preset level (default: 9).",
    )
    parser.add_argument(
        "--no-extreme",
        action="store_true",
        help="Disable LZMA2 PRESET_EXTREME mode (faster, slightly larger archive).",
    )
    parser.add_argument(
        "--max-ram-gb",
        type=float,
        default=DEFAULT_MAX_RAM_GB,
        help="RAM budget in GiB for selecting LZMA2 dictionary size (default: 5.0).",
    )
    parser.add_argument(
        "--dict-size-mb",
        type=int,
        default=None,
        help="Explicit LZMA2 dictionary size in MiB (1-1536); overrides --max-ram-gb.",
    )
    parser.add_argument(
        "--nice-len",
        type=int,
        default=273,
        help="LZMA2 nice match length (8-273; default: 273 for maximum ratio).",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete existing dest directory before collecting (disables accumulation for this run).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview actions without copying files or creating .7z archive.",
    )
    args = parser.parse_args(argv)

    if not (8 <= args.nice_len <= 273):
        parser.error("--nice-len must be between 8 and 273.")

    exp_root = args.exp_root
    dest_dir = args.dest if args.dest is not None else (exp_root / "trace_collect")
    archive_path = (
        args.archive_path
        if args.archive_path is not None
        else (exp_root / "trace_collect.7z")
    )

    collect_traces(
        exp_root,
        dest_dir,
        archive_path,
        overwrite=args.overwrite,
        create_archive=not args.no_archive,
        compress_level=args.compress_level,
        extreme=not args.no_extreme,
        max_ram_gb=args.max_ram_gb,
        dict_size_mb=args.dict_size_mb,
        nice_len=args.nice_len,
        clean=args.clean,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()