#!/usr/bin/env python3
"""Collect Stage 1 trace files cumulatively into experiments/trace_collect and archive to a zip."""

from __future__ import annotations

import argparse
import os
import shutil
import zipfile
from pathlib import Path

TRACE_GLOBS: tuple[str, ...] = (
    "training_traces/*/traces.jsonl",
    "training_traces/*/metadata.json",
    "alternative_traces/*/traces.jsonl",
    "alternative_traces/*/metadata.json",
)
RESERVED_DIR_NAMES: frozenset[str] = frozenset({"final", "trace_collect"})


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


def _write_zip_from_dir(source_dir: Path, zip_path: Path, *, compress_level: int) -> int:
    """Compress all files in source_dir into zip_path atomically, returning zip size in bytes."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_name(f".{zip_path.name}.tmp")
    files = sorted(p for p in source_dir.rglob("*") if p.is_file())
    try:
        with zipfile.ZipFile(
            tmp_zip,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=compress_level,
        ) as archive:
            for file_path in files:
                arcname = file_path.relative_to(source_dir)
                archive.write(file_path, arcname=arcname)
        os.replace(tmp_zip, zip_path)
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()
    return zip_path.stat().st_size


def collect_traces(
    exp_root: Path,
    dest_dir: Path,
    zip_path: Path,
    *,
    overwrite: bool = False,
    create_zip: bool = True,
    compress_level: int = 6,
    clean: bool = False,
    dry_run: bool = False,
) -> None:
    """Cumulatively collect trace files into dest_dir and create zip_path."""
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

    if not create_zip:
        return
    if total_files == 0 and not dry_run:
        print(f"[collect_traces] No trace files in {dest_dir}; skipping zip creation.")
        return

    if dry_run:
        print(f"[dry-run ZIP] Would compress {dest_dir} -> {zip_path}")
        return

    zip_bytes = _write_zip_from_dir(dest_dir, zip_path, compress_level=compress_level)
    ratio = (zip_bytes / total_bytes * 100.0) if total_bytes > 0 else 0.0
    print(
        f"[collect_traces] Created zip: {zip_path} "
        f"(size={_format_bytes(zip_bytes)}, {ratio:.1f}% of uncompressed)"
    )


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    repo_root = Path(__file__).resolve().parent
    default_exp_root = Path(os.environ.get("EXP_ROOT", repo_root / "experiments"))

    parser = argparse.ArgumentParser(
        description="Cumulatively collect trace files into experiments/trace_collect and compress to zip.",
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
        "--zip-path",
        type=Path,
        default=None,
        help="Output zip path (default: <exp-root>/trace_collect.zip).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-copy files even when size and mtime match existing files in dest.",
    )
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="Only collect files into dest without creating the zip archive.",
    )
    parser.add_argument(
        "--compress-level",
        type=int,
        default=6,
        choices=range(0, 10),
        metavar="0-9",
        help="ZIP deflate compression level (default: 6).",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete existing dest directory before collecting (disables accumulation for this run).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview actions without copying files or creating zip.",
    )
    args = parser.parse_args(argv)

    exp_root = args.exp_root
    dest_dir = args.dest if args.dest is not None else (exp_root / "trace_collect")
    zip_path = args.zip_path if args.zip_path is not None else (exp_root / "trace_collect.zip")

    collect_traces(
        exp_root,
        dest_dir,
        zip_path,
        overwrite=args.overwrite,
        create_zip=not args.no_zip,
        compress_level=args.compress_level,
        clean=args.clean,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
