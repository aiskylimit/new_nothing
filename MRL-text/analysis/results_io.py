"""Checkpoint resolution and unified parser for result.json and run logs."""

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

from analysis.constants import MODEL_DIR_NAMES, MODEL_ORDER, TASK_GROUP_MAP, TASK_ORDER, TRAINED_METHOD_ORDER

GROUP_ORDER: Tuple[str, ...] = ("STS", "Retrieval", "Classification", "Overall")


def _discover_optional_run_logs(repo_root: Path) -> List[Path]:
    """Return any top-level _run-*.log files (newest first) as an optional local fallback."""
    return sorted((p for p in repo_root.glob("_run-*.log") if p.is_file()), reverse=True)


@dataclass
class RunResult:
    model: str
    method: str
    dims: List[int]
    tasks: Dict[str, List[float]]  # scale x100
    metrics: Dict[str, str]
    groups: Dict[str, List[float]]  # scale x100
    source: str
    eval_seconds: Optional[float] = None
    extra: Dict = field(default_factory=dict)

    def overall_avg_low3(self) -> Tuple[float, float]:
        return compute_avg_low3(self.groups["Overall"])

    def group_avg_low3(self, group: str) -> Tuple[float, float]:
        return compute_avg_low3(self.groups[group])

    def task_avg_low3(self, task: str) -> Tuple[float, float]:
        return compute_avg_low3(self.tasks[task])


def compute_avg_low3(values: List[float]) -> Tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    avg = sum(values) / float(len(values))
    low3_n = min(3, len(values))
    low3 = sum(values[:low3_n]) / float(low3_n)
    return avg, low3


def _is_complete_result_dir(path: Path) -> bool:
    res_file = path / "result.json"
    if not res_file.is_file():
        return False
    try:
        data = json.loads(res_file.read_text(encoding="utf-8"))
        return data.get("status") == "complete"
    except Exception:
        return False


def _candidate_main_dirs(repo_root: Path, model_key: str, method: str) -> List[Path]:
    mdir = MODEL_DIR_NAMES[model_key]
    paper_main = repo_root / "checkpoints" / "paper_runs" / "main_table" / mdir
    old_main = repo_root / "checkpoints" / "main_table" / mdir / "n150000_ep1_s42"
    cands: List[Path] = []
    if method == "flag_mrl":
        cands.append(paper_main / "flag3_pca_rsd1_pca4096")
        if model_key == "bgem3":
            cands.append(
                repo_root
                / "checkpoints"
                / "flag_mrl_3"
                / "bge-m3"
                / "bs64_lr2e-5_t0.05_ep1_s42_initpca_lru0p05_rsd1p0_td0p1_poolmean_wr0.1_cosine"
            )
        cands.append(old_main / "flag3_pca")
    elif method == "mrl":
        if model_key == "qwen3":
            cands.append(paper_main / "mrl_bf16")
        cands.append(paper_main / "mrl")
        cands.append(old_main / "mrl")
    elif method == "ese":
        if model_key == "qwen3":
            cands.append(paper_main / "ese_bf16")
        cands.append(paper_main / "ese")
        cands.append(old_main / "ese")
    else:
        cands.append(paper_main / method)
        cands.append(old_main / method)
    return cands


CHECKPOINT_MARKERS = ("config.json", "encoder", "flagmrl3_config.json", "spec_config.json")


def resolve_checkpoint(repo_root: Path, model_key: str, method: str, *, require_complete: bool = False) -> Optional[Path]:
    cands = _candidate_main_dirs(repo_root, model_key, method)
    # Always prefer a complete evaluated checkpoint first so an aborted/partial dir never shadows one.
    for c in cands:
        if _is_complete_result_dir(c):
            return c
    if require_complete:
        return None
    for c in cands:
        if c.is_dir() and any((c / marker).exists() for marker in CHECKPOINT_MARKERS):
            return c
    return None


def _candidate_ablation_dirs(repo_root: Path, variant: str) -> List[Path]:
    paper_abl = repo_root / "checkpoints" / "paper_runs" / "ablations" / "bge-m3"
    sweep_root = repo_root / "checkpoints" / "flag_mrl_3" / "bge-m3"
    old_main = repo_root / "checkpoints" / "main_table" / "bge-m3" / "n150000_ep1_s42"
    mapping = {
        "flag_mrl_full": [
            sweep_root / "bs64_lr2e-5_t0.05_ep1_s42_initpca_lru0p05_rsd1p0_td0p1_poolmean_wr0.1_cosine",
            repo_root / "checkpoints" / "paper_runs" / "main_table" / "bge-m3" / "flag3_pca_rsd1_pca4096",
        ],
        "comp_no_rsd": [
            sweep_root / "bs64_lr2e-5_t0.05_ep1_s42_initpca_lru0p05_rsd0p0_td0p1_poolmean_wr0.1_cosine",
        ],
        "comp_static_pca_rsd1": [paper_abl / "comp_static_pca_rsd1"],
        "comp_static_pca_rsd0": [paper_abl / "comp_static_pca_rsd0"],
        "comp_mrl_rsd1": [paper_abl / "comp_mrl_rsd1"],
        "mrl": [old_main / "mrl"],
        "init_identity_rsd1": [paper_abl / "init_identity_rsd1"],
        "init_random_rsd1": [paper_abl / "init_random_rsd1"],
        "init_pca_rsd1": [
            sweep_root / "bs64_lr2e-5_t0.05_ep1_s42_initpca_lru0p05_rsd1p0_td0p1_poolmean_wr0.1_cosine",
        ],
        "lam_0.0": [sweep_root / "bs64_lr2e-5_t0.05_ep1_s42_initpca_lru0p05_rsd0p0_td0p1_poolmean_wr0.1_cosine"],
        "lam_1.0": [sweep_root / "bs64_lr2e-5_t0.05_ep1_s42_initpca_lru0p05_rsd1p0_td0p1_poolmean_wr0.1_cosine"],
        "lam_2.0": [sweep_root / "bs64_lr2e-5_t0.05_ep1_s42_initpca_lru0p05_rsd2p0_td0p1_poolmean_wr0.1_cosine"],
        "lam_3.0": [old_main / "flag3_pca"],
        "lam_4.0": [sweep_root / "bs64_lr2e-5_t0.05_ep1_s42_initpca_lru0p05_rsd4p0_td0p1_poolmean_wr0.1_cosine"],
        "lam_5.0": [sweep_root / "bs64_lr2e-5_t0.05_ep1_s42_initpca_lru0p05_rsd5p0_td0p1_poolmean_wr0.1_cosine"],
        "sweep_lru_0p0": [paper_abl / "comp_static_pca_rsd1"],
        "sweep_lru_0p01": [paper_abl / "sweep_lru_0p01"],
        "sweep_lru_0p05": [
            sweep_root / "bs64_lr2e-5_t0.05_ep1_s42_initpca_lru0p05_rsd1p0_td0p1_poolmean_wr0.1_cosine",
            repo_root / "checkpoints" / "paper_runs" / "main_table" / "bge-m3" / "flag3_pca_rsd1_pca4096",
        ],
        "sweep_lru_0p1": [paper_abl / "sweep_lru_0p1"],
        "sweep_lru_0p2": [paper_abl / "sweep_lru_0p2"],
        "sweep_pca_n512": [paper_abl / "sweep_pca_n512"],
        "sweep_pca_n1024": [paper_abl / "sweep_pca_n1024"],
        "sweep_pca_n2048": [paper_abl / "sweep_pca_n2048"],
        "sweep_pca_n8192": [
            sweep_root / "bs64_lr2e-5_t0.05_ep1_s42_initpca_lru0p05_rsd1p0_td0p1_poolmean_wr0.1_cosine",
            repo_root / "checkpoints" / "paper_runs" / "main_table" / "bge-m3" / "flag3_pca_rsd1_pca4096",
        ],
        "sweep_pca_n16384": [paper_abl / "sweep_pca_n16384"],
    }
    return mapping.get(variant, [])


def resolve_ablation_checkpoint(repo_root: Path, variant: str) -> Optional[Path]:
    cands = _candidate_ablation_dirs(repo_root, variant)
    for c in cands:
        if _is_complete_result_dir(c):
            return c
    for c in cands:
        if c.is_dir() and any((c / marker).exists() for marker in CHECKPOINT_MARKERS):
            return c
    return None


def _compute_groups_from_tasks(tasks: Dict[str, List[float]], dims: List[int]) -> Dict[str, List[float]]:
    n_dims = len(dims)
    groups: Dict[str, List[float]] = {}
    for gname in ("STS", "Retrieval", "Classification"):
        g_tasks = [t for t in TASK_ORDER if TASK_GROUP_MAP[t] == gname and t in tasks]
        if g_tasks:
            groups[gname] = [sum(tasks[t][i] for t in g_tasks) / float(len(g_tasks)) for i in range(n_dims)]
    present_all = [t for t in TASK_ORDER if t in tasks]
    if present_all:
        groups["Overall"] = [sum(tasks[t][i] for t in present_all) / float(len(present_all)) for i in range(n_dims)]
    return groups


def load_result_json(res_path: Path, model_key: str, method: str) -> Optional[RunResult]:
    if not res_path.is_file():
        return None
    try:
        data = json.loads(res_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if data.get("status") != "complete":
        return None
    dims = sorted(int(d) for d in data.get("matryoshka_dims", []))
    if not dims:
        return None
    scores = data.get("scores", {})
    metrics = data.get("metrics", {})
    tasks: Dict[str, List[float]] = {}
    for task in data.get("completed_tasks", list(TASK_ORDER)):
        vals = []
        ok = True
        for d in dims:
            raw_v = scores.get(f"dim_{d}", {}).get(task)
            if raw_v is None:
                ok = False
                break
            vals.append(float(raw_v) * 100.0)
        if ok:
            tasks[task] = vals
    groups = _compute_groups_from_tasks(tasks, dims)
    # Use printed overall_x100 if present and matching dim count
    if "overall_x100" in data:
        ov = [data["overall_x100"].get(f"dim_{d}") for d in dims]
        if all(v is not None for v in ov):
            groups["Overall"] = [float(v) for v in ov]
    return RunResult(
        model=model_key,
        method=method,
        dims=dims,
        tasks=tasks,
        metrics=metrics,
        groups=groups,
        source=str(res_path),
        eval_seconds=float(data["eval_seconds"]) if data.get("eval_seconds") is not None else None,
    )


def parse_complete_blocks_from_log(log_path: Path) -> Dict[str, RunResult]:
    """Parse all complete 13/13 MTEB summary blocks from a (possibly interleaved) log file."""
    if not log_path.is_file():
        return {}
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    results: Dict[str, RunResult] = {}
    i = 0
    while i < len(lines):
        m = re.match(r"Task complete: MassiveIntentClassification \(13/13\)\. Summary updated: (.+)/summary\.txt", lines[i])
        if not m:
            i += 1
            continue
        ckpt_full = m.group(1)
        rel = ckpt_full.split("checkpoints/")[-1] if "checkpoints/" in ckpt_full else ckpt_full
        dims: List[int] = []
        tasks: Dict[str, List[float]] = {}
        metrics: Dict[str, str] = {}
        groups: Dict[str, List[float]] = {}
        eval_seconds: Optional[float] = None
        mode = None
        j = i + 1
        while j < len(lines) and j < i + 65:
            line = lines[j]
            if line.startswith("MTEB results:"):
                break
            em = re.search(r"Eval time:\s*([0-9.]+)s", line)
            if em:
                eval_seconds = float(em.group(1))
            if line.startswith("| Task | Metric |"):
                parts = [p.strip() for p in line.strip("|").split("|")]
                dims = [int(x) for x in parts[2:]]
                mode = "tasks"
            elif line.startswith("| Group | Tasks |"):
                mode = "groups"
            elif line.startswith("|") and not line.startswith("| ---"):
                parts = [p.strip() for p in line.strip("|").split("|")]
                if mode == "tasks" and dims and len(parts) == 2 + len(dims):
                    tasks[parts[0]] = [float(x) * 100.0 for x in parts[2:]]
                    metrics[parts[0]] = parts[1]
                elif mode == "groups" and dims and len(parts) == 2 + len(dims):
                    groups[parts[0].replace("**", "")] = [float(x) for x in parts[2:]]
            j += 1
        if dims and len(tasks) == 13 and "Overall" in groups:
            results[rel] = RunResult(
                model="",
                method="",
                dims=dims,
                tasks=tasks,
                metrics=metrics,
                groups=groups,
                source=f"{log_path.name}:{i + 1}",
                eval_seconds=eval_seconds,
            )
        i = j
    return results


def load_all_log_results(repo_root: Path) -> Dict[str, RunResult]:
    merged: Dict[str, RunResult] = {}
    # Load older first so newer overrides if duplicated
    for p in reversed(_discover_optional_run_logs(repo_root)):
        merged.update(parse_complete_blocks_from_log(p))
    return merged


def _match_log_key(log_results: Dict[str, RunResult], cand_paths: List[Path], repo_root: Path) -> Optional[RunResult]:
    for c in cand_paths:
        rel = c.relative_to(repo_root).as_posix()
        if rel.startswith("checkpoints/"):
            rel_key = rel[len("checkpoints/") :]
        else:
            rel_key = rel
        if rel_key in log_results:
            return log_results[rel_key]
    return None


def load_all_results(repo_root: Path) -> Tuple[Dict[str, Dict[str, RunResult]], Dict[str, RunResult]]:
    """Return (main_results[model][method], ablation_results[variant]).

    Reads result.json directly from checkpoint folders under checkpoints/ (paper_runs first).
    Only scans optional top-level _run-*.log files lazily if any slot is missing on disk.
    """
    log_results: Optional[Dict[str, RunResult]] = None

    def _get_log_results() -> Dict[str, RunResult]:
        nonlocal log_results
        if log_results is None:
            log_results = load_all_log_results(repo_root)
        return log_results

    main_results: Dict[str, Dict[str, RunResult]] = {m: {} for m in MODEL_ORDER}

    for model_key in MODEL_ORDER:
        for method in TRAINED_METHOD_ORDER:
            cands = _candidate_main_dirs(repo_root, model_key, method)
            loaded: Optional[RunResult] = None
            for c in cands:
                res = load_result_json(c / "result.json", model_key, method)
                if res is not None:
                    loaded = res
                    break
            matched_rel = ""
            if loaded is None:
                logs = _get_log_results()
                fallback = _match_log_key(logs, cands, repo_root)
                if fallback is not None:
                    matched_rel = _rel_of_match(cands, logs, repo_root)
                    loaded = RunResult(
                        model=model_key,
                        method=method,
                        dims=list(fallback.dims),
                        tasks={k: list(v) for k, v in fallback.tasks.items()},
                        metrics=dict(fallback.metrics),
                        groups={k: list(v) for k, v in fallback.groups.items()},
                        source=fallback.source,
                        eval_seconds=fallback.eval_seconds,
                        extra={"from_log_fallback": True, "is_lambda3_fallback": "n150000_ep1_s42/flag3_pca" in fallback.source or "flag3_pca" in matched_rel},
                    )
            if loaded is not None:
                # Track whether flag_mrl is lambda=1.0 vs older lambda=3.0 fallback
                if method == "flag_mrl" and "rsd1" not in loaded.source and "rsd1" not in matched_rel:
                    loaded.extra["note"] = "λ=3.0 (old log; re-run at λ=1.0 pending)"
                elif method == "mrl" and model_key == "qwen3" and "mrl_bf16" not in loaded.source:
                    loaded.extra["note"] = "fp16 (old log; bf16 re-run pending)"
                main_results[model_key][method] = loaded

    ablation_variants = (
        "flag_mrl_full",
        "comp_no_rsd",
        "comp_static_pca_rsd1",
        "comp_static_pca_rsd0",
        "comp_mrl_rsd1",
        "mrl",
        "init_identity_rsd1",
        "init_random_rsd1",
        "init_pca_rsd1",
        "lam_0.0",
        "lam_1.0",
        "lam_2.0",
        "lam_3.0",
        "lam_4.0",
        "lam_5.0",
        "sweep_lru_0p0",
        "sweep_lru_0p01",
        "sweep_lru_0p05",
        "sweep_lru_0p1",
        "sweep_lru_0p2",
        "sweep_pca_n512",
        "sweep_pca_n1024",
        "sweep_pca_n2048",
        "sweep_pca_n8192",
        "sweep_pca_n16384",
    )
    ablation_results: Dict[str, RunResult] = {}
    for var in ablation_variants:
        cands = _candidate_ablation_dirs(repo_root, var)
        loaded = None
        for c in cands:
            res = load_result_json(c / "result.json", "bgem3", var)
            if res is not None:
                loaded = res
                break
        if loaded is None:
            logs = _get_log_results()
            fallback = _match_log_key(logs, cands, repo_root)
            if fallback is not None:
                loaded = RunResult(
                    model="bgem3",
                    method=var,
                    dims=list(fallback.dims),
                    tasks={k: list(v) for k, v in fallback.tasks.items()},
                    metrics=dict(fallback.metrics),
                    groups={k: list(v) for k, v in fallback.groups.items()},
                    source=fallback.source,
                    eval_seconds=fallback.eval_seconds,
                    extra={"from_log_fallback": True},
                )
        if loaded is not None:
            ablation_results[var] = loaded

    return main_results, ablation_results


def _rel_of_match(cands: List[Path], log_results: Dict[str, RunResult], repo_root: Path) -> str:
    for c in cands:
        rel = c.relative_to(repo_root).as_posix()
        rel_key = rel[len("checkpoints/") :] if rel.startswith("checkpoints/") else rel
        if rel_key in log_results:
            return rel_key
    return ""


def _parse_single_log_runtime(lines: List[str], start_idx: int, end_idx: int) -> Dict:
    rec: Dict = {}
    for line in lines[start_idx:end_idx]:
        if "precision" in line and "precision" not in rec:
            pm = re.search(r"precision[=:\s]+(bf16|fp16|fp32)", line)
            if pm:
                rec["precision"] = pm.group(1)
        if "skipped" in line and "Epoch 1" in line:
            sm = re.search(r"skipped(?: optimizer steps| updates)?=(\d+)", line)
            if sm:
                rec["skipped_steps"] = int(sm.group(1))
        tm = re.search(r"Total training time:\s*([0-9.]+)s.*?pure train steps:\s*([0-9.]+)s", line)
        if tm:
            rec["train_seconds"] = float(tm.group(1))
            rec["pure_seconds"] = float(tm.group(2))
        spm = re.search(r"Avg training speed:\s*([0-9.]+) it/s \| Throughput:\s*([0-9.]+) samples/s", line)
        if spm:
            rec["speed_its"] = float(spm.group(1))
            rec["throughput_sps"] = float(spm.group(2))
        vm = re.search(r"Peak training VRAM:\s*allocated=([0-9.]+) GB.*?reserved=([0-9.]+) GB", line)
        if vm:
            rec["vram_alloc_gb"] = float(vm.group(1))
            rec["vram_reserved_gb"] = float(vm.group(2))
        em = re.search(r"Total eval time:\s*([0-9.]+)s", line)
        if em:
            rec["eval_seconds"] = float(em.group(1))
    return rec


def parse_runtime_from_logs(repo_root: Path) -> Dict[str, Dict]:
    """Parse runtime & peak VRAM keyed by checkpoint relative path under checkpoints/.

    Matches strictly on 'Epoch 1 ... saved <path>' and scans the immediately following
    lines so interleaved parallel jobs NEVER mix metrics.
    """
    records: Dict[str, Dict] = {}
    for log_path in reversed(_discover_optional_run_logs(repo_root)):
        fname = log_path.name
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        # First pass: collect precision per output path from "Model: ... output: <path>" lines
        prec_by_rel: Dict[str, str] = {}
        for idx, line in enumerate(lines):
            if "output:" in line and "checkpoints/" in line:
                om = re.search(r"output:\s*(\S+)", line)
                if not om:
                    continue
                rel = om.group(1).split("checkpoints/")[-1].rstrip("/")
                pm = re.search(r"precision[=:\s]+(bf16|fp16|fp32)", line)
                if pm:
                    prec_by_rel[rel] = pm.group(1)
                elif idx > 0:
                    pm_prev = re.search(r"precision[=:\s]+(bf16|fp16|fp32)", lines[idx - 1])
                    if pm_prev:
                        prec_by_rel[rel] = pm_prev.group(1)
            elif "method: spec_mrl" in line:
                # SpecMRL prints output in the preceding line and precision 5 lines later
                out_rel = None
                for k in range(max(0, idx - 3), idx):
                    om = re.search(r"out=(\S+)", lines[k])
                    if om:
                        out_rel = om.group(1).split("checkpoints/")[-1].rstrip("/")
                if out_rel:
                    for k in range(idx, min(len(lines), idx + 35)):
                        pm = re.search(r"precision[=:\s]+(bf16|fp16|fp32)", lines[k])
                        if pm:
                            prec_by_rel[out_rel] = pm.group(1)
                            break

        # Second pass: match exact saved checkpoint lines -> next 6 lines are contiguous summary
        for idx, line in enumerate(lines):
            if "Epoch 1" in line and "saved " in line and "checkpoints/" in line:
                sm = re.search(r"saved\s+(\S+)", line)
                if not sm:
                    continue
                rel = sm.group(1).split("checkpoints/")[-1].rstrip("/")
                rec = _parse_single_log_runtime(lines, idx, min(len(lines), idx + 6))
                if rel in prec_by_rel:
                    rec.setdefault("precision", prec_by_rel[rel])
                if "skipped_steps" not in rec:
                    rec["skipped_steps"] = 0
                rec["source"] = f"{fname}:{idx + 1}"
                records[rel] = rec

        # Third pass: attach eval_seconds from matching "MTEB results: <path>/result.json"
        for idx, line in enumerate(lines):
            if line.startswith("MTEB results:") and "checkpoints/" in line:
                mm = re.search(r"MTEB results:\s*(\S+)/result\.json", line)
                if not mm:
                    continue
                rel = mm.group(1).split("checkpoints/")[-1].rstrip("/")
                for k in range(max(0, idx - 3), idx):
                    em = re.search(r"Total eval time:\s*([0-9.]+)s", lines[k])
                    if em and rel in records:
                        records[rel]["eval_seconds"] = float(em.group(1))
                        break
    return records


def _load_runtime_from_checkpoint_dir(ckpt_dir: Path) -> Optional[Dict]:
    """Read runtime, VRAM, precision, eval time, and skipped_steps directly from a checkpoint folder."""
    if not ckpt_dir.is_dir():
        return None
    rec: Dict = {}
    source: Optional[str] = None

    summary_path = ckpt_dir / "training_summary.json"
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("total_train_seconds") is not None:
                rec["train_seconds"] = float(summary["total_train_seconds"])
            if summary.get("train_step_seconds") is not None:
                rec["pure_seconds"] = float(summary["train_step_seconds"])
            if summary.get("iterations_per_sec") is not None:
                rec["speed_its"] = float(summary["iterations_per_sec"])
            if summary.get("samples_per_sec") is not None:
                rec["throughput_sps"] = float(summary["samples_per_sec"])
            if summary.get("peak_vram_allocated_mb") is not None:
                rec["vram_alloc_gb"] = float(summary["peak_vram_allocated_mb"]) / 1024.0
            if summary.get("peak_vram_reserved_mb") is not None:
                rec["vram_reserved_gb"] = float(summary["peak_vram_reserved_mb"]) / 1024.0
            if "train_seconds" in rec:
                source = str(summary_path)
        except Exception:
            pass

    for cfg_name in ("training_config.json", "train_config.json"):
        cfg_path = ckpt_dir / cfg_name
        if cfg_path.is_file() and "precision" not in rec:
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                prec = cfg.get("resolved_precision") or cfg.get("precision")
                if prec:
                    rec["precision"] = str(prec)
            except Exception:
                pass

    res_path = ckpt_dir / "result.json"
    if res_path.is_file():
        try:
            res_data = json.loads(res_path.read_text(encoding="utf-8"))
            if res_data.get("eval_seconds") is not None:
                rec["eval_seconds"] = float(res_data["eval_seconds"])
        except Exception:
            pass

    for log_name in ("console.log", "train.log"):
        lp = ckpt_dir / log_name
        if lp.is_file():
            lines = lp.read_text(encoding="utf-8", errors="replace").splitlines()
            log_rec = _parse_single_log_runtime(lines, 0, len(lines))
            for k, v in log_rec.items():
                rec.setdefault(k, v)
            if source is None and "train_seconds" in rec:
                source = str(lp)

    if "train_seconds" not in rec:
        return None
    rec.setdefault("skipped_steps", 0)
    rec["source"] = source or str(ckpt_dir)
    return rec


def parse_runtime_and_vram(repo_root: Path) -> Dict[str, Dict[str, Dict]]:
    """Return runtime/VRAM dict[model_key][method] from checkpoint folders (optional _run-*.log fallback)."""
    log_records: Optional[Dict[str, Dict]] = None

    def _get_log_records() -> Dict[str, Dict]:
        nonlocal log_records
        if log_records is None:
            log_records = parse_runtime_from_logs(repo_root)
        return log_records

    out: Dict[str, Dict[str, Dict]] = {m: {} for m in MODEL_ORDER}

    for model_key in MODEL_ORDER:
        for method in TRAINED_METHOD_ORDER:
            cands = _candidate_main_dirs(repo_root, model_key, method)
            found: Optional[Dict] = None
            # Pass 1: prefer complete evaluated checkpoint folders so aborted runs never shadow them.
            for c in cands:
                if _is_complete_result_dir(c):
                    found = _load_runtime_from_checkpoint_dir(c)
                    if found is not None:
                        break
            # Pass 2: any checkpoint folder with training_summary.json / train.log.
            if found is None:
                for c in cands:
                    found = _load_runtime_from_checkpoint_dir(c)
                    if found is not None:
                        break
            # Pass 3: lazy fallback to optional top-level _run-*.log files.
            if found is None:
                logs = _get_log_records()
                for c in cands:
                    rel = c.relative_to(repo_root).as_posix()
                    rel_key = rel[len("checkpoints/") :] if rel.startswith("checkpoints/") else rel
                    if rel_key in logs:
                        found = dict(logs[rel_key])
                        break
            if found is not None:
                out[model_key][method] = found
    return out
