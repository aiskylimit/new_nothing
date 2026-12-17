"""Train-row selections for the data selection runs (run20.sh), from the teacher dumps of dump_teachers.sh.

N rows per dataset (the same N for every dataset of the domain), three ways:
  random   N rows drawn at random
  correct  N rows drawn at random among the rows the best teacher answers right (rows.jsonl "correct": no FP or
           FN on the task's main metric: trigger for EE, entity for NER, triple for RE)
  strat    rows split into thirds by difficulty (easy, middle, hard), drawn at random from each third in the
           ratio --strat (default 0.25,0.35,0.4: more hard rows than a random draw, which takes 1/3 of each;
           the opposite lean of "correct", whose rows are mostly easy)
Difficulty of a row = the epoch0 teacher's entropy on the gold answer, teacher-forced, summed over the answer
tokens and normalized by ln V (rows.jsonl gold_entropy_norm_sum), as a percentile inside its own dataset
(entropies of different tasks do not compare). epoch0 because the best teachers have ~0 entropy on almost every
train token. Each file lists the rows of <domain>/all/qwen/train.jsonl (what training reads) sorted easy to hard
(percentile, ties at random), so the datasets interleave; --curriculum-epochs walks that order, the shuffled
runs ignore it.
  python tools/build_selection.py --domain specific_domain --n 2000
writes selections/<domain>/n<N>/{random,correct,strat}.json: {"rows": [...], "datasets": {name: count}, ...}.
--random-only: only random.json, with no teacher dumps (a domain that has none, run26.sh); rows of
<domain>/<--data>/qwen/train.jsonl in random order, min(N, rows) per dataset (GENEVA has 1872 < 2000).
  python tools/build_selection.py --domain general_domain --data mt_v2 --n 2000 --random-only"""
import argparse
import glob
import json
import os
import random


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def dump_rows(dumps, dataset, ckpt):
    """rows.jsonl lines of the dump of dataset at checkpoint ckpt ("epoch0" or "best", any best_epoch<e>)."""
    dirs = sorted(glob.glob(os.path.join(dumps, dataset, ckpt if ckpt == "epoch0" else "best_epoch*")))
    assert len(dirs) == 1, f"want one {ckpt} dump of {dataset} in {dumps}, found {dirs}"
    assert os.path.exists(os.path.join(dirs[0], "meta.json")), f"{dirs[0]} is not finished (no meta.json)"
    rows = [r for p in sorted(glob.glob(os.path.join(dirs[0], "part_*", "rows.jsonl"))) for r in read_jsonl(p)]
    return {r["row"]: r for r in rows}


def random_only(a, out, path):
    names = [r["dataset"] for r in read_jsonl(path)]
    rng = random.Random(a.seed)
    rows, counts = [], {}
    for d in sorted(set(names)):
        mine = [i for i, x in enumerate(names) if x == d]
        counts[d] = min(a.n, len(mine))
        rows += rng.sample(mine, counts[d])
    rng.shuffle(rows)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "random.json"), "w") as f:
        json.dump({"selection": "random", "n_per_dataset": a.n, "seed": a.seed, "order": "random",
                   "source": path, "datasets": counts, "rows": rows}, f)
    print(f"wrote {out}/random.json from {path}: {counts}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="specific_domain")
    ap.add_argument("--n", type=int, default=2000, help="rows per dataset")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--strat", default="0.25,0.35,0.4", help="share of easy, middle, hard rows in strat")
    ap.add_argument("--dumps", default=None, help="default teacher_train_outputs/<domain>")
    ap.add_argument("--out", default=None, help="default selections/<domain>/n<N>")
    ap.add_argument("--data", default="all", help="data folder the student trains on (mt_v2 for general_domain)")
    ap.add_argument("--random-only", action="store_true", help="only random.json, no teacher dumps needed")
    a = ap.parse_args()
    dumps = a.dumps or os.path.join("teacher_train_outputs", a.domain)
    out = a.out or os.path.join("selections", a.domain, f"n{a.n}")
    base = os.path.join("processed_data", a.domain)
    if a.random_only:
        random_only(a, out, os.path.join(base, a.data, "qwen", "train.jsonl"))
        return

    # row of all/train.jsonl for each (prompt, response); the per-task folders hold the same rows
    all_rows = read_jsonl(os.path.join(base, "all", "qwen", "train.jsonl"))
    where = {}
    for i, r in enumerate(all_rows):
        assert (r["prompt"], r["response"]) not in where, f"row {i} of all/train.jsonl twice"
        where[(r["prompt"], r["response"])] = i
    datasets = sorted({r["dataset"] for r in all_rows})

    shares = [float(x) for x in a.strat.split(",")]
    assert len(shares) == 3 and abs(sum(shares) - 1) < 1e-6, f"--strat {a.strat}: three shares summing to 1"
    quota = [round(a.n * x) for x in shares]
    quota[-1] = a.n - sum(quota[:-1])
    rng = random.Random(a.seed)
    picks = {"random": [], "correct": [], "strat": []}
    stats = {}
    for d in datasets:
        folders = [p for p in glob.glob(os.path.join(base, "*", "qwen", "train.jsonl"))
                   if os.path.basename(os.path.dirname(os.path.dirname(p))) != "all"
                   and any(r["dataset"] == d for r in read_jsonl(p))]
        assert len(folders) == 1, f"{d}: want one per-task folder, found {folders}"
        task_rows = read_jsonl(folders[0])
        ep0, best = dump_rows(dumps, d, "epoch0"), dump_rows(dumps, d, "best")
        rows = [i for i, r in enumerate(task_rows) if r["dataset"] == d]
        assert set(rows) == set(ep0) == set(best), f"{d}: the dumps do not cover every train row"
        assert a.n <= len(rows), f"{d}: {len(rows)} rows < --n {a.n}"
        to_all = {i: where[(task_rows[i]["prompt"], task_rows[i]["response"])] for i in rows}

        # difficulty percentile in [0, 1], ties broken at random
        order = sorted(rows, key=lambda i: (ep0[i]["gold_entropy_norm_sum"], rng.random()))
        pct = {i: k / (len(order) - 1) for k, i in enumerate(order)}

        correct = [i for i in rows if best[i]["correct"]]
        assert a.n <= len(correct), f"{d}: only {len(correct)} rows the teacher answers right < --n {a.n}"
        thirds = [order[k * len(order) // 3:(k + 1) * len(order) // 3] for k in range(3)]
        chosen = {"random": rng.sample(rows, a.n), "correct": rng.sample(correct, a.n),
                  "strat": [i for t, q in zip(thirds, quota) for i in rng.sample(t, q)]}
        for name, sel in chosen.items():
            picks[name] += [(pct[i], rng.random(), to_all[i]) for i in sel]
        stats[d] = {"rows": len(rows), "teacher_correct": len(correct),
                    **{f"{name}_teacher_correct": sum(best[i]["correct"] for i in sel) for name, sel in chosen.items()},
                    **{f"{name}_mean_pct": round(sum(pct[i] for i in sel) / a.n, 3) for name, sel in chosen.items()}}

    os.makedirs(out, exist_ok=True)
    for name, sel in picks.items():
        rows = [i for _, _, i in sorted(sel)]
        counts = {}
        for i in rows:
            counts[all_rows[i]["dataset"]] = counts.get(all_rows[i]["dataset"], 0) + 1
        with open(os.path.join(out, f"{name}.json"), "w") as f:
            json.dump({"selection": name, "n_per_dataset": a.n, "seed": a.seed, "strat": a.strat, "order": "easy to hard",
                       "datasets": counts, "rows": rows}, f)
    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))
    print(f"wrote {out}/{{random,correct,strat}}.json")


if __name__ == "__main__":
    main()
