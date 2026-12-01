"""Why RE pair recall is low: every gold (subject, object) pair the model missed, put in one bucket, from the
test answers a run saved at its last epoch.

    python tools/re_error_breakdown.py --all results/qwen3 > logs/re_errors.log

Buckets, checked in this order for each missed gold pair (strings lowercased as in ed_eval):
  no_output   the model wrote no triple for the sentence
  swapped     it wrote the pair the other way round (object, subject)
  boundary    both of its entities overlap the gold ones (one string inside the other) but not exactly
  one_entity  one entity exact (or overlapping), the other one different: right anchor, wrong partner
  other_pair  neither entity overlaps: it picked a different pair of the sentence
Also printed: gold and predicted pairs per sentence, so "skips pairs" (fewer predicted than gold) shows up."""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ed_eval import normalize, safe_load


def pairs(text):
    out = set()
    for z in safe_load(text).get("relations", []):
        try:
            out.add((normalize(z[0]), normalize(z[2])))
        except (TypeError, IndexError, AttributeError):
            continue
    return out


def near(a, b):
    return bool(a) and bool(b) and (a in b or b in a)


def bucket(g, pred):
    h, t = g
    if not pred:
        return "no_output"
    if (t, h) in pred:
        return "swapped"
    if any(near(h, ph) and near(t, pt) for ph, pt in pred):
        return "boundary"
    if any(near(h, ph) or near(t, pt) or near(h, pt) or near(t, ph) for ph, pt in pred):
        return "one_entity"
    return "other_pair"


def run(run_dir):
    with open(os.path.join(run_dir, "args.json")) as f:
        args = json.load(f)
    eval_dir = os.path.join(run_dir, "eval")
    epochs = sorted((e for e in os.listdir(eval_dir) if os.path.exists(os.path.join(eval_dir, e, "test_answers.jsonl"))),
                    key=int)
    if not epochs:
        return
    with open(os.path.join(eval_dir, epochs[-1], "test_answers.jsonl")) as f:
        answers = [json.loads(line)["text"] for line in f]
    wanted = set(args["datasets"].split(",")) if args.get("datasets") else None
    with open(os.path.join(args["data_dir"], "test.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    rows = [r for r in rows if wanted is None or r["dataset"] in wanted][:len(answers)]
    stats = {}
    for ans, row in zip(answers, rows):
        if row.get("task") != "re":
            continue
        s = stats.setdefault(row["dataset"], {"b": Counter(), "gold": 0, "pred": 0, "hit": 0, "n": 0})
        gold, pred = pairs(row["response"]), pairs(ans)
        s["n"] += 1
        s["gold"] += len(gold)
        s["pred"] += len(pred)
        for g in gold:
            if g in pred:
                s["hit"] += 1
            else:
                s["b"][bucket(g, pred)] += 1
    if not stats:
        return
    print(f"== {run_dir} (test, epoch index {epochs[-1]})")
    for ds, s in sorted(stats.items()):
        miss = s["gold"] - s["hit"]
        parts = " | ".join(f"{k} {s['b'][k]} ({100 * s['b'][k] / max(1, miss):.1f}%)"
                           for k in ("no_output", "swapped", "boundary", "one_entity", "other_pair"))
        print(f"{ds}: sentences {s['n']} | gold pairs {s['gold']} ({s['gold'] / s['n']:.2f}/sent) | predicted "
              f"{s['pred']} ({s['pred'] / s['n']:.2f}/sent) | exact {s['hit']} | missed {miss}: {parts}")


if __name__ == "__main__":
    if sys.argv[1] == "--all":
        dirs = sorted(root for root, _, files in os.walk(sys.argv[2])
                      if "args.json" in files and os.path.isdir(os.path.join(root, "eval")))
    else:
        dirs = sys.argv[1:]
    for d in dirs:
        try:
            run(d)
        except (OSError, KeyError, ValueError) as e:   # unfinished or foreign run dir: report and go on
            print(f"== {d}\nskipped: {e!r}")
