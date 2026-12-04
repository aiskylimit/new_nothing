import argparse
import os
import re
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="parse result")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--method", type=str, required=True)
    parser.add_argument(
        "--eval-dir",
        type=str,
        default=None,
        help="Evaluation output root (default: $EVAL_SAVE_ROOT or ./results/<model>/eval_main)",
    )
    args = parser.parse_args()

    model = args.model
    method = args.method.strip("/")
    method_split = method.split("/")
    name = ""
    name_log = ""
    for idx in range(len(method_split)):
        if idx == len(method_split) - 1:
            name = f"{name[:-1]}/{method_split[-1]}" if name else method_split[-1]
            name_log = f"{name_log[:-1]}#{method_split[-1]}" if name_log else method_split[-1]
        else:
            name += f"{method_split[idx]}_"
            name_log += f"{method_split[idx]}_"

    metric_list = ["dolly-512", "self_inst-512", "vicuna-512", "sinst_11_-512", "uinst_11_-512"]
    seed_list = [10, 20, 30, 40, 50]

    eval_root = args.eval_dir or os.environ.get("EVAL_SAVE_ROOT") or os.path.join("./results", model, "eval_main")
    output_path = os.path.join(eval_root, "_summary")
    os.makedirs(output_path, exist_ok=True)

    print(name)

    missing = []
    for metric in metric_list:
        for seed in seed_list:
            log_path = os.path.join(eval_root, metric, name, str(seed), "log.txt")
            if not os.path.exists(log_path):
                missing.append(log_path)

    if missing:
        print(f"Not yet ({len(missing)} missing eval logs, e.g. {missing[0]})")
        sys.exit(1)

    summary_file = os.path.join(output_path, f"{name_log}.txt")
    with open(summary_file, "w", encoding="utf-8") as f:
        for metric in metric_list:
            res = []
            for seed in seed_list:
                log_path = os.path.join(eval_root, metric, name, str(seed), "log.txt")
                rouge_val = None
                with open(log_path, "r", encoding="utf-8") as _f:
                    for line in _f:
                        m = re.search(r"'rougeL'\s*:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", line)
                        if m:
                            rouge_val = float(m.group(1))
                if rouge_val is None:
                    sys.exit(f"No rougeL found in {log_path}")
                res.append(rouge_val)
            log = f"{metric:<15} | {np.mean(res):.2f} ({np.std(res):.2f}) | {res}\n"
            print(log, end="")
            f.write(log)


if __name__ == "__main__":
    main()
