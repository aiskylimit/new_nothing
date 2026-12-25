"""Llama-3 copy of a tokenized data folder, for the Llama rows of the "other model families" table (run38.sh).

  python tools/qwen_to_llama.py --tokenizer models/Llama-3.2-1B-Instruct processed_data/specific_domain/all ...
reads <folder>/qwen/{train,valid,test}.jsonl and writes the same files (.bin, .idx, .jsonl) to <folder>/llama.
Same rows in the same order, so a --train-rows selection made on the Qwen folder picks the same sentences.
Only the chat markup changes: system and user text move from Qwen's template to Llama-3's. The template is
written out here because Llama-3.2's own one adds today's date to the system turn and Llama-3's does not.
As in tools/process_data.py: -1 between prompt and answer, answer closed by the end-of-turn token, test prompts
cut at --max-prompt-length. A train or dev row that is too long stops the script (dropping it would shift the rows).
"""
import argparse
import json
import os
import re

import numpy as np
import torch
from transformers import AutoTokenizer

from data_utils.indexed_dataset import make_builder

QWEN = re.compile(r"<\|im_start\|>system\n(.*)<\|im_end\|>\n<\|im_start\|>user\n(.*)<\|im_end\|>\n"
                  r"<\|im_start\|>assistant\n(?:<think>\n\n</think>\n\n)?", re.S)
LLAMA = ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{}<|eot_id|>"
         "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")

ap = argparse.ArgumentParser()
ap.add_argument("folders", nargs="+")
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--max-prompt-length", type=int, default=480)
ap.add_argument("--max-length", type=int, default=768)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.tokenizer)
encode = lambda texts: tok(texts, add_special_tokens=False)["input_ids"]

for folder in a.folders:
    out = os.path.join(folder, "llama")
    os.makedirs(out, exist_ok=True)
    for split in ("valid", "test", "train"):   # train_0.bin last: the launchers look for it
        with open(os.path.join(folder, "qwen", f"{split}.jsonl"), encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        for r in rows:
            r["prompt"] = LLAMA.format(*(t.strip() for t in QWEN.fullmatch(r["prompt"]).groups()))
        prompts = encode([r["prompt"] for r in rows])
        fulls = encode([r["prompt"] + r["response"] for r in rows])
        builder = make_builder(os.path.join(out, f"{split}_0.bin"), impl="mmap", dtype=np.uint32)
        cut = 0
        for i, (p, full) in enumerate(zip(prompts, fulls)):
            assert full[:len(p)] == p, f"{folder} {split} row {i}: the answer changes the prompt's tokens"
            answer = full[len(p):] + [tok.eos_token_id]
            if len(p) > a.max_prompt_length or len(p) + len(answer) > a.max_length:
                assert split == "test", f"{folder} {split} row {i}: {len(p)} + {len(answer)} tokens"
                cut += len(p) > a.max_prompt_length
            builder.add_item(torch.IntTensor(p[:a.max_prompt_length] + [-1] + answer))
        builder.finalize(os.path.join(out, f"{split}_0.idx"))
        with open(os.path.join(out, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(f"{out} {split}: {len(rows)} rows, longest prompt {max(map(len, prompts))}, "
              f"longest row {max(map(len, fulls)) + 1}, prompts cut {cut}")
