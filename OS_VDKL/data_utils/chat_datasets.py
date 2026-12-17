"""JSONL chat dataset for instruct models (e.g. Qwen2.5-Coder-Instruct).

Avoids the legacy uint16 / 65535-separator binary format used for GPT-2, which
overflows vocabularies larger than 65535 (Qwen2.5 has 151,936 tokens).

Reads ``<data_dir>/<split>.jsonl`` with ``{"prompt": str, "output": str}`` rows
and exposes the exact same ``(model_batch, no_model_batch, gen_data)`` collate
and ``move_to_device`` contract as ``LMTrainDataset``.
"""

import json
import os

import torch
from torch.utils.data import Dataset

from utils import print_rank


class ChatJSONLDataset(Dataset):
    def __init__(self, args, tokenizer, path, split, num=-1, system_prompt=None):
        self.args = args
        self.tokenizer = tokenizer
        self.split = split
        self.pad_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )
        self.eos_id = tokenizer.eos_token_id
        self.max_length = int(args.max_length)
        self.max_prompt_length = int(args.max_prompt_length)
        self.system_prompt = system_prompt

        jsonl_path = os.path.join(path, f"{split}.jsonl")
        if not os.path.isfile(jsonl_path):
            raise FileNotFoundError(f"Missing chat JSONL split: {jsonl_path}")

        self.raw = []
        with open(jsonl_path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                self.raw.append(json.loads(line))
                if num is not None and num > 0 and len(self.raw) >= num:
                    break

        self.answers = [
            row["output"] if isinstance(row["output"], list) else [row["output"]]
            for row in self.raw
        ]
        self.num = len(self.raw)
        print_rank(f"Num chat JSONL ({split}) instances: {self.num}")

    def __len__(self):
        return self.num

    def _encode_prompt(self, prompt_text):
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt_text})
        if getattr(self.tokenizer, "chat_template", None):
            formatted = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            return self.tokenizer.encode(formatted, add_special_tokens=False)
        return self.tokenizer.encode(prompt_text, add_special_tokens=True)

    def __getitem__(self, index):
        row = self.raw[index]
        prompt_ids = self._encode_prompt(row["prompt"])
        if len(prompt_ids) > self.max_prompt_length:
            prompt_ids = prompt_ids[: self.max_prompt_length]

        output = row["output"][0] if isinstance(row["output"], list) else row["output"]
        resp_ids = self.tokenizer.encode(output, add_special_tokens=False)
        if self.eos_id is not None and (not resp_ids or resp_ids[-1] != self.eos_id):
            resp_ids = resp_ids + [self.eos_id]

        # Reserve at least 1 response token when possible
        max_resp = max(1, self.max_length - len(prompt_ids))
        resp_ids = resp_ids[:max_resp]
        full_ids = (prompt_ids + resp_ids)[: self.max_length]
        source_len = min(len(prompt_ids), max(1, len(full_ids) - 1))
        return {
            "full_ids": full_ids,
            "prompt_ids": prompt_ids,
            "source_len": source_len,
        }

    def move_to_device(self, model_data, no_model_data, gen_data, device):
        for k in model_data:
            model_data[k] = model_data[k].to(device)
        for k in no_model_data:
            no_model_data[k] = no_model_data[k].to(device)
        for k in gen_data:
            gen_data[k] = gen_data[k].to(device)
        return model_data, no_model_data, gen_data

    def collate(self, samples):
        bs = len(samples)
        max_seq = max(2, max(len(s["full_ids"]) for s in samples))
        max_seq = min(max_seq, self.max_length)
        seq_len = max_seq - 1

        max_prompt = max(1, max(len(s["prompt_ids"]) for s in samples))
        max_prompt = min(max_prompt, self.max_prompt_length)

        model_data = {
            "input_ids": torch.full((bs, seq_len), self.pad_id, dtype=torch.long),
            "attention_mask": torch.zeros((bs, seq_len), dtype=torch.long),
        }
        no_model_data = {
            "label": torch.full((bs, seq_len), -100, dtype=torch.long),
            "loss_mask": torch.zeros((bs, seq_len), dtype=torch.float32),
        }
        gen_data = {
            "input_ids": torch.full((bs, max_prompt), self.pad_id, dtype=torch.long),
            "attention_mask": torch.zeros((bs, max_prompt), dtype=torch.long),
        }

        for i, samp in enumerate(samples):
            full_ids = samp["full_ids"][:max_seq]
            src_len = samp["source_len"]
            inp_len = len(full_ids) - 1
            if inp_len > 0:
                model_data["input_ids"][i, :inp_len] = torch.tensor(full_ids[:-1], dtype=torch.long)
                model_data["attention_mask"][i, :inp_len] = 1
                no_model_data["label"][i, :inp_len] = torch.tensor(full_ids[1:], dtype=torch.long)
                mask_prefix = max(0, src_len - 1)
                no_model_data["label"][i, :mask_prefix] = -100
                no_model_data["loss_mask"][i, mask_prefix:inp_len] = 1.0

            p_ids = samp["prompt_ids"][:max_prompt]
            if p_ids:
                gen_data["input_ids"][i, -len(p_ids):] = torch.tensor(p_ids, dtype=torch.long)
                gen_data["attention_mask"][i, -len(p_ids):] = 1

        return model_data, no_model_data, gen_data
