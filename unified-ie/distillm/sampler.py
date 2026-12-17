import torch
import os
from transformers import GenerationConfig


class SampleGenerator():
    def __init__(self, args, tokenizer):
        self.args = args
        self.tokenizer = tokenizer
        self.max_new_token = self.args.max_length - self.args.max_prompt_length
        self.pad_id = tokenizer.pad_token_id
        self.eos_ids = [tokenizer.eos_token_id, 151643]
        self.generation_config = GenerationConfig(
            do_sample=args.do_sample,
            top_p=args.gen_top_p,
            top_k=args.top_k,
            temperature=args.temperature,
            repetition_penalty=args.repetition_penalty,
            max_length=args.max_length,
            min_length=None,
            eos_token_id=[tokenizer.eos_token_id, 151643],   # as eval_loop: <|im_end|> and <|endoftext|>
            pad_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=False
        )
        
    def run_sample(self, model, gen_data):
        """The student's answers to the prompts of gen_data (left padded), sampled as DistiLLM does (top_k,
        gen_top_p, temperature), packed like a gold row of LMTrainDataset._process_lm: right padded, input =
        ids[:-1], label = ids[1:] with the prompt part -100, the answer cut after its first EOS (kept as the
        last label). The prompt is taken by gen_data's attention mask, not by the pad id: Qwen's pad id is
        <|im_end|>, which the chat prompt itself holds."""
        bs, width = gen_data["input_ids"].shape
        device = gen_data["input_ids"].device
        L = self.args.max_length
        results = {
            "input_ids": torch.full((bs, L), self.pad_id, dtype=torch.long, device=device),
            "attention_mask": torch.zeros(bs, L, dtype=torch.float, device=device),
        }
        label = torch.full((bs, L), -100, dtype=torch.long, device=device)

        model.eval()
        with torch.no_grad():
            # the sampling settings go in as kwargs: transformers >= 4.50 fills config fields left at their
            # defaults from Qwen3's generation_config.json (see eval_loop.generation_kwargs)
            full_ids = model.generate(**gen_data, generation_config=self.generation_config,
                                      max_new_tokens=self.max_new_token, do_sample=True, top_k=self.args.top_k,
                                      top_p=self.args.gen_top_p, temperature=self.args.temperature).sequences
        eos = torch.tensor(self.eos_ids, device=device)
        for i in range(bs):
            prompt = gen_data["input_ids"][i][gen_data["attention_mask"][i] == 1]
            response = full_ids[i, width:]
            stop = torch.isin(response, eos).nonzero()
            if stop.numel():
                response = response[:stop[0, 0] + 1]
            ids = torch.cat([prompt, response])[:L]
            n, p = len(ids), len(prompt)
            results["input_ids"][i, :n - 1] = ids[:-1]
            results["attention_mask"][i, :n - 1] = 1.0
            label[i, p - 1:n - 1] = ids[p:]
        if self.args.model_type in ["gpt2", "llama"]:
            results["position_ids"] = (torch.cumsum(results["attention_mask"], dim=-1).long() - 1).clamp(min=0)
        results["no_model_batch"] = label
        return results
