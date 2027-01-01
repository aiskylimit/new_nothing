import multiprocessing
import os
import time
import json
import sys
import random
from pathlib import Path
from data_utils.records import get_raw_prompt, get_response
from tools.attach_sft_original_response import attach_sft_original_response
from tools.ensure_math_boxed import extract_last_boxed, prepare_math_boxed_records
from tools.verify_teacher_ultrainteract import prepare_verified_math_records

random.seed(42)

MATH_PROMPT_MARKER = (
    "Solve the following math problem step-by-step.\n"
    "Simplify your answer as much as possible."
)
DATA_SUBSET_CHOICES = ("math", "math_boxed", "original")
PROCESS_SUBSET_CHOICES = ("both", "math", "math_boxed", "original")
SUBSET_DIR_NAMES = {
    "original": "ultrainteract",
    "math": "ultrainteract-math",
    "math_boxed": "ultrainteract-math-boxed",
}


def validate_data_subset(data_subset, allow_both=False):
    allowed = PROCESS_SUBSET_CHOICES if allow_both else DATA_SUBSET_CHOICES
    if data_subset not in allowed:
        raise ValueError(
            f"Unsupported data_subset: {data_subset!r}. Expected one of {allowed}."
        )
    return data_subset


def is_math_record(record):
    """Return True if the record prompt contains the math problem marker."""
    try:
        prompt = get_raw_prompt(record, None)
    except ValueError:
        return False
    return MATH_PROMPT_MARKER in prompt


def reference_response(record):
    """Use the same first reference for tokenization and JSONL metadata."""
    response = get_response(record)
    if isinstance(response, list):
        response = response[0] if response else None
    return response if isinstance(response, str) and response.strip() else None


def read_raw_data(path, data_subset="math"):
    validate_data_subset(data_subset)
    records = []
    skipped_lines = []
    filtered_count = 0
    with open(path, "r", encoding="utf-8") as source:
        for line_number, text in enumerate(source, 1):
            if not text.strip():
                continue
            record = json.loads(text)
            if not isinstance(record, dict):
                raise ValueError(f"JSONL line {line_number} must contain an object")
            if reference_response(record) is None:
                skipped_lines.append(line_number)
                continue
            if data_subset == "math" and not is_math_record(record):
                filtered_count += 1
                continue
            records.append(record)
    return records, skipped_lines, filtered_count


# 1. Implement an Encoder, which gives it a line of input data and it returns you the tokenized result.
class Encoder(object):
    def __init__(self, args):
        self.args = args

    def initializer(self):
        from transformers import AutoTokenizer

        Encoder.tokenizer = AutoTokenizer.from_pretrained(self.args.model_path)
        if not getattr(Encoder.tokenizer, "chat_template", None) and getattr(
            self.args, "teacher_model_path", None
        ):
            teacher_tok = AutoTokenizer.from_pretrained(self.args.teacher_model_path)
            if getattr(teacher_tok, "chat_template", None):
                Encoder.tokenizer.chat_template = teacher_tok.chat_template

    def encode(self, line):
        raw_prompt = get_raw_prompt(line, Encoder.tokenizer)
        response = reference_response(line)
        if response is None:
            raise ValueError("Preprocessing requires a nonempty reference response")

        messages = []
        if line.get("system_prompt"):
            messages.append({"role": "system", "content": line["system_prompt"]})
        messages.append({"role": "user", "content": raw_prompt})
        
        if getattr(Encoder.tokenizer, "chat_template", None):
            prompt_str = Encoder.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            # Insert teacher-only context inside the user turn, before the assistant header.
            privileged_prompt = Encoder.tokenizer.apply_chat_template(
                messages[:-1] + [{"role": "user", "content": raw_prompt + "{privileged_context}"}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt_str = "\n\n".join(msg["content"] for msg in messages)
            privileged_prompt = "\n\n".join(
                [msg["content"] for msg in messages[:-1]] + [raw_prompt + "{privileged_context}"]
            )
            bos = getattr(Encoder.tokenizer, "bos_token", None) or ""
            if bos:
                if not prompt_str.startswith(bos):
                    prompt_str = bos + prompt_str
                if not privileged_prompt.startswith(bos):
                    privileged_prompt = bos + privileged_prompt

        # Tokenize the two causal segments independently. Tokenizing their text
        # concatenation can create a BPE token across the boundary, making the
        # response IDs disagree with JSONL loading and step-span alignment.
        prompt_tokens = Encoder.tokenizer.encode(prompt_str, add_special_tokens=False)
        response_tokens = Encoder.tokenizer.encode(response, add_special_tokens=False) + [
            Encoder.tokenizer.eos_token_id]

        # Match data_utils.lm_datasets._pack_example: retain the suffix so chat
        # generation headers immediately before the response are not discarded.
        prompt_tokens = prompt_tokens[-self.args.max_prompt_length:]
            
        bytes_processed = len(prompt_str.encode('utf-8')) + len(response.encode('utf-8'))

        return line, prompt_str, privileged_prompt, prompt_tokens, response_tokens, bytes_processed


def processed_record(line, prompt, privileged_prompt):
    # Raw question validity was already checked in the encoding worker.
    record = dict(instruction=get_raw_prompt(line, None), prompt=prompt,
                  privileged_prompt=privileged_prompt, output=reference_response(line))
    if "context" in line:
        if not isinstance(line["context"], str) or not line["context"].strip():
            raise ValueError("Prepared raw rows must contain nonempty context")
        record["context"] = line["context"]
    if "original_response" in line:
        orig = line["original_response"]
        if not isinstance(orig, str) or not orig.strip():
            raise ValueError("Prepared raw rows with original_response must contain nonempty text")
        record["original_response"] = orig
    if line.get("system_prompt"):
        record["system_prompt"] = line["system_prompt"]
    return record


def resolve_processed_data_dir(processed_data_dir, model_path, base_path=None, data_subset="math"):
    validate_data_subset(data_subset)
    model_path = Path(model_path)
    if model_path.is_absolute():
        project_root = Path(base_path or Path.cwd()).resolve()
        try:
            model_subdir = model_path.resolve().relative_to(project_root)
        except ValueError:
            model_subdir = Path("models") / model_path.name
    else:
        model_subdir = model_path
    if ".." in model_subdir.parts:
        model_subdir = Path("models") / model_path.name
    return str(Path(processed_data_dir) / SUBSET_DIR_NAMES[data_subset] / model_subdir)


def write_processed_subset(raw_data, out_dir, args, make_builder, torch, np):
    os.makedirs(out_dir, exist_ok=True)
    if args.dev_num > 0:
        if args.dev_num >= len(raw_data):
            raise ValueError("--dev-num must leave at least one training example")
        valid_indices = set(random.Random(args.seed).sample(range(len(raw_data)), args.dev_num))
        valid_data = [row for index, row in enumerate(raw_data) if index in valid_indices]
        train_data = [row for index, row in enumerate(raw_data) if index not in valid_indices]
        all_data = {
            "valid": valid_data,
            "train": train_data,
        }
    else:
        all_data = {
            "train": raw_data,
        }

    for split in all_data:
        encoder = Encoder(args)
        mp_ctx = multiprocessing.get_context("spawn") if torch.cuda.is_initialized() else multiprocessing
        pool = mp_ctx.Pool(processes=args.data_process_workers, initializer=encoder.initializer)
        encoded_docs = pool.imap_unordered(encoder.encode, all_data[split], chunksize=50)
        proc_start = time.time()
        total_bytes_processed = 0

        bin_file = os.path.join(out_dir, f"{split}_{0}.bin")
        idx_file = os.path.join(out_dir, f"{split}_{0}.idx")

        if args.model_type not in ("qwen", "qwen3", "gemma", "gemma2", "gemma3"):
            binary_builder = make_builder(bin_file, impl="mmap", dtype=np.uint16)
        else:
            binary_builder = make_builder(bin_file, impl="mmap", dtype=np.uint32)

        inst_num = 0
        print("#" * 10, split, "#" * 10)

        prompt_lens = []
        response_lens = []
        boxed_total = 0
        boxed_in_max_len = 0

        json_file = open(os.path.join(out_dir, f"{split}.jsonl"), "w")

        for lid, (line, prompt_str, privileged_prompt, prompt, response, bytes_processed) in enumerate(encoded_docs):
            total_bytes_processed += bytes_processed
            if prompt is None:
                continue

            if args.only_prompt:
                if len(prompt) < args.max_length:
                    binary_builder.add_item(torch.IntTensor(prompt))
                else:
                    continue
            else:
                binary_builder.add_item(torch.IntTensor(prompt + [-1] + response))

            rec = processed_record(line, prompt_str, privileged_prompt)
            json_file.write(json.dumps(rec) + "\n")

            if extract_last_boxed(rec["output"]) is not None:
                boxed_total += 1
                if len(prompt) + len(response) <= args.max_length:
                    boxed_in_max_len += 1

            prompt_lens.append(len(prompt))
            response_lens.append(len(response))

            inst_num += 1
            if lid % 1000 == 0:
                current = time.time()
                elapsed = current - proc_start
                mbs = total_bytes_processed / elapsed / 1024 / 1024
                print(f"Processed {lid} documents. {inst_num} instances.",
                      f"({lid / elapsed:.2f} docs/s, {mbs:.4f} MB/s).",
                      file=sys.stderr)

        binary_builder.finalize(idx_file)
        pool.close()
        pool.join()
        json_file.close()

        print("Data num", len(prompt_lens))
        if prompt_lens:
            print("Prompt lengths.", "Mean:", np.mean(prompt_lens), "Max:", np.max(prompt_lens), "Min:",
                  np.min(prompt_lens))
            print("Response", "Mean:", np.mean(response_lens), "Max:", np.max(response_lens), "Min:",
                  np.min(response_lens))
            print(
                f"Boxed coverage: {boxed_total}/{len(prompt_lens)} "
                f"({100.0 * boxed_total / len(prompt_lens):.1f}%), "
                f"within max_length={args.max_length}: {boxed_in_max_len}/{len(prompt_lens)} "
                f"({100.0 * boxed_in_max_len / len(prompt_lens):.1f}%)"
            )


def _parse_args():
    from common.arguments import build_base_parser, finalize_base_args

    parser = build_base_parser()
    group = parser.add_argument_group("math_boxed", "Teacher prefill \\boxed{} formatting")
    group.add_argument(
        "--ensure-math-boxed",
        action="store_true",
        help="Ensure math subset responses end with 'The final answer is \\boxed{...}.' via teacher prefill",
    )
    group.add_argument(
        "--boxed-output-jsonl",
        type=str,
        default=None,
        help="Path to save/reuse the deduplicated math boxed JSONL file",
    )
    group.add_argument("--boxed-tp-size", type=int, default=1)
    group.add_argument("--boxed-gpu-memory-utilization", type=float, default=0.85)
    group.add_argument("--boxed-max-model-len", type=int, default=4096)
    group.add_argument("--boxed-max-new-tokens", type=int, default=64)
    group.add_argument("--boxed-chunk-size", type=int, default=2048)
    group.add_argument("--boxed-on-fail", type=str, choices=["keep", "drop"], default="keep")
    group.add_argument(
        "--force-boxed",
        action="store_true",
        help="Rebuild --boxed-output-jsonl even if it already exists",
    )
    verify_group = parser.add_argument_group(
        "sft_verify", "Reverse-lookup \\boxed{} verification against openbmb/UltraInteract_sft"
    )
    verify_group.add_argument(
        "--verify-with-sft",
        action="store_true",
        help="Verify math_boxed rows against openbmb/UltraInteract_sft (task=Math_CoT) \\boxed{} answers",
    )
    verify_group.add_argument(
        "--sft-source",
        type=str,
        default=None,
        help="Local mirror path (.jsonl/.json/.parquet/.arrow/dir) or HF dataset ID for UltraInteract_sft",
    )
    verify_group.add_argument(
        "--sft-split",
        type=str,
        default="train",
        help="Split of openbmb/UltraInteract_sft to load",
    )
    verify_group.add_argument(
        "--verified-output-jsonl",
        type=str,
        default=None,
        help="Path to save/reuse the verified math_boxed JSONL file",
    )
    verify_group.add_argument(
        "--verify-multi-gold-policy",
        type=str,
        choices=["consensus", "any"],
        default="consensus",
    )
    verify_group.add_argument("--verify-workers", type=int, default=8)
    verify_group.add_argument("--verify-timeout", type=int, default=3)
    verify_group.add_argument(
        "--force-verify",
        action="store_true",
        help="Rebuild --verified-output-jsonl even if it already exists",
    )
    ctx_group = parser.add_argument_group(
        "sft_context", "Attach original SFT response from openbmb/UltraInteract_sft (Math_CoT)"
    )
    ctx_group.add_argument(
        "--attach-sft-original-response",
        action="store_true",
        help=(
            "Attach original_response from openbmb/UltraInteract_sft (task=Math_CoT) directly into "
            "--boxed-output-jsonl and drop unmatched rows"
        ),
    )
    ctx_group.add_argument(
        "--force-attach-sft",
        action="store_true",
        help="Re-attach original_response into --boxed-output-jsonl even if already present",
    )
    args, unknown = parser.parse_known_args()
    assert all("--" not in x for x in unknown), unknown
    return finalize_base_args(args)


def main():
    import torch
    import numpy as np
    from data_utils.indexed_dataset import make_builder

    print("OK")
    args = _parse_args()
    validate_data_subset(args.data_subset, allow_both=True)

    print(f"Reading data from: {args.data_dir} (subset={args.data_subset})")
    raw_data, skipped_lines, _ = read_raw_data(args.data_dir, data_subset="original")
    if skipped_lines:
        preview = ", ".join(map(str, skipped_lines[:10]))
        suffix = ", ..." if len(skipped_lines) > 10 else ""
        print(f"Skipped {len(skipped_lines)} rows with empty/missing reference responses "
              f"(JSONL lines: {preview}{suffix}).", file=sys.stderr)
    if not raw_data:
        raise ValueError("No rows with nonempty reference responses remain")

    target_subsets = ("original", "math") if args.data_subset == "both" else (args.data_subset,)
    for subset in target_subsets:
        subset_data = raw_data if subset == "original" else [row for row in raw_data if is_math_record(row)]
        if not subset_data:
            raise ValueError(
                f"No rows remain for data_subset={subset!r} with nonempty reference responses"
            )
        if subset == "math_boxed" or (subset == "math" and args.ensure_math_boxed):
            boxed_jsonl = args.boxed_output_jsonl or os.path.join(
                args.processed_data_dir,
                SUBSET_DIR_NAMES[subset],
                "generated_train_math_boxed.jsonl",
            )
            subset_data = prepare_math_boxed_records(
                subset_data,
                boxed_jsonl,
                args.teacher_model_path,
                force=args.force_boxed or args.force_process,
                tp_size=args.boxed_tp_size,
                gpu_memory_utilization=args.boxed_gpu_memory_utilization,
                max_model_len=args.boxed_max_model_len,
                max_new_tokens=args.boxed_max_new_tokens,
                chunk_size=args.boxed_chunk_size,
                on_fail=args.boxed_on_fail,
            )
            if not subset_data:
                raise ValueError("No math rows remain after ensure_math_boxed filtering")
            if args.attach_sft_original_response:
                sft_source = args.sft_source or "openbmb/UltraInteract_sft"
                subset_data, _ = attach_sft_original_response(
                    subset_data,
                    boxed_jsonl,
                    sft_source,
                    sft_split=args.sft_split,
                    force=args.force_attach_sft or args.force_boxed or args.force_process,
                )
                if not subset_data:
                    raise ValueError("No math rows remain after attaching SFT original_response")
            if args.verify_with_sft:
                sft_source = args.sft_source or "openbmb/UltraInteract_sft"
                default_verified = (
                    f"{boxed_jsonl[:-6]}_verified.jsonl"
                    if boxed_jsonl.endswith(".jsonl")
                    else f"{boxed_jsonl}_verified.jsonl"
                )
                verified_jsonl = args.verified_output_jsonl or default_verified
                subset_data, _ = prepare_verified_math_records(
                    subset_data,
                    verified_jsonl,
                    sft_source,
                    sft_split=args.sft_split,
                    multi_gold_policy=args.verify_multi_gold_policy,
                    num_workers=args.verify_workers,
                    timeout=args.verify_timeout,
                    force=args.force_verify or args.force_boxed or args.force_process,
                )
                if not subset_data:
                    raise ValueError("No math rows remain after SFT \\boxed{} verification")
        out_dir = resolve_processed_data_dir(
            args.processed_data_dir,
            args.model_path,
            args.base_path,
            subset,
        )
        print(f"\n[subset={subset}] Instances: {len(subset_data)} -> {out_dir}")
        write_processed_subset(subset_data, out_dir, args, make_builder, torch, np)


if __name__ == '__main__':
    main()
