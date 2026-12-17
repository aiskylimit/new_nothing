import argparse
import gzip
import json
import os
import random
from collections import Counter

from transformers import AutoTokenizer

TARGET_TASKS = {"math_cot": (0, "Math_Cot"), "logic": (1, "Logic")}

# Prefix chuẩn của UltraInteract trong ./data_gen/*/generated_train.jsonl
PROMPT_PREFIX_TO_TASK = (
    ("Solve the following math problem step-by-step.", (0, "Math_Cot")),
    ("Solve the following problem step-by-step:", (1, "Logic")),
)


def open_reader(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def open_writer(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "wt", encoding="utf-8", compresslevel=6)
    return open(path, "w", encoding="utf-8")


def resolve_data_gen_path(data_gen_path: str | None, data_gen_dir: str, teacher_model: str) -> str:
    """Tìm file jsonl/jsonl.gz từ --data_gen_path hoặc tự khớp theo --teacher_model trong --data_gen_dir."""
    if data_gen_path:
        if os.path.isfile(data_gen_path):
            return data_gen_path
        if os.path.isdir(data_gen_path):
            for fname in ("generated_train.jsonl", "generated_train.jsonl.gz"):
                cand = os.path.join(data_gen_path, fname)
                if os.path.isfile(cand):
                    return cand
            jsonls = sorted(
                f for f in os.listdir(data_gen_path) if f.endswith((".jsonl", ".jsonl.gz"))
            )
            if len(jsonls) == 1:
                return os.path.join(data_gen_path, jsonls[0])
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu hợp lệ tại --data_gen_path={data_gen_path!r}")

    if not os.path.isdir(data_gen_dir):
        raise FileNotFoundError(f"Không tìm thấy thư mục --data_gen_dir={data_gen_dir!r}")

    model_leaf = os.path.basename(teacher_model.rstrip("/")).strip().lower()
    subdirs = [d for d in sorted(os.listdir(data_gen_dir)) if os.path.isdir(os.path.join(data_gen_dir, d))]

    matched_dir = None
    for d in subdirs:
        if d.strip().lower() == model_leaf:
            matched_dir = os.path.join(data_gen_dir, d)
            break
    if matched_dir is None:
        for d in subdirs:
            norm = d.strip().lower()
            if norm and (norm in model_leaf or model_leaf in norm):
                matched_dir = os.path.join(data_gen_dir, d)
                break

    if matched_dir is None:
        raise FileNotFoundError(
            f"Không tự khớp được thư mục cho teacher_model={teacher_model!r} trong {data_gen_dir!r}. "
            f"Các thư mục hiện có: {subdirs}. Hãy truyền trực tiếp --data_gen_path."
        )

    return resolve_data_gen_path(matched_dir, data_gen_dir, teacher_model)


def infer_task(rec: dict, instruction: str):
    """Xác định (domain_id, task_name) cho Math_Cot / Logic từ cột task hoặc prefix prompt."""
    task_val = str(rec.get("task", "")).strip().lower()
    if task_val in TARGET_TASKS:
        return TARGET_TASKS[task_val]
    if task_val:
        return None

    first_line = instruction.splitlines()[0].strip() if instruction else ""
    for prefix, task_info in PROMPT_PREFIX_TO_TASK:
        if first_line.startswith(prefix):
            return task_info
    return None


def apply_chat_template_safe(tokenizer, instruction: str, enable_thinking: bool = True) -> str:
    """Áp dụng chat template; hỗ trợ enable_thinking=True cho Qwen3 mà không lỗi với model khác."""
    msgs = [{"role": "user", "content": instruction}]
    try:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
        )


def prompt_opens_think(tokenizer, enable_thinking: bool = True) -> bool:
    """Kiểm tra chat template của teacher có tự gắn thẻ mở <think> ở cuối prompt hay không."""
    probe = apply_chat_template_safe(tokenizer, "test", enable_thinking=enable_thinking)
    return probe.rstrip().endswith("<think>")


def check_think_and_response(response: str, prompt_has_open_think: bool) -> tuple[bool, str, str]:
    """
    Kiểm tra mẫu có đủ cặp thẻ đóng mở <think>...</think>, có nội dung suy luận
    và có đủ phần trả lời sau </think>.
    Trả về (is_valid, reason, answer_text).
    """
    if not response or not response.strip():
        return False, "empty_response", ""

    if prompt_has_open_think and "<think>" not in response:
        full_turn = "<think>\n" + response
    else:
        full_turn = response

    n_open = full_turn.count("<think>")
    n_close = full_turn.count("</think>")
    if n_open == 0:
        return False, "missing_open_think", ""
    if n_close == 0:
        return False, "missing_close_think", ""
    if n_open != 1 or n_close != 1:
        return False, "multiple_think_tags", ""

    open_idx = full_turn.find("<think>")
    close_idx = full_turn.find("</think>")
    if open_idx >= close_idx:
        return False, "malformed_think_order", ""

    think_body = full_turn[open_idx + len("<think>") : close_idx].strip()
    answer_body = full_turn[close_idx + len("</think>") :].strip()
    if not think_body:
        return False, "empty_think_body", ""
    if not answer_body:
        return False, "empty_after_think", ""

    return True, "ok", answer_body


def batch_token_lengths(texts: list[str], tokenizer, batch_size: int = 4096) -> list[int]:
    lens = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        enc = tokenizer(
            chunk,
            add_special_tokens=False,
            return_attention_mask=False,
        )
        lens.extend(len(ids) for ids in enc["input_ids"])
    return lens


def detect_generation_cap(no_close_tok_lens: list[int]) -> int | None:
    """
    Tự phát hiện ngưỡng max_tokens dùng khi sinh data_gen dựa trên phân bố độ dài
    của các mẫu chưa kịp đóng </think> (bị cắt đúng tại max_tokens).
    """
    if len(no_close_tok_lens) < 50:
        return None
    sorted_lens = sorted(no_close_tok_lens)
    med = sorted_lens[len(sorted_lens) // 2]
    near_med = sum(1 for x in sorted_lens if abs(x - med) <= 8)
    if near_med / len(sorted_lens) >= 0.5:
        return int(med)
    return None


def load_and_filter_data_gen(
    data_gen_path: str,
    tokenizer,
    prompt_has_open_think: bool,
    length_metric: str,
    min_resp_tokens: int,
    min_answer_tokens: int,
    max_gen_tokens: int | None,
    truncation_margin: int,
    keep_truncated: bool,
):
    """
    Đọc dữ liệu đã gen trong ./data_gen, lọc Math_Cot + Logic có đủ thẻ đóng mở <think>,
    có đủ phần response sau </think> và không bị cắt cụt do chạm ngưỡng max_tokens.
    """
    raw_items = []
    stats = Counter()
    open_in_resp_cnt = 0
    close_in_resp_cnt = 0

    with open_reader(data_gen_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            stats["total_rows"] += 1
            rec = json.loads(line)
            inst = (rec.get("instruction") or rec.get("prompt") or "").strip()
            resp = rec.get("generated_text")
            if resp is None:
                resp = rec.get("response")
            resp = resp if isinstance(resp, str) else ""

            if not inst:
                stats["drop_empty_instruction"] += 1
                continue

            task_info = infer_task(rec, inst)
            if task_info is None:
                stats["drop_other_task"] += 1
                continue

            dom_id, task_name = task_info
            stats[f"target_{task_name}"] += 1
            if "<think>" in resp:
                open_in_resp_cnt += 1
            if "</think>" in resp:
                close_in_resp_cnt += 1

            raw_items.append(
                {
                    "instruction": inst,
                    "response": resp,
                    "domain_id": dom_id,
                    "task": task_name,
                    "dataset": str(rec.get("dataset", "")),
                }
            )

    if not raw_items:
        raise ValueError(f"Không tìm thấy mẫu Math_Cot/Logic nào trong {data_gen_path!r}.")

    if (not prompt_has_open_think) and open_in_resp_cnt == 0 and close_in_resp_cnt > 0:
        print(
            "[Warn] Chat template không có <think> ở prompt, nhưng 0 mẫu trong data_gen có <think> "
            f"(dù có {close_in_resp_cnt} mẫu có </think>). Hãy kiểm tra xem --teacher_model có khớp "
            "với file data_gen không (vd: DeepSeek-R1 đặt <think> trong prompt, Qwen3 sinh <think> trong response)."
        )

    # Tính độ dài token cho toàn bộ mẫu Math_Cot + Logic để phát hiện ngưỡng cắt cụt chính xác
    resp_tok_lens = batch_token_lengths([x["response"] for x in raw_items], tokenizer)
    no_close_lens = [
        tok_len for item, tok_len in zip(raw_items, resp_tok_lens) if "</think>" not in item["response"]
    ]

    detected_cap = None
    if not keep_truncated:
        if max_gen_tokens is not None and max_gen_tokens > 0:
            detected_cap = max_gen_tokens
        else:
            detected_cap = detect_generation_cap(no_close_lens)

    # Lọc thẻ <think>...</think>, độ dài và cắt cụt
    prelim_valid = []
    answer_texts = []
    for item, tok_len in zip(raw_items, resp_tok_lens):
        ok, reason, answer_body = check_think_and_response(item["response"], prompt_has_open_think)
        if not ok:
            stats[f"drop_{reason}"] += 1
            continue
        if tok_len < min_resp_tokens:
            stats["drop_too_short_resp"] += 1
            continue
        if detected_cap is not None and tok_len >= detected_cap - truncation_margin:
            stats["drop_truncated_at_max_tokens"] += 1
            continue

        item["resp_tok_len"] = tok_len
        item["resp_len"] = tok_len if length_metric == "tokens" else len(item["response"])
        prelim_valid.append(item)
        answer_texts.append(answer_body)

    # Kiểm tra độ dài token phần response sau </think> và khử trùng instruction (giữ bản ngắn nhất)
    answer_tok_lens = batch_token_lengths(answer_texts, tokenizer) if prelim_valid else []
    best_by_inst = {}
    for item, ans_tok_len in zip(prelim_valid, answer_tok_lens):
        if ans_tok_len < min_answer_tokens:
            stats["drop_too_short_answer"] += 1
            continue
        item["answer_tok_len"] = ans_tok_len
        inst = item["instruction"]
        prev = best_by_inst.get(inst)
        if prev is None:
            best_by_inst[inst] = item
        else:
            stats["drop_duplicate_instruction"] += 1
            if item["resp_len"] < prev["resp_len"]:
                best_by_inst[inst] = item

    valid_items = list(best_by_inst.values())
    return valid_items, stats, detected_cap


def compute_balanced_quotas(avail0: int, avail1: int, n_distill: int, n_train: int):
    """Phân bổ cân bằng 50/50 cho cả 2 tập; tự chia tỷ lệ nếu 1 task ít hơn hạn mức."""
    total_need = n_distill + n_train
    if total_need == 0:
        return (0, 0), (0, 0)
    if avail0 + avail1 < total_need:
        raise ValueError(
            f"Không đủ mẫu hợp lệ: có {avail0 + avail1} (Math_Cot={avail0}, Logic={avail1}), "
            f"cần {total_need} (distill={n_distill} + train={n_train})."
        )

    tot1 = min(avail1, (n_distill // 2) + (n_train // 2))
    d1 = min(n_distill // 2, int(round(tot1 * n_distill / total_need)))
    t1 = min(n_train // 2, tot1 - d1)

    d0 = min(avail0, n_distill - d1)
    t0 = min(avail0 - d0, n_train - t1)

    rem1 = avail1 - d1 - t1
    if d0 + d1 < n_distill:
        add = min(rem1, n_distill - d0 - d1)
        d1 += add
        rem1 -= add
    if t0 + t1 < n_train:
        add = min(rem1, n_train - t0 - t1)
        t1 += add

    return (d0, d1), (t0, t1)


def resolve_split_counts(avail: int, req_distill: int, req_train: int, strict_counts: bool) -> tuple[int, int]:
    """Tự co giãn tỷ lệ nếu tổng số mẫu lọc được ít hơn num_distill + num_train (trừ khi bật --strict_counts)."""
    if req_distill < 0 or req_train < 0:
        raise ValueError("num_distill và num_train phải >= 0.")
    total_req = req_distill + req_train
    if total_req == 0:
        raise ValueError("Ít nhất một trong hai giá trị num_distill hoặc num_train phải > 0.")
    if avail >= total_req:
        return req_distill, req_train
    if strict_counts:
        raise ValueError(
            f"Không đủ mẫu hợp lệ: có {avail}, yêu cầu {total_req} "
            f"(distill={req_distill} + train={req_train})."
        )

    n_distill = int(round(avail * req_distill / total_req)) if req_distill > 0 else 0
    n_train = avail - n_distill if req_train > 0 else 0
    if req_train == 0:
        n_distill = avail
    print(
        f"[Warn] Chỉ có {avail} mẫu hợp lệ < yêu cầu {total_req} (distill={req_distill}, train={req_train}). "
        f"Tự điều chỉnh theo tỷ lệ -> distill={n_distill}, train={n_train}."
    )
    return n_distill, n_train


def split_distill_and_train(
    items,
    num_distill: int,
    num_train: int,
    balance_tasks: bool,
    seed: int,
):
    rng = random.Random(seed)
    # Gán khóa ngẫu nhiên để phá hòa khi có nhiều response bằng độ dài
    for x in items:
        x["_tie"] = rng.random()

    if balance_tasks:
        by_task = {0: [], 1: []}
        for x in items:
            by_task[x["domain_id"]].append(x)

        (d0, d1), (t0, t1) = compute_balanced_quotas(
            len(by_task[0]), len(by_task[1]), num_distill, num_train
        )
        d_quota, t_quota = {0: d0, 1: d1}, {0: t0, 1: t1}

        distill_items, train_items = [], []
        for dom in (0, 1):
            by_task[dom].sort(key=lambda x: (x["resp_len"], x["_tie"]))
            dq = d_quota[dom]
            distill_items.extend(by_task[dom][:dq])
            remaining = by_task[dom][dq:]
            rng.shuffle(remaining)
            train_items.extend(remaining[: t_quota[dom]])
    else:
        if len(items) < num_distill + num_train:
            raise ValueError(
                f"Không đủ mẫu hợp lệ: có {len(items)}, cần {num_distill + num_train}."
            )
        items.sort(key=lambda x: (x["resp_len"], x["_tie"]))
        distill_items = items[:num_distill]
        remaining = items[num_distill:]
        rng.shuffle(remaining)
        train_items = remaining[:num_train]

    rng.shuffle(distill_items)
    rng.shuffle(train_items)

    # Khóa chắc chắn 0% trùng lặp prompt giữa tập student distill và tập train rollout
    assert {x["instruction"] for x in distill_items}.isdisjoint(
        {x["instruction"] for x in train_items}
    ), "Data leakage detected between distill and train splits!"

    return distill_items, train_items


def format_prompts(items, tokenizer, enable_thinking: bool = True):
    return [
        apply_chat_template_safe(tokenizer, x["instruction"], enable_thinking=enable_thinking)
        for x in items
    ]


def load_source_prompts(source_jsonl: str, max_samples: int | None = None) -> list[dict]:
    """Đọc danh sách instruction Math_Cot + Logic từ file split có sẵn (vd: rollouts_train_deepseek.jsonl.gz)."""
    items = []
    seen = set()
    with open_reader(source_jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            inst = (rec.get("instruction") or "").strip()
            if not inst:
                inst = (rec.get("prompt") or "").strip()
            if not inst or inst in seen:
                continue

            if "domain_id" in rec and "task" in rec and int(rec["domain_id"]) in (0, 1):
                dom_id = int(rec["domain_id"])
                task_name = str(rec["task"])
            else:
                task_info = infer_task(rec, inst)
                if task_info is None:
                    continue
                dom_id, task_name = task_info

            seen.add(inst)
            items.append(
                {
                    "instruction": inst,
                    "domain_id": dom_id,
                    "task": task_name,
                    "dataset": str(rec.get("dataset", "")),
                    "source_sample_id": rec.get("sample_id"),
                }
            )
            if max_samples is not None and max_samples > 0 and len(items) >= max_samples:
                break
    return items


def load_existing_generated(paths: list[str]) -> dict[str, dict]:
    """Đọc các prompt đã gen sẵn từ file output cũ / --existing_jsonl, lập chỉ mục theo instruction."""
    existing: dict[str, dict] = {}
    for path in paths:
        if not path or not os.path.isfile(path):
            continue
        with open_reader(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                inst = (rec.get("instruction") or rec.get("prompt") or "").strip()
                resp = rec.get("response")
                if resp is None:
                    resp = rec.get("generated_text")
                if not inst or not isinstance(resp, str) or not resp:
                    continue
                if inst not in existing:
                    existing[inst] = {
                        "prompt": rec.get("prompt") if rec.get("instruction") else None,
                        "response": resp,
                        "resp_tok_len": rec.get("resp_tok_len"),
                        "answer_tok_len": rec.get("answer_tok_len"),
                    }
    return existing


def generate_rollouts_for_items(
    llm,
    tokenizer,
    items: list[dict],
    prompt_has_open_think: bool,
    enable_thinking: bool,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    max_tokens: int,
    min_resp_tokens: int,
    min_answer_tokens: int,
    keep_truncated: bool,
    no_filter: bool,
    max_retries: int,
    seed: int,
    tag: str,
    existing_by_inst: dict[str, dict] | None = None,
) -> tuple[list[dict], list[str], Counter]:
    """
    Chạy vLLM rollout cho danh sách items:
    - Nếu có existing_by_inst: tái sử dụng các prompt đã gen sẵn, không gen lại.
    - Nếu no_filter=True: chấp nhận toàn bộ response gen ra (không loại bỏ, không retry).
    - Nếu no_filter=False: lọc thẻ <think>...</think> + đủ response, retry mẫu hỏng nếu cần.
    """
    formatted_prompts = format_prompts(items, tokenizer, enable_thinking=enable_thinking)
    results: list[dict | None] = [None] * len(items)
    pending: list[int] = []
    reused_need_tok: list[tuple[int, str]] = []

    existing_map = existing_by_inst or {}
    reused_cnt = 0
    for idx, src_item in enumerate(items):
        prev = existing_map.get(src_item["instruction"])
        if prev is not None:
            item = dict(src_item)
            item["response"] = prev["response"]
            if prev.get("prompt"):
                formatted_prompts[idx] = prev["prompt"]
            if prev.get("resp_tok_len") is not None and prev.get("answer_tok_len") is not None:
                item["resp_tok_len"] = int(prev["resp_tok_len"])
                item["answer_tok_len"] = int(prev["answer_tok_len"])
                item["resp_len"] = item["resp_tok_len"]
            else:
                reused_need_tok.append((idx, prev["response"]))
            results[idx] = item
            reused_cnt += 1
        else:
            pending.append(idx)

    if reused_need_tok:
        r_lens = batch_token_lengths([t for _, t in reused_need_tok], tokenizer)
        ans_texts = [
            (t.split("</think>", 1)[1].strip() if "</think>" in t else "")
            for _, t in reused_need_tok
        ]
        non_empty_pos = [i for i, t in enumerate(ans_texts) if t]
        a_lens = [0] * len(ans_texts)
        if non_empty_pos:
            non_empty_lens = batch_token_lengths([ans_texts[i] for i in non_empty_pos], tokenizer)
            for i, l_val in zip(non_empty_pos, non_empty_lens):
                a_lens[i] = l_val
        for (idx, _), r_len, a_len in zip(reused_need_tok, r_lens, a_lens):
            res_item = results[idx]
            assert res_item is not None
            res_item["resp_tok_len"] = r_len
            res_item["answer_tok_len"] = a_len
            res_item["resp_len"] = r_len

    if existing_by_inst is not None:
        print(
            f"[Resume {tag}] reused={reused_cnt}/{len(items)}, remaining_to_gen={len(pending)}"
        )

    last_reasons: dict[int, str] = {}
    if pending:
        from vllm import SamplingParams

        if no_filter:
            sampling_params = SamplingParams(
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                max_tokens=max_tokens,
                seed=seed,
            )
            batch_prompts = [formatted_prompts[idx] for idx in pending]
            print(
                f"[vLLM {tag}] Generating {len(batch_prompts)} samples (no_filter=True, "
                f"temp={temperature}, top_p={top_p}, top_k={top_k}, min_p={min_p}, max_tokens={max_tokens})..."
            )
            outputs = llm.generate(batch_prompts, sampling_params)

            info_stats = Counter()
            ans_texts = []
            gen_records = []
            for idx, out in zip(pending, outputs):
                comp = out.outputs[0]
                text = comp.text
                resp_tok_len = len(comp.token_ids)
                finish_reason = getattr(comp, "finish_reason", None)
                info_stats[f"finish_{finish_reason}"] += 1
                ok, reason, answer_body = check_think_and_response(text, prompt_has_open_think)
                info_stats[f"think_{reason}"] += 1
                if not ok and "</think>" in text:
                    answer_body = text.split("</think>", 1)[1].strip()
                ans_texts.append(answer_body)
                gen_records.append((idx, text, resp_tok_len))

            non_empty_pos = [i for i, t in enumerate(ans_texts) if t]
            ans_tok_lens = [0] * len(ans_texts)
            if non_empty_pos:
                non_empty_lens = batch_token_lengths(
                    [ans_texts[i] for i in non_empty_pos], tokenizer
                )
                for i, l_val in zip(non_empty_pos, non_empty_lens):
                    ans_tok_lens[i] = l_val

            for (idx, text, resp_tok_len), ans_tok_len in zip(gen_records, ans_tok_lens):
                item = dict(items[idx])
                item["response"] = text
                item["resp_tok_len"] = resp_tok_len
                item["answer_tok_len"] = ans_tok_len
                item["resp_len"] = resp_tok_len
                results[idx] = item

            print(
                f"[vLLM {tag}] Accepted all {len(gen_records)} newly generated samples (no_filter=True) | "
                f"info={dict(sorted(info_stats.items()))}"
            )
            pending = []
        else:
            for attempt in range(max_retries + 1):
                if not pending:
                    break
                sampling_params = SamplingParams(
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    max_tokens=max_tokens,
                    seed=seed + attempt,
                )
                batch_prompts = [formatted_prompts[idx] for idx in pending]
                print(
                    f"[vLLM {tag}] Attempt {attempt + 1}/{max_retries + 1}: generating {len(batch_prompts)} samples "
                    f"(temp={temperature}, top_p={top_p}, top_k={top_k}, min_p={min_p}, max_tokens={max_tokens})..."
                )
                outputs = llm.generate(batch_prompts, sampling_params)

                # Kiểm tra độ dài token của phần answer sau </think> theo batch
                cand_indices = []
                cand_records = []
                cand_answers = []
                next_pending = []
                attempt_drops = Counter()

                for idx, out in zip(pending, outputs):
                    comp = out.outputs[0]
                    text = comp.text
                    resp_tok_len = len(comp.token_ids)
                    finish_reason = getattr(comp, "finish_reason", None)

                    if (not keep_truncated) and finish_reason is not None and finish_reason != "stop":
                        reason = f"truncated_{finish_reason}"
                        attempt_drops[f"drop_{reason}"] += 1
                        last_reasons[idx] = reason
                        next_pending.append(idx)
                        continue

                    ok, reason, answer_body = check_think_and_response(text, prompt_has_open_think)
                    if not ok:
                        attempt_drops[f"drop_{reason}"] += 1
                        last_reasons[idx] = reason
                        next_pending.append(idx)
                        continue

                    if resp_tok_len < min_resp_tokens:
                        attempt_drops["drop_too_short_resp"] += 1
                        last_reasons[idx] = "too_short_resp"
                        next_pending.append(idx)
                        continue

                    cand_indices.append(idx)
                    cand_records.append((text, resp_tok_len))
                    cand_answers.append(answer_body)

                ans_tok_lens = batch_token_lengths(cand_answers, tokenizer) if cand_answers else []
                accepted_this_attempt = 0
                for idx, (text, resp_tok_len), ans_tok_len in zip(
                    cand_indices, cand_records, ans_tok_lens
                ):
                    if ans_tok_len < min_answer_tokens:
                        attempt_drops["drop_too_short_answer"] += 1
                        last_reasons[idx] = "too_short_answer"
                        next_pending.append(idx)
                        continue
                    item = dict(items[idx])
                    item["response"] = text
                    item["resp_tok_len"] = resp_tok_len
                    item["answer_tok_len"] = ans_tok_len
                    item["resp_len"] = resp_tok_len
                    results[idx] = item
                    last_reasons.pop(idx, None)
                    accepted_this_attempt += 1

                print(
                    f"[vLLM {tag}] Attempt {attempt + 1}: accepted={accepted_this_attempt}, "
                    f"remaining={len(next_pending)}, drops={dict(sorted(attempt_drops.items()))}"
                )
                pending = next_pending

    final_items = []
    final_prompts = []
    final_drops = Counter()
    for idx, res in enumerate(results):
        if res is not None:
            final_items.append(res)
            final_prompts.append(formatted_prompts[idx])
        else:
            final_drops[f"drop_{last_reasons.get(idx, 'failed')}"] += 1

    return final_items, final_prompts, final_drops


def summarize_lengths(items):
    if not items:
        return "empty"
    lens = sorted(x["resp_len"] for x in items)
    return f"min={lens[0]}, med={lens[len(lens) // 2]}, max={lens[-1]}"


def save_split(items, formatted_prompts, out_path: str, tag: str):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tmp_path = (
        f"{out_path[:-3]}.tmp.gz" if out_path.endswith(".gz") else f"{out_path}.tmp"
    )
    dom_cnt = Counter()
    with open_writer(tmp_path) as f:
        for sid, (item, fmt_prompt) in enumerate(zip(items, formatted_prompts)):
            rec = {
                "sample_id": sid,
                "domain_id": item["domain_id"],
                "task": item["task"],
                "dataset": item["dataset"],
                "instruction": item["instruction"],
                "prompt": fmt_prompt,
                "response": item["response"],
                "resp_tok_len": item["resp_tok_len"],
                "answer_tok_len": item["answer_tok_len"],
            }
            if item.get("source_sample_id") is not None:
                rec["source_sample_id"] = item["source_sample_id"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            dom_cnt[item["domain_id"]] += 1
    os.replace(tmp_path, out_path)
    mb = os.path.getsize(out_path) / (1024**2)
    print(
        f"[Saved {tag}] {out_path} ({mb:.2f} MB) | "
        f"count={len(items)} | Math_Cot={dom_cnt[0]}, Logic={dom_cnt[1]}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher_model", type=str, required=True)
    # Chế độ 1: Re-generate bằng vLLM từ danh sách prompt đã lọc sẵn (vd: rollouts_train_deepseek.jsonl.gz)
    parser.add_argument(
        "--source_jsonl",
        type=str,
        default=None,
        help="File .jsonl/.jsonl.gz nguồn chứa các mẫu train cần gen lại bằng vLLM "
        "(vd: cache/rollouts_train_deepseek.jsonl.gz). Khi truyền cờ này sẽ chạy chế độ vLLM generation.",
    )
    parser.add_argument(
        "--source_distill_jsonl",
        type=str,
        default=None,
        help="Tùy chọn gen luôn tập distill trong cùng 1 lần load vLLM "
        "(vd: cache/distill_deepseek.jsonl.gz -> --distill_out_path).",
    )
    parser.add_argument(
        "--out_path",
        type=str,
        default=None,
        help="Đường dẫn file output cho --source_jsonl (nếu bỏ trống sẽ dùng --train_out_path).",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Giới hạn số mẫu đọc từ --source_jsonl (dùng để test nhanh).",
    )
    parser.add_argument(
        "--no_thinking",
        action="store_true",
        help="Tắt enable_thinking khi gọi apply_chat_template (mặc định: enable_thinking=True).",
    )
    parser.add_argument("--tp_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    parser.add_argument("--max_model_len", type=int, default=None)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Sampling temperature (Qwen3 thinking mode khuyến nghị 0.6; không dùng greedy 0.0).",
    )
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--min_p", type=float, default=0.0)
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=4096,
        help="Số token sinh tối đa khi chạy vLLM (khuyến nghị >= 4096 cho Qwen3 thinking mode).",
    )
    parser.add_argument(
        "--max_retries",
        type=int,
        default=1,
        help="Số lần gen lại tối đa cho các mẫu bị cắt cụt hoặc thiếu thẻ <think>...</think>.",
    )
    parser.add_argument(
        "--no_filter",
        action="store_true",
        help="Chấp nhận giữ toàn bộ mẫu sinh ra từ --source_jsonl (không loại bỏ mẫu cắt cụt/thiếu thẻ/ngắn và không retry).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Nếu file output (hoặc --existing_jsonl) đã có prompt gen rồi thì giữ lại, không gen lại nữa.",
    )
    parser.add_argument(
        "--existing_jsonl",
        type=str,
        default=None,
        help="Tùy chọn đường dẫn file .jsonl/.jsonl.gz chứa các mẫu đã gen sẵn để tái sử dụng (không gen lại).",
    )
    # Chế độ 2: Lọc trực tiếp từ data đã gen trong ./data_gen
    parser.add_argument(
        "--data_gen_path",
        type=str,
        default=None,
        help="Đường dẫn tới file .jsonl/.jsonl.gz hoặc thư mục model trong ./data_gen. "
        "Nếu bỏ trống sẽ tự tìm trong --data_gen_dir theo --teacher_model.",
    )
    parser.add_argument("--data_gen_dir", type=str, default="./data_gen")
    parser.add_argument("--distill_out_path", type=str, default="cache/distill_10k.jsonl.gz")
    parser.add_argument("--train_out_path", type=str, default="cache/rollouts_train_10k.jsonl.gz")
    parser.add_argument("--num_distill", type=int, default=10_000)
    parser.add_argument("--num_train", type=int, default=10_000)
    parser.add_argument(
        "--length_metric",
        type=str,
        default="tokens",
        choices=["tokens", "chars"],
        help="Tiêu chí đo độ dài response để chọn các câu ngắn nhất cho tập distill.",
    )
    parser.add_argument(
        "--no_balance_tasks",
        action="store_true",
        help="Tắt cân bằng Math_Cot/Logic, lấy toàn cục ngắn nhất cho distill.",
    )
    parser.add_argument(
        "--min_resp_tokens",
        type=int,
        default=32,
        help="Số token tối thiểu của toàn bộ response.",
    )
    parser.add_argument(
        "--min_answer_tokens",
        type=int,
        default=1,
        help="Số token tối thiểu của phần câu trả lời sau thẻ </think>.",
    )
    parser.add_argument(
        "--max_gen_tokens",
        type=int,
        default=None,
        help="Ngưỡng max_tokens khi lọc data_gen (mặc định: tự phát hiện từ data_gen).",
    )
    parser.add_argument(
        "--truncation_margin",
        type=int,
        default=4,
        help="Biên an toàn (tokens) dưới max_gen_tokens để bù sai lệch khi re-tokenize BPE.",
    )
    parser.add_argument(
        "--keep_truncated",
        action="store_true",
        help="Không lọc các mẫu bị cắt cụt (chỉ cần có đủ thẻ <think>...</think> và chữ sau </think>).",
    )
    parser.add_argument(
        "--strict_counts",
        action="store_true",
        help="Báo lỗi nếu số mẫu lọc được ít hơn num_distill + num_train thay vì tự co giãn theo tỷ lệ.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    enable_thinking = not args.no_thinking
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model)
    has_open_think_in_prompt = prompt_opens_think(tokenizer, enable_thinking=enable_thinking)
    print(
        f"[ChatTemplate] enable_thinking={enable_thinking} | prompt_opens_think={has_open_think_in_prompt} "
        f"({'<think> nằm ở cuối prompt' if has_open_think_in_prompt else '<think> nằm trong response'})"
    )

    # ===== CHẾ ĐỘ 1: Gen rollout bằng vLLM từ sample có sẵn (vd: train split của DeepSeek) =====
    if args.source_jsonl or args.source_distill_jsonl:
        if enable_thinking and args.temperature <= 0:
            raise ValueError(
                "Thinking mode (enable_thinking=True) không được dùng greedy decoding (temperature <= 0). "
                "Hãy dùng temperature=0.6, top_p=0.95, top_k=20, min_p=0.0."
            )

        jobs = []
        if args.source_distill_jsonl:
            jobs.append(("Distill", args.source_distill_jsonl, args.distill_out_path))
        if args.source_jsonl:
            jobs.append(("Rollout", args.source_jsonl, args.out_path or args.train_out_path))

        prepared_jobs = []
        total_pending = 0
        use_resume = args.resume or (args.existing_jsonl is not None)
        for tag, src_path, dst_path in jobs:
            src_items = load_source_prompts(src_path, max_samples=args.max_samples)
            src_cnt = Counter(x["domain_id"] for x in src_items)
            print(
                f"[Source {tag}] {src_path} -> n={len(src_items)} "
                f"(Math_Cot={src_cnt[0]}, Logic={src_cnt[1]})"
            )
            if not src_items:
                raise ValueError(f"Không đọc được mẫu Math_Cot/Logic hợp lệ nào từ {src_path!r}.")

            existing_by_inst = None
            if use_resume:
                reuse_paths = []
                if args.existing_jsonl:
                    reuse_paths.append(args.existing_jsonl)
                if args.resume and dst_path not in reuse_paths:
                    reuse_paths.append(dst_path)
                existing_by_inst = load_existing_generated(reuse_paths)
                n_pending = sum(1 for x in src_items if x["instruction"] not in existing_by_inst)
            else:
                n_pending = len(src_items)

            total_pending += n_pending
            prepared_jobs.append((tag, src_items, dst_path, existing_by_inst))

        llm = None
        if total_pending > 0:
            from vllm import LLM

            llm_kwargs = {
                "model": args.teacher_model,
                "tensor_parallel_size": args.tp_size,
                "dtype": "bfloat16",
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "seed": args.seed,
            }
            if args.max_model_len is not None:
                llm_kwargs["max_model_len"] = args.max_model_len

            print(
                f"[vLLM] Loading {args.teacher_model} (tp={args.tp_size}, bf16) "
                f"for {total_pending} pending samples..."
            )
            llm = LLM(**llm_kwargs)
        else:
            print("[vLLM] Tất cả prompt đã được gen sẵn — bỏ qua bước load vLLM.")

        for tag, src_items, dst_path, existing_by_inst in prepared_jobs:
            kept_items, kept_prompts, final_drops = generate_rollouts_for_items(
                llm=llm,
                tokenizer=tokenizer,
                items=src_items,
                prompt_has_open_think=has_open_think_in_prompt,
                enable_thinking=enable_thinking,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                min_p=args.min_p,
                max_tokens=args.max_tokens,
                min_resp_tokens=args.min_resp_tokens,
                min_answer_tokens=args.min_answer_tokens,
                keep_truncated=args.keep_truncated,
                no_filter=args.no_filter,
                max_retries=args.max_retries,
                seed=args.seed,
                tag=tag,
                existing_by_inst=existing_by_inst,
            )
            kept_cnt = Counter(x["domain_id"] for x in kept_items)
            print(
                f"[Result {tag}] kept={len(kept_items)}/{len(src_items)} "
                f"(Math_Cot={kept_cnt[0]}, Logic={kept_cnt[1]}) | "
                f"resp_tokens: {summarize_lengths(kept_items)} | drops={dict(sorted(final_drops.items()))}"
            )
            if not kept_items:
                raise ValueError(f"Không có mẫu hợp lệ nào sau khi gen cho {tag}.")
            save_split(kept_items, kept_prompts, dst_path, tag=tag)
        return

    # ===== CHẾ ĐỘ 2: Lọc trực tiếp từ data đã gen sẵn trong ./data_gen =====
    data_gen_path = resolve_data_gen_path(args.data_gen_path, args.data_gen_dir, args.teacher_model)
    print(f"[Input] Using pre-generated data: {data_gen_path}")

    valid_items, stats, detected_cap = load_and_filter_data_gen(
        data_gen_path=data_gen_path,
        tokenizer=tokenizer,
        prompt_has_open_think=has_open_think_in_prompt,
        length_metric=args.length_metric,
        min_resp_tokens=args.min_resp_tokens,
        min_answer_tokens=args.min_answer_tokens,
        max_gen_tokens=args.max_gen_tokens,
        truncation_margin=args.truncation_margin,
        keep_truncated=args.keep_truncated,
    )

    total_cnt = Counter(x["domain_id"] for x in valid_items)
    print(
        f"[Filter] total_rows={stats['total_rows']} | "
        f"Math_Cot+Logic={stats['target_Math_Cot'] + stats['target_Logic']} "
        f"(Math_Cot={stats['target_Math_Cot']}, Logic={stats['target_Logic']}) | "
        f"trunc_cap={detected_cap}"
    )
    drop_summary = {k: v for k, v in sorted(stats.items()) if k.startswith("drop_")}
    print(f"[Drops]  {drop_summary}")
    print(
        f"[Valid]  Unique valid prompts -> Math_Cot={total_cnt[0]}, Logic={total_cnt[1]} "
        f"(total={len(valid_items)})"
    )

    if not valid_items:
        raise ValueError("Không còn mẫu hợp lệ nào sau khi lọc.")

    n_distill, n_train = resolve_split_counts(
        avail=len(valid_items),
        req_distill=args.num_distill,
        req_train=args.num_train,
        strict_counts=args.strict_counts,
    )

    distill_items, train_items = split_distill_and_train(
        valid_items,
        num_distill=n_distill,
        num_train=n_train,
        balance_tasks=not args.no_balance_tasks,
        seed=args.seed,
    )

    d_cnt = Counter(x["domain_id"] for x in distill_items)
    t_cnt = Counter(x["domain_id"] for x in train_items)
    print(
        f"[Distill split] n={len(distill_items)} (Math_Cot={d_cnt[0]}, Logic={d_cnt[1]}) | "
        f"resp_{args.length_metric}: {summarize_lengths(distill_items)}"
    )
    print(
        f"[Train split]   n={len(train_items)} (Math_Cot={t_cnt[0]}, Logic={t_cnt[1]}) | "
        f"resp_{args.length_metric}: {summarize_lengths(train_items)}"
    )

    if distill_items:
        distill_prompts = format_prompts(distill_items, tokenizer, enable_thinking=enable_thinking)
        save_split(distill_items, distill_prompts, args.distill_out_path, tag="Distill")

    if train_items:
        train_prompts = format_prompts(train_items, tokenizer, enable_thinking=enable_thinking)
        save_split(train_items, train_prompts, args.train_out_path, tag="Rollout")


if __name__ == "__main__":
    main()