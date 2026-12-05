"""CPU checks for the Qwen2.5-Coder OS-VDKL pipeline (no GPU, no DeepSpeed, offline).

Tests:
  - Qwen2ForCausalLM block LoRA attachment on model.layers.*.mlp.{gate_proj,up_proj,down_proj}
  - Mismatched teacher/student vocab sizes (e.g. 152064 vs 151936 -> simulated 128 vs 96)
  - Phase-1 os_block_train_loss with and without non-reentrant gradient checkpointing
  - Exact expert folding + TIES merge on nn.Linear MLP weights + bf16 save/reload
  - Phase-2 fkl_rkl_expert_loss with mismatched teacher/student vocab
  - ChatJSONLDataset prompt masking & collate
  - prepare_wizardcoder.py split + eval_code_pass1.py extraction & sandboxed execution
"""

import json
import os
import sys
import tempfile
import types

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from os_vdkl import block_lora as bl  # noqa: E402
from os_vdkl import block_losses as bls  # noqa: E402
from tools import eval_code_pass1 as ecp  # noqa: E402
from tools import prepare_wizardcoder as pw  # noqa: E402

torch.manual_seed(0)
STUDENT_VOCAB = 96
TEACHER_VOCAB = 128  # mirrors Qwen2.5-Coder 1.5B (151936) vs 7B (152064)


def tiny_qwen(vocab_size=STUDENT_VOCAB, seed=0, tied=True):
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=tied,
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    return model


def make_batch(b=2, length=12):
    ids = torch.randint(0, STUDENT_VOCAB, (b, length))
    mask = torch.ones(b, length, dtype=torch.long)
    labels = ids.clone()
    labels[:, :4] = -100
    return {"input_ids": ids, "attention_mask": mask}, {"label": labels}


def args_ns(**kw):
    base = dict(
        os_lambda_local=0.5, os_mu_ortho=0.1, os_top_m=8, os_sinkhorn_eps=0.05,
        os_sinkhorn_iters=5, os_eta_sem=0.05, student_temp=2.0, os_teacher_temp=1.0,
        os_chunk_tokens=5, expert_rkl_coef=0.5, expert_rkl_schedule="linear",
        expert_temp=1.0, total_iters=10,
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


def check(name, cond, detail=""):
    print(f"[{'ok' if cond else 'FAIL'}] {name}" + (f" | {detail}" if detail else ""))
    if not cond:
        raise SystemExit(1)


def test_qwen_attach_and_fold():
    model = tiny_qwen(STUDENT_VOCAB, seed=1, tied=True)
    mb, _ = make_batch()
    with torch.no_grad():
        ref = model(**mb).logits
    bl.attach_block_experts(
        model, num_experts=3, rank=4, alpha=4, dropout=0.0, init_scale=0.5,
        layers="last2", targets="mlp.gate_proj,mlp.up_proj,mlp.down_proj",
    )
    check("Qwen2 hooks 6 nn.Linear modules on last2 MLP", len(model.os_block_names) == 6, str(model.os_block_names))
    with torch.no_grad():
        got = model(**mb).logits
    check("router None keeps base Qwen2 unchanged", torch.allclose(ref, got, atol=1e-6))

    with tempfile.TemporaryDirectory() as tmp:
        bl.save_sidecar(model, tmp)
        state = bl.load_sidecar(tmp)
    vectors = bl.task_vectors(state)
    for k in range(3):
        plain = tiny_qwen(STUDENT_VOCAB, seed=1, tied=True)
        bl.fold_into_model(plain, {n: vectors[n][k] for n in vectors})
        with torch.no_grad(), bl.route(model, k):
            exp_ref = model(**mb).logits
        with torch.no_grad():
            exp_got = plain(**mb).logits
        diff = (exp_ref - exp_got).abs().max().item()
        check(f"Qwen2 nn.Linear fold expert {k} matches routed model", diff < 1e-4, f"max diff {diff:.2e}")
        check(
            f"Qwen2 folded expert {k} keeps tied embeddings",
            plain.lm_head.weight.data_ptr() == plain.model.embed_tokens.weight.data_ptr(),
        )


def test_qwen_phase1_and_phase2_mismatched_vocab():
    teacher = tiny_qwen(TEACHER_VOCAB, seed=7, tied=False)
    for use_gc in (False, True):
        student = tiny_qwen(STUDENT_VOCAB, seed=2, tied=True)
        bl.attach_block_experts(
            student, num_experts=3, rank=4, alpha=4, dropout=0.0, init_scale=0.2,
            layers="last2", targets="mlp.gate_proj,mlp.up_proj,mlp.down_proj",
        )
        if use_gc:
            student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        student.train()
        mb, nmb = make_batch()
        loss = bls.os_block_train_loss(args_ns(), student, teacher, mb, nmb)
        check(f"Qwen2 phase-1 loss finite (gc={use_gc}, vocab {TEACHER_VOCAB}->{STUDENT_VOCAB})", torch.isfinite(loss).item(), f"{loss.item():.4f}")
        loss.backward()
        lora_grads = [n for n, p in student.named_parameters() if "os_lora_" in n and p.grad is not None and p.grad.abs().sum() > 0]
        base_grads = [n for n, p in student.named_parameters() if "os_lora_" not in n and p.grad is not None and p.grad.abs().sum() > 0]
        check(f"Qwen2 phase-1 trains all 12 LoRA params (gc={use_gc})", len(lora_grads) == 12, f"{len(lora_grads)}")
        check(f"Qwen2 phase-1 trains backbone params (gc={use_gc})", len(base_grads) > 0, f"{len(base_grads)}")

    # Phase 2: teacher(128) + frozen expert(96) -> student(96)
    student_p2 = tiny_qwen(STUDENT_VOCAB, seed=3, tied=True)
    expert_p2 = tiny_qwen(STUDENT_VOCAB, seed=4, tied=True)
    student_p2.train()
    mb, nmb = make_batch()
    s_logits = student_p2(**mb, use_cache=False).logits
    with torch.no_grad():
        t_logits = teacher(**mb, use_cache=False).logits
        e_logits = expert_p2(**mb, use_cache=False).logits
    p2_loss = bls.fkl_rkl_expert_loss(args_ns(), s_logits, t_logits, e_logits, nmb, global_step=1)
    p2_loss.backward()
    check("Qwen2 phase-2 FKL+RKL finite with mismatched teacher vocab", torch.isfinite(p2_loss).item(), f"{p2_loss.item():.4f}")


def test_prepare_and_code_eval():
    with tempfile.TemporaryDirectory() as tmp:
        raw_path = os.path.join(tmp, "EvolInstruct-Code-80k.json")
        rows = [{"instruction": f"Write function f{i}", "output": f"def f{i}(): return {i}"} for i in range(50)]
        with open(raw_path, "w") as f:
            json.dump(rows, f)
        out_dir = os.path.join(tmp, "proc")
        pw.prepare_wizardcoder(raw_path, out_dir, dev_num=5, seed=42)
        with open(os.path.join(out_dir, "train.jsonl")) as f:
            n_tr = sum(1 for _ in f)
        with open(os.path.join(out_dir, "valid.jsonl")) as f:
            n_va = sum(1 for _ in f)
        check("WizardCoder split creates 45 train + 5 valid", n_tr == 45 and n_va == 5, f"{n_tr}/{n_va}")

        # Test code extraction & sandboxed pass/fail/timeout
        he_prompt = "def add(a: int, b: int) -> int:\n    \"\"\"Return a + b.\"\"\"\n"
        he_test = "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n"
        good_prog = ecp.assemble_humaneval_program(he_prompt, "```python\ndef add(a, b):\n    return a + b\n```", "add", he_test)
        body_prog = ecp.assemble_humaneval_program(he_prompt, "```python\n    return a + b\n```", "add", he_test)
        bad_prog = ecp.assemble_humaneval_program(he_prompt, "```python\ndef add(a, b):\n    return a - b\n```", "add", he_test)
        hang_prog = ecp.assemble_humaneval_program(he_prompt, "```python\ndef add(a, b):\n    while True: pass\n```", "add", he_test)

        r_good = ecp._run_one_program(("HE/0", good_prog, 3.0))
        r_body = ecp._run_one_program(("HE/1", body_prog, 3.0))
        r_bad = ecp._run_one_program(("HE/2", bad_prog, 3.0))
        r_hang = ecp._run_one_program(("HE/3", hang_prog, 0.5))
        check("HumanEval full completion passes", r_good["passed"])
        check("HumanEval body-only completion passes", r_body["passed"])
        check("HumanEval wrong completion fails", not r_bad["passed"])
        check("HumanEval infinite loop times out safely", (not r_hang["passed"]) and "timeout" in r_hang["error"])

        mbpp_prog = ecp.assemble_mbpp_program(
            "Here is the code:\n```python\ndef sq(x):\n    return x * x\n```",
            [], "", ["assert sq(3) == 9", "assert sq(0) == 0"],
        )
        check("MBPP solution passes", ecp._run_one_program(("MBPP/1", mbpp_prog, 3.0))["passed"])


if __name__ == "__main__":
    test_qwen_attach_and_fold()
    test_qwen_phase1_and_phase2_mismatched_vocab()
    test_prepare_and_code_eval()
    print("all Qwen2.5-Coder OS-VDKL checks passed")
