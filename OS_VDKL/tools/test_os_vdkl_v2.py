"""Unit tests for OS-VDKL v2 unified architecture, freeze-base LoRA, diagnostics, merging, and reporting.

Run locally on CPU (no GPU, no DeepSpeed, strictly offline):
    python3 tools/test_os_vdkl_v2.py
"""

import json
import math
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import torch
from transformers import GPT2Config, GPT2LMHeadModel, Qwen2Config, Qwen2ForCausalLM

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from os_vdkl import block_lora as bl  # noqa: E402
from os_vdkl import block_losses as bls  # noqa: E402
from tools.eval_code_pass1 import classify_error, compute_method_analysis  # noqa: E402
from tools.os_block_merge import compute_bridge_diagnostics, flat_avg, flat_ties  # noqa: E402


def tiny_gpt2(n_layer=4):
    cfg = GPT2Config(
        vocab_size=96, n_positions=32, n_embd=32, n_layer=n_layer, n_head=4,
        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
    )
    return GPT2LMHeadModel(cfg)


def tiny_qwen2(n_layer=4, vocab_size=96):
    cfg = Qwen2Config(
        vocab_size=vocab_size, hidden_size=32, intermediate_size=64,
        num_hidden_layers=n_layer, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=32, tie_word_embeddings=True,
    )
    return Qwen2ForCausalLM(cfg)


def test_resolve_layers():
    assert bl.resolve_layers("all", 6) == [0, 1, 2, 3, 4, 5]
    assert bl.resolve_layers("half", 12) == [6, 7, 8, 9, 10, 11]
    assert bl.resolve_layers("half", 28) == list(range(14, 28))
    assert bl.resolve_layers("last4", 12) == [8, 9, 10, 11]
    assert bl.resolve_layers("1,3,5", 6) == [1, 3, 5]
    print("[PASS] resolve_layers")


def _make_args(**kw):
    base = dict(
        os_lambda_local=0.5, os_mu_ortho=0.1, os_top_m=16, os_sinkhorn_eps=0.05,
        os_sinkhorn_iters=5, os_eta_sem=0.05, os_chunk_tokens=16,
        student_temp=1.0, os_teacher_temp=1.0,
        expert_rkl_coef=0.3, expert_rkl_schedule="linear", expert_temp=1.0, total_iters=10,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_freeze_base_and_single_pass_equivalence():
    torch.manual_seed(0)
    for fam in ("gpt2", "qwen2"):
        for use_gc in (False, True):
            if fam == "gpt2":
                student = tiny_gpt2(4)
                teacher = tiny_gpt2(4).eval()
                targets = "attn.c_attn,attn.c_proj,mlp.c_fc,mlp.c_proj"
            else:
                student = tiny_qwen2(4, vocab_size=96)
                teacher = tiny_qwen2(4, vocab_size=128).eval()
                targets = "self_attn.q_proj,self_attn.k_proj,self_attn.v_proj,self_attn.o_proj,mlp.gate_proj,mlp.up_proj,mlp.down_proj"

            if use_gc:
                student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

            bl.attach_block_experts(
                student, num_experts=3, rank=4, alpha=8.0, dropout=0.0,
                layers="half", targets=targets, freeze_base=True,
            )
            assert bl.is_base_frozen(student), f"{fam} base must be frozen"
            assert student.os_block_config["layers"] == [2, 3]
            assert student.os_block_config["freeze_base"] is True

            # Verify lora_delta_rms matches explicit dense Frobenius RMS
            rms_fast = bl.lora_delta_rms(student).item()
            sq, n_el = 0.0, 0
            scale = student.os_block_router.scale
            for _, mod in bl.lora_modules(student):
                for k in range(3):
                    d = scale * (mod.os_lora_B[k].float() @ mod.os_lora_A[k].float())
                    sq += (d ** 2).sum().item()
                    n_el += d.numel()
            rms_exact = math.sqrt(sq / n_el)
            assert abs(rms_fast - rms_exact) < 1e-6, f"rms mismatch: {rms_fast} vs {rms_exact}"

            ids = torch.randint(0, 96, (2, 10))
            mask = torch.ones_like(ids)
            labels = ids.clone()
            labels[:, :3] = -100
            args = _make_args()

            loss = bls.os_block_train_loss(args, student, teacher, {"input_ids": ids, "attention_mask": mask}, {"label": labels})
            loss.backward()

            # Zero grads on all base params, non-zero grads on LoRA params
            for name, p in student.named_parameters():
                if "os_lora_" in name:
                    assert p.requires_grad and p.grad is not None and p.grad.abs().sum().item() > 0, f"missing grad on {name}"
                else:
                    assert not p.requires_grad and p.grad is None, f"base param {name} got grad!"

            metrics = bls.last_block_metrics()
            for k in ("l_global", "l_local", "r_ortho", "entropy_gain", "mean_tv",
                      "student_entropy", "teacher_entropy", "logit_std_student", "logit_std_teacher", "lora_delta_rms"):
                assert k in metrics and math.isfinite(metrics[k]), f"missing/non-finite metric {k}"

            # Check exact equivalence between single-pass frozen hidden_loc and functional_call detach_base
            grads_fast = {n: p.grad.detach().clone() for n, p in student.named_parameters() if "os_lora_" in n}
            student.zero_grad()
            # Force functional_call path by temporarily calling _expert_hidden(..., detach_base=True)
            with torch.no_grad():
                t_logits = teacher(input_ids=ids, attention_mask=mask, use_cache=False).logits
            h1 = bls._expert_hidden(student, {"input_ids": ids, "attention_mask": mask}, 3, detach_base=False)
            h2 = bls._expert_hidden(student, {"input_ids": ids, "attention_mask": mask}, 3, detach_base=True)
            assert (h1 - h2).abs().max().item() < 1e-6
            m = labels != -100
            he = h1[:, m].transpose(0, 1)
            hl = h2[:, m].transpose(0, 1)
            te = t_logits[m]
            g_s, l_s, _, _ = bls.block_token_losses(he, hl, te, student.lm_head.weight, 1.0, 1.0, 16, 0.05, 5, 0.05)
            denom = he.size(0)
            loss_ref = g_s / denom + 0.5 * l_s / (denom * 3) + 0.1 * bl.ortho_penalty(student)
            loss_ref.backward()
            for n, p in student.named_parameters():
                if "os_lora_" in n:
                    diff = (p.grad - grads_fast[n]).abs().max().item()
                    assert diff < 1e-5, f"{fam} gc={use_gc} grad mismatch on {n}: {diff}"

    print("[PASS] freeze_base + single-pass equivalence + diagnostics (gpt2 & qwen2, gc=False/True)")


def test_phase2_diagnostics():
    torch.manual_seed(1)
    args = _make_args()
    logits = torch.randn(2, 8, 96, requires_grad=True)
    t_logits = torch.randn(2, 8, 128)
    e_logits = torch.randn(2, 8, 96)
    labels = torch.randint(0, 96, (2, 8))
    labels[:, :2] = -100
    loss = bls.fkl_rkl_expert_loss(args, logits, t_logits, e_logits, {"label": labels}, global_step=3)
    loss.backward()
    m = bls.last_block_metrics()
    for k in ("fkl_teacher", "rkl_expert", "rkl_teacher", "beta", "student_entropy",
              "teacher_entropy", "logit_std_student", "logit_std_teacher", "logit_std_expert"):
        assert k in m and math.isfinite(m[k]), f"missing p2 metric {k}"
    print("[PASS] phase-2 diagnostics")


def test_bridge_merge_and_diagnostics():
    torch.manual_seed(2)
    model = tiny_qwen2(4, vocab_size=96)
    targets = "self_attn.q_proj,self_attn.o_proj,mlp.gate_proj,mlp.down_proj"
    bl.attach_block_experts(model, num_experts=3, rank=4, alpha=8.0, dropout=0.0, layers="half", targets=targets, freeze_base=True)
    with tempfile.TemporaryDirectory() as tmp:
        bl.save_sidecar(model, tmp)
        state = bl.load_sidecar(tmp)
    names = list(state["modules"].keys())
    vecs = bl.task_vectors(state)
    m_avg = flat_avg(vecs, names)
    m_ties, tstats = flat_ties(vecs, names, density=0.5, lam=0.7)
    diag = compute_bridge_diagnostics(model, vecs, m_avg, m_ties, names, tstats)
    assert len(diag["expert_norms"]) == 3
    assert len(diag["pairwise_cosine_global"]) == 3
    assert "attn" in diag["per_projection_group"] and "mlp" in diag["per_projection_group"]
    assert "2" in diag["per_layer"] and "3" in diag["per_layer"]
    assert 0.0 <= diag["ties_stats"]["sign_conflict_fraction_before_trim"] <= 1.0
    print("[PASS] bridge merge & diagnostics")


def test_code_analysis_and_oracle():
    assert classify_error(True, "") == "passed"
    assert classify_error(False, "timeout (5.0s)") == "timeout"
    assert classify_error(False, "SyntaxError: invalid syntax") == "syntax_error"
    assert classify_error(False, "AssertionError") == "assertion_error"
    assert classify_error(False, "NameError: name 'x' is not defined") == "name_type_value_error"

    with tempfile.TemporaryDirectory() as tmp:
        def _write_res(name, passed_ids):
            p = os.path.join(tmp, f"{name}.jsonl")
            with open(p, "w") as f:
                for i in range(4):
                    f.write(json.dumps({"task_id": f"T/{i}", "passed": i in passed_ids}) + "\n")
            return p

        e0_he = _write_res("e0_he", {0, 1})
        e1_he = _write_res("e1_he", {1, 2})
        e0_mb = _write_res("e0_mb", {0})
        e1_mb = _write_res("e1_mb", {1, 2})

        entries = [
            {"label": "Base Student", "humaneval": {"pass@1": 25.0}, "mbpp_full": {"pass@1": 25.0}, "mbpp_sanitized": {"pass@1": 25.0}},
            {"label": "Phase-1 Expert 0", "humaneval": {"pass@1": 50.0, "results_path": e0_he}, "mbpp_full": {"pass@1": 25.0, "results_path": e0_mb}, "mbpp_sanitized": {"pass@1": 25.0, "results_path": e0_mb}},
            {"label": "Phase-1 Expert 1", "humaneval": {"pass@1": 50.0, "results_path": e1_he}, "mbpp_full": {"pass@1": 50.0, "results_path": e1_mb}, "mbpp_sanitized": {"pass@1": 50.0, "results_path": e1_mb}},
            {"label": "Phase-1 Merged (Avg)", "humaneval": {"pass@1": 50.0}, "mbpp_full": {"pass@1": 50.0}, "mbpp_sanitized": {"pass@1": 50.0}},
            {"label": "Phase-1 Merged (TIES)", "humaneval": {"pass@1": 75.0}, "mbpp_full": {"pass@1": 50.0}, "mbpp_sanitized": {"pass@1": 50.0}},
            {"label": "Phase-2 Final", "humaneval": {"pass@1": 75.0}, "mbpp_full": {"pass@1": 75.0}, "mbpp_sanitized": {"pass@1": 75.0}},
        ]
        analysis = compute_method_analysis(entries)
        assert analysis["expert_oracle"]["humaneval"]["union_passed"] == 3
        assert analysis["expert_oracle"]["humaneval"]["union_pass@1"] == 75.0
        assert analysis["expert_oracle"]["humaneval"]["pairwise_exclusive_solved"] == [[0, 1], [1, 0]]
        assert analysis["gain_breakdown"]["delta_ties_vs_avg_merge"] == 12.5
        assert analysis["gain_breakdown"]["delta_phase2_refine_vs_ties"] == 12.5
        assert analysis["gain_breakdown"]["delta_total_final_vs_base"] == 50.0
    print("[PASS] code analysis, error taxonomy, and expert oracle")


def test_parse_result_non_digit_and_digit():
    with tempfile.TemporaryDirectory() as tmp:
        metrics = ["dolly-512", "self_inst-512", "vicuna-512", "sinst_11_-512", "uinst_11_-512"]
        # Case 1: non-digit tag like run/cache/expert0 -> run_cache_expert0
        for m in metrics:
            for s in (10, 20, 30, 40, 50):
                d = os.path.join(tmp, m, "run_cache_expert0", str(s))
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, "log.txt"), "w") as f:
                    f.write("test | {'rougeL': 25.5}\n")
        subprocess.run(
            [sys.executable, os.path.join(ROOT, "parse_result.py"), "--model", "gpt2", "--method", "run/cache/expert0", "--eval-dir", tmp],
            check=True, stdout=subprocess.DEVNULL,
        )
        assert os.path.isfile(os.path.join(tmp, "_summary", "run_cache_expert0.txt"))

        # Case 2: digit step tag like run/phase2/7000 -> run_phase2/7000
        for m in metrics:
            for s in (10, 20, 30, 40, 50):
                d = os.path.join(tmp, m, "run_phase2", "7000", str(s))
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, "log.txt"), "w") as f:
                    f.write("test | {'rougeL': 28.0}\n")
        subprocess.run(
            [sys.executable, os.path.join(ROOT, "parse_result.py"), "--model", "gpt2", "--method", "run/phase2/7000", "--eval-dir", tmp],
            check=True, stdout=subprocess.DEVNULL,
        )
        assert os.path.isfile(os.path.join(tmp, "_summary", "run_phase2#7000.txt"))
    print("[PASS] parse_result digit & non-digit tags")


def test_warmup_cosine_schedule_math():
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)
    total_steps, warmup_steps, lr_min = 100, 10, 1e-6
    min_ratio = lr_min / 1e-4

    def _lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = min(1.0, max(0.0, float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    lrs = []
    for _ in range(total_steps):
        lrs.append(sched.get_last_lr()[0])
        opt.step()
        sched.step()
    assert abs(lrs[0] - 1e-5) < 1e-9, lrs[0]
    assert abs(lrs[9] - 1e-4) < 1e-9, lrs[9]
    assert lrs[50] < lrs[10] and lrs[-1] >= lr_min
    print("[PASS] warmup cosine scheduler")


if __name__ == "__main__":
    test_resolve_layers()
    test_freeze_base_and_single_pass_equivalence()
    test_phase2_diagnostics()
    test_bridge_merge_and_diagnostics()
    test_code_analysis_and_oracle()
    test_parse_result_non_digit_and_digit()
    test_warmup_cosine_schedule_math()
    print("ALL OS-VDKL v2 TESTS PASSED")
