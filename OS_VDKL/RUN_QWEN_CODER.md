# OS-VDKL Qwen2.5-Coder (7B → 1.5B, WASD Table 8) — Offline Runbook

Reuses the existing `/mnt/local/uvenvs/os-vdkl` environment (no new env job needed!).
100% offline, zero API cost: HumanEval and MBPP `pass@1` are executed locally in isolated Python subprocesses.

## Job 1: environment (skip if `/mnt/local/uvenvs/os-vdkl` is already built)

```text
#i os-vdkl.txt
#os-vdkl
#v1
```

## Job 2: download Qwen2.5-Coder models and datasets (once)

Replace the header of `commands.sh` with the full contents of [`OS_VDKL/download_qwen_coder.txt`](download_qwen_coder.txt) (starts with `#d`).
Downloads into `/mnt/local/aiskylimit_new_nothing/os_vdkl_qwen_coder/`:
- `models/`: `Qwen/Qwen2.5-Coder-7B-Instruct`, `Qwen/Qwen2.5-Coder-1.5B-Instruct`
- `data/`: `nickrosh/Evol-Instruct-Code-80k-v1` (WizardCoder), `openai/openai_humaneval`, `google-research-datasets/mbpp`

## Job 3: run end-to-end (resubmit until `ALL DONE`)

```text
#1 +120
#os-vdkl-qwen
#v1
```

In `commands.sh`, uncomment only:

```bash
cd ./OS_VDKL
bash ./project_commands_qwen_coder.sh
```

Stages (all resumable):
0. Verify offline assets + deterministically split WizardCoder into `train.jsonl` (~79k) and `valid.jsonl` (1,000).
1. **Phase 1**: train `K=3` block LoRA experts on `last4` MLP (`gate_proj, up_proj, down_proj`), 1 epoch, batch size 32, lr `5e-5`, max length `1024`.
2. **Merge + cache**: fold experts + TIES merge into plain `Qwen2ForCausalLM` checkpoints (`bf16`).
3. **Validation + selection**: compute NLL on held-out WizardCoder valid split (zero test leakage) and pick the best Phase-2 RKL expert.
4. **Phase 2**: distill plain `Qwen2.5-Coder-1.5B-Instruct` with `FKL(teacher) + beta * RKL(expert)` (1 epoch) and save best checkpoint locally.
5. **Evaluation + report**: generate greedy completions and run unit tests (`pass@1`) on HumanEval (164), MBPP full (500), and MBPP sanitized (257) for both Base Student and OS-VDKL, then write the comparison table vs WASD Table 8.

## Job 4: fetch results & logs (or saved model)

Fetch lightweight results, tables, and logs:

```text
#2 -f-/mnt/local/aiskylimit_new_nothing/OS_VDKL/results_qwen_coder/ +a
#os-vdkl-qwen
#v1
```

Fetch the saved best distilled `Qwen2.5-Coder-1.5B` model checkpoint:

```text
#2 -f-/mnt/local/aiskylimit_new_nothing/os_vdkl_qwen_coder/saved_models/qwen25_coder_k3_r16_last4/best/ +a
#os-vdkl-qwen
#v1
```
