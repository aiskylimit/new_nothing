# OS-VDKL on the new_nothing server (offline)

All jobs are submitted by editing the header (first 3 lines) of the root `commands.sh`,
matching the workflow of the other projects in this repository. During runs the server is
strictly offline: no outbound network calls, no Hugging Face Hub uploads, no W&B, no telemetry.
Only local models, evaluation results, and logs are saved.

## Job 1: install environment (once)

```text
#i os_vdkl.txt
#os_vdkl
#v1
```

This builds `/mnt/local/uvenvs/os-vdkl` from the root `os_vdkl.txt` (Python 3.11, matching `OS_VDKL/requirements.txt`).

## Job 2: download models and datasets (once)

Replace the header of `commands.sh` with the full contents of [`OS_VDKL/download.txt`](download.txt) (starts with `#d`).
It downloads into `/mnt/local/aiskylimit_new_nothing/os_vdkl/`:
- `models/`: `MiniLLM/teacher-gpt2-1.5B`, `MiniLLM/init-gpt2-120M`, `openai-community/gpt2`
- `processed_data/`: `MiniLLM/dolly-processed`, `MiniLLM/openwebtext-processed`
- `data/`: `MiniLLM/dolly`, `MiniLLM/self-inst`, `MiniLLM/Vicuna`, `MiniLLM/sinst`, `MiniLLM/uinst`

## Job 3: run end-to-end (resubmit until it prints `ALL DONE`)

```text
#1 +120
#os_vdkl
#v1
```

In the body of `commands.sh`, keep only this block uncommented:

```bash
cd ./OS_VDKL
bash ./project_commands.sh
```

What one run does end-to-end:
1. Verify all pre-downloaded offline models and datasets (`tools/os_block_prepare.py`).
2. **Phase 1**: train `K=3` block LoRA experts on GPT-2 Base (`5` epochs, resumable per epoch).
3. **Merge + cache**: fold each expert + TIES-merge into plain GPT-2 checkpoints (`tools/os_block_merge.py`).
4. **Validation + selection**: evaluate candidates on Dolly valid and pick the best Phase-2 RKL expert (`tools/os_block_select.py`).
5. **Phase 2**: distill plain GPT-2 student with `FKL(teacher) + beta * RKL(expert)` (`20` epochs, resumable per epoch) and save the best checkpoint locally.
6. **Evaluation**: evaluate the best Phase-2 checkpoint on all 5 benchmarks (Dolly, Self-Instruct, Vicuna, S-NI, UnNI) × 5 seeds (`10, 20, 30, 40, 50`, resumable per benchmark/seed).
7. **Report**: write `report.md`, `report.json`, `model_info.json`, and sync all logs & results into `OS_VDKL/results/`.

If a job times out (`exit 143`), resubmit Job 3 (flip `#v1`/`#v2`): completed stages, finished epochs, and finished evaluation seeds are automatically resumed.

## Job 4: fetch results and logs (or saved model)

Fetch lightweight results, tables, and logs:

```text
#2 -f-/mnt/local/aiskylimit_new_nothing/OS_VDKL/results/ +a
#os_vdkl
#v1
```

Fetch the saved best distilled GPT-2 model checkpoint (stored under `/mnt/local/aiskylimit_new_nothing/os_vdkl/`):

```text
#2 -f-/mnt/local/aiskylimit_new_nothing/os_vdkl/saved_models/B_k3_r16_last4/best/ +a
#os_vdkl
#v1
```

## Outputs

- **Small results & logs** (`OS_VDKL/results/`):
  - `logs/job_*.log`: full job console logs
  - `B_k3_r16_last4/logs/`: per-stage logs (`0_verify.log` .. `6_report.log`)
  - `B_k3_r16_last4/report.md`, `report.json`: comparison table vs WASD
  - `B_k3_r16_last4/model_info.json`: exact local paths of all saved checkpoints
  - `B_k3_r16_last4/{phase1,cache,phase2}/`: training logs, `val_scores.json`, `manifest.json`, `selection.json`, `time_estimate.json`
  - `gpt2/eval_main/_summary/*.txt`: 5-benchmark × 5-seed mean/std ROUGE-L summary
- **Saved models & checkpoints** (`/mnt/local/aiskylimit_new_nothing/os_vdkl/`):
  - `saved_models/B_k3_r16_last4/best/`: best Phase-2 distilled GPT-2 checkpoint (`pytorch_model.bin`, `config.json`, tokenizer)
  - `results/gpt2/train/0.1B_1.5B#os_block/B_k3_r16_last4/{phase1,cache,phase2}/`: full epoch checkpoints, merged experts, and resume states

## Settings

Edit the defaults near the top of `OS_VDKL/project_commands.sh`:
- `GPU_IDS`: GPU(s) to use (default `0`; e.g., `6` or `2,3`)
- `PROTOCOL`: `B` (WASD Table 3 main setting, default) or `A` (WASD Table 2, no LM loss / no SGO)
- `RUN_NAME`, `BATCH`, `GRAD_ACC`, `LR`, `P1_EPOCHS`, `P2_EPOCHS`, `MIN_FREE_MB`
