# OS-VDKL v2: Unified Architecture, Training/Eval Hyperparameters & Analysis Protocol

Tài liệu này mô tả thiết kế tổng quát **OS-VDKL v2** dùng chung một codebase duy nhất cho mọi họ LLM (`GPT-2`, `Qwen2.5-Coder`, và dễ mở rộng cho `Llama` / `Gemma` / `DeepSeek-Coder`), cùng lý do chọn từng tham số training/eval, nguyên tắc đảm bảo **eval fairness** với các baseline (WASD / AMiD / DistiLLM-2), tối ưu tốc độ cho GPU **NVIDIA B200 (180 GB)**, và hệ thống log chẩn đoán để phân tích phương pháp.

---

## 1. Phân tích nguyên nhân bản v1 rớt điểm trên Qwen2.5-Coder

Trong lần chạy v1 (`qwen25_coder_k3_r16_last4`), `Qwen2.5-Coder-1.5B-Instruct` giảm mạnh sau distill (`HumanEval: 68.29% → 53.05%`, `MBPP-sanitized: 64.20% → 43.97%`) do 5 nguyên nhân cộng hưởng:

1. **Phase 1 chưa freeze backbone**: v1 để `requires_grad=True` trên toàn bộ weights của student ở Phase 1, nên cả Phase 1 và Phase 2 đều chạy **full-parameter fine-tuning** thay vì chỉ train LoRA experts ở Phase 1.
2. **LR full-FT quá cao & thiếu warmup**: `CosineAnnealingLR` bỏ qua `--warmup-iters`, khiến full-FT chạy ngay ở `LR = 5e-5` từ step 1 trên instruction-tuned 1.5B (trong khi DistiLLM-2 / WASD Table 8 dùng `LR = 5e-5` cho **LoRA `r=16, alpha=128`** có `warmup_ratio=0.1`).
3. **`student_temp = 2` không phù hợp với KL/RKL trên code greedy eval**: Chia logits student cho 2 trong khi teacher ở `T = 1` ép student nhân đôi biên độ logits (`z_S ≈ 2 z_T`), gây shock gradient ở step đầu và làm sai calibration khi decode greedy `pass@1`. Kiểm tra repo gốc cho thấy **DistiLLM-2 và AMiD đều dùng `student_temp = 1.0`**; chỉ riêng CSD/WASD dùng `T = 2` như trick giảm over-diversity cho ROUGE-L sampling.
4. **Dữ liệu WizardCoder gốc dùng cột `output` của GPT-3.5 (2023)**: Trong WASD Table 8 / DistiLLM-2 (`jongwooko/distillm-2`), cả 4 baseline (`DistiLLM-2`, `CSD`, `AMiD`, `WASD`) đều **chỉ lấy prompt từ WizardCoder** và sinh câu trả lời từ chính Teacher (`Qwen2.5-Coder-7B-Instruct`).
5. **TIES merge `density = 0.2, lambda = 1.0` quá gắt & thiếu eval từng mốc**: Cắt bỏ 80% tọa độ LoRA delta làm mất tín hiệu khi chỉ gắn 4 layer MLP cuối, đồng thời chưa eval riêng `expert0..K-1` và `merged_ties` để tách biệt hiệu quả của Phase 1, Merge, và Phase 2.

---

## 2. Thiết kế tổng quát OS-VDKL v2 (1 codebase cho mọi họ model)

Pipeline thống nhất qua **`scripts/run_os_vdkl.sh`** + file cấu hình preset **`configs/presets/<preset>.env`**:

```text
[Stage 0] Verify offline assets (+ Optional offline Teacher Response Gen cho Qwen2.5-Coder)
    │
[Stage 1] Phase 1 — Frozen-Backbone Multi-Layer LoRA Experts (--os-freeze-base)
    │     Backbone W_0 đóng băng 100%; chỉ train K LoRA experts (A_k, B_k)
    │     trên nửa sau layers (Attention + MLP) với:
    │       L_P1 = L_global(p_T || Q_bar) + λ_local * L_local(Sinkhorn) + μ_ortho * R_ortho
    │     (Tối ưu: bỏ qua pass functional_call thứ 2 khi base frozen → nhanh ~2x, nhẹ VRAM)
    │
[Stage 2] Bridge — Fold Experts & Merge (os_block_merge.py)
    │     • expert_0 .. expert_{K-1} : W_0 + s * ΔW_k (khớp chính xác ~1e-5 vs routed)
    │     • merged_avg               : W_0 + (1/K) Σ ΔW_k (mốc đối chứng naive average)
    │     • merged_ties              : W_0 + λ_ties * TIES(ΔW_0..ΔW_{K-1}, density)
    │     • Ghi bridge_diagnostics.json (norm, pairwise cosine, sign conflict)
    │
[Stage 3] Candidate Validation & Selection (os_block_select.py)
    │     Validate tất cả candidates trên dev split → chọn best expert làm frozen RKL target p_E
    │     và chọn merged_ties làm khởi tạo (student_init) cho Phase 2
    │
[Stage 4] Phase 2 — Full-Parameter Refinement từ Merged Init
    │     Unfreeze toàn bộ model, khởi tạo từ W_init = merged_ties, train full-param với:
    │       L_P2 = FKL(p_T || q_S) + β(t) * RKL(q_S || p_E)  (+ λ_lm * L_PT nếu Protocol B)
    │     Linear warmup + Cosine decay, LR_P2 thấp hơn nhiều so với LR_P1
    │
[Stage 5] Fair Multi-Candidate Evaluation (B200 high-batch)
    │     Eval ĐỒNG THỜI trên cùng giao thức công bằng:
    │       Base Student | Expert 0..K-1 | Merged Avg | Merged TIES | Phase 2 Final
    │
[Stage 6] Unified Report & Deep Analysis Logs
          Xuất report.md, report.json, analysis_metrics.json để phân tích từng thành phần.
```

### Quy chuẩn hạ tầng & Offline Safety
- **100% Offline**: `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, không upload HF/W&B, không telemetry.
- **Không đụng port**: Mọi lệnh distributed dùng `torchrun --standalone --nproc_per_node "${GPUS}"` (không hardcode `--master_port`).
- **Resumable toàn diện**: Mọi stage (Teacher gen, Phase 1 per epoch, Merge, Val, Phase 2 per epoch, Eval per benchmark/seed/task_id) đều tự tiếp tục khi chạy lại.

---

## 3. Phân tích & Đề xuất Tham số Chi tiết

### 3.1. Bảng so sánh tham số đề xuất (2 presets chính)

| Nhóm | Tham số | `gpt2_0.1b` (Protocol B — WASD Table 3) | `qwen25_coder_1.5b` (WASD Table 8) | Lý do thiết kế |
|---|---|---|---|---|
| **Model** | Teacher → Student | `GPT-2 XL (1.5B)` → `init-gpt2-120M` | `Qwen2.5-Coder-7B-Inst` → `1.5B-Inst` | Theo đúng WASD Table 3 & Table 8 |
| **Data** | Dataset | Dolly-15k + OpenWebText (LM loss) | WizardCoder prompts + **Offline Teacher-7B responses** (`USE_TEACHER_GEN=1`) | Khớp 100% pipeline DistiLLM-2 / WASD Table 8 (bỏ output GPT-3.5 yếu) |
| **Phase 1** | Freeze backbone | **`--os-freeze-base` (True)** | **`--os-freeze-base` (True)** | Bảo toàn tri thức gốc `W_0`, ép `K` experts học các không gian con trực giao sạch sẽ |
| | Epochs (`P1_EPOCHS`) | **`5`** (giữ nguyên như cũ) | **`1`** (giữ nguyên như cũ) | Giữ đúng tổng epoch quen thuộc |
| | Số experts (`K`) | `3` | `3` | Cân bằng giữa diversity và tốc độ (`K`-fold batch) |
| | Layers (`LAYERS`) | **`half`** (6/12 tầng cuối: `6..11`) | **`half`** (14/28 tầng cuối: `14..27`) | Nửa đầu giữ biểu diễn cú pháp/từ vựng chung; nửa sau chuyên biệt hóa ngữ nghĩa & lập luận |
| | Projections (`TARGETS`) | **`attn.c_attn,attn.c_proj,mlp.c_fc,mlp.c_proj`** | **`self_attn.q_proj,self_attn.k_proj,self_attn.v_proj,self_attn.o_proj,mlp.gate_proj,mlp.up_proj,mlp.down_proj`** | Bao phủ cả Attention (routing/syntax) lẫn MLP (knowledge), khớp thiết kế LoRA của DistiLLM-2 |
| | Rank / Alpha / Dropout | `r=16, alpha=32` (`scale=2.0`), `drop=0.05` | `r=16, alpha=64` (`scale=4.0`), `drop=0.05` | Scale `alpha/r` đủ mạnh cho LoRA-only (v1 chỉ `alpha/r=1` nên LoRA cập nhật quá yếu khi freeze) |
| | Learning Rate (`LR_P1`) | **`3e-4`** | **`1e-4`** | LoRA-only cần LR cao hơn full-FT 3–5× (Qwen 1.5B nhạy hơn GPT-2 nên đặt `1e-4`) |
| | Warmup (`WARMUP_RATIO_P1`) | `0.05` (cosine) | `0.10` (cosine) | Ổn định gradient ở các step đầu (khớp DistiLLM-2 `warmup_ratio=0.1`) |
| | Loss gates Phase 1 | `λ_local=0.5`, `μ_ortho=0.1`, `top_m=64`, `ε=0.05`, `η_sem=0.05` | `λ_local=0.3`, `μ_ortho=0.05`, `top_m=64`, `ε=0.05`, `η_sem=0.05` | Giảm nhẹ `λ_local` & `μ_ortho` trên Qwen để không kéo lệch phân phối code đã instruct-tuned |
| **Bridge** | TIES `density` / `lambda` | **`density=0.5`**, **`lambda=0.8`** | **`density=0.5`**, **`lambda=0.7`** | `density=0.2` ở v1 cắt 80% tham số quá mạnh; `0.5` giữ lõi tín hiệu mà vẫn khử nhiễu dấu; `λ<1` tránh phóng đại norm sau cộng gộp `K=3` experts |
| | Export candidates | `expert0..2`, `merged_avg`, `merged_ties` | `expert0..2`, `merged_avg`, `merged_ties` | Có đầy đủ mốc đối chứng để tách biệt gain của Expert vs Avg vs TIES |
| **Phase 2** | Init (`P2_INIT`) | **`merged_ties`** (Full-param unfrozen) | **`merged_ties`** (Full-param unfrozen) | Khởi tạo từ điểm hội tụ đa chuyên gia rồi tinh chỉnh toàn tham số |
| | Epochs (`P2_EPOCHS`) | **`20`** (giữ nguyên như cũ) | **`1`** (giữ nguyên như cũ) | Giữ đúng tổng epoch |
| | Learning Rate (`LR_P2`) | **`5e-5`** | **`5e-6`** | Full-FT từ merged init chỉ cần tinh chỉnh mịn; `5e-6` trên Qwen-1.5B-Instruct chống catastrophic forgetting hiệu quả |
| | Warmup (`WARMUP_RATIO_P2`) | `0.05` (cosine) | `0.10` (cosine) | Chống shock gradient khi chuyển từ LoRA sang full-param |
| | RKL gate (`RKL_BETA`) | `0.5` (`linear` decay → 0) | **`0.3`** (`linear` decay → 0) | Neo distribution về best Phase-1 expert ở đầu Phase 2, rồi nhả dần cho FKL(teacher) tinh chỉnh |
| | `student_temp` / `expert_temp` | **`1.0`** / `1.0` | **`1.0`** / `1.0` | **Fair & ổn định**: khớp DistiLLM-2 & AMiD (không dùng trick `T=2`) |
| **Batch** | Train effective batch | `32` (`2 GPU × 16 × acc 1`) | `32` (`2 GPU × 4 × acc 4`, P1; `2 × 4 × acc 4`, P2) | Đúng chuẩn batch 32 của WASD Table 3 & Table 8; B200 180GB dư sức micro-batch 4 |
| **Eval** | Validation batch (`EVAL_BS`) | **`64`** (P1: `64`, P2: `64`) | **`32`** (P1: `16`, P2: `32`) | Khớp WASD/AMiD (`64` cho GPT-2), tăng tốc 4× trên B200 |
| | Final Test Eval batch | **`128`** (5 datasets × 5 seeds) | **`128`** (HumanEval + MBPP) | Tận dụng B200 180GB, nhanh gấp 6–8× mà giữ nguyên độ fair |

### 3.2. Giải thích các "cổng" (gates) quan trọng ở Phase 1 & Phase 2

1. **Cổng chọn tầng & module ở Phase 1 (`LAYERS`, `TARGETS`)**:
   - **Tại sao `half` thay vì `last4` hay `all`?**
     - `last4` trên Qwen 28 tầng chỉ chạm 14% chiều sâu mạng → khi đóng băng backbone, capacity LoRA hơi hẹp để hấp thu kiến thức từ 7B.
     - `all` chạm cả các tầng đầu (vốn encode token/syntax cơ bản) → dễ làm xáo trộn biểu diễn chuẩn và tốn gấp 2× thời gian hook/merge.
     - **`half`** (6/12 tầng ở GPT-2, 14/28 tầng ở Qwen2.5-1.5B) + **Attention & MLP** tạo sự cân bằng tối ưu giữa khả năng chuyên biệt hóa (capacity) và bảo toàn nền tảng ngôn ngữ.
2. **Cổng cân bằng đa chuyên gia Phase 1 (`λ_local`, `μ_ortho`, `ε_sinkhorn`)**:
   - `L_global` kéo hỗn hợp `Q_bar = (1/K) Σ q_k` phủ toàn phân phối Teacher (mode-covering).
   - `λ_local * L_local` dùng Sinkhorn OT trên top-`M=64` tokens để chia phân phối Teacher cho từng expert (mode-seeking có kiểm soát).
   - `μ_ortho * R_ortho` ép các ma trận `B_k` trực giao → ngăn mode collapse (mọi expert học giống hệt nhau).
3. **Cổng chuyển pha Bridge (`TIES density`, `TIES lambda`, `RKL_POOL`)**:
   - `density=0.5`: giữ 50% tham số biên độ lớn nhất của mỗi expert trước khi bầu dấu (elect sign) và lấy trung bình rời rạc.
   - `lambda=0.7–0.8`: hệ số giảm chấn nhẹ khi gộp 3 expert, đảm bảo `merged_ties` nằm đúng vùng loss thấp làm init tốt cho Phase 2.
   - `RKL_POOL=experts`: chọn expert tốt nhất trên validation làm frozen anchor `p_E` cho Phase 2.
4. **Cổng cân bằng Phase 2 (`RKL_BETA`, `RKL_SCHEDULE=linear`, `LR_P2`)**:
   - Loss Phase 2: `L = FKL(p_T || q_S) + β(t) * RKL(q_S || p_E)` với `β(t) = β_0 * (1 - t/T)`.
   - Ở giai đoạn đầu Phase 2, `RKL(q_S || p_E)` giữ student full-param không bị "trôi" quá xa khỏi không gian mode sắc nét đã tìm được ở Phase 1. Về cuối Phase 2, `β(t) → 0` để student hội tụ trơn về Teacher trên toàn bộ tham số.
   - `LR_P2` giảm mạnh (`5e-5` cho GPT-2; `5e-6` cho Qwen2.5-Coder-1.5B) là chốt chặn quyết định để full-FT **tinh chỉnh** chứ không **phá hủy** tri thức pretrain/merged init.

---

## 4. Giao thức Eval Fair & Tối ưu tốc độ trên B200

### 4.1. Đảm bảo Fairness tuyệt đối ở bước Eval
- **GPT-2 (WASD Table 3 / Protocol B)**:
  - Đúng 5 bộ test chuẩn MiniLLM/AMiD/WASD: `Dolly`, `Self-Inst`, `Vicuna`, `Super-NI`, `UnNI`.
  - Đúng 5 evaluation seeds: `10, 20, 30, 40, 50` (báo cáo `mean ± std`).
  - Đúng decoding hyperparameters: `--do-sample --temperature 1.0 --top-p 1.0 --top-k 0 --max-length 512 --max-prompt-length 256`.
  - **Không sửa metric, không filter sample, không thay đổi prompt template.**
- **Qwen2.5-Coder (WASD Table 8)**:
  - Đúng 2 benchmark chuẩn: `HumanEval` (164 bài) và `MBPP` (báo cáo cả `full 500` và `sanitized 257`).
  - **Greedy decoding (`do_sample=False`, `pass@1`)**, `max_new_tokens=512`, thực thi trong subprocess Python cô lập với timeout `5.0s`.
  - Tăng `batch_size` từ `16 → 128` với `left-padding` + `attention_mask` **không làm thay đổi tính công bằng** vì mỗi bài độc lập hoàn toàn và không dùng RNG (tương đương continuous batching vLLM trong DistiLLM-2).

### 4.2. Eval đầy đủ toàn bộ các mốc của phương pháp
Trong mỗi lần chạy, pipeline sẽ tự động đánh giá và in bảng so sánh chung cho tất cả các checkpoint:
1. `Base Student` (mô hình khởi tạo trước khi distill)
2. `Phase-1 Expert 0`, `Expert 1`, ..., `Expert K-1` (từng LoRA expert sau khi fold chính xác vào base weights)
3. `Phase-1 Merged (Avg)` (trung bình đều `1/K Σ ΔW_k` — ablation cho TIES)
4. `Phase-1 Merged (TIES)` (init thực tế đưa vào Phase 2)
5. `Phase-2 Final (Best)` (kết quả cuối cùng sau full-param refinement)

---

## 5. Hệ thống Log & Chỉ số Chẩn đoán để Phân tích Phương pháp

Mọi số liệu đều được lưu dạng JSON/JSONL có cấu trúc trong `RESULTS_ROOT/<run_name>/` để dễ vẽ biểu đồ & phân tích ablation cho paper:

### 5.1. Training Diagnostics (`phase1/train_metrics.jsonl`, `phase2/train_metrics.jsonl`)
Ghi mỗi `log_interval` bước tối ưu:
- Chung: `epoch`, `global_step`, `lr`, `loss`, `ds_loss`, `lm_loss`, `grad_norm`, `sgo_frac` (tỉ lệ batch dùng on-policy SGO), `step_time_sec`.
- Phase 1: `l_global`, `l_local`, `r_ortho`, `entropy_gain` (`H(Q_bar) - mean H(q_k)`), `mean_tv` (khoảng cách TV trung bình giữa các cặp expert), `student_entropy`, `teacher_entropy`, `logit_std_student`, `logit_std_teacher`, `lora_delta_rms`.
- Phase 2: `fkl_teacher`, `rkl_expert`, `beta`, `rkl_teacher` (chẩn đoán mode-seeking vs teacher), `student_entropy`, `teacher_entropy`, `logit_std_student`, `logit_std_teacher`, `logit_std_expert`.

### 5.2. Bridge & Merging Diagnostics (`cache/bridge_diagnostics.json`)
- `expert_norms`: Frobenius norm `||ΔW_k||_F` và tỉ lệ `||ΔW_k||_F / ||W_0||_F` (tổng thể, theo từng tầng, và theo từng loại projection `attn` vs `mlp`).
- `pairwise_cosine_global` & `pairwise_cosine_per_layer`: Ma trận cosine similarity `K × K` giữa `ΔW_i` và `ΔW_j` → đo trực tiếp mức độ trực giao / chuyên biệt hóa giữa các expert.
- `ties_stats`: `sign_conflict_before_trim`, `sign_conflict_after_trim`, `kept_fraction`, `norm_ties`, `norm_avg`, `cos_ties_vs_experts`, `cos_avg_vs_experts`.
- `max_logit_diff_vs_routed`: kiểm chứng độ chính xác phép fold LoRA (`< 1e-4` ở fp32).

### 5.3. Evaluation & Gain Breakdown (`analysis_metrics.json`, `report.md`)
- **Phân rã mức tăng điểm (Stage-by-stage Gain Breakdown)**:
  - `Δ_phase1_mean = Mean(Experts) - Base`
  - `Δ_phase1_best = Best(Experts) - Base`
  - `Δ_ties_vs_avg = Merged_TIES - Merged_Avg` (hiệu quả thực của TIES merge)
  - `Δ_merge_synergy = Merged_TIES - Mean(Experts)` (merge có mạnh hơn từng expert lẻ không?)
  - `Δ_phase2_refine = Phase2_Final - Merged_TIES` (giá trị cộng thêm của Phase 2 full-param)
  - `Δ_total = Phase2_Final - Base`
- **Riêng Qwen2.5-Coder (Code Generation Diagnostics)**:
  - **Expert Oracle (Union pass@1)**: % bài toán mà *ít nhất 1 trong K experts* giải đúng → đo trực tiếp trần chuyên biệt hóa (complementarity) của các expert!
  - **Pairwise Complementarity Matrix**: số bài mà `expert_i` giải đúng nhưng `expert_j` sai.
  - **Error Taxonomy**: phân loại lỗi chi tiết (`passed`, `assertion_error`, `syntax_error`, `name_type_error`, `runtime_other`, `timeout`) + độ dài sinh trung bình (`avg_chars`, `avg_lines`).
