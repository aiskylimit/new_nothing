# Research Context: KEO-ADFP (ICML Target)

> **Mục đích tài liệu:** Cung cấp đầy đủ bối cảnh, cơ sở lý thuyết, kết quả chẩn đoán thực nghiệm (Finite-Difference) đã đạt được, thiết kế phương pháp đề xuất và các bước kiểm chứng tiếp theo cho cuộc thảo luận mới.

## 1. Bối cảnh & 2 Bài báo nền tảng

### 1.1. ADFP — Antidistillation Fingerprinting (Xu et al., ICML 2026)

* **Cơ chế:** Dùng một proxy LLM độc lập $\theta_p$ (ví dụ `Qwen2.5-3B` chạy song song teacher `7B`) ở mỗi bước decode để lấy phân phối $q(\cdot \mid x_{1:l}; \theta_p)$ và tính nhiễu logit dấu vân tay:
  $$
  \Delta_t^{\text{ADS}} = q_t \cdot (\mathbb{I}[t \in S] - L), \qquad L = \sum_{i \in S} q_i
  $$
  với green list $S = H(x_{-w:}, k)$ phụ thuộc $w$ token cuối và khóa bí mật $k$.
* **Điểm mạnh:** Phát hiện distillation bằng kiểm định giả thuyết $GTP(\mathcal{X}, \theta_s, k)$ với chặn trên FPR chặt $p = \exp(-2n(g_{\text{obs}} - \gamma)^2)$ (Lemma 3.1 & Theorem 3.1).
* **3 Điểm yếu cốt lõi:**
  1. **Chi phí inference cao:** Phải chạy thêm 1 proxy LLM + 1 KV cache thứ hai ở mỗi bước sinh token (~3.5× thời gian, ~2× peak VRAM).
  2. **Giả định đẳng hướng bị gãy trong LoRA:** Proposition 4.1 chứng minh $K = JJ^\top \propto I$ dưới giả định *chỉ lớp linear cuối `lm_head` được huấn luyện*, ngược hoàn toàn với thiết lập distill thực tế bằng LoRA (đóng băng `lm_head`, chỉ cập nhật backbone).
  3. **Suy thoái fluency ở $\lambda$ lớn:** Sinh lặp ký tự vô nghĩa (ví dụ `+0+0+0...`, `,},},}...`) do không kiểm soát đuôi phân phối.

### 1.2. CALA — Conflict-Aware Logit Adapters (Dao et al., NeurIPS 2026)

* **Mô hình mối đe dọa & "Anti-Distillation Hacking":**
  * Kẻ tấn công có quyền truy cập hộp đen (*black-box*) vào teacher $T_\Theta$, thu thập cặp `(câu hỏi, chuỗi suy luận)` để huấn luyện student $S_\phi$ bằng cross-entropy chuẩn $\mathcal{L}_{\text{CE}}(\phi) = -\frac{1}{N}\sum_{t=1}^N \log p_\phi(x_{t+1} \mid x_{\le t})$.
  * Tác giả chỉ ra 2 nút cổ chai của ADS: (1) chi phí chạy proxy online cao, và (2) hiện tượng **Anti-Distillation Hacking** — ở mức phòng thủ mạnh, ADS giữ đáp án cuối đúng nhưng làm hỏng nặng chuỗi suy luận trung gian (trộn tiếng Trung giữa câu hỏi tiếng Anh, chèn token rác, lặp cơ học hàng trăm lần). Do đó phải đo song song **Teacher Accuracy** và **Fluency**.
* **Kiến trúc Residual Logit Adapter:**
  * Đóng băng hoàn toàn backbone và `LM Head` ($W_{\text{lm}}$) của teacher; chỉ huấn luyện duy nhất adapter $A_\theta$ dạng bottleneck (`Down_prj (Linear + SiLU)` $\to$ `Linear + SiLU` $\to$ `Up_prj (LM Head)`):
    $$
    z_t = \tilde{z}_t + A_\theta(h_t), \qquad \tilde{z}_t = W_{\text{lm}} h_t, \qquad q_t = \text{softmax}(z_t)
    $$
* **Ba thành phần hàm mục tiêu trên miền hỗ trợ Top-$k$ ($k = 50$):**
  * *Mỏ neo tầng cuối ($\mathcal{L}_{\text{base}}$):* Giữ chất lượng tác vụ trên tập top-$k$ của teacher $\mathcal{K}_t^T$:
    $$
    \mathcal{L}_{\text{base}} = \frac{1}{N}\sum_t \text{KL}\!\left(\Pi_{\mathcal{K}_t^T}(\tilde{z}_t) \,\|\, \Pi_{\mathcal{K}_t^T}(z_t)\right)
    $$
  * *Mỏ neo tầng trung gian ($\mathcal{L}_{\text{mid}}$):* Chiếu hidden state tầng giữa cố định $h_t^{(m)}$ qua `LM Head` đóng băng ($\tilde{z}_t^{(m)} = W_{\text{lm}} h_t^{(m)}$) để giữ độ mượt ngôn ngữ bằng phân kỳ JS đối xứng trên $\mathcal{K}_t^m$:
    $$
    \mathcal{L}_{\text{mid}} = \frac{1}{N}\sum_t \text{JS}\!\left(\Pi_{\mathcal{K}_t^m}(z_t),\; \Pi_{\mathcal{K}_t^m}(\tilde{z}_t^{(m)})\right), \qquad \mathcal{L}_{\text{util}} = \mathcal{L}_{\text{base}} + \mathcal{L}_{\text{mid}}
    $$
  * *Mục tiêu chống chắt lọc dẫn hướng bởi Proxy ($\mathcal{L}_{\text{anti}}$):* Proxy $S_\phi$ chỉ xuất hiện lúc train, thực hiện 1 bước gradient ascent ảo không ghi đè (*virtual, non-committed ascent step*) $\phi^+ = \phi + \rho \frac{\nabla_\phi \mathcal{L}_{\text{CE}}(\phi)}{\|\nabla_\phi \mathcal{L}_{\text{CE}}(\phi)\|_2}$ để tạo logit đích $u_t^+ = S_{\phi^+}(x_{\le t})$ (stop-gradient), rồi kéo $z_t$ về $u_t^+$ trên $\mathcal{K}_t^S$ có trọng số entropy $w_t^S = \text{Entropy}(\text{softmax}(u_t^+))/\log |\mathcal{V}|$:
    $$
    \mathcal{L}_{\text{anti}} = \frac{\sum_t w_t^S \,\text{KL}\!\left(\Pi_{\mathcal{K}_t^S}(u_t^+) \,\|\, \Pi_{\mathcal{K}_t^S}(z_t)\right)}{\sum_t w_t^S}
    $$
* **Tối ưu Conflict-Aware (Theorem 1) & Kiểm soát suy luận:**
  * Giải bài toán chiếu $d^* = \arg\min_d \frac{1}{2}\|d - g_u\|_2^2$ với ràng buộc $\langle g_a, d \rangle \ge \kappa \|g_a\|_2^2$ cho nghiệm đóng:
    $$
    \nabla_\theta \mathcal{L} = \nabla_\theta \mathcal{L}_{\text{util}} + \lambda \nabla_\theta \mathcal{L}_{\text{anti}}, \qquad \lambda = \max\!\left(0,\; \kappa - \frac{\langle \nabla_\theta \mathcal{L}_{\text{util}}, \nabla_\theta \mathcal{L}_{\text{anti}} \rangle}{\|\nabla_\theta \mathcal{L}_{\text{anti}}\|_2^2 + \epsilon}\right)
    $$
  * Lúc inference, bỏ hoàn toàn proxy và điều chỉnh cường độ liên tục bằng $\delta \in [0, 1]$: $z_t^{(\delta)} = \tilde{z}_t + \delta A_\theta(h_t)$ (kết hợp top-$k$ sampling $k = 50$).
* **Thiết lập & Kết quả thực nghiệm chính của CALA:**
  * *Mô hình & Train:* Frozen teacher `DeepSeek-R1-Distill-Qwen-7B`, training proxy `Qwen2.5-1.5B`, downstream student chính `Llama-3.2-3B` (cùng transfer sang `Gemma-2-2B-IT`, `Qwen2.5-3B`). Train trên 6.800 mẫu `MetaMathQA` (5 epochs, bs 8, AdamW $\text{lr} = 3\times 10^{-4}$, $\rho = 10^{-3}$, $\kappa = 0.5$, $k = 50$). Student distill bằng LoRA ($r=128, \alpha=128$, 3 epochs).
  * *Chi phí suy luận (1× H100, bs 64, len 1024):* Base teacher (`25.8 s/batch`, `828.5 tok/s`, peak `20.07 GB`) vs. ADS (`89.2 s`, `465.1 tok/s`, peak `39.28 GB`) vs. CALA (`31.5 s`, `708.3 tok/s`, peak `20.24 GB`).
  * *Hiệu quả & Fluency:* Trên GSM8K (3 seeds), CALA giảm student acc thấp hơn ADS 3.1–4.5 điểm ở P1–P3 đồng thời giữ Fluency (`GPT-4o mini` judge) cao hơn hẳn (`87.5%` vs. `64.5%` ở P3; `79.3%` vs. `36.6%` ở P4). Ablation xác nhận bỏ *virtual ascent* tăng student acc từ `34.2% → 41.0%`, bỏ *conflict-aware* lên `42.0%`, bỏ $\mathcal{L}_{\text{mid}} + \text{top-}k$ đẩy student lên `47.9%` và hạ fluency từ `85.6% → 57.3%`.
* **Hạn chế của CALA & Điểm nối sang KEO-ADFP:**
  1. *Không truy vết được (No Attribution):* Chỉ cản trở distill chứ không cài được dấu vân tay có $p$-value.
  2. *Vẫn tốn ~22% latency:* Do `Up_prj` chiếu lại ra toàn bộ từ điển $|\mathcal{V}|$.
  3. *Phụ thuộc khớp tokenizer với proxy:* Proxy huấn luyện phải cùng họ tokenizer với teacher.
  4. *Bất lực với hàm băm động:* Adapter tĩnh $A_\theta(h_t)$ không thể tổng quát hóa sang tập xanh giả ngẫu nhiên $H(x_{-w:}, k)$ trên $w$-gram mới hoặc khóa bí mật $k$ mới $\implies$ động lực trực tiếp chuyển sang **toán tử đẳng biến có điều kiện theo khóa trên Top-$k$** của KEO-ADFP.

---

## 2. Phương pháp đề xuất: KEO-ADFP

*(Key-Conditioned Equivariant Operators for Fast, LoRA-Aware Antidistillation Fingerprinting)*

### 3 Đóng góp cốt lõi cho ICML

#### Contribution 1 — Chẩn đoán lý thuyết & thực nghiệm về giới hạn của ADFP trong chế độ LoRA

1. **Định lý sụp đổ biến phân (Variational Collapse):** Nếu huấn luyện mạng nhiễu $\Delta_t$ chỉ để tối ưu xác suất token xanh $\sum_{v \in S_t} \tilde{p}_{t,v}$ dưới ràng buộc phạt KL (Forward hoặc Reverse KL) giữ sát phân phối teacher $p_t$ mà **không có tín hiệu động lực student**, nghiệm tối ưu giải tích luôn sụp đổ về đẩy đều kiểu Red-and-Green-List.
2. **Cấu trúc phi đẳng hướng của eNTK trong LoRA:** Khi đóng băng `lm_head` $W$ và chỉ cập nhật backbone bằng LoRA ($z = W h(\theta_{\text{LoRA}})$):
   $$
   K_{\text{LoRA}} = J J^\top = W \underbrace{(J_h J_h^\top)}_{\Sigma_h(x)} W^\top
   $$
   * Khi $\Sigma_h(x) = \bar{\sigma}^2 I_d + E(x)$, ước lượng tuyến tính tối ưu có dạng co rút (shrinkage) $(1-\alpha) I + \alpha \hat{W}\hat{W}^\top$ với $\alpha \in (0, 1)$ để cân bằng bias–variance trước nhiễu không đẳng hướng $E(x)$.

#### Contribution 2 — Toán tử nhiễu đẳng biến có điều kiện theo khóa trên Top-$k$ ($f_\psi$)

* **Miền hoạt động:** Chỉ chạy trên tập $k$ ứng viên xác suất cao nhất của teacher $\mathcal{K}_t^T$ ($k = 64$, vừa làm Fluency Guard chặn rò rỉ token rác, vừa cắt ~2.000× FLOPs so với chiếu toàn từ điển).
* **Tính đẳng biến hoán vị (Zero-shot Key Agility):** $f_\psi(\pi U_t, \pi C_t \pi^\top) = \pi f_\psi(U_t, C_t)$ giúp đổi khóa bí mật $k$ tùy ý lúc inference mà không cần học hàm băm $H$.
* **Đặc trưng đầu vào cục bộ $u_{t,v}$ ($v \in \mathcal{K}_t^T$):**
  * *Phân phối teacher:* $p_{t,v}$, $\log p_{t,v}$, $\delta z_{t,v} = \tilde{z}_{t,v} - \max_j \tilde{z}_{t,j}$, entropy chuẩn hóa $\bar{H}_t = H(p_t)/\log k$.
  * *Độ sâu & độ mượt nội tại:* chiếu tầng giữa $h_t^{(m)}$ qua đúng $k$ hàng $W_{t,\mathcal{K}}$ của frozen `lm_head` để lấy $p_{t,v}^{(m)}$, $\log p_{t,v}^{(m)}$, $\log p_{t,v} - \log p_{t,v}^{(m)}$.
  * *Điều kiện khóa:* nhãn xanh/đỏ $m_{t,v} = \mathbb{I}[v \in S_t]$ (GPU hash trên đúng 64 ID) và tổng xác suất xanh cục bộ $L_t^T = \sum_{j \in \mathcal{K}_t^T} p_{t,j} m_{t,j}$.
  * *Ngữ cảnh nén (ablation-gated):* $c_t = W_c h_t \in \mathbb{R}^{32}$ (để nắm bắt $\Sigma_h(x)$ động; chỉ giữ nếu không gây overfit cross-domain).
* **Bias hình học:** $C_t = \hat{W}_{t,\mathcal{K}} \hat{W}_{t,\mathcal{K}}^\top \in \mathbb{R}^{k \times k}$ lấy từ `lm_head` đóng băng của teacher.
* **Thân mạng (Geometry-Aware Set Attention, ~150K params, ~0.3 MB `bf16`):**
  $$
  e_v = \text{MLP}_{\text{enc}}(u_{t,v}), \qquad A_{vj} = \text{softmax}_j\!\left(\frac{(W_Q e_v)^\top (W_K e_j)}{\sqrt{d_h}} + \beta_h\, C_{t,vj} + \gamma_h \log p_{t,j}\right)
  $$
  $$
  e_v' = \text{LayerNorm}\!\left(e_v + \sum_{j \in \mathcal{K}_t^T} A_{vj}(W_V e_j)\right), \qquad \Delta_{t,v} = \Delta_{\max} \cdot \tanh\!\left(\text{MLP}_{\text{dec}}(e_v')\right)
  $$
* **Khởi tạo & Suy luận:** Zero-init lớp cuối; lúc decode chỉ sample trên $\mathcal{K}_t^T$ với thanh trượt cường độ $\delta \in [0, 1]$: $z_{t,\mathcal{K}}^{(\delta)} = \tilde{z}_{t,\mathcal{K}} + \delta \Delta_{t,\mathcal{K}}$. **Chi phí inference:** 0 proxy LLM, 0 KV cache phụ, ~0.08% FLOPs của teacher 7B.
* **Detection:** Giữ nguyên 100% **Algorithm 2 của ADFP** (bảo toàn hoàn toàn Lemma 3.1 & Theorem 3.1).

#### Contribution 3 — Amortize hóa ngoại tuyến tín hiệu eNTK LoRA chính xác ($\Delta_t^{\text{exact}}$)

* Thay vì dùng công thức tĩnh $W W^\top r$ làm nhãn (vốn bị trần `+0.01` trên GSM8K), dùng trực tiếp $\Delta_{t,\mathcal{K}}^{\text{exact}} = \langle \nabla_{\phi} \log q_{t,\mathcal{K}}, \nabla_{\phi} L_t \rangle$ tính ngoại tuyến 1 lần bằng 1 backward + 1 JVP/FD (đã kiểm chứng `cos = 1.000000`, `rel_l2 ~ 2e-4 – 1.5e-3`) trên ngân hàng quỹ đạo LoRA $\mathcal{B} = \{\phi^{(1)}, \dots, \phi^{(M)}\}$ (ví dụ `init` + `e1`).
* **Hàm mất mát huấn luyện:**
  $$
  \mathcal{L}_{\text{learn}}(\psi) = -\mathbb{E}_{t, k_{\text{train}}}\!\left[\, \frac{1}{M}\sum_{j=1}^{M} \frac{1}{\sigma_j} \sum_{v \in \mathcal{K}_t^T} \left(\tilde{p}_{t,v}(\psi) - p_{t,v}\right) \Delta_{t,v}^{\text{exact}}(\phi^{(j)}) \,\right]
  $$
  *(với $\sigma_j$ là EMA std toàn cục, không chuẩn hóa per-token)*, kết hợp với $\mathcal{L}_{\text{util}}$ (KL trên $\mathcal{K}_t^T$ + JS với tầng giữa $\tilde{z}_t^{(m)}$) và cập nhật Conflict-Aware (hoặc Lagrangian cố định tùy ablation).

---

## 3. Số liệu chẩn đoán thực nghiệm đã có (`diagnostics/diagnose_lora_ntk.py`)

**Thiết lập:** `positions=128`, kiểm chứng FD (`eps` vs `2*eps`) đạt `cos = 1.000000`, `rel_l2 = 2.05e-4 – 1.55e-3`.

* Cấu trúc phi đẳng hướng: `cross_to_diag_ratio_norm` = **1.5680** (Llama GSM8K), **1.2919** (Qwen GSM8K), **1.1776** (Qwen OASST1); tỷ lệ đảo dấu `green_flipped_neg_rate` $\approx 44.8\text{–}46.2\%$, `red_flipped_pos_rate` $\approx 45.0\text{–}49.6\%$.

### Bảng tóm tắt `ParetoEff` (và Spearman / Top1 nổi bật)

| Surrogate | `llama_gsm8k_trained` | `qwen_gsm8k_init` | `qwen_gsm8k_trained` | `qwen_oasst1_trained` | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `adfp_orig` | 0.8811 | 0.9067 | 0.8925 | 0.8381 | Spearman rất thấp (`0.11–0.16`) |
| `lora_ww_norm_full` ($\alpha=1$) | 0.8868 | 0.9095 | 0.8946 | 0.8535 | Spearman nhảy lên `0.43–0.47`; Top1 hơi tụt trên GSM8K |
| `lora_ww_norm_topk_split` | 0.8873 | 0.9096 | 0.8951 | 0.8536 | **Luôn $\ge$ `full` trên cả 4/4 chế độ** |
| `lora_norm_split_a0.8` | **0.8913** | **0.9174** | **0.9020** | 0.8566 | **Hiệu ứng chữ U ngược trên cả 4/4 chế độ**; phục hồi & vượt Top1 |
| `lora_norm_split_noflip` | 0.8857 | 0.9080 | 0.9019 | 0.8555 | Nhảy mạnh ở `high(>=1.5)` trên Qwen-trained (`0.3100 → 0.3620`) |
| `lora_ww_rmsnorm_full` | n/a | 0.9050 | 0.8899 | **0.8616** | Thắng mạnh ở OASST1 `mid` (`0.7876 → 0.8362`) |
| `lora_ww_teacher_norm_full` | 0.8663 | 0.9088 | 0.8905 | 0.8560 | Dùng $\hat{W}_t$ của Teacher + $r$ của Proxy; giữ ~90% mức tăng Spearman (`0.40–0.44`) |

### Phân tích theo bin Entropy (điểm mấu chốt)

* Bin `mid(0.5–1.5)` tăng rất rõ với `lora_norm_split_a0.8`: Llama GSM8K `0.7494 → 0.7696` (+0.020), Qwen GSM8K init `0.8245 → 0.8588` (+0.034), Qwen GSM8K trained `0.8287 → 0.8724` (+0.044).
* Bin `high(>=1.5)` trên GSM8K vẫn kẹt rất thấp ở cả `adfp_orig` lẫn mọi công thức tĩnh (`0.3100–0.3257` trên Qwen-trained, `0.4553–0.5088` trên Qwen-init, `0.4978` trên Llama-trained) $\implies$ động lực trực tiếp để amortize hóa $\Delta_t^{\text{exact}}$ bằng $f_\psi$.

---

## 4. Ba Cổng Go/No-Go bắt buộc phải chạy tiếp theo

1. **Gate 1 — Bổ sung vào `diagnose_lora_ntk.py` (~15 phút):**
   * In số mẫu từng bin (`n_low`, `n_mid`, `n_high`) để xác minh bin `high(>=1.5)` trên GSM8K không bị nhiễu mẫu nhỏ.
   * Thêm baseline Zero-Cost **`self_proxy_teacher`** ($p_t^{(\tau)}$ với $\tau \in \{1.0, 1.5, 2.0\}$) và **`self_lora_teacher_a0.8`** (cả $p_t$ và $\hat{W}_t$ đều từ teacher — 0 proxy, 0 train).
   * Thêm **`lora_teacher_norm_split_a{0.4, 0.6, 0.8}`** để kiểm tra xem cắt top-$k$ + shrinkage có xóa mức tụt `0.8663` trên Llama hay không.
2. **Gate 2 — Cross-Family Oracle Check cho `Exact FD`:**
   * Đo tương quan của `Qwen_exact_FD` vs. `Qwen_adfp_orig` khi chấm trên ground-truth `Llama_exact_FD`.
   * *Tiêu chí:* Nếu `Qwen_exact_FD` tương quan kém hơn `Qwen_adfp_orig` trên Llama, chứng tỏ $\Sigma_h(x)$ quá đặc thù họ kiến trúc $\implies$ khi tạo cache offline cho $f_\psi$ bắt buộc trộn `Exact FD` từ $\ge 2$ họ proxy.
3. **Gate 3 — Kiểm tra Amortization Gap & Key-Agility của $f_\psi$:**
   * Cache ~5k vị trí $\Delta_t^{\text{exact}}$, train nhanh $f_\psi$, kiểm tra trên vị trí held-out và khóa bí mật hoàn toàn mới $k_{\text{test}}$.
   * *Tiêu chí Go cho ICML:* $f_\psi$ đạt `ParetoEff` ngang hoặc vượt `adfp_orig` (đặc biệt kéo mạnh bin `mid/high`), thắng rõ `self_proxy_teacher`, và duy trì tốt khi `Proxy ≠ Student`.

---

## 5. Quyết định thiết kế đã chốt (Tránh lỗi Kitchen-Sink cho ICML)

* **KHÔNG** đi theo hướng Model-Aware Zero-Bias Partitioning làm bài chính (dễ va chạm prior work *Semantic Balanced Green-red Lists* / *SSG* và không giải quyết chi phí inference).
* **KHÔNG** quảng cáo Conflict-Aware Update hay $\mathcal{L}_{\text{mid}}$ (của CALA) làm đóng góp mới; chỉ dùng như công cụ tối ưu/regularization tiêu chuẩn và ablation với Lagrangian cố định.
* **KHÔNG** đưa Soft-Minimax KL-DRO vào mô hình chính trừ khi ablation chứng minh vượt rõ trung bình đều trên Trajectory LoRA Bank.