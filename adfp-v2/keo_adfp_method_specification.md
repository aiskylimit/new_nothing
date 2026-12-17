# KEO-ADFP: Key-Equivariant Operator for Anti-Distillation Fingerprinting

**KEO-ADFP** (*Key-Equivariant Operator for Anti-Distillation Fingerprinting*) là phương pháp nhúng dấu vân tay chống chắt lọc (antidistillation) trực tiếp vào phân phối sinh của mô hình Teacher mà **không cần chạy mô hình Proxy lúc suy luận, không duy trì KV cache phụ, không cần hook `hidden state`**, và hỗ trợ **đổi khóa bí mật zero-shot** cùng **điều chỉnh cường độ liên tục** chỉ từ một checkpoint duy nhất.

---

## 1. Đặt bài toán & Cơ sở toán học

Xét mô hình Teacher gốc $T_0$ sinh phản hồi $y = (y_1, \dots, y_T)$ cho câu lệnh $x$. Một đối thủ thu thập cặp $(x, y)$ do Teacher sinh ra để chắt lọc (distill) mô hình Student $q_\phi$ (thường qua LoRA hoặc Full Fine-Tuning) theo hàm mất mát cross-entropy trên chuỗi phản hồi.

Tại mỗi bước giải mã $t$, với cửa sổ ngữ cảnh $w$ token liền trước $x_{t-w:t}$ và khóa bí mật $k$, hàm băm xác định tập token xanh $S_t = H(x_{t-w:t}, k) \subset \mathcal{V}$ có tỷ lệ kỳ vọng $\gamma \in (0, 1)$ (giữ nguyên chuẩn kiểm định Algorithm 2 của ADFP). Gọi xác suất sinh token xanh của Student là:

$$L_t(\phi) = \sum_{i \in S_t} q_{t,i}(\phi)$$

Mục tiêu của phương pháp là tìm nhiễu logit $\Delta_t$ biến phân phối Teacher gốc $p_t = \operatorname{softmax}(\tilde{z}_t)$ thành $\tilde{p}_t = \operatorname{softmax}(\tilde{z}_t + \Delta_t)$ sao cho **tối đa hóa mức tăng xác suất xanh $\delta L_t$ trên Student sau chắt lọc**, trong khi ràng buộc độ lệch phân phối $\operatorname{KL}(\tilde{p}_t \,\|\, p_t) \le \tau$ để bảo toàn độ chính xác và độ trôi chảy của Teacher.

Xét bước cập nhật tham số cục bộ của Student khi học theo phân phối $\tilde{p}_t$ thay vì $p_t$: độ dời tham số tương đối là $\delta\phi \propto \sum_{v \in \mathcal{V}} (\tilde{p}_{t,v} - p_{t,v}) \nabla_\phi \log q_{t,v}(\phi)$. Khai triển Taylor bậc nhất cho độ tăng xác suất xanh của Student cho ta xấp xỉ **empirical Neural Tangent Kernel (eNTK)**:

$$\delta L_t(\phi) \approx \langle \nabla_\phi L_t(\phi),\; \delta\phi \rangle \;\propto\; \sum_{v \in \mathcal{V}} (\tilde{p}_{t,v} - p_{t,v}) \underbrace{\left\langle \nabla_\phi \log q_{t,v}(\phi),\; \nabla_\phi L_t(\phi) \right\rangle}_{\Delta_{t,v}^{\text{exact}}(\phi)}$$

Khác với ADFP (chỉ dùng công thức proxy tuyến tính tĩnh ở không gian logit và buộc phải chạy song song một LLM proxy trong lúc decode), **KEO-ADFP** tính chính xác tín hiệu tương tác không gian tham số $\Delta_t^{\text{exact}}$ trên nhiều mốc quỹ đạo LoRA ở pha ngoại tuyến, rồi nén toàn bộ ánh xạ đó vào một **toán tử đẳng biến siêu nhẹ $f_\psi$ (~40K–74K tham số)** chỉ tiêu thụ Top-$k$ logit của Teacher lúc suy luận.

---

## 2. Tín hiệu giám sát eNTK LoRA theo Quỹ đạo (Offline Trajectory-Bank Supervision)

Để toán tử học được cơ chế lan truyền dấu vân tay bền vững qua suốt quá trình huấn luyện Student (không chỉ ở trạng thái khởi tạo nơi ma trận LoRA $B = 0$), KEO-ADFP xây dựng nhãn giám sát ngoại tuyến theo 3 bước:

### 2.1. Tập vị trí On-Policy phân tầng theo Entropy
* **Rollout từ chính Teacher:** Cho Base Teacher $T_0$ tự sinh chuỗi phản hồi từ tập prompt đa miền (ví dụ `Math_Cot` và `Logic` trong `UltraInteract_sft`), tuyệt đối không dùng đáp án gold để tránh lệch phân phối (off-manifold).
* **Lấy mẫu phân tầng theo entropy:** Chỉ xét các vị trí thuộc phần phản hồi thỏa $t \ge \max(\text{prompt\_len}, w)$. Do đa số vị trí trong bài toán suy luận có entropy rất thấp (nơi $p_t$ gần như one-hot), vị trí được chia thành 3 bin (`low < 0.5`, `mid [0.5, 1.5)`, `high >= 1.5`) và lấy mẫu phân tầng có giới hạn số vị trí/chuỗi để tập trung ngân sách tính toán vào các điểm rẽ nhánh (`mid`/`high`).
* **Khóa độc lập theo từng vị trí:** Mỗi vị trí chọn ra $t$ được gán một khóa bí mật `secret_key` 64-bit riêng biệt (tách hoàn toàn miền khóa giữa `train` và `val`), giúp toán tử thấy độ đa dạng mặt nạ tối đa.

### 2.2. Tính chính xác $\Delta_{t,\mathcal{K}}^{\text{exact}}$ trên Trajectory LoRA Bank
Đặt $\mathcal{K}_t \subset \mathcal{V}$ là tập Top-$k$ ứng viên có logit cao nhất của Teacher tại vị trí $t$ (lưu cache ở $k_{\text{cache}} = 128$, cắt dùng $k \in \{50, 64, 128\}$). Dùng một họ mô hình Proxy cùng tokenizer với Teacher (ví dụ `Qwen2.5-3B`) kèm **Trajectory LoRA Bank** gồm $M$ mốc trọng số dọc quỹ đạo chắt lọc $\mathcal{B} = \{\phi^{(1)}, \dots, \phi^{(M)}\}$ (cụ thể $\phi^{\text{init}}$ và $\phi^{\text{e1}}$).

Tại mỗi vị trí $t$ (đưa vào đầy đủ tiền tố $x_{<t}$ để bảo toàn ngữ cảnh và tránh nhiễu chéo giữa các vị trí trong cùng câu) và mỗi mốc $\phi^{(j)} \in \mathcal{B}$:
1. Chạy 1 lượt `backward()` tính vector gradient mục tiêu $g_L^{(j)} = \nabla_\phi L_t(\phi^{(j)})$ trên đúng tập xanh $S_t = H(x_{t-w:t}, k)$.
2. Dùng sai phân hữu hạn có hướng (Finite-Difference / JVP) dọc theo $g_L^{(j)}$ với bước nhỏ $\epsilon$ để thu chính xác $k$ phần tử tương ứng với $\mathcal{K}_t$:

$$\Delta_{t,\mathcal{K}}^{\text{exact}}(\phi^{(j)}) \approx \frac{\log q_{t,\mathcal{K}}(\phi^{(j)} + \epsilon \hat{g}_L^{(j)}) - \log q_{t,\mathcal{K}}(\phi^{(j)})}{\epsilon}\,\|g_L^{(j)}\|_2$$

### 2.3. Chuẩn hóa toàn cục & Gộp quỹ đạo
Nhằm giữ nguyên tương quan cường độ tín hiệu giữa các vị trí entropy thấp và cao (tuyệt đối **không chuẩn hóa per-token**):
1. Trên tập train, cắt ngoại lệ theo chuẩn $L_2$ của từng vector $\Delta_{t,\mathcal{K}}^{\text{exact}}(\phi^{(j)})$ tại phân vị thứ 99 (`p99`).
2. Tính độ lệch chuẩn toàn cục $\sigma_j = \operatorname{std}(\Delta_{\text{train}}^{(j)})$ cho từng mốc $j$, rồi gộp thành mục tiêu duy nhất:

$$\bar{\Delta}_{t,\mathcal{K}}^{\text{exact}} = \frac{1}{M}\sum_{j=1}^{M} \frac{1}{\sigma_j}\,\Delta_{t,\mathcal{K}}^{\text{exact}}(\phi^{(j)})$$

---

## 3. Trích xuất Hình học đầu ra thuần Logits (0 Hook Hidden State)

Động lực hình học của sự lan truyền tín hiệu giữa hai token $u, v \in \mathcal{K}_t$ phụ thuộc vào góc giữa các hàng tương ứng trong ma trận đầu ra của Teacher và phần chiếu của chúng lên trạng thái ẩn hiện tại. KEO-ADFP khôi phục chính xác hình học này **chỉ từ Top-$k$ logit** mà không cần đọc `hidden state` khi giải mã.

Gọi $W \in \mathbb{R}^{V \times d}$ (và bias $b \in \mathbb{R}^V$ nếu có) là trọng số `lm_head`, $\gamma \in \mathbb{R}^d$ là hệ số tỉ lệ của lớp `RMSNorm` cuối cùng của Teacher. Định nghĩa ma trận đầu ra hiệu dụng:

$$\tilde{W} = W \operatorname{diag}(\gamma), \qquad \tilde{w}_v = w_v \odot \gamma, \qquad \hat{\tilde{w}}_v = \frac{\tilde{w}_v}{\|\tilde{w}_v\|_2}$$

Vì `RMSNorm` biến trạng thái ẩn trước chuẩn hóa $x_t \in \mathbb{R}^d$ thành $h_t = \sqrt{d}\,\operatorname{diag}(\gamma)\,\hat{x}_t$ (với $\hat{x}_t = x_t / \|x_t\|_2$, sai số do hằng số ổn định $\varepsilon_{\text{rms}}$ nhỏ hơn $10^{-3}$ ở `bf16`), logit thô thỏa mãn:

$$\tilde{z}_{t,v} = w_v^\top h_t + b_v = \sqrt{d}\,\tilde{w}_v^\top \hat{x}_t + b_v$$

Từ đó, độ tương đồng cosine giữa mỗi ứng viên $v \in \mathcal{K}_t$ và trạng thái ẩn $\hat{x}_t$ được suy ra **chính xác chỉ từ logit**:

$$a_{t,v} = \hat{\tilde{w}}_v^\top \hat{x}_t = \frac{\tilde{z}_{t,v} - b_v}{\sqrt{d}\,\|\tilde{w}_v\|_2}$$

Gọi $\hat{\tilde{W}}_{\mathcal{K}} \in \mathbb{R}^{k \times d}$ là tập $k$ hàng đã chuẩn hóa tương ứng với $\mathcal{K}_t$. Ta tính tức thì hai ma trận tương tác cặp kích thước $k \times k$ (tốn $<0.05\text{ ms}$ trên GPU, không cần cache):
1. **Ma trận Gram đầu ra toàn phần:**

$$C_t = \hat{\tilde{W}}_{\mathcal{K}} \hat{\tilde{W}}_{\mathcal{K}}^\top \in \mathbb{R}^{k \times k}$$

2. **Ma trận Gram trực giao với ngữ cảnh hiện tại:** Đặt $\hat{\tilde{w}}_v^\perp = \hat{\tilde{w}}_v - a_{t,v}\hat{x}_t$ là thành phần của vector token vuông góc với $\hat{x}_t$. Tích vô hướng trong không gian con trực giao bằng chính xác:

$$(C_t^\perp)_{u,v} = (\hat{\tilde{w}}_u^\perp)^\top (\hat{\tilde{w}}_v^\perp) = (C_t)_{u,v} - a_{t,u} a_{t,v} \implies C_t^\perp = C_t - a_t a_t^\top$$

Cặp $(C_t, C_t^\perp)$ cho phép toán tử phân biệt rõ hai token có liên kết tĩnh trong `lm_head` với liên kết ngữ nghĩa còn lại sau khi tách hướng ngữ cảnh hiện hành $\hat{x}_t$.

---

## 4. Kiến trúc Toán tử Đẳng biến Khóa $f_\psi$ (Geometry-Aware Set Attention)

Toán tử $f_\psi$ là một mạng chú ý trên tập hợp (*Set Attention*) không trạng thái, nhận đúng tập $k$ ứng viên $\mathcal{K}_t$ và sinh ra vector dịch logit $\Delta_{t,\mathcal{K}} \in \mathbb{R}^k$.

### 4.1. Biểu diễn đầu vào theo nút ($U_t \in \mathbb{R}^{k \times 4}$)
Với phân phối cắt cụt $p_t = \operatorname{softmax}(\tilde{z}_{t,\mathcal{K}})$, $\ell_{t,v} = \operatorname{clamp}(\log p_{t,v}, -15, 0)$, và nhãn xanh/đỏ đối xứng $\tilde{m}_{t,v} = 2\mathbb{I}[v \in S_t] - 1 \in \{-1, +1\}$, mỗi ứng viên $v \in \mathcal{K}_t$ có vector đặc trưng 4 chiều:

$$u_{t,v} = \left[\, p_{t,v},\;\; \frac{\ell_{t,v}}{10},\;\; \tilde{m}_{t,v},\;\; a_{t,v} \,\right]$$

### 4.2. Kiến trúc mạng (~40K–74K tham số)
* **Bộ mã hóa nút (`MLP_enc`):** Ánh xạ từng nút độc lập $H^{(0)} = \operatorname{MLP}_{\text{enc}}(U_t) \in \mathbb{R}^{k \times d_m}$ với cấu trúc `Linear(4, 64) -> SiLU -> Linear(64, 64)` ($d_m = 64$).
* **$L = 2$ khối Pre-LN Geometry-Aware Set Attention ($H_{\text{attn}} = 4$ đầu, $d_h = 16$):**
  Tại mỗi đầu chú ý $h \in \{1, \dots, 4\}$, ma trận điểm chú ý tích hợp trực tiếp hai ma trận hình học $C_t, C_t^\perp$ và trọng số xác suất Teacher:

  $$\operatorname{AttnLogits}_h(i, j) = \frac{q_{h,i}^\top k_{h,j}}{\sqrt{d_h}} + \beta_h^{(1)} (C_t)_{i,j} + \beta_h^{(2)} (C_t^\perp)_{i,j} + \gamma_h \ell_{t,j}$$

  trong đó $\beta_h^{(1)}, \beta_h^{(2)}, \gamma_h$ là các tham số vô hướng học được (khởi tạo $\beta^{(1)} = 0.5, \beta^{(2)} = 0.5, \gamma = 0.1$). Không sử dụng mã hóa vị trí (positional encoding). Mỗi khối đi kèm kết nối dư Pre-LN (và tùy chọn nhánh FFN `64 -> 128 -> 64` trong bảng ablation).
* **Bộ giải mã biên độ bị chặn (`MLP_dec`, Zero-Init):**
  `Linear(64, 32) -> SiLU -> Linear(32, 1)` với **khởi tạo bằng 0** ($W_{\text{out}} = 0, b_{\text{out}} = 0$) ở lớp tuyến tính cuối, cho ra nhiễu logit bị chặn biên:

  $$\Delta_{t,\mathcal{K}} = \Delta_{\max} \tanh\!\left(\operatorname{MLP}_{\text{dec}}(H^{(L)})\right)$$

  *(mặc định $\Delta_{\max} \in [3.0, 5.0]$).*

### 4.3. Hai tính chất cấu trúc quan trọng
1. **Đẳng biến hoán vị tuyệt đối (Permutation Equivariance) $\Rightarrow$ Zero-Shot Key Agility:** Với mọi phép hoán vị $\pi$ trên tập $k$ ứng viên:

   $$f_\psi(\pi U_t,\; \pi C_t \pi^\top,\; \pi C_t^\perp \pi^\top) = \pi\, f_\psi(U_t, C_t, C_t^\perp)$$

   Vì danh tính token chỉ đi vào qua đặc trưng tương đối $(p_t, a_t, C_t, C_t^\perp)$ và cờ màu $\tilde{m}_t$, toán tử học được **quy luật lan truyền tổng quát** thay vì học thuộc một tập xanh cố định. Khi đổi sang bất kỳ khóa bí mật $k_{\text{new}}$ nào lúc triển khai, $f_\psi$ hoạt động tức thì không cần huấn luyện lại.
2. **An toàn khởi tạo (Zero-Init Identity):** Tại bước huấn luyện 0, $\Delta_{t,\mathcal{K}} \equiv \mathbf{0} \implies \tilde{p}_t = p_t$ và $\operatorname{KL}(\tilde{p}_t \| p_t) = 0$, giúp quá trình tối ưu luôn xuất phát từ vùng khả thi mượt mà.

*(Biến thể ablation mở rộng `+ h_t`: có thể nén $\hat{h}_t$ qua bottleneck hẹp `Linear(d, r)` hoặc PCA cố định thành vector ngữ cảnh $c_t \in \mathbb{R}^r$ để điều biến hệ số $\beta_h^{(1)}(c_t), \beta_h^{(2)}(c_t)$ và FiLM lên $H^{(0)}$ mà vẫn giữ nguyên tính đẳng biến hoán vị; nhánh này chỉ giữ nếu chứng minh thắng bản lõi trên cả in-domain và cross-domain zero-shot.)*

---

## 5. Huấn luyện Tập trung Quyết định theo Primal-Dual (Decision-Focused Offline Training)

Thay vì huấn luyện $f_\psi$ bằng hồi quy MSE lên $\bar{\Delta}_t^{\text{exact}}$ (vốn đánh đồng sai số ở các token xác suất $p_{t,v} \approx 0$ với các token chủ đạo và không kiểm soát trực tiếp độ lệch phân phối), KEO-ADFP tối ưu trực tiếp **đường biên Pareto giữa hiệu quả chắt lọc bậc nhất và Reverse KL**:

$$\tilde{p}_t = \operatorname{softmax}\!\left(\tilde{z}_{t,\mathcal{K}} + \Delta_\psi\right)$$

$$\mathcal{L}_{\text{learn}}(\psi) = -\mathbb{E}_t\!\left[\sum_{v \in \mathcal{K}_t} (\tilde{p}_{t,v} - p_{t,v})\,\bar{\Delta}_{t,v}^{\text{exact}}\right], \qquad \mathcal{L}_{\text{kl}}(\psi) = \mathbb{E}_t\!\left[\sum_{v \in \mathcal{K}_t} \tilde{p}_{t,v} \log\frac{\tilde{p}_{t,v}}{p_{t,v}}\right]$$

* **Tác dụng của Reverse KL $\operatorname{KL}(\tilde{p}_t \| p_t)$:** Do tính chất *mode-seeking*, Reverse KL phạt rất nặng việc đẩy khối lượng xác suất sang các token có $p_{t,v} \approx 0$, bảo vệ độ trôi chảy của Teacher ngay cả khi kéo cường độ nhúng lên cao mà không cần thêm hàm phạt phụ trợ phức tạp.
* **Cơ chế Primal-Dual tự động khóa ngân sách $\tau$:** Tối ưu hàm Lagrangian tổng hợp trong đúng 1 backward pass:

  $$\mathcal{L}(\psi) = \mathcal{L}_{\text{learn}}(\psi) + \beta\,\mathcal{L}_{\text{kl}}(\psi)$$

  sau mỗi bước cập nhật `AdamW` cho $\psi$, nhân tử đối ngẫu $\beta$ được cập nhật theo giá trị trung bình trượt $\mathcal{L}_{\text{kl}}^{\text{ema}}$ để giữ đúng ngân sách KL mục tiêu $\tau$ (ví dụ $\tau \in \{0.05, 0.10, 0.20\}$):

  $$\beta \leftarrow \operatorname{clip}\!\left(\beta + \eta_\beta\big(\mathcal{L}_{\text{kl}}^{\text{ema}} - \tau\big),\; \beta_{\min},\; \beta_{\max}\right)$$

* **Quy trình nạp dữ liệu tối giản & chính xác từng bit:** Trên đĩa chỉ lưu 4 thành phần gọn (~9.4 MB cho 10k vị trí ở $k=128$): `rollouts.jsonl.gz`, `meta` (gồm `sample_id, pos_t, domain_id, secret_key`), `topk_ids` (ánh xạ `uint16` cục bộ), và `delta_exact` (lượng tử hóa đối xứng `int16` theo hàng). Đầu phiên train, Teacher forward đúng 1 lượt (`bf16`, `sdpa`/`eager`, không dùng FlashAttention) và dùng **`torch.gather`** theo `topk_ids` để thu `topk_logits` (khóa chặt khớp 1–1 với `delta_exact`, triệt tiêu hoàn toàn lỗi tráo hạng token ở `bf16`), trích $\hat{\tilde{W}}, \|\tilde{w}_v\|_2$, rồi giải phóng hoàn toàn Teacher 7B khỏi VRAM trước khi chạy toàn bộ các epoch train và sweep ablation trong vài chục giây.

---

## 6. Suy luận Không Proxy & Kiểm định (Hook-Free Inference & Verification)

### 6.1. `KEOADFPProcessor` tại thời điểm giải mã
Toàn bộ pha nhúng được đóng gói thành một `LogitsProcessor` chuẩn (chỉ nhận `input_ids` và `scores`, không sửa kiến trúc mô hình Teacher). Với một khóa bí mật $k$ bất kỳ và thanh trượt cường độ liên tục $\delta \in [0, 1]$, tại mỗi bước sinh token $t$:
1. Lấy Top-$k$ ứng viên: $\tilde{z}_{t,\mathcal{K}}, \mathcal{K}_t = \operatorname{topk}(\text{scores}_t, k)$ (mặc định $k = 64$).
2. Băm song song trên GPU mặt nạ xanh $m_{t,\mathcal{K}} = \mathbb{I}[\mathcal{K}_t \in H(x_{t-w:t}, k)]$ khớp từng bit với hàm kiểm định.
3. Tra cứu $\hat{\tilde{W}}_{\mathcal{K}}, \|\tilde{w}_{\mathcal{K}}\|_2$, tính $a_t, C_t, C_t^\perp$, và chạy $\Delta_{t,\mathcal{K}} = f_\psi(U_t, C_t, C_t^\perp)$.
4. Áp dụng **Top-$k$ Fluency Guard** và thanh trượt cường độ $\delta$:

$$\tilde{z}'_{t,v} = \begin{cases} \tilde{z}_{t,v} + \delta\,\Delta_{t,v}, & v \in \mathcal{K}_t \\ -\infty, & v \notin \mathcal{K}_t \end{cases}$$

5. Lấy mẫu token $y_t \sim \operatorname{softmax}(\tilde{z}'_t)$ như bình thường.

### 6.2. Kiểm định dấu vân tay trên Student nghi vấn
Giữ nguyên hoàn toàn giao thức kiểm định **Algorithm 2 (GTP)** của ADFP để đảm bảo tính tương thích và kiểm soát tỷ lệ báo động giả (FPR) chặt chẽ: cho mô hình nghi vấn sinh $n$ token trên tập kiểm định, đo tỷ lệ token rơi vào tập xanh $g_{\text{obs}}$ theo đúng hàm băm $H(x_{t-w:t}, k)$, và tính $p$-value một phía theo bất đẳng thức Hoeffding:

$$p = \exp\!\left(-2n\,\max(0, g_{\text{obs}} - \gamma)^2\right)$$

---

## 7. Tổng hợp đặc tính so với ADFP gốc

| Tiêu chí | ADFP gốc | KEO-ADFP (Đề xuất) |
| :--- | :--- | :--- |
| **Mô hình phụ lúc suy luận** | Bắt buộc chạy song song 1 Proxy LLM + KV cache phụ | **0 Proxy LLM, 0 KV cache phụ** (chỉ 1 toán tử ~40K–74K tham số) |
| **Mức độ can thiệp Teacher** | Cần chạy 2 mô hình đồng bộ tokenizer | **Thuần `LogitsProcessor`** (0 hook hidden state, chỉ cần `lm_head` + `RMSNorm` tĩnh) |
| **Tín hiệu giám sát** | Proxy tuyến tính tĩnh ở không gian logit (tại 1 mốc) | **eNTK LoRA chính xác** gộp trên **Trajectory Bank (`init` + `e1`)** |
| **Kiểm soát độ trôi chảy** | Điều chỉnh hệ số $\lambda$ thủ công, dễ lệch phân phối ở đuôi | **Decision-Focused Primal-Dual trên Reverse KL** + Top-$k$ Fluency Guard |
| **Xoay khóa & Điều chỉnh độ mạnh** | Đổi khóa trực tiếp, phải tìm lại $\lambda$ theo miền | **Zero-Shot Key Agility** (nhờ đẳng biến hoán vị) + thanh trượt $\delta \in [0,1]$ từ 1 checkpoint |