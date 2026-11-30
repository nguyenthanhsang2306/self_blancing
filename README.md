# 🤖 Nhánh **SAC v2.3** — Xe 2 Bánh Tự Cân Bằng (STM32L476RG)

> Nhánh này chỉ chứa cấu hình, notebook Colab, checkpoint, C header và mô hình ONNX riêng của thuật toán **SAC**.
> Nhánh so sánh tổng hợp đa thuật toán (`PPO vs SAC vs A2C vs Cascade PID`) nằm tại **`p1-balance-robot`**.

---

## 1. Cấu hình Phần cứng & Mô phỏng CAD v2.3 (`configs/real_6v_cad_v2_sac.yaml`)

* **Thông số CAD (`Khung_Frame.step`):** $M = 0.350\text{ kg}$, $l = 0.0329\text{ m}$, $J = 0.00070\text{ kg}\cdot\text{m}^2$, bánh xe $r = 0.022\text{ m}$ ($D = 44\text{ mm}$), Encoder $1400\text{ CPR}$ (`50 Hz`, lọc $N = 16$).
* **Động cơ GA12-N20 @ `6.0V` (`09:29`):** Phản lực mô-men 2 bánh (`-F_motor * r`), Stribeck mượt (`145/135 -> 105/95`), `back_emf = 18.0 V/(m/s)`, **`deadband = 125`**, **`deadband_ramp = 80`**, `gyro_lpf_alpha = 0.55`, trễ điện cơ `12 ms`, rơ hộp số `2°`.
* **Observation 6D & Actor `SAC`:** $[\theta_t, \dot{\theta}_t, x_t, v_t, a_{t-1}, a_{t-2}]$ (`obs_scale = [0.35, 5.0, 0.20, 0.40, 1.0, 1.0]`), mạng `[32, 32]` **bias-free 1 lượt** + **Padé-7 Tanh** (`~113–211 µs @ 80 MHz`).
* **Chi tiết kiến trúc:** `6D -> [32, 32] (bias_free=True, Padé-7 Tanh) -> 1 (tanh)`, `300k` bước (`buffer_size=100000`, `batch_size=256`, `target_entropy=auto`, phạt mượt `3.5 / 2.5 / 1.5`, `w_pos=4.0`, `zero_offset/slope=±0.35°`).

## 2. Lệnh Huấn luyện, Đánh giá & Kiểm chứng Độc lập

```bash
# 1. Huấn luyện SAC v2.3 + xuất ONNX & C Header
python train.py --config configs/real_6v_cad_v2_sac.yaml --algo sac --tag cad_v2_sac --export-onnx

# 2. Đánh giá ma trận 98 ca + Stress độc lập cho SAC
python inference.py --config configs/real_6v_cad_v2_sac.yaml --weights outputs/checkpoints/best_policy_cad_v2_sac.npz --eval-matrix --report-out outputs/reports/eval_matrix_sac.md

# 3. Kiểm chứng đồng nhất toán học (SB3 <-> NumPy <-> C biên dịch GCC)
python verify_export.py --weights outputs/checkpoints/best_policy_cad_v2_sac.npz --header outputs/firmware_headers/rl_sb3_stm32_cad_v2_sac.h
```
