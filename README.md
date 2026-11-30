# 🤖 Nhánh **A2C v2.3** — Xe 2 Bánh Tự Cân Bằng (STM32L476RG)

> Nhánh này chỉ chứa cấu hình, notebook Colab, checkpoint, C header và mô hình ONNX riêng của thuật toán **A2C**.
> Nhánh so sánh tổng hợp đa thuật toán (`PPO vs SAC vs A2C vs Cascade PID`) nằm tại **`p1-balance-robot`**.

---

## 1. Cấu hình Phần cứng & Mô phỏng CAD v2.3 (`configs/real_6v_cad_v2_a2c.yaml`)

* **Thông số CAD (`Khung_Frame.step`):** $M = 0.350\text{ kg}$, $l = 0.0329\text{ m}$, $J = 0.00070\text{ kg}\cdot\text{m}^2$, bánh xe $r = 0.022\text{ m}$ ($D = 44\text{ mm}$), Encoder $1400\text{ CPR}$ (`50 Hz`, lọc $N = 16$).
* **Động cơ GA12-N20 @ `6.0V` (`09:29`):** Phản lực mô-men 2 bánh (`-F_motor * r`), Stribeck mượt (`145/135 -> 105/95`), `back_emf = 18.0 V/(m/s)`, **`deadband = 125`**, **`deadband_ramp = 80`**, `gyro_lpf_alpha = 0.55`, trễ điện cơ `12 ms`, rơ hộp số `2°`.
* **Observation 6D & Actor `A2C`:** $[\theta_t, \dot{\theta}_t, x_t, v_t, a_{t-1}, a_{t-2}]$ (`obs_scale = [0.35, 5.0, 0.20, 0.40, 1.0, 1.0]`), mạng `[32, 32]` **bias-free 1 lượt** + **Padé-7 Tanh** (`~113–211 µs @ 80 MHz`).
* **Chi tiết kiến trúc:** `6D -> [32, 32] (bias_free=True, Padé-7 Tanh) -> 1 (clip)`, `700k` bước (`a2c_n_steps=64`, `a2c_learning_rate=1.5e-4`, `a2c_ent_coef=1e-4`, `a2c_gae_lambda=0.95`, `a2c_normalize_advantage=True`).

## 2. Lệnh Huấn luyện, Đánh giá & Kiểm chứng Độc lập

```bash
# 1. Huấn luyện A2C v2.3 + xuất ONNX & C Header
python train.py --config configs/real_6v_cad_v2_a2c.yaml --algo a2c --tag cad_v2_a2c --export-onnx

# 2. Đánh giá ma trận 98 ca + Stress độc lập cho A2C
python inference.py --config configs/real_6v_cad_v2_a2c.yaml --weights outputs/checkpoints/best_policy_cad_v2_a2c.npz --eval-matrix --report-out outputs/reports/eval_matrix_a2c.md

# 3. Kiểm chứng đồng nhất toán học (SB3 <-> NumPy <-> C biên dịch GCC)
python verify_export.py --weights outputs/checkpoints/best_policy_cad_v2_a2c.npz --header outputs/firmware_headers/rl_sb3_stm32_cad_v2_a2c.h
```
