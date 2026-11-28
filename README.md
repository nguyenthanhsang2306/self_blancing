# 🤖 Reinforcement Learning (PPO / SAC / A2C) cho Xe 2 Bánh Tự Cân Bằng (STM32L476RG)

Hệ thống mô phỏng Sim-to-Real, huấn luyện Học tăng cường (Stable-Baselines3) và xuất trực tiếp sang mã nguồn C nhúng (`rl_sb3_stm32.h`) + `.onnx` (Netron) cho STM32L476RG.

---

## 1. Cấu hình Phần cứng & Mô phỏng CAD v2 (`configs/real_6v_cad_v2.yaml`)

* **Thông số CAD (`Khung_Frame.step`):** $M = 0.350\text{ kg}$, $l = 0.0329\text{ m}$, $J = 0.00070\text{ kg}\cdot\text{m}^2$, bánh xe $r = 0.022\text{ m}$ ($D = 44\text{ mm}$), Encoder $1400\text{ CPR}$ (`50 Hz`, lọc $N = 16$).
* **Động cơ GA12-N20 @ `6.0V`:** Mô hình hóa đầy đủ **back-EMF** (`18.0 V/(m/s)`, $v_{\max} \approx 0.325\text{ m/s}$), vùng chết Stribeck bất đối xứng (`L = 160`, `R = 140`, lăn `90`), lệch hai bánh (`0.91 / 1.09`), trễ điện cơ (`12 ms`), độ rơ hộp số (`2°`), lọc gyro ICM-20602 (`alpha = 0.55`) và **`deadband_ramp = 60`**.
* **Domain Randomization mở rộng:** Khối lượng, chiều cao trọng tâm, mô-men quán tính, điện áp pin, độ dốc sàn, lệch điểm `ZERO` (`±1.5°`), trễ hành động (`5–20 ms`), độ lợi back-EMF, vùng chết và nhiễu/bias gyro.

## 2. Kiến trúc Mạng & Suy luận Siêu nhẹ v2

* **Observation Space 6D (`obs_mode: "6d"`):** $[\theta_t, \dot{\theta}_t, x_t, v_t, a_{t-1}, a_{t-2}]$ chuẩn hóa theo `obs_scale = [0.35, 5.0, 0.50, 0.40, 1.0, 1.0]` (loại bỏ $\dot{\theta}_{t-1}$ để tránh khuếch đại vi phân 15 Hz, giữ lịch sử 2 bước hành động để bù trễ).
* **Mạng đối xứng lẻ nội tại 1 lượt (`bias_free: true`, `[32, 32]`):** Vì $\tanh(-z) = -\tanh(z)$, đặt `bias=False` ở Actor đảm bảo $f(0) = 0$ và $f(-x) = -f(x)$ chỉ với **1 lượt forward** kết hợp xấp xỉ **Padé bậc 7 (`fast_tanh`)**, giảm thời gian suy luận trên STM32L476RG từ `~1.87 ms` xuống **`< 250 µs`**.
* **Tương thích ngược:** Vẫn giữ nguyên cấu hình di sản (`configs/default.yaml`, `configs/real_6v.yaml`, `configs/real_6v_db130.yaml`) cho mạng `9D [64, 64]`.

## 3. Huấn luyện, Đánh giá & Kiểm chứng

```bash
# 1. Huấn luyện PPO v2 (Curriculum 3 giai đoạn + TensorBoard + xuất ONNX & C Header)
python train.py --config configs/real_6v_cad_v2.yaml --tag cad_v2_ppo --export-onnx

# 2. Huấn luyện SAC v2 để so sánh thuật toán
python train.py --config configs/real_6v_cad_v2_sac.yaml --tag cad_v2_sac --export-onnx

# 3. Đánh giá & so sánh đa thuật toán với Cascade PID chuẩn STM32 (98 ca + Stress trễ 10/20/30 ms)
python inference.py --config configs/real_6v_cad_v2.yaml --compare outputs/checkpoints/best_policy_cad_v2_ppo.npz outputs/checkpoints/best_policy_cad_v2_sac.npz PID

# 4. Kiểm chứng đồng nhất toán học (SB3 <-> NumPy <-> C biên dịch GCC)
python verify_export.py

# 5. (Tùy chọn) Kiểm chứng chéo 3D trên MuJoCo CAD Twin
python scripts/validate_mujoco.py --config configs/real_6v_cad_v2.yaml --weights outputs/checkpoints/best_policy_cad_v2_ppo.npz
```
