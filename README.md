# 🤖 Reinforcement Learning (PPO / SAC / A2C) cho Xe 2 Bánh Tự Cân Bằng (STM32L476RG)

Hệ thống mô phỏng Sim-to-Real, huấn luyện Học tăng cường (Stable-Baselines3) và xuất trực tiếp sang mã nguồn C nhúng (`rl_sb3_stm32.h`) + `.onnx` (Netron) cho STM32L476RG.

---

## 1. Cấu hình Phần cứng & Mô phỏng CAD v2.3 (`configs/real_6v_cad_v2.yaml`)

* **Thông số CAD (`Khung_Frame.step`):** $M = 0.350\text{ kg}$, $l = 0.0329\text{ m}$, $J = 0.00070\text{ kg}\cdot\text{m}^2$, bánh xe $r = 0.022\text{ m}$ ($D = 44\text{ mm}$), Encoder $1400\text{ CPR}$ (`50 Hz`, lọc $N = 16$).
* **Động cơ GA12-N20 @ `6.0V` & Chuẩn thực nghiệm `09:29`:**
  * Bật phản lực mô-men 2 bánh (`use_wheel_reaction_torque: true`, $-F_{\text{motor}} \cdot r$) và đường cong Stribeck mượt (`smooth_stribeck: true`, tĩnh `145/135` → lăn `105/95`).
  * Khớp phương trình đo thực tế `PWM ≈ 135 sgn(v) + 2600 v + 250 a` (`back_emf = 18.0 V/(m/s)`, $v_{\max} \approx 0.327\text{ m/s}$), **`deadband = 125`**, **`deadband_ramp = 80`** (hệ số dốc `2.5625×`), `gyro_lpf_alpha = 0.55`, trễ điện cơ `12 ms`, độ rơ hộp số `2°`.
  * **Baseline đối chứng (`CascadePIDBaselinePolicy`):** `PID 115/0/5.5`, `PPID 10/1.0/24` trên trạng thái khối tâm (`use_com_state: true`), `Tref LPF = 0.35`.
* **Domain Randomization chuẩn hóa thực tế (v2.3):** Khối lượng, chiều cao trọng tâm, mô-men quán tính, điện áp pin (`5.6–6.4V`), độ dốc sàn (`±0.35°`), lệch điểm `ZERO` (`±0.35°`, trong khi stress test đánh giá vẫn kiểm tra tới `±1.0°` & trễ `10–30 ms`), trễ hành động (`5–25 ms`), độ lợi back-EMF, vùng chết và nhiễu/bias gyro.

## 2. Kiến trúc Mạng, Chống Rung 15 Hz & Suy luận Siêu nhẹ v2.3

* **Observation Space 6D (`obs_mode: "6d"`):** $[\theta_t, \dot{\theta}_t, x_t, v_t, a_{t-1}, a_{t-2}]$ chuẩn hóa theo `obs_scale = [0.35, 5.0, 0.20, 0.40, 1.0, 1.0]` (loại bỏ $\dot{\theta}_{t-1}$ để tránh khuếch đại vi phân 15 Hz, tăng độ nhạy vị trí $x$ kèm `w_pos = 4.0, sigma_pos_m = 0.035, r_hold_bonus = 0.25` giúp cả PPO và SAC học `Kx ≈ 16–20 PWM/cm` kéo gọn $|x| < 1\text{ cm}$ vượt cổng STM32).
* **Mạng đối xứng lẻ nội tại 1 lượt (`bias_free: true`, `[32, 32]`):** Vì $\tanh(-z) = -\tanh(z)$, đặt `bias=False` ở Actor đảm bảo $f(0) = 0$ và $f(-x) = -f(x)$ chỉ với **1 lượt forward** kết hợp xấp xỉ **Padé bậc 7 (`fast_tanh`)**, giảm thời gian suy luận trên STM32L476RG từ `~1.87 ms` xuống **`~113–211 µs`**.
* **Xếp hạng `smooth_ok` & Cân bằng thuật toán:** `PolicyEvaluator` ưu tiên policy đạt ngưỡng chống rung (`HF_PWM <= 100`, `Kd_eff <= 12.0`) lên trước khi chọn `ab_winner` (sàng lọc `top-k = 5` qua 22 ca và chấm đủ `top 3` / 98 ca); SAC dùng phạt mượt cân bằng (`3.5 / 2.5 / 1.5`, `buffer_size = 100k`, `target_entropy = auto`); A2C dùng `a2c_n_steps = 64`, `a2c_learning_rate = 1.5e-4`, `a2c_ent_coef = 1e-4`, `normalize_advantage = True`, `gae_lambda = 0.95`.

## 3. Huấn luyện, Đánh giá & Kiểm chứng

```bash
# 1. Huấn luyện PPO v2.3 (Curriculum 3 giai đoạn 700k + TensorBoard + xuất ONNX & C Header)
python train.py --config configs/real_6v_cad_v2.yaml --tag cad_v2_ppo --export-onnx

# 2. Huấn luyện SAC v2.3 & A2C v2.3 để so sánh thuật toán
python train.py --config configs/real_6v_cad_v2_sac.yaml --tag cad_v2_sac --export-onnx
python train.py --config configs/real_6v_cad_v2.yaml --algo a2c --tag cad_v2_a2c --export-onnx

# 3. Đánh giá & so sánh đa thuật toán với Cascade PID 09:29 (98 ca + Stress trễ 10/20/30 ms)
python inference.py --config configs/real_6v_cad_v2.yaml --compare outputs/checkpoints/best_policy_cad_v2_ppo.npz outputs/checkpoints/best_policy_cad_v2_sac.npz outputs/checkpoints/best_policy_cad_v2_a2c.npz PID --export-winner

# 4. Kiểm chứng đồng nhất toán học (SB3 <-> NumPy <-> C biên dịch GCC)
python verify_export.py

# 5. (Tùy chọn) Kiểm chứng chéo 3D trên MuJoCo CAD Twin
python scripts/validate_mujoco.py --config configs/real_6v_cad_v2.yaml --weights outputs/checkpoints/best_policy_cad_v2_ppo.npz
```
