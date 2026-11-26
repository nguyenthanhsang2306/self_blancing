# CHẨN ĐOÁN 6 CA ĐỐI XỨNG VỊ TRÍ ĐẦU (±2, ±5, ±10 cm) — `best_policy_wpos_030.npz`

- **Điều kiện mô phỏng:** `10.0s`, `V_bat = 7.4V`, `θ₀ = 0.0°`, `kick = 0.0 N`, `fixed_physics = True`, `seed = 5001`.
- **Mục tiêu kiểm tra:** Xe có quay về `x = 0` từ cả hai phía hay không, và độ lệch một phía có sẵn trong `u_ppo` (trước bù deadband) hay chỉ xuất hiện sau vùng chết motor.

## 1. Lệnh PPO Thuần Tại Trạng Thái Tĩnh Đối Xứng (`noise = 0, θ = 0, v = 0`)

| Vị trí `x` | `action` | `u_raw = action × 999 × 1.30` | Ghi chú |
|:---:|:---:|:---:|:---|
| -10 cm | -0.012898 | -16.75 PWM | Nhỏ hơn về độ lớn so với `+10 cm` (`+26.43`) |
| -5 cm | -0.004542 | -5.90 PWM | Yếu hơn nhiều so với `+5 cm` (`+15.72`) |
| -2 cm | +0.000465 | **+0.60 PWM** | **Ngược dấu** (vẫn dương thay vì âm) |
| **0 cm** | **+0.003797** | **+4.93 PWM** | **Offset dương tại gốc -> điểm `u_ppo = 0` nằm quanh `x ≈ -2.3 cm`** |
| +2 cm | +0.007124 | +9.25 PWM | Kéo mạnh về `0` |
| +5 cm | +0.012101 | +15.72 PWM | Kéo mạnh về `0` |
| +10 cm | +0.020350 | +26.43 PWM | Kéo mạnh về `0` |

## 2. Kết Quả Mô Phỏng 6 Ca Có Dấu (10s @ 7.4V, θ₀ = 0°)

| Ca (`x₀`) | `x(2s)` | `x(5s)` | `x(10s)` | Dải `x` (2s cuối) | TB `x` (2s cuối) | Max \|θ\| (2s cuối) | `u_ppo` TB (0–2s) | `applied` TB (0–2s) | `eff` TB (0–2s) | `t ≥ 5s` dải `u_ppo` / `applied` / `eff` (PWM) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| `-2 cm` | -3.69 cm | -0.87 cm | -0.46 cm | [-4.32, -0.46] cm | -2.43 cm | 0.231° | -7.99 | -47.91 | -3.29 | `[-29.9,+26.1]` / `[-110,+106]` / `[-32.6,+28.3]` |
| `+2 cm` | -1.92 cm | -0.52 cm | -0.17 cm | [-3.21, -0.12] cm | -1.27 cm | 0.238° | -10.34 | -59.29 | -6.64 | `[-29.6,+24.9]` / `[-110,+105]` / `[-32.6,+27.2]` |
| `-5 cm` | -1.82 cm | -4.12 cm | -3.81 cm | [-4.17, -1.29] cm | -3.23 cm | 0.245° | +9.94 | +58.78 | +5.36 | `[-27.3,+30.9]` / `[-107,+111]` / `[-29.4,+33.7]` |
| `+5 cm` | -0.61 cm | -0.75 cm | -0.64 cm | [-4.07, -0.64] cm | -2.60 cm | 0.245° | -12.02 | -67.73 | -8.80 | `[-31.1,+26.4]` / `[-111,+106]` / `[-33.7,+28.3]` |
| `-10 cm` | -4.06 cm | -4.40 cm | -3.61 cm | [-4.09, -1.49] cm | -3.28 cm | 0.236° | +12.80 | +72.36 | +9.08 | `[-27.5,+31.4]` / `[-108,+111]` / `[-30.4,+33.7]` |
| `+10 cm` | +1.70 cm | +0.21 cm | -0.31 cm | [-4.06, -0.31] cm | -2.24 cm | 0.233° | -14.42 | -76.86 | -11.80 | `[-30.1,+26.0]` / `[-110,+106]` / `[-32.6,+28.3]` |

## 3. Đồ Thị Đối Chiếu 3 Cặp Trái/Phải
- `outputs/figures/diag_old030_pair_pm2cm.png`
- `outputs/figures/diag_old030_pair_pm5cm.png`
- `outputs/figures/diag_old030_pair_pm10cm.png`

## 4. Kết Luận
1. Từ phía dương (`+2, +5, +10 cm`), xe kéo về rất nhanh rồi lắc quanh `-1.3` đến `-2.6 cm`. Từ phía âm (`-5, -10 cm`), xe kéo về tới khoảng `-1.8 cm` rồi dừng lắc ở `-3.2 cm`; riêng ca **`-2 cm`** trong 2 giây đầu lại bị kéo ngược sang `-3.69 cm`.
2. Độ lệch một phía **đã nằm sẵn trong lệnh PPO (`u_ppo`) trước khâu bù vùng chết** do offset tĩnh `+4.93 PWM` tại `x = 0` (làm `x = -2 cm` vẫn cho `u_raw = +0.60 PWM` thay vì âm). Vùng chết motor chỉ phóng đại dao động nhỏ quanh `0` thành bước nhảy `±110 PWM` ở `applied_pwm` (`std ≈ 67–70 PWM`), không phải nguyên nhân tạo lệch hướng.
3. **Hướng xử lý:** Sửa phần **train giữ vị trí** trước (giảm lệch tĩnh/bất đối xứng qua `x = 0` và ổn định PPO), giữ nguyên mô hình motor và header trong `Project_self`.
