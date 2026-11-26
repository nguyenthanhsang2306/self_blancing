# BÁO CÁO A/B ĐỐI XỨNG LẺ (ODD-SYMMETRIC) — `best_policy_wpos_030.npz`

- **Bản A (Lệnh gốc):** `a = policy.forward(obs)`
- **Bản B (Đối xứng lẻ):** `a = 0.5 * (policy.forward(obs) - policy.forward(-obs))` (đảo dấu toàn bộ vector 9D, truyền `a` trực tiếp vào `env.step(a)`, giữ nguyên lọc PWM `0.60/0.40`, deadband và seed).

## 1. Lệnh Tĩnh Tại Gốc & 6 Ca Lệch Gốc (`±2, ±5, ±10 cm`, 10s @ 7.4V, `θ₀ = 0°`, `seed = 5001`)

| Ca `x₀` | Bản A: Đạt `±2 cm` | Bản A: TB `x` (`2s` cuối) | Bản A: Max `\|x\|` (`2s` cuối) | Bản B: Đạt `±2 cm` | Bản B: TB `x` (`2s` cuối) | Bản B: Max `\|x\|` (`2s` cuối) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `-10 cm` | KHÔNG | `-3.28 cm` | `4.09 cm` | **ĐẠT** | `-1.10 cm` | `1.74 cm` |
| `-5 cm` | KHÔNG | `-3.23 cm` | `4.17 cm` | **ĐẠT** | `-1.16 cm` | `1.79 cm` |
| `-2 cm` | KHÔNG | `-2.43 cm` | `4.32 cm` | KHÔNG | `-0.74 cm` | `2.01 cm` |
| `+2 cm` | KHÔNG | `-1.27 cm` | `3.21 cm` | KHÔNG | `+0.82 cm` | `2.08 cm` |
| `+5 cm` | KHÔNG | `-2.60 cm` | `4.07 cm` | **ĐẠT** | `+0.05 cm` | `1.83 cm` |
| `+10 cm` | KHÔNG | `-2.24 cm` | `4.06 cm` | **ĐẠT** | `-0.04 cm` | `1.90 cm` |
| **Tổng 6 ca** | **`0/6`** | **`-2.51 cm`** | **TB `3.99` (Max `4.32`) cm** | **`4/6`** | **`-0.36 cm`** | **TB `1.89` (Max `2.08`) cm** |

## 2. Chấm 18 Ca Không Nhiễu 10s (`kick = 0 N`) & 22 Ca Sàng Lọc

| Pin | Góc đầu | Bản A Đạt | Bản A TB `x` (`2s`) | Bản A Max `\|x\|` (`2s`) | Bản B Đạt | Bản B TB `x` (`2s`) | Bản B Max `\|x\|` (`2s`) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 7.2V | -5.0° | KHÔNG | -3.41 cm | 4.04 cm | **ĐẠT** | -1.13 cm | 1.78 cm |
| 7.2V | -3.0° | KHÔNG | -3.11 cm | 4.33 cm | **ĐẠT** | -1.01 cm | 1.94 cm |
| 7.2V | -1.0° | KHÔNG | -2.33 cm | 4.35 cm | **ĐẠT** | +0.10 cm | 1.96 cm |
| 7.2V | +1.0° | KHÔNG | -2.77 cm | 4.20 cm | **ĐẠT** | -0.44 cm | 1.87 cm |
| 7.2V | +3.0° | KHÔNG | -1.53 cm | 3.35 cm | **ĐẠT** | +0.69 cm | 1.86 cm |
| 7.2V | +5.0° | KHÔNG | -1.01 cm | 2.28 cm | **ĐẠT** | +1.27 cm | 1.90 cm |
| 7.4V | -5.0° | KHÔNG | -3.01 cm | 3.90 cm | **ĐẠT** | -0.52 cm | 1.68 cm |
| 7.4V | -3.0° | KHÔNG | -3.44 cm | 4.44 cm | **ĐẠT** | -1.32 cm | 1.95 cm |
| 7.4V | -1.0° | KHÔNG | -2.39 cm | 4.23 cm | **ĐẠT** | -0.05 cm | 1.89 cm |
| 7.4V | +1.0° | KHÔNG | -2.40 cm | 4.06 cm | **ĐẠT** | -0.05 cm | 1.88 cm |
| 7.4V | +3.0° | KHÔNG | -1.38 cm | 3.57 cm | KHÔNG | +0.98 cm | 2.43 cm |
| 7.4V | +5.0° | KHÔNG | -1.10 cm | 2.42 cm | **ĐẠT** | +1.15 cm | 1.78 cm |
| 8.4V | -5.0° | KHÔNG | -3.19 cm | 3.98 cm | **ĐẠT** | -1.03 cm | 1.67 cm |
| 8.4V | -3.0° | KHÔNG | -2.97 cm | 3.85 cm | **ĐẠT** | -0.52 cm | 1.31 cm |
| 8.4V | -1.0° | KHÔNG | -2.19 cm | 3.88 cm | **ĐẠT** | +0.08 cm | 1.65 cm |
| 8.4V | +1.0° | KHÔNG | -2.38 cm | 3.75 cm | **ĐẠT** | -0.50 cm | 1.54 cm |
| 8.4V | +3.0° | KHÔNG | -1.64 cm | 3.22 cm | **ĐẠT** | +0.41 cm | 1.89 cm |
| 8.4V | +5.0° | KHÔNG | -1.21 cm | 2.08 cm | **ĐẠT** | +1.13 cm | 1.76 cm |

- **Tổng 18 ca không nhiễu 10s:**
  - **Bản A:** `0/18` giữ VT | TB `x` có dấu = `-2.30 cm` | `max|x|` TB = `3.66 cm` (xấu nhất `4.44 cm`)
  - **Bản B:** **`17/18` giữ VT** | TB `x` có dấu = **`-0.04 cm`** | `max|x|` TB = **`1.82 cm`** (xấu nhất `2.43 cm`)
- **Trên đủ 22 ca sàng lọc (`PolicyEvaluator.evaluate_no_kick_screen`):**
  - **Bản A:** `0/22` (`0/18` 10s + `0/4` dài 25–30s)
  - **Bản B:** **`20/22` (`17/18` 10s + `3/4` dài 25–30s)**, `0` ca ngã.
- **Đồ thị so sánh:** `outputs/figures/ab_symmetry_old030.png`

## 3. Quyết Định Sau A/B
- Tính đối xứng lẻ đã **kéo tâm về đúng `0`** (`-2.30 cm → -0.04 cm` trên 18 ca; `-2.51 cm → -0.36 cm` trên 6 ca) và **tăng vọt số ca giữ vị trí đạt** (`0/18 → 17/18`, `0/6 → 4/6`, `0/22 → 20/22`).
- Đủ điều kiện để **đưa tính đối xứng lẻ vào policy ở lượt train tiếp** (và lưu ý biên độ dao động hiện sát ngưỡng `1.8–2.4 cm` ở `3` ca còn hụt nhẹ `-2, +2 cm` và `7.4V +3°`, nên đồng thời giữ ổn định PPO hoặc hạ nhẹ phần dao động để nới biên an toàn dưới `2 cm`).
