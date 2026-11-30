### CHỌN CHECKPOINT 2 BƯỚC (SÀNG LỌC 22 CA KHÔNG NHIỄU -> TOP 2 TRÊN 98 CA)
#### Giai đoạn 2: Sàng lọc trên 18 ca không nhiễu 10s + 4 ca dài không nhiễu (22 ca)
| Hạng 22 ca | Checkpoint | Quick 6s (Ngã / Giữ VT) | 22 ca Ngã | 22 ca Giữ VT | Final X TB (22 ca) | HF PWM (8–30 Hz) |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| #1 | step_250000 (quick) | 0/18 | 0/18 | 0/22 | 0/22 | 41.54 / 78.23 cm | 128.6 |
| #2 | step_300000 (quick+final) | 0/18 | 0/18 | 0/22 | 0/22 | 45.42 / 66.96 cm | 49.7 |
| #3 | step_275000 (quick) | 0/18 | 0/18 | 0/22 | 0/22 | 53.52 / 78.50 cm | 55.0 |
| #4 | step_225000 (quick) | 0/18 | 0/18 | 4/22 | 0/22 | 41.39 / 50.68 cm | 112.8 |
| #5 | step_125000 (quick) | 0/18 | 0/18 | 22/22 | 0/22 | Ngã hết | 999.0 |

#### Giai đoạn 3: Chấm đủ 98 ca cho các bản đứng đầu
| Hạng 98 ca | Checkpoint | Ngã (98 ca) | Giữ VT (98 ca) | Final X TB / Max | HF PWM (8–30 Hz) | Không nhiễu 10s | Cổng STM32 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| #1 | step_250000 (quick) | 0/98 (0.0%) | 0/98 (0.0%) | 36.14 / 78.23 cm | 96.5 | Ngã 0/18, Giữ 0/18 | CHƯA ĐẠT |
| #2 | step_300000 (quick+final) | 0/98 (0.0%) | 0/98 (0.0%) | 40.59 / 66.96 cm | 52.7 | Ngã 0/18, Giữ 0/18 | CHƯA ĐẠT |
| #3 | step_275000 (quick) | 0/98 (0.0%) | 0/98 (0.0%) | 48.50 / 78.50 cm | 56.6 | Ngã 0/18, Giữ 0/18 | CHƯA ĐẠT |

---

**Quyết định chọn checkpoint:** Không dùng init-weights; chọn theo ranking_key chuẩn.

---

### Checkpoint #1 (`step_250000 (quick)`) — Chi tiết các ca cổng STM32 (`real_robot`): 0/24 ca đạt
Còn thiếu 24/24 ca:
- [Không nhiễu 10s] 5.8V, -5.0°, kick +0.00 N, 10s: **CHƯA GIỮ VT** (final|x|=37.25 cm, max|x|=39.40 cm, max|θ|=5.14°)
- [Không nhiễu 10s] 5.8V, -3.0°, kick +0.00 N, 10s: **CHƯA GIỮ VT** (final|x|=34.89 cm, max|x|=37.17 cm, max|θ|=3.54°)
- [Không nhiễu 10s] 5.8V, -1.0°, kick +0.00 N, 10s: **CHƯA GIỮ VT** (final|x|=31.16 cm, max|x|=31.87 cm, max|θ|=3.50°)
- [Không nhiễu 10s] 5.8V, +1.0°, kick +0.00 N, 10s: **CHƯA GIỮ VT** (final|x|=31.16 cm, max|x|=32.25 cm, max|θ|=3.60°)
- [Không nhiễu 10s] 5.8V, +3.0°, kick +0.00 N, 10s: **CHƯA GIỮ VT** (final|x|=34.31 cm, max|x|=36.78 cm, max|θ|=3.47°)
- [Không nhiễu 10s] 5.8V, +5.0°, kick +0.00 N, 10s: **CHƯA GIỮ VT** (final|x|=36.92 cm, max|x|=39.03 cm, max|θ|=5.14°)
- [Không nhiễu 10s] 6.0V, -5.0°, kick +0.00 N, 10s: **CHƯA GIỮ VT** (final|x|=35.45 cm, max|x|=37.26 cm, max|θ|=5.13°)
- [Không nhiễu 10s] 6.0V, -3.0°, kick +0.00 N, 10s: **CHƯA GIỮ VT** (final|x|=34.14 cm, max|x|=35.16 cm, max|θ|=3.54°)
- [Không nhiễu 10s] 6.0V, -1.0°, kick +0.00 N, 10s: **CHƯA GIỮ VT** (final|x|=32.21 cm, max|x|=32.21 cm, max|θ|=3.51°)
- [Không nhiễu 10s] 6.0V, +1.0°, kick +0.00 N, 10s: **CHƯA GIỮ VT** (final|x|=32.19 cm, max|x|=32.19 cm, max|θ|=3.46°)
- [Không nhiễu 10s] 6.0V, +3.0°, kick +0.00 N, 10s: **CHƯA GIỮ VT** (final|x|=33.85 cm, max|x|=34.80 cm, max|θ|=3.54°)
- [Không nhiễu 10s] 6.0V, +5.0°, kick +0.00 N, 10s: **CHƯA GIỮ VT** (final|x|=35.19 cm, max|x|=36.92 cm, max|θ|=5.14°)
- [Không nhiễu 10s] 6.2V, -5.0°, kick +0.00 N, 10s: **CHƯA GIỮ VT** (final|x|=35.41 cm, max|x|=35.41 cm, max|θ|=5.13°)
- [Không nhiễu 10s] 6.2V, -3.0°, kick +0.00 N, 10s: **CHƯA GIỮ VT** (final|x|=34.81 cm, max|x|=34.81 cm, max|θ|=3.48°)
- [Không nhiễu 10s] 6.2V, -1.0°, kick +0.00 N, 10s: **CHƯA GIỮ VT** (final|x|=32.81 cm, max|x|=32.81 cm, max|θ|=3.59°)
- [Không nhiễu 10s] 6.2V, +1.0°, kick +0.00 N, 10s: **CHƯA GIỮ VT** (final|x|=33.08 cm, max|x|=33.08 cm, max|θ|=3.49°)
- [Không nhiễu 10s] 6.2V, +3.0°, kick +0.00 N, 10s: **CHƯA GIỮ VT** (final|x|=34.70 cm, max|x|=34.70 cm, max|θ|=3.51°)
- [Không nhiễu 10s] 6.2V, +5.0°, kick +0.00 N, 10s: **CHƯA GIỮ VT** (final|x|=35.19 cm, max|x|=35.19 cm, max|θ|=5.13°)
- [Chạy dài không nhiễu (25–30s)] 6.0V, -5.0°, kick +0.00 N, 25s: **CHƯA GIỮ VT** (final|x|=72.57 cm, max|x|=72.58 cm, max|θ|=5.13°)
- [Chạy dài không nhiễu (25–30s)] 6.0V, +5.0°, kick +0.00 N, 25s: **CHƯA GIỮ VT** (final|x|=73.11 cm, max|x|=73.11 cm, max|θ|=5.14°)
- [Chạy dài không nhiễu (25–30s)] 5.8V, -1.0°, kick +0.00 N, 30s: **CHƯA GIỮ VT** (final|x|=78.23 cm, max|x|=78.23 cm, max|θ|=3.56°)
- [Chạy dài không nhiễu (25–30s)] 6.2V, +1.0°, kick +0.00 N, 30s: **CHƯA GIỮ VT** (final|x|=75.13 cm, max|x|=75.17 cm, max|θ|=3.47°)
- [Cú đẩy 0°] 6.0V, +0.0°, kick +0.50 N, 10s: **CHƯA GIỮ VT** (final|x|=28.12 cm, max|x|=30.94 cm, max|θ|=3.83°)
- [Cú đẩy 0°] 6.0V, +0.0°, kick -0.50 N, 10s: **CHƯA GIỮ VT** (final|x|=28.20 cm, max|x|=30.97 cm, max|θ|=3.86°)

---

### BÁO CÁO ĐÁNH GIÁ ĐỘC LẬP CHÙM BÀI TEST TOÀN DIỆN
- **Tổng số ca kiểm thử:** 98 kịch bản (92 ca 10s + 6 ca dài 20–30s, Seed cố định)
- **Cổng kiểm tra STM32 (`real_robot`):** **CHƯA ĐẠT (Chặn ghi đè STM32)**
  - [✗] Không nhiễu 10s: ngã 0/18, giữ VT 0/18
  - [✗] Chạy dài không nhiễu (25–30s): ngã 0/4, giữ VT 0/4
  - [✗] Cú đẩy 0° (+0.5/-0.5 N): ngã 0/2, giữ VT 0/2 (Final X max 28.20 cm)
  - [✗] Anti-15Hz Kd_eff: 17.87 <= 12.0 PWM/(°/s)
  - [✓] Anti-15Hz HF_PWM (8–30 Hz): 96.5 <= 100.0
- **Tỷ lệ ngã (Fall Rate):** 0.0% (0/98 bài ngã)
- **Giữ vị trí đạt (|θ| ≤ 1.0°, |x| ≤ 2 cm trong 2s cuối):** 0/98 ca (0.0%)
- **Sai số vị trí cuối (các ca sống sót):** TB 36.14 cm (Xấu nhất: 78.23 cm)
- **Độ lệch vị trí cực đại TB:** 37.14 cm (Xấu nhất: 78.23 cm)
- **Thời gian ổn định TB (trên ca đạt):** Không đạt
- **Độ mượt & Chống rung 15 Hz:** RMS PWM = 321.4 | RMS ΔPWM = 39.7 | HF PWM (8–30 Hz) = 96.5 (Max: 450.4) | HF θ = 0.128°
- **Độ lợi tuyến tính hóa tại gốc (`obs=0`):** `Kp = 56.39 PWM/°`, `Kd_eff = 17.87 PWM/(°/s)` (curr=17.87, prev=0.00), `Kx = -35.87 PWM/cm`, `PWM(0) = +0.000`

#### Phân Tích Theo Nhóm Kịch Bản (Không nhiễu / Có nhiễu / Chạy dài 20–30s)
| Nhóm kịch bản | Số ca | Ngã | Giữ VT (2s cuối) | Max X (TB / Xấu nhất) | Final X (TB / Xấu nhất) | HF PWM (8–30 Hz) | Settle TB |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Không nhiễu 10s (kick = 0 N) | 18 | 0/18 (0.0%) | 0/18 (0.0%) | 35.06 / 39.40 cm | 34.15 / 37.25 cm | 82.9 | Không đạt |
| Có nhiễu 10s | 74 | 0/74 (0.0%) | 0/74 (0.0%) | 34.87 / 44.50 cm | 33.77 / 44.34 cm | 85.0 | Không đạt |
| Chạy dài 20–30s (bắt trôi chậm) | 6 | 0/6 (0.0%) | 0/6 (0.0%) | 71.28 / 78.23 cm | 71.27 / 78.23 cm | 279.4 | Không đạt |

#### Các kịch bản 10s tại điện áp danh định 6.0V
| Góc đầu | Nhiễu (N) | Pin | Sống sót | Max Theta | Max X | Final X | Giữ VT | HF PWM | RMS ΔPWM |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| -5.0° | +0.00 N | 6.0V | 10.0s | 5.13° | 37.3 cm | 35.45 cm | KHÔNG ĐẠT | 83.8 | 34.1 |
| -3.0° | +0.00 N | 6.0V | 10.0s | 3.54° | 35.2 cm | 34.14 cm | KHÔNG ĐẠT | 87.9 | 36.3 |
| -1.0° | +0.00 N | 6.0V | 10.0s | 3.51° | 32.2 cm | 32.21 cm | KHÔNG ĐẠT | 79.5 | 33.6 |
| +1.0° | +0.00 N | 6.0V | 10.0s | 3.46° | 32.2 cm | 32.19 cm | KHÔNG ĐẠT | 88.5 | 36.1 |
| +3.0° | +0.00 N | 6.0V | 10.0s | 3.54° | 34.8 cm | 33.85 cm | KHÔNG ĐẠT | 80.5 | 32.6 |
| +5.0° | +0.00 N | 6.0V | 10.0s | 5.14° | 36.9 cm | 35.19 cm | KHÔNG ĐẠT | 76.3 | 32.5 |
| -5.0° | +0.40 N | 6.0V | 10.0s | 5.14° | 35.8 cm | 35.76 cm | KHÔNG ĐẠT | 63.3 | 28.2 |
| -3.0° | +0.40 N | 6.0V | 10.0s | 4.86° | 33.4 cm | 33.39 cm | KHÔNG ĐẠT | 79.5 | 33.3 |
| -1.0° | +0.40 N | 6.0V | 10.0s | 5.01° | 25.3 cm | 23.69 cm | KHÔNG ĐẠT | 89.1 | 37.3 |
| +1.0° | +0.40 N | 6.0V | 10.0s | 3.54° | 33.6 cm | 30.98 cm | KHÔNG ĐẠT | 89.2 | 36.1 |
| +3.0° | +0.40 N | 6.0V | 10.0s | 3.47° | 37.5 cm | 35.60 cm | KHÔNG ĐẠT | 85.8 | 35.6 |
| +5.0° | +0.40 N | 6.0V | 10.0s | 5.13° | 39.4 cm | 37.68 cm | KHÔNG ĐẠT | 84.6 | 36.1 |
| -5.0° | -0.40 N | 6.0V | 10.0s | 5.13° | 39.4 cm | 37.93 cm | KHÔNG ĐẠT | 97.3 | 39.6 |
| -3.0° | -0.40 N | 6.0V | 10.0s | 3.61° | 37.3 cm | 35.43 cm | KHÔNG ĐẠT | 94.5 | 38.9 |
| -1.0° | -0.40 N | 6.0V | 10.0s | 3.54° | 33.8 cm | 31.27 cm | KHÔNG ĐẠT | 91.9 | 38.1 |
| +1.0° | -0.40 N | 6.0V | 10.0s | 5.02° | 28.3 cm | 27.98 cm | KHÔNG ĐẠT | 86.8 | 36.9 |
| +3.0° | -0.40 N | 6.0V | 10.0s | 4.85° | 33.5 cm | 33.46 cm | KHÔNG ĐẠT | 75.5 | 32.3 |
| +5.0° | -0.40 N | 6.0V | 10.0s | 5.14° | 35.2 cm | 35.16 cm | KHÔNG ĐẠT | 86.2 | 34.4 |
| -5.0° | +0.70 N | 6.0V | 10.0s | 5.85° | 33.4 cm | 33.41 cm | KHÔNG ĐẠT | 84.6 | 34.7 |
| -3.0° | +0.70 N | 6.0V | 10.0s | 6.12° | 32.4 cm | 32.44 cm | KHÔNG ĐẠT | 87.1 | 35.8 |
| -1.0° | +0.70 N | 6.0V | 10.0s | 5.77° | 29.1 cm | 26.45 cm | KHÔNG ĐẠT | 89.6 | 37.5 |
| +1.0° | +0.70 N | 6.0V | 10.0s | 3.62° | 36.7 cm | 35.28 cm | KHÔNG ĐẠT | 87.7 | 36.6 |
| +3.0° | +0.70 N | 6.0V | 10.0s | 3.52° | 40.1 cm | 39.09 cm | KHÔNG ĐẠT | 91.4 | 39.3 |
| +5.0° | +0.70 N | 6.0V | 10.0s | 5.14° | 42.1 cm | 41.28 cm | KHÔNG ĐẠT | 93.6 | 38.4 |
| -5.0° | -0.70 N | 6.0V | 10.0s | 5.13° | 42.1 cm | 41.17 cm | KHÔNG ĐẠT | 82.4 | 34.6 |
| -3.0° | -0.70 N | 6.0V | 10.0s | 3.57° | 39.9 cm | 38.89 cm | KHÔNG ĐẠT | 84.2 | 34.6 |
| -1.0° | -0.70 N | 6.0V | 10.0s | 3.50° | 36.4 cm | 34.72 cm | KHÔNG ĐẠT | 81.6 | 34.3 |
| +1.0° | -0.70 N | 6.0V | 10.0s | 5.75° | 26.8 cm | 24.91 cm | KHÔNG ĐẠT | 88.3 | 34.7 |
| +3.0° | -0.70 N | 6.0V | 10.0s | 6.14° | 32.1 cm | 32.13 cm | KHÔNG ĐẠT | 79.8 | 33.1 |
| +5.0° | -0.70 N | 6.0V | 10.0s | 5.86° | 33.7 cm | 33.69 cm | KHÔNG ĐẠT | 85.5 | 35.1 |
| +0.0° | +0.50 N | 6.0V | 10.0s | 3.83° | 30.9 cm | 28.12 cm | KHÔNG ĐẠT | 81.4 | 34.8 |
| +0.0° | -0.50 N | 6.0V | 10.0s | 3.86° | 31.0 cm | 28.20 cm | KHÔNG ĐẠT | 75.6 | 32.3 |

#### Các kịch bản dài 20–30s (Kiểm tra trôi vị trí chậm)
| Thời lượng | Góc đầu | Nhiễu (N) | Pin | Sống sót | Max Theta | Max X | Final X | Giữ VT | HF PWM |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 25s | -5.0° | +0.0 N | 6.0V | 25.0s | 5.13° | 72.6 cm | 72.57 cm | KHÔNG ĐẠT | 361.8 |
| 25s | +5.0° | +0.0 N | 6.0V | 25.0s | 5.14° | 73.1 cm | 73.11 cm | KHÔNG ĐẠT | 369.4 |
| 20s | -3.0° | -0.4 N | 6.0V | 20.0s | 3.55° | 64.6 cm | 64.57 cm | KHÔNG ĐẠT | 165.5 |
| 20s | +3.0° | +0.4 N | 6.0V | 20.0s | 3.62° | 64.0 cm | 64.03 cm | KHÔNG ĐẠT | 173.1 |
| 30s | -1.0° | +0.0 N | 5.8V | 30.0s | 3.56° | 78.2 cm | 78.23 cm | KHÔNG ĐẠT | 156.4 |
| 30s | +1.0° | +0.0 N | 6.2V | 30.0s | 3.47° | 75.2 cm | 75.13 cm | KHÔNG ĐẠT | 450.4 |

#### Kiểm Chứng Sức Bền Sim-to-Real (Trễ 10–30 ms & Lệch ZERO)
| Kịch bản Stress | Sống sót | Max Theta | Final X | Giữ VT | HF PWM (8–30 Hz) |
|:---|:---:|:---:|:---:|:---:|:---:|
| Trễ 10 ms (-3°) | 10.0s | 3.45° | 33.91 cm | KHÔNG ĐẠT | 87.8 |
| Trễ 10 ms (+3°) | 10.0s | 3.50° | 34.29 cm | KHÔNG ĐẠT | 74.8 |
| Trễ 20 ms (-3°) | 10.0s | 4.70° | 78.25 cm | KHÔNG ĐẠT | 720.4 |
| Trễ 20 ms (+3°) | 10.0s | 5.03° | 74.67 cm | KHÔNG ĐẠT | 720.7 |
| Trễ 30 ms (-3°) | 10.0s | 8.75° | 74.00 cm | KHÔNG ĐẠT | 158.7 |
| Trễ 30 ms (+3°) | NGÃ (7.56s) | 5.74° | 100.04 cm | KHÔNG ĐẠT | 189.7 |
| Lệch ZERO -1.0° | 10.0s | 2.70° | 56.95 cm | KHÔNG ĐẠT | 81.6 |
| Lệch ZERO +1.0° | 10.0s | 2.60° | 57.58 cm | KHÔNG ĐẠT | 98.1 |
