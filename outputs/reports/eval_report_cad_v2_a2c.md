### CHỌN CHECKPOINT 2 BƯỚC (SÀNG LỌC 22 CA KHÔNG NHIỄU -> TOP 2 TRÊN 98 CA)
#### Giai đoạn 2: Sàng lọc trên 18 ca không nhiễu 10s + 4 ca dài không nhiễu (22 ca)
| Hạng 22 ca | Checkpoint | Quick 6s (Ngã / Giữ VT) | 22 ca Ngã | 22 ca Giữ VT | Final X TB (22 ca) | HF PWM (8–30 Hz) |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| #1 | step_700416 (final) | 18/18 | 0/18 | 22/22 | 0/22 | Ngã hết | 999.0 |
| #2 | step_700000 (quick) | 18/18 | 0/18 | 22/22 | 0/22 | Ngã hết | 999.0 |
| #3 | step_675000 (quick) | 18/18 | 0/18 | 22/22 | 0/22 | Ngã hết | 999.0 |
| #4 | step_650000 (quick) | 18/18 | 0/18 | 22/22 | 0/22 | Ngã hết | 999.0 |
| #5 | step_625000 (quick) | 18/18 | 0/18 | 22/22 | 0/22 | Ngã hết | 999.0 |
| #6 | step_600000 (quick) | 18/18 | 0/18 | 22/22 | 0/22 | Ngã hết | 999.0 |

#### Giai đoạn 3: Chấm đủ 98 ca cho các bản đứng đầu
| Hạng 98 ca | Checkpoint | Ngã (98 ca) | Giữ VT (98 ca) | Final X TB / Max | HF PWM (8–30 Hz) | Không nhiễu 10s | Cổng STM32 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| #1 | step_700416 (final) | 98/98 (100.0%) | 0/98 (0.0%) | Ngã hết | 999.0 | Ngã 18/18, Giữ 0/18 | CHƯA ĐẠT |
| #2 | step_700000 (quick) | 98/98 (100.0%) | 0/98 (0.0%) | Ngã hết | 999.0 | Ngã 18/18, Giữ 0/18 | CHƯA ĐẠT |
| #3 | step_675000 (quick) | 98/98 (100.0%) | 0/98 (0.0%) | Ngã hết | 999.0 | Ngã 18/18, Giữ 0/18 | CHƯA ĐẠT |

---

**Quyết định chọn checkpoint:** Không dùng init-weights; chọn theo ranking_key chuẩn.

---

### Checkpoint #1 (`step_700416 (final)`) — Chi tiết các ca cổng STM32 (`real_robot`): 0/24 ca đạt
Còn thiếu 24/24 ca:
- [Không nhiễu 10s] 5.8V, -5.0°, kick +0.00 N, 10s: **NGÃ @ 0.29s** (final|x|=1.56 cm, max|x|=1.56 cm, max|θ|=15.30°)
- [Không nhiễu 10s] 5.8V, -3.0°, kick +0.00 N, 10s: **NGÃ @ 0.39s** (final|x|=1.97 cm, max|x|=1.97 cm, max|θ|=15.17°)
- [Không nhiễu 10s] 5.8V, -1.0°, kick +0.00 N, 10s: **NGÃ @ 0.57s** (final|x|=2.31 cm, max|x|=2.31 cm, max|θ|=15.25°)
- [Không nhiễu 10s] 5.8V, +1.0°, kick +0.00 N, 10s: **NGÃ @ 0.57s** (final|x|=2.32 cm, max|x|=2.32 cm, max|θ|=15.46°)
- [Không nhiễu 10s] 5.8V, +3.0°, kick +0.00 N, 10s: **NGÃ @ 0.40s** (final|x|=2.03 cm, max|x|=2.03 cm, max|θ|=15.51°)
- [Không nhiễu 10s] 5.8V, +5.0°, kick +0.00 N, 10s: **NGÃ @ 0.29s** (final|x|=1.56 cm, max|x|=1.56 cm, max|θ|=15.30°)
- [Không nhiễu 10s] 6.0V, -5.0°, kick +0.00 N, 10s: **NGÃ @ 0.29s** (final|x|=1.65 cm, max|x|=1.65 cm, max|θ|=15.21°)
- [Không nhiễu 10s] 6.0V, -3.0°, kick +0.00 N, 10s: **NGÃ @ 0.40s** (final|x|=2.11 cm, max|x|=2.11 cm, max|θ|=15.36°)
- [Không nhiễu 10s] 6.0V, -1.0°, kick +0.00 N, 10s: **NGÃ @ 0.58s** (final|x|=2.43 cm, max|x|=2.43 cm, max|θ|=15.32°)
- [Không nhiễu 10s] 6.0V, +1.0°, kick +0.00 N, 10s: **NGÃ @ 0.58s** (final|x|=2.45 cm, max|x|=2.45 cm, max|θ|=15.30°)
- [Không nhiễu 10s] 6.0V, +3.0°, kick +0.00 N, 10s: **NGÃ @ 0.40s** (final|x|=2.11 cm, max|x|=2.11 cm, max|θ|=15.34°)
- [Không nhiễu 10s] 6.0V, +5.0°, kick +0.00 N, 10s: **NGÃ @ 0.29s** (final|x|=1.65 cm, max|x|=1.65 cm, max|θ|=15.23°)
- [Không nhiễu 10s] 6.2V, -5.0°, kick +0.00 N, 10s: **NGÃ @ 0.30s** (final|x|=1.74 cm, max|x|=1.74 cm, max|θ|=15.13°)
- [Không nhiễu 10s] 6.2V, -3.0°, kick +0.00 N, 10s: **NGÃ @ 0.41s** (final|x|=2.18 cm, max|x|=2.18 cm, max|θ|=15.00°)
- [Không nhiễu 10s] 6.2V, -1.0°, kick +0.00 N, 10s: **NGÃ @ 0.58s** (final|x|=2.54 cm, max|x|=2.54 cm, max|θ|=15.20°)
- [Không nhiễu 10s] 6.2V, +1.0°, kick +0.00 N, 10s: **NGÃ @ 0.58s** (final|x|=2.55 cm, max|x|=2.55 cm, max|θ|=15.50°)
- [Không nhiễu 10s] 6.2V, +3.0°, kick +0.00 N, 10s: **NGÃ @ 0.41s** (final|x|=2.24 cm, max|x|=2.24 cm, max|θ|=15.38°)
- [Không nhiễu 10s] 6.2V, +5.0°, kick +0.00 N, 10s: **NGÃ @ 0.30s** (final|x|=1.74 cm, max|x|=1.74 cm, max|θ|=15.13°)
- [Chạy dài không nhiễu (25–30s)] 6.0V, -5.0°, kick +0.00 N, 25s: **NGÃ @ 0.29s** (final|x|=1.65 cm, max|x|=1.65 cm, max|θ|=15.20°)
- [Chạy dài không nhiễu (25–30s)] 6.0V, +5.0°, kick +0.00 N, 25s: **NGÃ @ 0.29s** (final|x|=1.65 cm, max|x|=1.65 cm, max|θ|=15.23°)
- [Chạy dài không nhiễu (25–30s)] 5.8V, -1.0°, kick +0.00 N, 30s: **NGÃ @ 0.57s** (final|x|=2.31 cm, max|x|=2.31 cm, max|θ|=15.27°)
- [Chạy dài không nhiễu (25–30s)] 6.2V, +1.0°, kick +0.00 N, 30s: **NGÃ @ 0.59s** (final|x|=2.56 cm, max|x|=2.56 cm, max|θ|=15.28°)
- [Cú đẩy 0°] 6.0V, +0.0°, kick +0.50 N, 10s: **NGÃ @ 2.27s** (final|x|=1.42 cm, max|x|=1.42 cm, max|θ|=15.09°)
- [Cú đẩy 0°] 6.0V, +0.0°, kick -0.50 N, 10s: **NGÃ @ 2.27s** (final|x|=1.42 cm, max|x|=1.42 cm, max|θ|=15.09°)

---

### BÁO CÁO ĐÁNH GIÁ ĐỘC LẬP CHÙM BÀI TEST TOÀN DIỆN
- **Tổng số ca kiểm thử:** 98 kịch bản (92 ca 10s + 6 ca dài 20–30s, Seed cố định)
- **Cổng kiểm tra STM32 (`real_robot`):** **CHƯA ĐẠT (Chặn ghi đè STM32)**
  - [✗] Không nhiễu 10s: ngã 18/18, giữ VT 0/18
  - [✗] Chạy dài không nhiễu (25–30s): ngã 4/4, giữ VT 0/4
  - [✗] Cú đẩy 0° (+0.5/-0.5 N): ngã 2/2, giữ VT 0/2 (Ngã hết)
  - [✓] Anti-15Hz Kd_eff: 0.72 <= 12.0 PWM/(°/s)
  - [✗] Anti-15Hz HF_PWM (8–30 Hz): 999.0 <= 100.0
- **Tỷ lệ ngã (Fall Rate):** 100.0% (98/98 bài ngã)
- **Giữ vị trí đạt (|θ| ≤ 1.0°, |x| ≤ 2 cm trong 2s cuối):** 0/98 ca (0.0%)
- **Sai số vị trí cuối (các ca sống sót):** TB 100.00 cm (Xấu nhất: 100.00 cm)
- **Độ lệch vị trí cực đại TB:** 100.00 cm (Xấu nhất: 100.00 cm)
- **Thời gian ổn định TB (trên ca đạt):** Không đạt
- **Độ mượt & Chống rung 15 Hz:** RMS PWM = 999.0 | RMS ΔPWM = 999.0 | HF PWM (8–30 Hz) = 999.0 (Max: 999.0) | HF θ = 99.000°
- **Độ lợi tuyến tính hóa tại gốc (`obs=0`):** `Kp = 7.59 PWM/°`, `Kd_eff = 0.72 PWM/(°/s)` (curr=0.72, prev=0.00), `Kx = -2.03 PWM/cm`, `PWM(0) = +0.000`

#### Phân Tích Theo Nhóm Kịch Bản (Không nhiễu / Có nhiễu / Chạy dài 20–30s)
| Nhóm kịch bản | Số ca | Ngã | Giữ VT (2s cuối) | Max X (TB / Xấu nhất) | Final X (TB / Xấu nhất) | HF PWM (8–30 Hz) | Settle TB |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Không nhiễu 10s (kick = 0 N) | 18 | 18/18 (100.0%) | 0/18 (0.0%) | Ngã hết | Ngã hết | 999.0 | Không đạt |
| Có nhiễu 10s | 74 | 74/74 (100.0%) | 0/74 (0.0%) | Ngã hết | Ngã hết | 999.0 | Không đạt |
| Chạy dài 20–30s (bắt trôi chậm) | 6 | 6/6 (100.0%) | 0/6 (0.0%) | Ngã hết | Ngã hết | 999.0 | Không đạt |

#### Các kịch bản 10s tại điện áp danh định 6.0V
| Góc đầu | Nhiễu (N) | Pin | Sống sót | Max Theta | Max X | Final X | Giữ VT | HF PWM | RMS ΔPWM |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| -5.0° | +0.00 N | 6.0V | NGÃ (0.29s) | 15.21° | 1.6 cm | 1.65 cm | KHÔNG ĐẠT | 68.1 | 17.5 |
| -3.0° | +0.00 N | 6.0V | NGÃ (0.40s) | 15.36° | 2.1 cm | 2.11 cm | KHÔNG ĐẠT | 57.4 | 11.4 |
| -1.0° | +0.00 N | 6.0V | NGÃ (0.58s) | 15.32° | 2.4 cm | 2.43 cm | KHÔNG ĐẠT | 47.5 | 5.6 |
| +1.0° | +0.00 N | 6.0V | NGÃ (0.58s) | 15.30° | 2.4 cm | 2.45 cm | KHÔNG ĐẠT | 47.3 | 5.6 |
| +3.0° | +0.00 N | 6.0V | NGÃ (0.40s) | 15.34° | 2.1 cm | 2.11 cm | KHÔNG ĐẠT | 57.3 | 11.5 |
| +5.0° | +0.00 N | 6.0V | NGÃ (0.29s) | 15.23° | 1.7 cm | 1.65 cm | KHÔNG ĐẠT | 68.3 | 17.5 |
| -5.0° | +0.40 N | 6.0V | NGÃ (0.29s) | 15.24° | 1.6 cm | 1.65 cm | KHÔNG ĐẠT | 68.1 | 17.5 |
| -3.0° | +0.40 N | 6.0V | NGÃ (0.40s) | 15.33° | 2.1 cm | 2.11 cm | KHÔNG ĐẠT | 57.2 | 11.6 |
| -1.0° | +0.40 N | 6.0V | NGÃ (0.58s) | 15.10° | 2.4 cm | 2.42 cm | KHÔNG ĐẠT | 47.1 | 5.6 |
| +1.0° | +0.40 N | 6.0V | NGÃ (0.58s) | 15.05° | 2.4 cm | 2.42 cm | KHÔNG ĐẠT | 47.4 | 5.6 |
| +3.0° | +0.40 N | 6.0V | NGÃ (0.40s) | 15.37° | 2.1 cm | 2.11 cm | KHÔNG ĐẠT | 57.0 | 11.5 |
| +5.0° | +0.40 N | 6.0V | NGÃ (0.29s) | 15.23° | 1.7 cm | 1.65 cm | KHÔNG ĐẠT | 68.2 | 17.5 |
| -5.0° | -0.40 N | 6.0V | NGÃ (0.29s) | 15.24° | 1.6 cm | 1.65 cm | KHÔNG ĐẠT | 68.1 | 17.5 |
| -3.0° | -0.40 N | 6.0V | NGÃ (0.40s) | 15.28° | 2.1 cm | 2.11 cm | KHÔNG ĐẠT | 57.2 | 11.5 |
| -1.0° | -0.40 N | 6.0V | NGÃ (0.58s) | 15.52° | 2.4 cm | 2.44 cm | KHÔNG ĐẠT | 47.7 | 5.6 |
| +1.0° | -0.40 N | 6.0V | NGÃ (0.58s) | 15.49° | 2.5 cm | 2.46 cm | KHÔNG ĐẠT | 47.3 | 5.7 |
| +3.0° | -0.40 N | 6.0V | NGÃ (0.40s) | 15.28° | 2.1 cm | 2.11 cm | KHÔNG ĐẠT | 57.3 | 11.6 |
| +5.0° | -0.40 N | 6.0V | NGÃ (0.29s) | 15.24° | 1.7 cm | 1.65 cm | KHÔNG ĐẠT | 68.3 | 17.5 |
| -5.0° | +0.70 N | 6.0V | NGÃ (0.29s) | 15.21° | 1.7 cm | 1.65 cm | KHÔNG ĐẠT | 68.0 | 17.4 |
| -3.0° | +0.70 N | 6.0V | NGÃ (0.40s) | 15.33° | 2.1 cm | 2.11 cm | KHÔNG ĐẠT | 57.1 | 11.5 |
| -1.0° | +0.70 N | 6.0V | NGÃ (0.58s) | 15.10° | 2.4 cm | 2.42 cm | KHÔNG ĐẠT | 47.1 | 5.6 |
| +1.0° | +0.70 N | 6.0V | NGÃ (0.58s) | 15.49° | 2.5 cm | 2.45 cm | KHÔNG ĐẠT | 47.2 | 5.7 |
| +3.0° | +0.70 N | 6.0V | NGÃ (0.40s) | 15.23° | 2.1 cm | 2.10 cm | KHÔNG ĐẠT | 57.3 | 11.5 |
| +5.0° | +0.70 N | 6.0V | NGÃ (0.29s) | 15.25° | 1.6 cm | 1.65 cm | KHÔNG ĐẠT | 68.1 | 17.4 |
| -5.0° | -0.70 N | 6.0V | NGÃ (0.29s) | 15.27° | 1.6 cm | 1.65 cm | KHÔNG ĐẠT | 68.1 | 17.5 |
| -3.0° | -0.70 N | 6.0V | NGÃ (0.40s) | 15.26° | 2.1 cm | 2.11 cm | KHÔNG ĐẠT | 57.4 | 11.4 |
| -1.0° | -0.70 N | 6.0V | NGÃ (0.58s) | 15.35° | 2.4 cm | 2.43 cm | KHÔNG ĐẠT | 47.8 | 5.6 |
| +1.0° | -0.70 N | 6.0V | NGÃ (0.58s) | 15.20° | 2.4 cm | 2.42 cm | KHÔNG ĐẠT | 47.2 | 5.6 |
| +3.0° | -0.70 N | 6.0V | NGÃ (0.40s) | 15.26° | 2.1 cm | 2.10 cm | KHÔNG ĐẠT | 57.3 | 11.6 |
| +5.0° | -0.70 N | 6.0V | NGÃ (0.29s) | 15.17° | 1.7 cm | 1.65 cm | KHÔNG ĐẠT | 68.0 | 17.5 |
| +0.0° | +0.50 N | 6.0V | NGÃ (2.27s) | 15.09° | 1.4 cm | 1.42 cm | KHÔNG ĐẠT | 22.8 | 5.0 |
| +0.0° | -0.50 N | 6.0V | NGÃ (2.27s) | 15.09° | 1.4 cm | 1.42 cm | KHÔNG ĐẠT | 22.8 | 4.9 |

#### Các kịch bản dài 20–30s (Kiểm tra trôi vị trí chậm)
| Thời lượng | Góc đầu | Nhiễu (N) | Pin | Sống sót | Max Theta | Max X | Final X | Giữ VT | HF PWM |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 25s | -5.0° | +0.0 N | 6.0V | NGÃ (0.29s) | 15.20° | 1.7 cm | 1.65 cm | KHÔNG ĐẠT | 68.2 |
| 25s | +5.0° | +0.0 N | 6.0V | NGÃ (0.29s) | 15.23° | 1.6 cm | 1.65 cm | KHÔNG ĐẠT | 68.4 |
| 20s | -3.0° | -0.4 N | 6.0V | NGÃ (0.40s) | 15.31° | 2.1 cm | 2.11 cm | KHÔNG ĐẠT | 57.2 |
| 20s | +3.0° | +0.4 N | 6.0V | NGÃ (0.40s) | 15.26° | 2.1 cm | 2.10 cm | KHÔNG ĐẠT | 57.0 |
| 30s | -1.0° | +0.0 N | 5.8V | NGÃ (0.57s) | 15.27° | 2.3 cm | 2.31 cm | KHÔNG ĐẠT | 47.9 |
| 30s | +1.0° | +0.0 N | 6.2V | NGÃ (0.59s) | 15.28° | 2.6 cm | 2.56 cm | KHÔNG ĐẠT | 46.6 |

#### Kiểm Chứng Sức Bền Sim-to-Real (Trễ 10–30 ms & Lệch ZERO)
| Kịch bản Stress | Sống sót | Max Theta | Final X | Giữ VT | HF PWM (8–30 Hz) |
|:---|:---:|:---:|:---:|:---:|:---:|
| Trễ 10 ms (-3°) | NGÃ (0.40s) | 15.32° | 2.11 cm | KHÔNG ĐẠT | 57.3 |
| Trễ 10 ms (+3°) | NGÃ (0.40s) | 15.30° | 2.11 cm | KHÔNG ĐẠT | 57.4 |
| Trễ 20 ms (-3°) | NGÃ (0.39s) | 15.34° | 1.96 cm | KHÔNG ĐẠT | 60.7 |
| Trễ 20 ms (+3°) | NGÃ (0.39s) | 15.47° | 1.96 cm | KHÔNG ĐẠT | 60.5 |
| Trễ 30 ms (-3°) | NGÃ (0.36s) | 15.10° | 1.75 cm | KHÔNG ĐẠT | 73.6 |
| Trễ 30 ms (+3°) | NGÃ (0.36s) | 15.06° | 1.75 cm | KHÔNG ĐẠT | 73.5 |
| Lệch ZERO -1.0° | 10.0s | 0.00° | 0.00 cm | ĐẠT | 1.8 |
| Lệch ZERO +1.0° | 10.0s | 0.00° | 0.00 cm | ĐẠT | 1.9 |
