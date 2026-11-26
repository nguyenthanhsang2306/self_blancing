### BÁO CÁO ĐÁNH GIÁ ĐỘC LẬP CHÙM BÀI TEST TOÀN DIỆN
- **Tổng số ca kiểm thử:** 98 kịch bản (92 ca 10s [gồm 90 ma trận + 2 ca 0° ±1.5 N] + 6 ca dài 20–30s, Seed cố định)
- **Cổng kiểm tra STM32 (`real_robot`):** **CHƯA ĐẠT (Chặn ghi đè STM32)**
  - [✗] Không nhiễu 10s: ngã 0/18, giữ VT 17/18
  - [✗] Chạy dài không nhiễu (25–30s): ngã 0/4, giữ VT 3/4
  - [✗] Cú đẩy 0° (±1.5 N): ngã 0/2, giữ VT 1/2 (Final X max 2.19 cm)
- **Tỷ lệ ngã (Fall Rate):** 24.5% (24/98 bài ngã)
- **Giữ vị trí đạt (|θ| ≤ 0.5°, |x| ≤ 2 cm trong 2s cuối):** 57/98 ca (58.2%)
- **Sai số vị trí cuối (các ca sống sót):** TB 1.21 cm (Xấu nhất: 2.59 cm)
- **Độ lệch vị trí cực đại TB:** 33.23 cm (Xấu nhất: 85.21 cm)
- **Thời gian ổn định TB (trên ca đạt):** 7.36 s
- **RMS PWM trung bình:** 117.8 / 999

#### Phân Tích Theo Nhóm Kịch Bản (Không nhiễu / Có nhiễu / Chạy dài 20–30s)
| Nhóm kịch bản | Số ca | Ngã | Giữ VT (2s cuối) | Max X (TB / Xấu nhất) | Final X (TB / Xấu nhất) | Settle TB (đạt) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Không nhiễu 10s (kick = 0 N) | 18 | 0/18 (0.0%) | 17/18 (94.4%) | 10.69 / 17.60 cm | 1.38 / 2.43 cm | 5.44s |
| Có nhiễu 10s (gồm 0° ±1.5 N) | 74 | 24/74 (32.4%) | 37/74 (50.0%) | 43.15 / 85.21 cm | 1.12 / 2.59 cm | 7.53s |
| Chạy dài 20–30s (bắt trôi chậm) | 6 | 0/6 (0.0%) | 3/6 (50.0%) | 18.09 / 32.83 cm | 1.47 / 1.97 cm | 16.27s |

#### Các kịch bản 10s tại điện áp danh định 7.4V (gồm 2 ca 0° ±1.5 N)
| Góc đầu | Nhiễu (N) | Pin | Sống sót | Max Theta | Max X | Final X | Giữ VT (2s cuối) | Settling | RMS PWM |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| -5.0° | +0.0 N | 7.4V | 10.0s | 5.02° | 17.4 cm | 1.42 cm | ĐẠT | 7.69s | 89 |
| -3.0° | +0.0 N | 7.4V | 10.0s | 3.01° | 10.9 cm | 0.92 cm | ĐẠT | 5.50s | 80 |
| -1.0° | +0.0 N | 7.4V | 10.0s | 1.00° | 4.3 cm | 1.89 cm | ĐẠT | 5.83s | 72 |
| +1.0° | +0.0 N | 7.4V | 10.0s | 1.00° | 4.3 cm | 1.88 cm | ĐẠT | 2.33s | 73 |
| +3.0° | +0.0 N | 7.4V | 10.0s | 3.01° | 10.9 cm | 2.43 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 80 |
| +5.0° | +0.0 N | 7.4V | 10.0s | 5.02° | 17.4 cm | 0.45 cm | ĐẠT | 5.50s | 89 |
| -5.0° | +1.0 N | 7.4V | 10.0s | 5.02° | 26.5 cm | 1.06 cm | ĐẠT | 7.34s | 130 |
| -3.0° | +1.0 N | 7.4V | 10.0s | 4.30° | 28.1 cm | 0.50 cm | ĐẠT | 7.45s | 126 |
| -1.0° | +1.0 N | 7.4V | 10.0s | 4.11° | 30.1 cm | 0.59 cm | ĐẠT | 7.58s | 120 |
| +1.0° | +1.0 N | 7.4V | 10.0s | 3.65° | 31.0 cm | 1.74 cm | ĐẠT | 7.49s | 117 |
| +3.0° | +1.0 N | 7.4V | 10.0s | 3.46° | 32.7 cm | 0.27 cm | ĐẠT | 7.70s | 121 |
| +5.0° | +1.0 N | 7.4V | 10.0s | 5.02° | 34.1 cm | 0.33 cm | ĐẠT | 7.62s | 125 |
| -5.0° | -1.0 N | 7.4V | 10.0s | 5.02° | 34.2 cm | 1.56 cm | ĐẠT | 7.59s | 125 |
| -3.0° | -1.0 N | 7.4V | 10.0s | 3.44° | 32.6 cm | 1.21 cm | ĐẠT | 7.62s | 121 |
| -1.0° | -1.0 N | 7.4V | 10.0s | 3.64° | 30.9 cm | 1.00 cm | ĐẠT | 7.53s | 117 |
| +1.0° | -1.0 N | 7.4V | 10.0s | 4.10° | 30.0 cm | 0.85 cm | ĐẠT | 7.52s | 120 |
| +3.0° | -1.0 N | 7.4V | 10.0s | 4.28° | 28.0 cm | 1.25 cm | ĐẠT | 7.46s | 125 |
| +5.0° | -1.0 N | 7.4V | 10.0s | 5.02° | 26.6 cm | 1.46 cm | ĐẠT | 7.33s | 131 |
| -5.0° | +2.0 N | 7.4V | NGÃ (2.13s) | 15.43° | 17.3 cm | 7.37 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 264 |
| -3.0° | +2.0 N | 7.4V | NGÃ (2.12s) | 15.00° | 10.8 cm | 4.11 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 249 |
| -1.0° | +2.0 N | 7.4V | NGÃ (2.12s) | 15.05° | 4.2 cm | 0.10 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 238 |
| +1.0° | +2.0 N | 7.4V | NGÃ (2.13s) | 15.38° | 5.9 cm | 5.90 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 241 |
| +3.0° | +2.0 N | 7.4V | NGÃ (2.13s) | 15.51° | 10.8 cm | 9.49 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 251 |
| +5.0° | +2.0 N | 7.4V | NGÃ (2.13s) | 15.61° | 17.4 cm | 13.05 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 263 |
| -5.0° | -2.0 N | 7.4V | NGÃ (2.12s) | 15.01° | 17.4 cm | 12.83 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 258 |
| -3.0° | -2.0 N | 7.4V | NGÃ (2.13s) | 15.47° | 10.7 cm | 9.33 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 252 |
| -1.0° | -2.0 N | 7.4V | NGÃ (2.13s) | 15.44° | 5.5 cm | 5.49 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 241 |
| +1.0° | -2.0 N | 7.4V | NGÃ (2.12s) | 15.10° | 4.4 cm | 0.43 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 238 |
| +3.0° | -2.0 N | 7.4V | NGÃ (2.13s) | 15.57° | 10.8 cm | 3.83 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 253 |
| +5.0° | -2.0 N | 7.4V | NGÃ (2.13s) | 15.44° | 17.3 cm | 7.42 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 264 |
| +0.0° | +1.5 N | 7.4V | 10.0s | 7.07° | 53.5 cm | 1.49 cm | ĐẠT | 7.93s | 152 |
| +0.0° | -1.5 N | 7.4V | 10.0s | 7.08° | 53.5 cm | 2.19 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 152 |

#### Các kịch bản dài 20–30s (Kiểm tra trôi vị trí chậm)
| Thời lượng | Góc đầu | Nhiễu (N) | Pin | Sống sót | Max Theta | Max X | Final X | Giữ VT (2s cuối) | Settling | RMS PWM |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 25s | -5.0° | +0.0 N | 7.4V | 25.0s | 5.02° | 17.4 cm | 1.34 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 77 |
| 25s | +5.0° | +0.0 N | 7.4V | 25.0s | 5.02° | 17.4 cm | 1.73 cm | ĐẠT | 22.98s | 78 |
| 20s | -3.0° | -1.0 N | 7.4V | 20.0s | 3.45° | 32.8 cm | 1.70 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 98 |
| 20s | +3.0° | +1.0 N | 7.4V | 20.0s | 3.44° | 32.6 cm | 1.97 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 98 |
| 30s | -1.0° | +0.0 N | 7.2V | 30.0s | 1.00° | 4.3 cm | 1.36 cm | ĐẠT | 23.54s | 71 |
| 30s | +1.0° | +0.0 N | 8.4V | 30.0s | 1.00° | 4.0 cm | 0.72 cm | ĐẠT | 2.27s | 65 |

## Deploy Gate (`real_robot`) Breakdown
- gate_ok: False
- [✗] Không nhiễu 10s: ngã 0/18, giữ VT 17/18
- [✗] Chạy dài không nhiễu (25–30s): ngã 0/4, giữ VT 3/4
- [✗] Cú đẩy 0° (±1.5 N): ngã 0/2, giữ VT 1/2 (Final X max 2.19 cm)

## Three Missing Cases in `real_robot` Deploy Gate (21/24 passed)
- **10s no-kick #35 (7.4V, +3.0deg, 0N)** (seed=5035): max|theta|_2s=0.248deg (out_th=0/400), max|x|_2s=2.43cm (out_x=105/400), range=[-1.21, +2.43]cm, mean_x_2s=+0.98cm, final_x=+2.43cm
- **Long no-kick #1 (7.4V, -5.0deg, 0N, 25s)** (seed=6001): max|theta|_2s=0.270deg (out_th=0/400), max|x|_2s=2.01cm (out_x=20/400), range=[-2.01, +1.34]cm, mean_x_2s=-0.79cm, final_x=+1.34cm
- **Zero-deg kick #2 (7.4V, 0.0deg, -1.5N, 10s)** (seed=5502): max|theta|_2s=0.317deg (out_th=0/400), max|x|_2s=2.19cm (out_x=27/400), range=[-2.19, -0.62]cm, mean_x_2s=-1.20cm, final_x=-2.19cm

## Fallen Cases (24/98)
- vbat=7.2V th0=-5.0deg kick=+2.00N dur=10s survive=2.12s
- vbat=7.2V th0=-3.0deg kick=+2.00N dur=10s survive=2.12s
- vbat=7.2V th0=-1.0deg kick=+2.00N dur=10s survive=2.12s
- vbat=7.2V th0=+1.0deg kick=+2.00N dur=10s survive=2.12s
- vbat=7.2V th0=+3.0deg kick=+2.00N dur=10s survive=2.12s
- vbat=7.2V th0=+5.0deg kick=+2.00N dur=10s survive=2.12s
- vbat=7.2V th0=-5.0deg kick=-2.00N dur=10s survive=2.12s
- vbat=7.2V th0=-3.0deg kick=-2.00N dur=10s survive=2.12s
- vbat=7.2V th0=-1.0deg kick=-2.00N dur=10s survive=2.12s
- vbat=7.2V th0=+1.0deg kick=-2.00N dur=10s survive=2.12s
- vbat=7.2V th0=+3.0deg kick=-2.00N dur=10s survive=2.12s
- vbat=7.2V th0=+5.0deg kick=-2.00N dur=10s survive=2.12s
- vbat=7.4V th0=-5.0deg kick=+2.00N dur=10s survive=2.13s
- vbat=7.4V th0=-3.0deg kick=+2.00N dur=10s survive=2.12s
- vbat=7.4V th0=-1.0deg kick=+2.00N dur=10s survive=2.12s
- vbat=7.4V th0=+1.0deg kick=+2.00N dur=10s survive=2.13s
- vbat=7.4V th0=+3.0deg kick=+2.00N dur=10s survive=2.13s
- vbat=7.4V th0=+5.0deg kick=+2.00N dur=10s survive=2.13s
- vbat=7.4V th0=-5.0deg kick=-2.00N dur=10s survive=2.12s
- vbat=7.4V th0=-3.0deg kick=-2.00N dur=10s survive=2.13s
- vbat=7.4V th0=-1.0deg kick=-2.00N dur=10s survive=2.13s
- vbat=7.4V th0=+1.0deg kick=-2.00N dur=10s survive=2.12s
- vbat=7.4V th0=+3.0deg kick=-2.00N dur=10s survive=2.13s
- vbat=7.4V th0=+5.0deg kick=-2.00N dur=10s survive=2.13s

## Survived But Failed Position Hold (17/98)
- vbat=7.4V th0=+3.0deg kick=+0.00N dur=10s final_x=2.43cm final_deg=0.25deg
- vbat=8.4V th0=-5.0deg kick=+2.00N dur=10s final_x=2.43cm final_deg=0.02deg
- vbat=8.4V th0=-3.0deg kick=+2.00N dur=10s final_x=2.13cm final_deg=0.04deg
- vbat=8.4V th0=-1.0deg kick=+2.00N dur=10s final_x=0.68cm final_deg=0.12deg
- vbat=8.4V th0=+1.0deg kick=+2.00N dur=10s final_x=0.32cm final_deg=0.03deg
- vbat=8.4V th0=+3.0deg kick=+2.00N dur=10s final_x=2.51cm final_deg=0.02deg
- vbat=8.4V th0=+5.0deg kick=+2.00N dur=10s final_x=0.40cm final_deg=0.04deg
- vbat=8.4V th0=-5.0deg kick=-2.00N dur=10s final_x=2.51cm final_deg=0.03deg
- vbat=8.4V th0=-3.0deg kick=-2.00N dur=10s final_x=1.90cm final_deg=0.01deg
- vbat=8.4V th0=-1.0deg kick=-2.00N dur=10s final_x=0.73cm final_deg=0.13deg
- vbat=8.4V th0=+1.0deg kick=-2.00N dur=10s final_x=2.13cm final_deg=0.03deg
- vbat=8.4V th0=+3.0deg kick=-2.00N dur=10s final_x=1.53cm final_deg=0.02deg
- vbat=8.4V th0=+5.0deg kick=-2.00N dur=10s final_x=2.59cm final_deg=0.19deg
- vbat=7.4V th0=+0.0deg kick=-1.50N dur=10s final_x=2.19cm final_deg=0.08deg
- vbat=7.4V th0=-5.0deg kick=+0.00N dur=25s final_x=1.34cm final_deg=0.11deg
- vbat=7.4V th0=-3.0deg kick=-1.00N dur=20s final_x=1.70cm final_deg=0.20deg
- vbat=7.4V th0=+3.0deg kick=+1.00N dur=20s final_x=1.97cm final_deg=0.24deg
