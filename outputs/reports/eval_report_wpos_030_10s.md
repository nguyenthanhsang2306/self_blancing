### BÁO CÁO ĐÁNH GIÁ ĐỘC LẬP CHÙM BÀI TEST TOÀN DIỆN
- **Tổng số ca kiểm thử:** 98 kịch bản (92 ca 10s [gồm 90 ma trận + 2 ca 0° ±1.5 N] + 6 ca dài 20–30s, Seed cố định)
- **Cổng kiểm tra STM32 (`real_robot`):** **CHƯA ĐẠT (Chặn ghi đè STM32)**
  - [✗] Không nhiễu 10s: ngã 3/18, giữ VT 0/18
  - [✗] Chạy dài không nhiễu (25–30s): ngã 3/4, giữ VT 0/4
  - [✗] Cú đẩy 0° (±1.5 N): ngã 2/2, giữ VT 0/2 (Ngã hết)
- **Tỷ lệ ngã (Fall Rate):** 60.2% (59/98 bài ngã)
- **Giữ vị trí đạt (|θ| ≤ 0.5°, |x| ≤ 2 cm trong 2s cuối):** 0/98 ca (0.0%)
- **Sai số vị trí cuối (các ca sống sót):** TB 39.89 cm (Xấu nhất: 92.78 cm)
- **Độ lệch vị trí cực đại TB:** 59.01 cm (Xấu nhất: 92.78 cm)
- **Thời gian ổn định TB (trên ca đạt):** Không đạt
- **RMS PWM trung bình:** 159.6 / 999

#### Phân Tích Theo Nhóm Kịch Bản (Không nhiễu / Có nhiễu / Chạy dài 20–30s)
| Nhóm kịch bản | Số ca | Ngã | Giữ VT (2s cuối) | Max X (TB / Xấu nhất) | Final X (TB / Xấu nhất) | Settle TB (đạt) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Không nhiễu 10s (kick = 0 N) | 18 | 3/18 (16.7%) | 0/18 (0.0%) | 57.54 / 85.02 cm | 40.57 / 75.38 cm | Không đạt |
| Có nhiễu 10s (gồm 0° ±1.5 N) | 74 | 52/74 (70.3%) | 0/74 (0.0%) | 59.05 / 92.78 cm | 38.49 / 92.78 cm | Không đạt |
| Chạy dài 20–30s (bắt trôi chậm) | 6 | 4/6 (66.7%) | 0/6 (0.0%) | 69.52 / 87.98 cm | 50.04 / 63.80 cm | Không đạt |

#### Các kịch bản 10s tại điện áp danh định 7.4V (gồm 2 ca 0° ±1.5 N)
| Góc đầu | Nhiễu (N) | Pin | Sống sót | Max Theta | Max X | Final X | Giữ VT (2s cuối) | Settling | RMS PWM |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| -5.0° | +0.0 N | 7.4V | NGÃ (8.60s) | 11.02° | 100.5 cm | 100.50 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 249 |
| -3.0° | +0.0 N | 7.4V | 10.0s | 6.61° | 71.7 cm | 11.09 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 180 |
| -1.0° | +0.0 N | 7.4V | 10.0s | 2.63° | 49.9 cm | 37.88 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 122 |
| +1.0° | +0.0 N | 7.4V | 10.0s | 2.45° | 48.3 cm | 48.25 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 118 |
| +3.0° | +0.0 N | 7.4V | 10.0s | 5.58° | 64.8 cm | 64.82 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 173 |
| +5.0° | +0.0 N | 7.4V | 10.0s | 12.24° | 76.8 cm | 54.64 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 259 |
| -5.0° | +1.0 N | 7.4V | NGÃ (3.71s) | 15.04° | 98.3 cm | 98.27 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 280 |
| -3.0° | +1.0 N | 7.4V | NGÃ (5.17s) | 10.54° | 100.4 cm | 100.38 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 251 |
| -1.0° | +1.0 N | 7.4V | NGÃ (8.70s) | 11.21° | 100.2 cm | 100.17 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 248 |
| +1.0° | +1.0 N | 7.4V | 10.0s | 6.58° | 60.9 cm | 3.16 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 187 |
| +3.0° | +1.0 N | 7.4V | 10.0s | 3.32° | 40.2 cm | 18.31 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 150 |
| +5.0° | +1.0 N | 7.4V | 10.0s | 5.57° | 39.8 cm | 35.65 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 140 |
| -5.0° | -1.0 N | 7.4V | 10.0s | 5.90° | 62.9 cm | 43.77 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 158 |
| -3.0° | -1.0 N | 7.4V | 10.0s | 4.31° | 66.4 cm | 66.43 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 153 |
| -1.0° | -1.0 N | 7.4V | 10.0s | 8.31° | 92.8 cm | 92.78 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 206 |
| +1.0° | -1.0 N | 7.4V | NGÃ (6.75s) | 9.36° | 100.3 cm | 100.27 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 229 |
| +3.0° | -1.0 N | 7.4V | NGÃ (5.49s) | 15.01° | 91.6 cm | 89.08 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 269 |
| +5.0° | -1.0 N | 7.4V | NGÃ (3.16s) | 7.26° | 100.4 cm | 100.41 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 246 |
| -5.0° | +2.0 N | 7.4V | NGÃ (2.08s) | 15.20° | 61.8 cm | 56.92 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 276 |
| -3.0° | +2.0 N | 7.4V | NGÃ (2.10s) | 15.02° | 41.7 cm | 38.83 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 256 |
| -1.0° | +2.0 N | 7.4V | NGÃ (2.12s) | 15.42° | 25.9 cm | 24.05 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 249 |
| +1.0° | +2.0 N | 7.4V | NGÃ (2.90s) | 14.69° | 100.1 cm | 100.12 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 351 |
| +3.0° | +2.0 N | 7.4V | NGÃ (3.00s) | 11.44° | 100.3 cm | 100.31 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 308 |
| +5.0° | +2.0 N | 7.4V | NGÃ (3.17s) | 8.74° | 100.0 cm | 100.03 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 288 |
| -5.0° | -2.0 N | 7.4V | NGÃ (2.79s) | 5.89° | 100.3 cm | 100.34 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 276 |
| -3.0° | -2.0 N | 7.4V | NGÃ (2.74s) | 8.59° | 100.3 cm | 100.25 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 285 |
| -1.0° | -2.0 N | 7.4V | NGÃ (2.69s) | 12.07° | 100.1 cm | 100.15 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 314 |
| +1.0° | -2.0 N | 7.4V | NGÃ (2.14s) | 15.23° | 11.2 cm | 11.15 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 263 |
| +3.0° | -2.0 N | 7.4V | NGÃ (2.12s) | 15.70° | 20.6 cm | 5.12 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 269 |
| +5.0° | -2.0 N | 7.4V | NGÃ (2.10s) | 16.00° | 39.7 cm | 21.96 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 288 |
| +0.0° | +1.5 N | 7.4V | NGÃ (5.20s) | 11.79° | 100.3 cm | 100.26 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 266 |
| +0.0° | -1.5 N | 7.4V | NGÃ (3.08s) | 6.22° | 100.1 cm | 100.07 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 211 |

#### Các kịch bản dài 20–30s (Kiểm tra trôi vị trí chậm)
| Thời lượng | Góc đầu | Nhiễu (N) | Pin | Sống sót | Max Theta | Max X | Final X | Giữ VT (2s cuối) | Settling | RMS PWM |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 25s | -5.0° | +0.0 N | 7.4V | NGÃ (8.60s) | 10.95° | 100.1 cm | 100.09 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 248 |
| 25s | +5.0° | +0.0 N | 7.4V | NGÃ (10.28s) | 12.40° | 100.8 cm | 100.79 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 259 |
| 20s | -3.0° | -1.0 N | 7.4V | NGÃ (17.02s) | 9.79° | 100.0 cm | 100.02 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 183 |
| 20s | +3.0° | +1.0 N | 7.4V | 20.0s | 9.19° | 88.0 cm | 63.80 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 181 |
| 30s | -1.0° | +0.0 N | 7.2V | NGÃ (19.34s) | 11.80° | 100.5 cm | 100.46 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 198 |
| 30s | +1.0° | +0.0 N | 8.4V | 30.0s | 1.37° | 51.1 cm | 36.28 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 101 |
