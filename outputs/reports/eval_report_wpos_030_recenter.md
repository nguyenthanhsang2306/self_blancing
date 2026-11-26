### BÁO CÁO ĐÁNH GIÁ ĐỘC LẬP CHÙM BÀI TEST TOÀN DIỆN
- **Tổng số ca kiểm thử:** 98 kịch bản (92 ca 10s [gồm 90 ma trận + 2 ca 0° ±1.5 N] + 6 ca dài 20–30s, Seed cố định)
- **Cổng kiểm tra STM32 (`real_robot`):** **CHƯA ĐẠT (Chặn ghi đè STM32)**
  - [✗] Không nhiễu 10s: ngã 0/18, giữ VT 0/18
  - [✗] Chạy dài không nhiễu (25–30s): ngã 4/4, giữ VT 0/4
  - [✗] Cú đẩy 0° (±1.5 N): ngã 0/2, giữ VT 0/2 (Final X max 92.47 cm)
- **Tỷ lệ ngã (Fall Rate):** 36.7% (36/98 bài ngã)
- **Giữ vị trí đạt (|θ| ≤ 0.5°, |x| ≤ 2 cm trong 2s cuối):** 0/98 ca (0.0%)
- **Sai số vị trí cuối (các ca sống sót):** TB 47.17 cm (Xấu nhất: 99.36 cm)
- **Độ lệch vị trí cực đại TB:** 54.79 cm (Xấu nhất: 99.36 cm)
- **Thời gian ổn định TB (trên ca đạt):** Không đạt
- **RMS PWM trung bình:** 133.1 / 999

#### Phân Tích Theo Nhóm Kịch Bản (Không nhiễu / Có nhiễu / Chạy dài 20–30s)
| Nhóm kịch bản | Số ca | Ngã | Giữ VT (2s cuối) | Max X (TB / Xấu nhất) | Final X (TB / Xấu nhất) | Settle TB (đạt) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Không nhiễu 10s (kick = 0 N) | 18 | 0/18 (0.0%) | 0/18 (0.0%) | 55.31 / 85.61 cm | 53.95 / 85.61 cm | Không đạt |
| Có nhiễu 10s (gồm 0° ±1.5 N) | 74 | 31/74 (41.9%) | 0/74 (0.0%) | 54.50 / 99.36 cm | 44.08 / 99.36 cm | Không đạt |
| Chạy dài 20–30s (bắt trôi chậm) | 6 | 5/6 (83.3%) | 0/6 (0.0%) | 57.74 / 57.74 cm | 57.74 / 57.74 cm | Không đạt |

#### Các kịch bản 10s tại điện áp danh định 7.4V (gồm 2 ca 0° ±1.5 N)
| Góc đầu | Nhiễu (N) | Pin | Sống sót | Max Theta | Max X | Final X | Giữ VT (2s cuối) | Settling | RMS PWM |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| -5.0° | +0.0 N | 7.4V | 10.0s | 5.03° | 85.6 cm | 85.61 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 111 |
| -3.0° | +0.0 N | 7.4V | 10.0s | 3.02° | 75.6 cm | 75.61 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 97 |
| -1.0° | +0.0 N | 7.4V | 10.0s | 1.01° | 67.9 cm | 67.89 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 86 |
| +1.0° | +0.0 N | 7.4V | 10.0s | 1.00° | 50.7 cm | 50.71 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 84 |
| +3.0° | +0.0 N | 7.4V | 10.0s | 3.01° | 30.5 cm | 30.46 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 96 |
| +5.0° | +0.0 N | 7.4V | 10.0s | 5.03° | 23.7 cm | 15.50 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 109 |
| -5.0° | +1.0 N | 7.4V | 10.0s | 5.75° | 49.7 cm | 49.73 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 155 |
| -3.0° | +1.0 N | 7.4V | 10.0s | 5.13° | 37.6 cm | 37.65 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 145 |
| -1.0° | +1.0 N | 7.4V | 10.0s | 4.62° | 25.4 cm | 25.36 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 136 |
| +1.0° | +1.0 N | 7.4V | 10.0s | 3.87° | 24.1 cm | 9.78 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 131 |
| +3.0° | +1.0 N | 7.4V | 10.0s | 3.57° | 31.5 cm | 5.07 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 135 |
| +5.0° | +1.0 N | 7.4V | 10.0s | 5.02° | 38.4 cm | 18.00 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 142 |
| -5.0° | -1.0 N | 7.4V | NGÃ (8.76s) | 5.03° | 100.1 cm | 100.06 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 147 |
| -3.0° | -1.0 N | 7.4V | 10.0s | 3.50° | 98.4 cm | 98.40 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 134 |
| -1.0° | -1.0 N | 7.4V | 10.0s | 3.91° | 84.7 cm | 84.72 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 131 |
| +1.0° | -1.0 N | 7.4V | 10.0s | 4.68° | 66.8 cm | 66.79 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 137 |
| +3.0° | -1.0 N | 7.4V | 10.0s | 5.16° | 51.9 cm | 51.91 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 145 |
| +5.0° | -1.0 N | 7.4V | 10.0s | 5.73° | 38.8 cm | 38.82 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 154 |
| -5.0° | +2.0 N | 7.4V | NGÃ (2.90s) | 15.04° | 77.1 cm | 77.07 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 331 |
| -3.0° | +2.0 N | 7.4V | NGÃ (2.16s) | 15.00° | 20.7 cm | 13.63 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 285 |
| -1.0° | +2.0 N | 7.4V | NGÃ (2.15s) | 15.07° | 12.5 cm | 8.62 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 265 |
| +1.0° | +2.0 N | 7.4V | NGÃ (2.16s) | 15.11° | 3.3 cm | 1.99 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 278 |
| +3.0° | +2.0 N | 7.4V | NGÃ (2.15s) | 15.19° | 13.5 cm | 8.61 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 282 |
| +5.0° | +2.0 N | 7.4V | NGÃ (2.14s) | 15.30° | 23.7 cm | 14.20 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 289 |
| -5.0° | -2.0 N | 7.4V | NGÃ (2.15s) | 15.23° | 30.7 cm | 28.20 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 292 |
| -3.0° | -2.0 N | 7.4V | NGÃ (2.16s) | 15.13° | 23.6 cm | 23.64 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 288 |
| -1.0° | -2.0 N | 7.4V | NGÃ (2.80s) | 14.73° | 100.6 cm | 100.57 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 306 |
| +1.0° | -2.0 N | 7.4V | NGÃ (2.16s) | 15.11° | 8.1 cm | 8.12 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 278 |
| +3.0° | -2.0 N | 7.4V | NGÃ (2.90s) | 14.98° | 100.1 cm | 100.07 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 322 |
| +5.0° | -2.0 N | 7.4V | NGÃ (2.89s) | 15.08° | 91.4 cm | 91.38 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 327 |
| +0.0° | +1.5 N | 7.4V | 10.0s | 6.96° | 38.3 cm | 2.77 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 171 |
| +0.0° | -1.5 N | 7.4V | 10.0s | 7.37° | 92.5 cm | 92.47 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 176 |

#### Các kịch bản dài 20–30s (Kiểm tra trôi vị trí chậm)
| Thời lượng | Góc đầu | Nhiễu (N) | Pin | Sống sót | Max Theta | Max X | Final X | Giữ VT (2s cuối) | Settling | RMS PWM |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 25s | -5.0° | +0.0 N | 7.4V | NGÃ (11.00s) | 5.03° | 100.0 cm | 100.00 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 109 |
| 25s | +5.0° | +0.0 N | 7.4V | NGÃ (19.54s) | 5.02° | 100.0 cm | 100.01 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 99 |
| 20s | -3.0° | -1.0 N | 7.4V | NGÃ (10.12s) | 3.52° | 100.0 cm | 100.00 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 134 |
| 20s | +3.0° | +1.0 N | 7.4V | 20.0s | 3.56° | 57.7 cm | 57.74 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 111 |
| 30s | -1.0° | +0.0 N | 7.2V | NGÃ (12.78s) | 1.01° | 100.1 cm | 100.06 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 88 |
| 30s | +1.0° | +0.0 N | 8.4V | NGÃ (14.90s) | 1.00° | 100.0 cm | 100.00 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 82 |
