### BÁO CÁO ĐÁNH GIÁ ĐỘC LẬP CHÙM BÀI TEST TOÀN DIỆN
- **Tổng số ca kiểm thử:** 98 kịch bản (92 ca 10s [gồm 90 ma trận + 2 ca 0° ±1.5 N] + 6 ca dài 20–30s, Seed cố định)
- **Cổng kiểm tra STM32 (`real_robot`):** **CHƯA ĐẠT (Chặn ghi đè STM32)**
  - [✗] Không nhiễu 10s: ngã 0/18, giữ VT 0/18
  - [✗] Chạy dài không nhiễu (25–30s): ngã 0/4, giữ VT 0/4
  - [✗] Cú đẩy 0° (±1.5 N): ngã 0/2, giữ VT 0/2 (Final X max 1.76 cm)
- **Tỷ lệ ngã (Fall Rate):** 36.7% (36/98 bài ngã)
- **Giữ vị trí đạt (|θ| ≤ 0.5°, |x| ≤ 2 cm trong 2s cuối):** 0/98 ca (0.0%)
- **Sai số vị trí cuối (các ca sống sót):** TB 2.08 cm (Xấu nhất: 4.46 cm)
- **Độ lệch vị trí cực đại TB:** 30.23 cm (Xấu nhất: 88.20 cm)
- **Thời gian ổn định TB (trên ca đạt):** Không đạt
- **RMS PWM trung bình:** 161.2 / 999

#### Phân Tích Theo Nhóm Kịch Bản (Không nhiễu / Có nhiễu / Chạy dài 20–30s)
| Nhóm kịch bản | Số ca | Ngã | Giữ VT (2s cuối) | Max X (TB / Xấu nhất) | Final X (TB / Xấu nhất) | Settle TB (đạt) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Không nhiễu 10s (kick = 0 N) | 18 | 0/18 (0.0%) | 0/18 (0.0%) | 13.36 / 20.49 cm | 1.66 / 3.65 cm | Không đạt |
| Có nhiễu 10s (gồm 0° ±1.5 N) | 74 | 36/74 (48.6%) | 0/74 (0.0%) | 39.67 / 88.20 cm | 2.33 / 4.46 cm | Không đạt |
| Chạy dài 20–30s (bắt trôi chậm) | 6 | 0/6 (0.0%) | 0/6 (0.0%) | 21.06 / 36.27 cm | 1.76 / 2.96 cm | Không đạt |

#### Các kịch bản 10s tại điện áp danh định 6.0V (gồm 2 ca 0° ±1.5 N)
| Góc đầu | Nhiễu (N) | Pin | Sống sót | Max Theta | Max X | Final X | Giữ VT (2s cuối) | Settling | RMS PWM |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| -5.0° | +0.0 N | 6.0V | 10.0s | 5.03° | 20.1 cm | 0.16 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 135 |
| -3.0° | +0.0 N | 6.0V | 10.0s | 3.03° | 13.2 cm | 1.14 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 126 |
| -1.0° | +0.0 N | 6.0V | 10.0s | 1.17° | 6.8 cm | 3.07 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 119 |
| +1.0° | +0.0 N | 6.0V | 10.0s | 1.16° | 6.9 cm | 3.51 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 119 |
| +3.0° | +0.0 N | 6.0V | 10.0s | 3.03° | 13.1 cm | 1.06 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 126 |
| +5.0° | +0.0 N | 6.0V | 10.0s | 5.04° | 20.1 cm | 0.25 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 135 |
| -5.0° | +1.0 N | 6.0V | 10.0s | 6.51° | 36.2 cm | 1.08 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 188 |
| -3.0° | +1.0 N | 6.0V | 10.0s | 6.25° | 37.6 cm | 1.38 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 182 |
| -1.0° | +1.0 N | 6.0V | 10.0s | 6.07° | 38.8 cm | 1.85 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 178 |
| +1.0° | +1.0 N | 6.0V | 10.0s | 4.63° | 35.0 cm | 3.35 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 167 |
| +3.0° | +1.0 N | 6.0V | 10.0s | 5.05° | 36.2 cm | 3.59 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 172 |
| +5.0° | +1.0 N | 6.0V | 10.0s | 5.31° | 37.5 cm | 3.40 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 177 |
| -5.0° | -1.0 N | 6.0V | 10.0s | 5.32° | 37.6 cm | 3.67 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 177 |
| -3.0° | -1.0 N | 6.0V | 10.0s | 5.00° | 36.1 cm | 3.45 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 171 |
| -1.0° | -1.0 N | 6.0V | 10.0s | 4.60° | 35.1 cm | 2.91 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 167 |
| +1.0° | -1.0 N | 6.0V | 10.0s | 6.07° | 38.7 cm | 1.72 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 178 |
| +3.0° | -1.0 N | 6.0V | 10.0s | 6.23° | 37.5 cm | 1.24 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 182 |
| +5.0° | -1.0 N | 6.0V | 10.0s | 6.50° | 36.3 cm | 1.12 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 188 |
| -5.0° | +2.0 N | 6.0V | NGÃ (2.10s) | 15.12° | 20.0 cm | 7.18 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 266 |
| -3.0° | +2.0 N | 6.0V | NGÃ (2.10s) | 15.45° | 13.1 cm | 4.16 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 250 |
| -1.0° | +2.0 N | 6.0V | NGÃ (2.10s) | 15.89° | 6.9 cm | 2.51 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 238 |
| +1.0° | +2.0 N | 6.0V | NGÃ (2.10s) | 15.08° | 7.0 cm | 4.60 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 234 |
| +3.0° | +2.0 N | 6.0V | NGÃ (2.10s) | 15.50° | 13.1 cm | 6.43 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 249 |
| +5.0° | +2.0 N | 6.0V | NGÃ (2.10s) | 15.80° | 20.1 cm | 9.39 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 268 |
| -5.0° | -2.0 N | 6.0V | NGÃ (2.10s) | 15.78° | 20.1 cm | 9.39 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 267 |
| -3.0° | -2.0 N | 6.0V | NGÃ (2.10s) | 15.49° | 13.1 cm | 6.46 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 249 |
| -1.0° | -2.0 N | 6.0V | NGÃ (2.10s) | 15.11° | 6.9 cm | 4.38 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 234 |
| +1.0° | -2.0 N | 6.0V | NGÃ (2.10s) | 15.86° | 6.9 cm | 2.30 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 238 |
| +3.0° | -2.0 N | 6.0V | NGÃ (2.10s) | 15.40° | 13.0 cm | 4.07 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 250 |
| +5.0° | -2.0 N | 6.0V | NGÃ (2.10s) | 15.11° | 20.0 cm | 7.09 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 267 |
| +0.0° | +1.5 N | 6.0V | 10.0s | 13.61° | 88.0 cm | 1.54 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 270 |
| +0.0° | -1.5 N | 6.0V | 10.0s | 13.63° | 88.2 cm | 1.76 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 271 |

#### Các kịch bản dài 20–30s (Kiểm tra trôi vị trí chậm)
| Thời lượng | Góc đầu | Nhiễu (N) | Pin | Sống sót | Max Theta | Max X | Final X | Giữ VT (2s cuối) | Settling | RMS PWM |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 25s | -5.0° | +0.0 N | 6.0V | 25.0s | 5.04° | 20.1 cm | 2.96 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 125 |
| 25s | +5.0° | +0.0 N | 6.0V | 25.0s | 5.04° | 20.1 cm | 2.91 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 125 |
| 20s | -3.0° | -1.0 N | 6.0V | 20.0s | 5.03° | 36.3 cm | 0.13 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 147 |
| 20s | +3.0° | +1.0 N | 6.0V | 20.0s | 5.01° | 36.0 cm | 0.48 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 147 |
| 30s | -1.0° | +0.0 N | 5.8V | 30.0s | 1.21° | 7.1 cm | 2.78 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 121 |
| 30s | +1.0° | +0.0 N | 6.2V | 30.0s | 1.13° | 6.8 cm | 1.30 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 116 |
