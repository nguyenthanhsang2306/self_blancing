# BÁO CÁO SO SÁNH CHECKPOINT A/B (98 KỊCH BẢN ĐỘC LẬP)

- **Deploy Gate kiểm tra STM32:** `real_robot`


## 1. Bảng Xếp Hạng Tổng Thể (98 kịch bản)

| Hạng | Checkpoint | Ngã | Giữ VT (2s cuối) | Max X (TB / Xấu nhất) | Final X (TB / Xấu nhất) | Settle TB (đạt) | RMS PWM | Cổng STM32 |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| #1 | best_policy_wpos_030.npz | 24/98 (24.5%) | 0/98 (0.0%) | 33.32 / 87.28 cm | 2.40 / 4.86 cm | Không đạt | 118.0 | CHẶN |
| #2 | best_policy_wpos_030_recenter.npz | 36/98 (36.7%) | 0/98 (0.0%) | 54.79 / 99.36 cm | 47.17 / 99.36 cm | Không đạt | 133.1 | CHẶN |
| #3 | best_policy_wpos_030_10s.npz | 59/98 (60.2%) | 0/98 (0.0%) | 59.01 / 92.78 cm | 39.89 / 92.78 cm | Không đạt | 159.6 | CHẶN |


## 2. So Sánh Theo Nhóm Kịch Bản (Không nhiễu / Có nhiễu / Chạy dài 20–30s)

| Checkpoint | Nhóm kịch bản | Ngã | Giữ VT (2s cuối) | Max X (TB / Xấu nhất) | Final X (TB / Xấu nhất) | Settle TB |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| best_policy_wpos_030.npz | Không nhiễu 10s (0 N) | 0/18 (0.0%) | 0/18 (0.0%) | 10.82 / 18.21 cm | 2.41 / 4.35 cm | Không đạt |
| best_policy_wpos_030.npz | Có nhiễu 10s (gồm 0° ±1.5 N) | 24/74 (32.4%) | 0/74 (0.0%) | 43.22 / 87.28 cm | 2.41 / 4.86 cm | Không đạt |
| best_policy_wpos_030.npz | Chạy dài 20–30s | 0/6 (0.0%) | 0/6 (0.0%) | 18.27 / 34.16 cm | 2.22 / 3.93 cm | Không đạt |
| best_policy_wpos_030_recenter.npz | Không nhiễu 10s (0 N) | 0/18 (0.0%) | 0/18 (0.0%) | 55.31 / 85.61 cm | 53.95 / 85.61 cm | Không đạt |
| best_policy_wpos_030_recenter.npz | Có nhiễu 10s (gồm 0° ±1.5 N) | 31/74 (41.9%) | 0/74 (0.0%) | 54.50 / 99.36 cm | 44.08 / 99.36 cm | Không đạt |
| best_policy_wpos_030_recenter.npz | Chạy dài 20–30s | 5/6 (83.3%) | 0/6 (0.0%) | 57.74 / 57.74 cm | 57.74 / 57.74 cm | Không đạt |
| best_policy_wpos_030_10s.npz | Không nhiễu 10s (0 N) | 3/18 (16.7%) | 0/18 (0.0%) | 57.54 / 85.02 cm | 40.57 / 75.38 cm | Không đạt |
| best_policy_wpos_030_10s.npz | Có nhiễu 10s (gồm 0° ±1.5 N) | 52/74 (70.3%) | 0/74 (0.0%) | 59.05 / 92.78 cm | 38.49 / 92.78 cm | Không đạt |
| best_policy_wpos_030_10s.npz | Chạy dài 20–30s | 4/6 (66.7%) | 0/6 (0.0%) | 69.52 / 87.98 cm | 50.04 / 63.80 cm | Không đạt |


## 3. Đối Chiếu Riêng 2 Ca Cú Đẩy Từ 0° (±1.5 N @ 7.4V, 10s)

| Checkpoint | Góc đầu | Nhiễu | Sống sót | Max Theta | Max X | Final X | Giữ VT (2s cuối) | Settling |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| best_policy_wpos_030.npz | +0.0° | +1.5 N | 10.0s | 7.50° | 51.7 cm | 0.77 cm | KHÔNG ĐẠT | KHÔNG ĐẠT |
| best_policy_wpos_030.npz | +0.0° | -1.5 N | 10.0s | 6.93° | 55.5 cm | 4.43 cm | KHÔNG ĐẠT | KHÔNG ĐẠT |
| best_policy_wpos_030_recenter.npz | +0.0° | +1.5 N | 10.0s | 6.96° | 38.3 cm | 2.77 cm | KHÔNG ĐẠT | KHÔNG ĐẠT |
| best_policy_wpos_030_recenter.npz | +0.0° | -1.5 N | 10.0s | 7.37° | 92.5 cm | 92.47 cm | KHÔNG ĐẠT | KHÔNG ĐẠT |
| best_policy_wpos_030_10s.npz | +0.0° | +1.5 N | NGÃ (5.20s) | 11.79° | 100.3 cm | 100.26 cm | KHÔNG ĐẠT | KHÔNG ĐẠT |
| best_policy_wpos_030_10s.npz | +0.0° | -1.5 N | NGÃ (3.08s) | 6.22° | 100.1 cm | 100.07 cm | KHÔNG ĐẠT | KHÔNG ĐẠT |


---
## Chi Tiết Hạng #1: `outputs/checkpoints/best_policy_wpos_030.npz`

### BÁO CÁO ĐÁNH GIÁ ĐỘC LẬP CHÙM BÀI TEST TOÀN DIỆN
- **Tổng số ca kiểm thử:** 98 kịch bản (92 ca 10s [gồm 90 ma trận + 2 ca 0° ±1.5 N] + 6 ca dài 20–30s, Seed cố định)
- **Cổng kiểm tra STM32 (`real_robot`):** **CHƯA ĐẠT (Chặn ghi đè STM32)**
  - [✗] Không nhiễu 10s: ngã 0/18, giữ VT 0/18
  - [✗] Chạy dài không nhiễu (25–30s): ngã 0/4, giữ VT 0/4
  - [✗] Cú đẩy 0° (±1.5 N): ngã 0/2, giữ VT 0/2 (Final X max 4.43 cm)
- **Tỷ lệ ngã (Fall Rate):** 24.5% (24/98 bài ngã)
- **Giữ vị trí đạt (|θ| ≤ 0.5°, |x| ≤ 2 cm trong 2s cuối):** 0/98 ca (0.0%)
- **Sai số vị trí cuối (các ca sống sót):** TB 2.40 cm (Xấu nhất: 4.86 cm)
- **Độ lệch vị trí cực đại TB:** 33.32 cm (Xấu nhất: 87.28 cm)
- **Thời gian ổn định TB (trên ca đạt):** Không đạt
- **RMS PWM trung bình:** 118.0 / 999

#### Phân Tích Theo Nhóm Kịch Bản (Không nhiễu / Có nhiễu / Chạy dài 20–30s)
| Nhóm kịch bản | Số ca | Ngã | Giữ VT (2s cuối) | Max X (TB / Xấu nhất) | Final X (TB / Xấu nhất) | Settle TB (đạt) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Không nhiễu 10s (kick = 0 N) | 18 | 0/18 (0.0%) | 0/18 (0.0%) | 10.82 / 18.21 cm | 2.41 / 4.35 cm | Không đạt |
| Có nhiễu 10s (gồm 0° ±1.5 N) | 74 | 24/74 (32.4%) | 0/74 (0.0%) | 43.22 / 87.28 cm | 2.41 / 4.86 cm | Không đạt |
| Chạy dài 20–30s (bắt trôi chậm) | 6 | 0/6 (0.0%) | 0/6 (0.0%) | 18.27 / 34.16 cm | 2.22 / 3.93 cm | Không đạt |

#### Các kịch bản 10s tại điện áp danh định 7.4V (gồm 2 ca 0° ±1.5 N)
| Góc đầu | Nhiễu (N) | Pin | Sống sót | Max Theta | Max X | Final X | Giữ VT (2s cuối) | Settling | RMS PWM |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| -5.0° | +0.0 N | 7.4V | 10.0s | 5.02° | 18.0 cm | 3.23 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 89 |
| -3.0° | +0.0 N | 7.4V | 10.0s | 3.01° | 11.6 cm | 4.22 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 79 |
| -1.0° | +0.0 N | 7.4V | 10.0s | 1.00° | 5.2 cm | 4.23 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 72 |
| +1.0° | +0.0 N | 7.4V | 10.0s | 1.00° | 4.1 cm | 0.48 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 72 |
| +3.0° | +0.0 N | 7.4V | 10.0s | 3.01° | 10.3 cm | 0.12 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 80 |
| +5.0° | +0.0 N | 7.4V | 10.0s | 5.02° | 16.8 cm | 2.42 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 90 |
| -5.0° | +1.0 N | 7.4V | 10.0s | 5.02° | 25.3 cm | 0.92 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 130 |
| -3.0° | +1.0 N | 7.4V | 10.0s | 4.31° | 26.8 cm | 1.41 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 126 |
| -1.0° | +1.0 N | 7.4V | 10.0s | 4.10° | 28.5 cm | 2.10 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 120 |
| +1.0° | +1.0 N | 7.4V | 10.0s | 3.66° | 29.5 cm | 0.71 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 118 |
| +3.0° | +1.0 N | 7.4V | 10.0s | 3.51° | 31.4 cm | 2.31 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 122 |
| +5.0° | +1.0 N | 7.4V | 10.0s | 5.02° | 32.8 cm | 1.45 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 126 |
| -5.0° | -1.0 N | 7.4V | 10.0s | 5.02° | 35.5 cm | 3.14 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 125 |
| -3.0° | -1.0 N | 7.4V | 10.0s | 3.43° | 34.0 cm | 3.49 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 121 |
| -1.0° | -1.0 N | 7.4V | 10.0s | 3.64° | 32.4 cm | 3.46 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 117 |
| +1.0° | -1.0 N | 7.4V | 10.0s | 4.10° | 31.3 cm | 3.21 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 120 |
| +3.0° | -1.0 N | 7.4V | 10.0s | 4.28° | 29.3 cm | 3.47 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 125 |
| +5.0° | -1.0 N | 7.4V | 10.0s | 5.02° | 27.9 cm | 3.69 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 130 |
| -5.0° | +2.0 N | 7.4V | NGÃ (2.12s) | 15.37° | 17.9 cm | 9.03 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 256 |
| -3.0° | +2.0 N | 7.4V | NGÃ (2.12s) | 15.56° | 11.4 cm | 5.47 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 245 |
| -1.0° | +2.0 N | 7.4V | NGÃ (2.12s) | 15.63° | 5.3 cm | 2.13 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 235 |
| +1.0° | +2.0 N | 7.4V | NGÃ (2.12s) | 15.36° | 3.8 cm | 3.75 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 234 |
| +3.0° | +2.0 N | 7.4V | NGÃ (2.12s) | 15.43° | 10.2 cm | 7.77 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 244 |
| +5.0° | +2.0 N | 7.4V | NGÃ (2.12s) | 15.51° | 16.9 cm | 11.48 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 256 |
| -5.0° | -2.0 N | 7.4V | NGÃ (2.13s) | 15.15° | 18.0 cm | 14.37 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 264 |
| -3.0° | -2.0 N | 7.4V | NGÃ (2.14s) | 15.47° | 11.5 cm | 11.13 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 258 |
| -1.0° | -2.0 N | 7.4V | NGÃ (2.14s) | 15.44° | 7.4 cm | 7.45 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 248 |
| +1.0° | -2.0 N | 7.4V | NGÃ (2.13s) | 15.17° | 3.5 cm | 1.75 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 245 |
| +3.0° | -2.0 N | 7.4V | NGÃ (2.13s) | 15.07° | 10.2 cm | 2.43 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 255 |
| +5.0° | -2.0 N | 7.4V | NGÃ (2.14s) | 15.44° | 16.7 cm | 5.69 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 270 |
| +0.0° | +1.5 N | 7.4V | 10.0s | 7.50° | 51.7 cm | 0.77 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 155 |
| +0.0° | -1.5 N | 7.4V | 10.0s | 6.93° | 55.5 cm | 4.43 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 154 |

#### Các kịch bản dài 20–30s (Kiểm tra trôi vị trí chậm)
| Thời lượng | Góc đầu | Nhiễu (N) | Pin | Sống sót | Max Theta | Max X | Final X | Giữ VT (2s cuối) | Settling | RMS PWM |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 25s | -5.0° | +0.0 N | 7.4V | 25.0s | 5.02° | 18.0 cm | 1.11 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 78 |
| 25s | +5.0° | +0.0 N | 7.4V | 25.0s | 5.02° | 16.8 cm | 3.93 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 77 |
| 20s | -3.0° | -1.0 N | 7.4V | 20.0s | 3.44° | 34.2 cm | 3.87 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 98 |
| 20s | +3.0° | +1.0 N | 7.4V | 20.0s | 3.49° | 31.2 cm | 0.22 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 99 |
| 30s | -1.0° | +0.0 N | 7.2V | 30.0s | 1.00° | 5.4 cm | 0.34 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 70 |
| 30s | +1.0° | +0.0 N | 8.4V | 30.0s | 1.00° | 4.1 cm | 3.87 cm | KHÔNG ĐẠT | KHÔNG ĐẠT | 65 |


---
## Chi Tiết Hạng #2: `outputs/checkpoints/best_policy_wpos_030_recenter.npz`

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


---
## Chi Tiết Hạng #3: `outputs/checkpoints/best_policy_wpos_030_10s.npz`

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
