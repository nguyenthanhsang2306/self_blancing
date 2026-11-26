# CHẨN ĐOÁN 18 CA KHÔNG NHIỄU — `outputs/checkpoints/best_policy_wpos_030.npz`

- **Ngưỡng giữ vị trí đạt (2 giây cuối, `t = 8.0–10.0s`):** `|θ| ≤ 0.50°` và `|x| ≤ 2.00 cm` (không ngã).
- **Tổng kết 18 ca:** `0/18` đạt giữ vị trí.
  - **Số ca trượt vì góc (`max|θ|_2s > 0.50°`):** `0/18` (toàn bộ 18 ca đều nằm trong `0.208° – 0.283°`).
  - **Số ca trượt vì vị trí (`max|x|_2s > 2.00 cm`):** `18/18` (`2.08 cm – 4.44 cm`).

## 1. Bảng Chi Tiết 18 Ca Không Nhiễu (10s, Kick = 0 N)

| Pin | Góc đầu | Seed | Max \|θ\| (2s cuối) | Max \|x\| (2s cuối) | Dải x trong 2s cuối | Final x (t=10s) | Lý do trượt |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 7.2V | -5.0° | 5001 | 0.264° | 4.04 cm | [-4.04, -2.17] cm | -2.17 cm | Vị trí |
| 7.2V | -3.0° | 5002 | 0.256° | 4.33 cm | [-4.33, -1.02] cm | -4.22 cm | Vị trí |
| 7.2V | -1.0° | 5003 | 0.254° | 4.35 cm | [-4.35, -0.66] cm | -4.35 cm | Vị trí |
| 7.2V | +1.0° | 5004 | 0.261° | 4.20 cm | [-4.20, -0.73] cm | -0.73 cm | Vị trí |
| 7.2V | +3.0° | 5005 | 0.261° | 3.35 cm | [-3.35, -0.61] cm | -1.07 cm | Vị trí |
| 7.2V | +5.0° | 5006 | 0.245° | 2.28 cm | [-2.28, -0.41] cm | -1.51 cm | Vị trí |
| 7.4V | -5.0° | 5031 | 0.283° | 3.90 cm | [-3.90, -1.12] cm | -3.23 cm | Vị trí |
| 7.4V | -3.0° | 5032 | 0.244° | 4.44 cm | [-4.44, -1.50] cm | -4.22 cm | Vị trí |
| 7.4V | -1.0° | 5033 | 0.254° | 4.23 cm | [-4.23, -0.57] cm | -4.23 cm | Vị trí |
| 7.4V | +1.0° | 5034 | 0.249° | 4.06 cm | [-4.06, -0.48] cm | -0.48 cm | Vị trí |
| 7.4V | +3.0° | 5035 | 0.212° | 3.57 cm | [-3.57, +0.12] cm | +0.12 cm | Vị trí |
| 7.4V | +5.0° | 5036 | 0.275° | 2.42 cm | [-2.42, -0.44] cm | -2.42 cm | Vị trí |
| 8.4V | -5.0° | 5061 | 0.220° | 3.98 cm | [-3.98, -1.58] cm | -3.62 cm | Vị trí |
| 8.4V | -3.0° | 5062 | 0.224° | 3.85 cm | [-3.85, -1.27] cm | -3.60 cm | Vị trí |
| 8.4V | -1.0° | 5063 | 0.218° | 3.88 cm | [-3.88, -0.83] cm | -3.88 cm | Vị trí |
| 8.4V | +1.0° | 5064 | 0.212° | 3.75 cm | [-3.75, -0.67] cm | -0.67 cm | Vị trí |
| 8.4V | +3.0° | 5065 | 0.208° | 3.22 cm | [-3.22, -0.75] cm | -0.90 cm | Vị trí |
| 8.4V | +5.0° | 5066 | 0.219° | 2.08 cm | [-2.08, -0.68] cm | -2.06 cm | Vị trí |

## 2. Phân Tích Đoạn Cuối (4–10s) & Đối Chiếu 3 Đường PWM

- Các hình zoom đoạn cuối đã lưu tại:
  - `outputs/figures/diag_old030_tail_7p4V_neg3deg.png` (`-3.0°`, `7.4V`)
  - `outputs/figures/diag_old030_tail_7p4V_neg1deg.png` (`-1.0°`, `7.4V`)
  - `outputs/figures/diag_old030_tail_7p4V_pos3deg.png` (`+3.0°`, `7.4V`)
- **Quỹ đạo vị trí:** Xe **không trôi một chiều vô hạn**, mà **lắc chu kỳ chậm (~4.5 giây/chu kỳ)** với tâm lệch về phía âm quanh **`x ≈ -2.5 cm`** (biên độ khoảng `±1.8 đến ±2.2 cm`, cụ thể ở `t ≥ 5s`: `[-4.69, -0.66] cm`, `[-4.26, -0.55] cm`, `[-4.19, +0.85] cm`).
  - Tại `obs = 0`, mạng `best_policy_wpos_030.npz` xuất `action = +0.00380` (`u_raw = +4.93 PWM`), tạo điểm cân bằng lệch sang `x < 0` khoảng `-2.5 cm`.
- **Đối chiếu 3 đường PWM (`t ≥ 5s`):**
  - `u_ppo` (trước bù vùng chết) tự nó đã mang **dao động cao tần biên độ lớn (`[-28.5, +31.0] PWM`)** bám theo nhiễu đo và chu kỳ lắc chậm.
  - Khi `u_ppo` đi qua vùng chuyển tiếp deadband (`|pwm_int| <= 2` chiếm `8.5%–10.3%` số bước, đoạn `3..15` dốc `80*mag/15`, và `>= 15` cộng `80`), đường **Applied motor PWM** bị phóng đại nhảy bậc thành các xung đảo chiều `[-108, +111] PWM`, trong khi **Effective motor PWM** trên mô hình vẫn quanh `[-30.4, +33.7] PWM`.
