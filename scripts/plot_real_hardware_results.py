"""Render report-ready real-hardware figures from STM32L476RG logs.

Generates 3 PNG figures (300 DPI) in MATLAB_RL_Workspace/outputs/figures/:
  1. real_ppo_v3_185s_overview.png     -- 185 s live-tuning session (37,000 ticks @ 200 Hz, 0 falls)
  2. real_ppo_v3_param_tuning_bar.png   -- Internal PPO v3 RMS Th / X / PWM across live-tuned blocks (1 Hz [STA])
  3. real_stm32_dwt_timing.png          -- STM32L476RG DWT cycle budget, Per>5.5ms jitter & RL latency evolution
"""

import math
import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


LOG_185S = (
    r"C:\Users\Nguyen Thanh Sang\.gemini\antigravity\brain"
    r"\cfdb480f-e021-4aa7-93a4-7f5dd14165e3\.user_uploaded"
    r"\media_1796170524436_8f71cd22.txt"
)
LOG_PID_100HZ = (
    r"C:\Users\Nguyen Thanh Sang\.gemini\antigravity\brain"
    r"\cfdb480f-e021-4aa7-93a4-7f5dd14165e3\.user_uploaded"
    r"\media_1796167338835_689d3bdb.txt"
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "outputs", "figures"))


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.8,
        "grid.color": "#E5E7EB",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFAFA",
        "savefig.dpi": 300,
    })


def parse_185s_run(path):
    """Parse ONLY the post-reset 185 s [STA] run starting at 07:09:38 (Tot:0 -> 37000)."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    # Locate the second boot session starting at 07:09:38 ([BOOT] line before Tot:0)
    start_idx = None
    for i, line in enumerate(lines):
        if "07:09:38" in line and "[BOOT]" in line:
            start_idx = i
            break
    if start_idx is None:
        for i, line in enumerate(lines):
            if "07:09:38" in line and "[STA]" in line and line.rstrip().endswith("Tot:0"):
                start_idx = max(0, i - 3)
                break
    if start_idx is None:
        raise RuntimeError("Could not find 07:09:38 session start in 185s log.")

    cfg = {"dead": 105, "ramp": 90, "boost": 1.00, "lpf": 0.50, "zero": 5.60}
    samples = []

    re_pid = re.compile(r"ZERO=([-\d.]+).*DEAD=(\d+)\s+RAMP=(\d+)")
    re_ctrl = re.compile(r"MODE=(\d+)\s+BOOST=([-\d.]+)\s+LPF=([-\d.]+)")
    re_sta = re.compile(
        r"^(\d\d:\d\d:\d\d).*\[STA\] Arm:(\d)\(([^)]+)\) Mod:(\d)\s+"
        r"Th:([-\d.]+)\s+X:\s*([-\d]+)mm\s+PWM:\s*([-\d]+)\s*\|"
        r"\s*Loop:\s*(\d+)us Max:\s*(\d+)us\s+PerMin:\s*(\d+)us\s+PerMax:\s*(\d+)us\s*\(IMU:\s*(\d+)us MaxIMU:\s*(\d+)us\s+"
        r"Ctrl:\s*(\d+)us\s+RL:\s*(\d+)us MaxRL:\s*(\d+)us\)\s+"
        r"Exec>5ms:(\d+)\s+Per>5\.5ms:(\d+)\s+Tot:(\d+)"
    )

    for line in lines[start_idx:]:
        s = line.strip()
        m_pid = re_pid.search(s)
        if m_pid:
            cfg["zero"] = float(m_pid.group(1))
            cfg["dead"] = int(m_pid.group(2))
            cfg["ramp"] = int(m_pid.group(3))
        m_ctrl = re_ctrl.search(s)
        if m_ctrl:
            cfg["boost"] = float(m_ctrl.group(2))
            cfg["lpf"] = float(m_ctrl.group(3))
        m_sta = re_sta.search(s)
        if m_sta:
            (
                ts, arm, reason, mod, th, xmm, pwm,
                loop_us, max_loop_us, per_min_us, per_max_us, imu_us, max_imu_us,
                ctrl_us, rl_us, max_rl_us, exec_ov, per_ov, tot
            ) = m_sta.groups()
            samples.append({
                "ts": ts,
                "t": int(tot) * 0.005,
                "tot": int(tot),
                "th": float(th),
                "x_mm": int(xmm),
                "pwm": int(pwm),
                "loop_us": int(loop_us),
                "max_loop_us": int(max_loop_us),
                "per_min_us": int(per_min_us),
                "per_max_us": int(per_max_us),
                "imu_us": int(imu_us),
                "max_imu_us": int(max_imu_us),
                "ctrl_us": int(ctrl_us),
                "rl_us": int(rl_us),
                "max_rl_us": int(max_rl_us),
                "exec_ov": int(exec_ov),
                "per_ov": int(per_ov),
                "dead": cfg["dead"],
                "ramp": cfg["ramp"],
                "boost": cfg["boost"],
                "lpf": cfg["lpf"],
                "zero": cfg["zero"],
            })

    if not samples:
        raise RuntimeError("No [STA] samples parsed from 07:09:38 session.")
    return samples


def parse_pid_steady_state(path):
    """Parse MODE=0 Cascade PID steady-state segment (skipping first 200 samples)."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    mode = None
    zero = 5.60
    pid_rows = []
    re_zero = re.compile(r"ZERO=([-\d.]+)")
    re_mode = re.compile(r"MODE=(\d+)")
    re_f = re.compile(
        r"^(\d\d:\d\d:\d\d).*?F,(\d+),([-\d.]+),([-\d.]+),([-\d]+),([-\d]+),([-\d.]+),([-\d.]+),([-\d.]+)"
    )
    for line in lines:
        s = line.strip()
        mz = re_zero.search(s)
        if mz:
            zero = float(mz.group(1))
        mm = re_mode.search(s)
        if mm:
            mode = int(mm.group(1))
        mf = re_f.search(s)
        if mf and mode == 0:
            ts, tick, ang, rate, a, b, x_cm, v, tref = mf.groups()
            pid_rows.append({
                "ts": ts,
                "th": float(ang) - zero,
                "x_mm": float(x_cm) * 10.0,
                "pwm": int(a),
            })

    if len(pid_rows) <= 200:
        raise RuntimeError("Insufficient MODE 0 PID rows parsed.")
    return pid_rows[200:]


def rms(vals):
    return math.sqrt(sum(v * v for v in vals) / len(vals))


def plot_185s_overview(samples, out_path):
    t = np.array([s["t"] for s in samples])
    th = np.array([s["th"] for s in samples])
    x = np.array([s["x_mm"] for s in samples])
    pwm = np.array([s["pwm"] for s in samples])

    # Group contiguous parameter blocks for clean shading
    raw_blocks = []
    for s in samples:
        key = (s["dead"], s["boost"], s["lpf"], s["zero"])
        if not raw_blocks or raw_blocks[-1]["key"] != key:
            raw_blocks.append({"key": key, "t0": s["t"], "t1": s["t"]})
        else:
            raw_blocks[-1]["t1"] = s["t"]

    # Build display bands covering full 0..185 s cleanly (merging tiny transition ticks)
    # Exact log segments:
    # 1. ZERO 5.60 (0..16.5s)
    # 2. D105/B1.0/L0.5 (16.5..50.5s)
    # 3. D85/B1.0/L0.5 (50.5..71.5s)
    # 4. D85/B1.0/L0.7 (71.5..79.5s)
    # 5. B0.65 yếu (79.5..85.5s)
    # 6. B1.00 kéo về (85.5..97.5s)
    # 7. B1.20 (D85/D125) (97.5..139.5s)
    # 8. D85/B1.0/L0.7 (139.5..185s)
    t_zero_end = next((b["t1"] for b in raw_blocks if b["key"][3] == 5.6), 16.0)
    b_list = []
    for b in raw_blocks:
        d, bo, lp, zr = b["key"]
        if zr == 5.6:
            lbl = "ZERO 5.60"
            col = "#E5E7EB"
        elif bo == 0.65:
            lbl = "B0.65 (yếu)"
            col = "#FEE2E2"
        elif bo == 1.20:
            lbl = "B1.20 (D85/D125)"
            col = "#FEF3C7"
        elif d == 105 and lp == 0.5:
            lbl = "D105 / B1.0 / L0.5"
            col = "#DBEAFE"
        elif d == 85 and lp == 0.5:
            lbl = "D85 / B1.0 / L0.5"
            col = "#E0F2FE"
        elif d == 85 and bo == 1.0 and lp == 0.7 and b["t0"] < 100.0:
            lbl = "B1.0 / L0.7" if b["t0"] < 79.0 else "B1.0 (kéo về)"
            col = "#DCFCE7" if b["t0"] < 79.0 else "#D1FAE5"
        else:
            lbl = "D85 / B1.0 / L0.7 ★ (45 s)"
            col = "#DCFCE7"
        if b_list and b_list[-1]["lbl"] == lbl:
            b_list[-1]["t1"] = b["t1"]
        else:
            b_list.append({"lbl": lbl, "col": col, "t0": b["t0"], "t1": b["t1"]})

    # Smooth edges between bands at midpoints
    for i in range(len(b_list) - 1):
        mid = 0.5 * (b_list[i]["t1"] + b_list[i + 1]["t0"])
        b_list[i]["t1"] = mid
        b_list[i + 1]["t0"] = mid
    b_list[0]["t0"] = float(t[0])
    b_list[-1]["t1"] = float(t[-1])

    fig, axes = plt.subplots(
        3, 1, figsize=(13.5, 8.2), sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.05, 0.95], "hspace": 0.16}
    )

    for ax in axes:
        for b in b_list:
            ax.axvspan(b["t0"], b["t1"], color=b["col"], alpha=0.55, zorder=0)
        for b in b_list[1:]:
            ax.axvline(b["t0"], color="#9CA3AF", linestyle=":", linewidth=0.8, zorder=1)
        ax.grid(True, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Top panel: Pitch Th
    axes[0].axhspan(-2.0, 2.0, color="#10B981", alpha=0.10, zorder=1, label="Vùng ±2°")
    axes[0].axhline(0.0, color="#6B7280", linewidth=0.8, linestyle="--", zorder=1)
    axes[0].plot(t, th, color="#1D4ED8", linewidth=1.45, zorder=3, label="Góc nghiêng Th (°)")
    axes[0].set_ylabel("Th (°)")
    axes[0].set_ylim(-7.8, 7.8)
    axes[0].legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5, ncol=2)

    # Top band labels above axes[0]
    y_lbl = 6.55
    for idx, b in enumerate(b_list):
        xc = 0.5 * (b["t0"] + b["t1"])
        # Stagger narrow bands vertically to prevent any overlap
        y_off = 6.6 if idx % 2 == 0 else 5.25
        axes[0].text(
            xc, y_off, b["lbl"],
            ha="center", va="center", fontsize=7.6, fontweight="bold",
            color="#1F2937",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D1D5DB", alpha=0.92),
            zorder=5,
        )

    # Middle panel: Position X
    axes[1].axhspan(-20.0, 20.0, color="#10B981", alpha=0.10, zorder=1, label="Vùng ±20 mm (±2 cm)")
    axes[1].axhline(0.0, color="#6B7280", linewidth=0.8, linestyle="--", zorder=1)
    axes[1].plot(t, x, color="#047857", linewidth=1.55, zorder=3, label="Vị trí bánh X (mm)")
    axes[1].set_ylabel("X (mm)")
    axes[1].set_ylim(-142.0, 62.0)
    axes[1].legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5, ncol=2)

    # Callout 1: BOOST 0.65 drift to -126 mm
    idx_min_x = int(np.argmin(x))
    axes[1].annotate(
        f"BOOST=0.65 quá yếu\ntrôi tới {x[idx_min_x]} mm",
        xy=(t[idx_min_x], x[idx_min_x]),
        xytext=(t[idx_min_x] - 28.0, -106.0),
        fontsize=8.2, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#EF4444", linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.3),
        zorder=6,
    )

    # Callout 2: t ~ 166 s (07:12:24) disturbance + recovery
    nudge_mask = (t >= 160.0) & (t <= 172.0)
    nudge_indices = np.where(nudge_mask)[0]
    idx_nudge = nudge_indices[int(np.argmin(x[nudge_indices]))]
    axes[1].annotate(
        f"Nhiễu @ {t[idx_nudge]:.0f} s (Th=+3.0°, X={x[idx_nudge]} mm)\ntự kéo về ±10 mm trong ~2 s",
        xy=(t[idx_nudge], x[idx_nudge]),
        xytext=(t[idx_nudge] - 43.0, -96.0),
        fontsize=8.0, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor="#10B981", linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3),
        zorder=6,
    )

    # Bottom panel: PWM
    axes[2].axhline(0.0, color="#6B7280", linewidth=0.8, linestyle="--", zorder=1)
    axes[2].plot(t, pwm, color="#B45309", linewidth=1.25, zorder=3, label="Lệnh motor PWM")
    axes[2].set_ylabel("PWM")
    axes[2].set_xlabel("Thời gian chạy thực tế trên sàn t (giây)")
    axes[2].set_ylim(-950, 520)
    axes[2].set_xlim(0.0, max(185.0, float(t[-1])))
    axes[2].legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)

    last = samples[-1]
    fig.suptitle(
        "Thực nghiệm xe thật STM32L476RG: Phiên hiệu chỉnh trực tuyến PPO v3 (185 s không đổ, 07:09:38 – 07:12:43)",
        fontsize=11.8, fontweight="bold", y=0.975, color="#111827"
    )
    fig.text(
        0.5, 0.935,
        f"Tot = {last['tot']:,} chu kỳ @ 200 Hz  |  0 lần đổ  |  Đoạn cố định dài nhất ~45 s  |  "
        f"Exec>5ms = {last['exec_ov']}  |  Per>5.5ms = {last['per_ov']}  |  "
        f"Mẫu cuối [STA]: RL = {last['rl_us']} µs (Max {last['max_rl_us']} µs), Loop = {last['loop_us']} µs",
        ha="center", va="center", fontsize=8.8, color="#374151"
    )

    fig.subplots_adjust(left=0.075, right=0.98, top=0.89, bottom=0.075)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_param_tuning_bar(samples_185, out_path):
    # Extract exact segments matching the tuned blocks from 07:09:55 onward
    segs_raw = []
    for s in samples_185:
        key = (s["dead"], s["ramp"], s["boost"], s["lpf"], s["zero"])
        if not segs_raw or segs_raw[-1]["key"] != key:
            segs_raw.append({"key": key, "rows": [s]})
        else:
            segs_raw[-1]["rows"].append(s)

    def find_seg(dead, boost, lpf, zero=5.15, min_len=5, occurrence=0):
        matches = [
            sg for sg in segs_raw
            if sg["key"][0] == dead and abs(sg["key"][2] - boost) < 1e-3
            and abs(sg["key"][3] - lpf) < 1e-3 and abs(sg["key"][4] - zero) < 1e-2
            and len(sg["rows"]) >= min_len
        ]
        return matches[occurrence]["rows"]

    seg_d105 = find_seg(105, 1.0, 0.5, min_len=25)
    seg_d85_l05 = find_seg(85, 1.0, 0.5, min_len=15)
    seg_win_short = find_seg(85, 1.0, 0.7, min_len=7, occurrence=0)
    seg_win_long = find_seg(85, 1.0, 0.7, min_len=35, occurrence=-1)
    seg_weak = find_seg(85, 0.65, 0.7, min_len=5)
    seg_d125 = find_seg(125, 1.2, 0.7, min_len=20)

    entries = [
        (f"D105 B1.0 L0.5\n(n={len(seg_d105)}, ~34s)", seg_d105, "normal"),
        (f"D85 B1.0 L0.5\n(n={len(seg_d85_l05)}, ~21s)", seg_d85_l05, "normal"),
        (f"D85 B1.0 L0.7 ★\n(n={len(seg_win_short)}, ~8s)", seg_win_short, "winner"),
        (f"D85 B1.0 L0.7 + nhiễu\n(n={len(seg_win_long)}, ~45s)", seg_win_long, "good"),
        (f"D85 B0.65 L0.7\n(n={len(seg_weak)}, ~6s)", seg_weak, "bad"),
        (f"D125 B1.2 L0.7\n(n={len(seg_d125)}, ~24s)", seg_d125, "warn"),
    ]

    labels = [e[0] for e in entries]
    th_vals = [rms([r["th"] for r in e[1]]) for e in entries]
    x_vals = [rms([r["x_mm"] for r in e[1]]) for e in entries]
    pwm_vals = [rms([r["pwm"] for r in e[1]]) for e in entries]
    kinds = [e[2] for e in entries]

    color_map = {
        "normal": "#3B82F6",
        "winner": "#10B981",
        "good": "#059669",
        "bad": "#EF4444",
        "warn": "#F59E0B",
    }
    colors = [color_map[k] for k in kinds]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.7))
    metrics = [
        ("Sai số góc Th RMS (°) — Thấp hơn tốt hơn", th_vals, "{:.2f}°", 3.6),
        ("Độ lệch vị trí X RMS (mm) — Thấp hơn tốt hơn", x_vals, "{:.1f}", 82.0),
        ("Công suất lệnh PWM RMS — Êm & tiết kiệm hơn", pwm_vals, "{:.0f}", 440.0),
    ]

    x_idx = np.arange(len(labels))
    for ax, (title, vals, fmt, ymax) in zip(axes, metrics):
        bars = ax.bar(x_idx, vals, width=0.60, color=colors, edgecolor="#1F2937", linewidth=0.7, zorder=3)
        for idx, (bar, k) in enumerate(zip(bars, kinds)):
            if k == "winner":
                bar.set_edgecolor("#064E3B")
                bar.set_linewidth(2.0)
            val = vals[idx]
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + ymax * 0.022,
                fmt.format(val),
                ha="center", va="bottom", fontsize=8.4,
                fontweight="bold" if k in ("winner", "bad") else "normal",
                color="#065F46" if k == "winner" else ("#991B1B" if k == "bad" else "#111827"),
            )
        ax.set_title(title, fontsize=10.0, pad=10)
        ax.set_ylim(0, ymax)
        ax.set_xticks(x_idx)
        ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.0)
        ax.grid(True, axis="y", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    legend_handles = [
        mpatches.Patch(facecolor="#10B981", edgecolor="#064E3B", linewidth=1.6, label="Cấu hình chốt ★ (D85/B1.0/L0.7, tĩnh)"),
        mpatches.Patch(facecolor="#059669", edgecolor="#1F2937", label="Cấu hình chốt kèm nhiễu đẩy (45 s)"),
        mpatches.Patch(facecolor="#3B82F6", edgecolor="#1F2937", label="Các mức PPO ổn định khác"),
        mpatches.Patch(facecolor="#EF4444", edgecolor="#1F2937", label="BOOST=0.65 quá yếu (trôi -126 mm)"),
        mpatches.Patch(facecolor="#F59E0B", edgecolor="#1F2937", label="D125/B1.2 biên dao động lớn hơn"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.915),
        ncol=3, frameon=True, facecolor="white", edgecolor="#D1D5DB", fontsize=8.2
    )

    fig.suptitle(
        "Khảo sát nội bộ ảnh hưởng tham số PPO v3 trong phiên hiệu chỉnh trực tuyến (ZERO = 5.15°, RAMP = 90)",
        fontsize=11.6, fontweight="bold", y=0.975, color="#111827"
    )
    fig.text(
        0.5, 0.022,
        "Ghi chú: Toàn bộ giá trị RMS tính từ bản ghi [STA] tần suất 1 Hz trong cùng phiên 07:09:38–07:12:43 "
        "(số mẫu từng đoạn n = 6–45, khác thời lượng); không dùng để so sánh trực tiếp với log Cascade PID 50–100 Hz.",
        ha="center", va="center", fontsize=8.0, color="#4B5563", style="italic"
    )

    fig.subplots_adjust(left=0.075, right=0.985, top=0.77, bottom=0.23, wspace=0.20)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

    return [(lbl.replace("\n", " "), th_v, x_v, p_v) for lbl, th_v, x_v, p_v in zip(labels, th_vals, x_vals, pwm_vals)]


def plot_dwt_timing(samples_185, out_path):
    last = samples_185[-1]
    active = [s for s in samples_185 if s["tot"] > 0]
    imu_last = last["imu_us"]
    imu_max = last["max_imu_us"]
    rl_last = last["rl_us"]
    rl_max = last["max_rl_us"]
    ctrl_last = last["ctrl_us"]
    other_ctrl = max(0, ctrl_last - rl_last)
    loop_last = last["loop_us"]
    loop_max = last["max_loop_us"]
    tot_cycles = last["tot"]
    exec_ov = last["exec_ov"]
    per_ov = last["per_ov"]
    per_min = last["per_min_us"]
    per_max = last["per_max_us"]

    loop_min_sta = min(s["loop_us"] for s in active)
    loop_max_sta = max(s["loop_us"] for s in active)
    rl_min_sta = min(s["rl_us"] for s in active)
    rl_max_sta = max(s["rl_us"] for s in active)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5))

    # Left panel: Cycle budget @ 200 Hz (5000 us)
    cats = [
        "Tổng Loop\n(IMU + Ctrl)",
        "Điều khiển khác\n(Kalman, pos, PWM)",
        "Suy luận RL\n(PPO v3 7D_int)",
        "Đọc IMU I²C\n(ICM-20602 @ 100 kHz)",
    ]
    last_vals = [loop_last, other_ctrl, rl_last, imu_last]
    max_vals = [loop_max, other_ctrl, rl_max, imu_max]
    bar_cols = ["#1D4ED8", "#9CA3AF", "#10B981", "#F59E0B"]
    y_pos = np.arange(len(cats))

    # Plot Max shadow bar first, then last-[STA] bar on top
    ax1.barh(y_pos, max_vals, height=0.50, color=bar_cols, alpha=0.28, edgecolor="#9CA3AF", linestyle="--", zorder=2, label="Cực đại tích lũy toàn phiên (Max)")
    ax1.barh(y_pos, last_vals, height=0.50, color=bar_cols, edgecolor="#1F2937", linewidth=0.8, zorder=3, label="Mẫu đo tức thời cuối [STA]")

    ax1.axvline(5000, color="#DC2626", linestyle="--", linewidth=1.6, zorder=4)
    ax1.text(5120, 2.55, "Ngưỡng thực thi\n5000 µs (200 Hz)", color="#DC2626", fontsize=8.1, fontweight="bold", va="center", ha="left")

    for i, (last_v, max_v) in enumerate(zip(last_vals, max_vals)):
        if i == 1:
            txt = f"{last_v} µs (mẫu cuối)"
            xpos = last_v + 90
        else:
            txt = f"{last_v} µs cuối (Max {max_v} µs)"
            xpos = max_v + 90
        if i in (0, 3):
            ax1.text(
                80, y_pos[i] + 0.30, txt,
                va="bottom", ha="left", fontsize=8.1,
                fontweight="bold" if i == 0 else "normal",
                color="#111827",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.85),
            )
        else:
            ax1.text(
                xpos, y_pos[i], txt,
                va="center", ha="left", fontsize=8.2,
                fontweight="bold" if i == 2 else "normal",
                color="#111827",
            )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(cats, fontsize=8.7)
    ax1.set_ylim(-0.58, 3.88)
    ax1.set_xlim(0, 6850)
    ax1.set_xlabel("Thời gian thực thi đo bằng DWT->CYCCNT (µs)")
    ax1.set_title("Ngân sách chu kỳ thực tế 200 Hz trên STM32L476RG", pad=10)
    ax1.grid(True, axis="x", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)

    pct_load = 100.0 * loop_last / 5000.0
    pct_per_ov = 100.0 * per_ov / tot_cycles
    ax1.text(
        0.74, 0.37,
        f"Exec > 5 ms: {exec_ov} / {tot_cycles:,}\n"
        f"Per > 5.5 ms: {per_ov} / {tot_cycles:,} ({pct_per_ov:.3f}%)\n"
        f"PerMin–Max: {per_min:,}–{per_max:,} µs\n"
        f"Tải mẫu cuối: {pct_load:.1f}% chu kỳ 5 ms",
        transform=ax1.transAxes, ha="center", va="center",
        fontsize=7.9, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor="#10B981", linewidth=1.1),
        zorder=6,
    )

    # Right panel: RL latency evolution
    vers = [
        "v1 9D [64,64]\n2 lượt (Debug -O0)",
        "v1 9D [64,64]\n2 lượt (Release -Os)",
        "v1 9D [64,64]\n2 lượt (Release -O2)",
        "v3 7D_int [32,32]\nBias-Free Padé-7",
    ]
    lat_vals = [5407, 2024, 1868, rl_last]
    lat_cols = ["#EF4444", "#F59E0B", "#3B82F6", "#10B981"]
    x2 = np.arange(len(vers))

    bars2 = ax2.bar(x2, lat_vals, width=0.56, color=lat_cols, edgecolor="#1F2937", linewidth=0.8, zorder=3)
    bars2[-1].set_edgecolor("#064E3B")
    bars2[-1].set_linewidth(2.0)

    ax2.axhline(5000, color="#DC2626", linestyle="--", linewidth=1.5, zorder=2)
    ax2.text(3.38, 5110, "Ngưỡng tràn thực thi 5000 µs", color="#DC2626", fontsize=8.2, fontweight="bold", ha="right")

    for i, (b, v) in enumerate(zip(bars2, lat_vals)):
        extra = "\n(mẫu cuối; 4.6% chu kỳ)" if i == 3 else (" (tràn 100%)" if i == 0 else "")
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            v + 120,
            f"{v} µs{extra}",
            ha="center", va="bottom", fontsize=8.1,
            fontweight="bold" if i in (0, 3) else "normal",
            color="#065F46" if i == 3 else ("#991B1B" if i == 0 else "#111827"),
        )

    speedup = 1868.0 / rl_last
    ax2.annotate(
        f"Nhanh hơn {speedup:.1f}×\n(so với v1 -O2)",
        xy=(3, rl_last + 620),
        xytext=(2.1, 3250),
        ha="center", fontsize=8.7, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor="#10B981", linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.6, connectionstyle="arc3,rad=-0.18"),
        zorder=6,
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(vers, fontsize=8.1)
    ax2.set_ylim(0, 6150)
    ax2.set_ylabel("Thời gian suy luận mạng RL (µs)")
    ax2.set_title("Tiến hóa tốc độ suy luận RL trên STM32L476RG @ 80 MHz", pad=10)
    ax2.grid(True, axis="y", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Kiểm chứng hiệu năng thời gian thực DWT (37.000 chu kỳ @ 200 Hz, phần cứng thật)",
        fontsize=12.0, fontweight="bold", y=0.97, color="#111827"
    )
    fig.text(
        0.5, 0.025,
        f"Ghi chú: Telemetry [STA] 1 Hz xuất giá trị tức thời chu kỳ gần nhất (dải 185 mẫu [STA]: Loop {loop_min_sta:,}–{loop_max_sta:,} µs, RL {rl_min_sta}–{rl_max_sta} µs). "
        f"{per_ov} lần tăng Per>5.5ms xuất hiện gần thời điểm gửi lệnh UART.",
        ha="center", va="center", fontsize=7.9, color="#4B5563", style="italic"
    )
    fig.subplots_adjust(left=0.155, right=0.985, top=0.84, bottom=0.18, wspace=0.25)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    setup_style()

    samples_185 = parse_185s_run(LOG_185S)
    print(f"[Log 185s] Parsed {len(samples_185)} [STA] samples (Tot: {samples_185[0]['tot']} -> {samples_185[-1]['tot']})")

    p1 = os.path.join(OUT_DIR, "real_ppo_v3_185s_overview.png")
    p2 = os.path.join(OUT_DIR, "real_ppo_v3_param_tuning_bar.png")
    p3 = os.path.join(OUT_DIR, "real_stm32_dwt_timing.png")

    plot_185s_overview(samples_185, p1)
    summary_rows = plot_param_tuning_bar(samples_185, p2)
    plot_dwt_timing(samples_185, p3)

    print("\n--- Internal PPO v3 Live-Tuning Summary (1 Hz [STA] RMS) ---")
    for lbl, th_v, x_v, pwm_v in summary_rows:
        print(f"  {lbl:38s} | Th_rms={th_v:5.2f} deg | X_rms={x_v:5.1f} mm | PWM_rms={pwm_v:5.0f}")

    print("\nSaved 3 real-hardware figures:")
    for p in (p1, p2, p3):
        print(f"  {p} ({os.path.getsize(p):,} bytes)")


if __name__ == "__main__":
    main()
