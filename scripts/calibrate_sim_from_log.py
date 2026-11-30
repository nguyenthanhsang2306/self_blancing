"""
Phân tích log thực nghiệm từ STM32 / ESP32 Web UI (LOG 1 @ 5 Hz, LOG 2 @ 50 Hz, LOG 3 @ 100 Hz)
và chạy đối chiếu trực tiếp với mô phỏng SelfBalancingGymEnv + CascadePIDBaselinePolicy
để hiệu chỉnh thông số vật lý Sim-to-Real trước khi huấn luyện RL.

Ví dụ:
    python scripts/calibrate_sim_from_log.py --log real_logs/log2_dead85_bemf0.txt --config configs/real_6v_cad_v3.yaml --plot-out outputs/figures/cal_dead85.png
"""

import os
import re
import sys
import copy
import math
import argparse
import yaml
import numpy as np

WORKSPACE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

from src.environment import SelfBalancingGymEnv
from src.models import CascadePIDBaselinePolicy, NumpyMLPPolicy
from src.evaluator import compute_band_rms


KV_RE = re.compile(r"(\w+)=([-\w\.,]+)")
PREFIX_RE = re.compile(r"^\s*(?:\d{2}:\d{2}:\d{2}\s+)?(?:[←→]|â†\x90|â†’|<-|->)?\s*")
FAST_RE = re.compile(
    r"^#?F,(-?\d+),([-+]?\d*\.?\d+),([-+]?\d*\.?\d+),(-?\d+),(-?\d+),"
    r"([-+]?\d*\.?\d+),([-+]?\d*\.?\d+),([-+]?\d*\.?\d+)\s*$"
)
CAP_ROW_RE = re.compile(
    r"^(\d+),(\d+),([-+]?\d*\.?\d+),([-+]?\d*\.?\d+),([-+]?\d*\.?\d+),"
    r"(-?\d+),(-?\d+),(-?\d+),(-?\d+),([01])\s*$"
)


def _strip_prefix(line):
    return PREFIX_RE.sub("", line.strip())


def _is_cmd_line(raw_line, body):
    if "→" in raw_line or "â†’" in raw_line or "->" in raw_line[:16]:
        return True
    cmd_heads = (
        "STATUS", "LOG ", "PID ", "PPID ", "YPID ", "KP2 ", "TLIM ",
        "BEMF ", "DEAD ", "RAMP ", "ZERO ", "ENC ", "ARM", "DISARM", "STOP",
        "BOOST ", "LPF ", "MODE ", "CAP", "DUMP",
    )
    return any(body == h.strip() or body.startswith(h) for h in cmd_heads)


def _parse_status_pid(body, cfg):
    d = dict(KV_RE.findall(body))
    if "PID" in d:
        parts = [float(x) for x in d["PID"].split(",")]
        if len(parts) >= 3:
            cfg["kp_angle"], cfg["ki_angle"], cfg["kd_angle"] = parts[0], parts[1], parts[2]
    if "PPID" in d:
        parts = [float(x) for x in d["PPID"].split(",")]
        if len(parts) >= 3:
            cfg["kp_pos"], cfg["ki_pos"], cfg["kd_pos"] = parts[0], parts[1], parts[2]
    if "ZERO" in d:
        cfg["zero_deg"] = float(d["ZERO"])
    if "DEAD" in d:
        cfg["deadband"] = float(d["DEAD"])
    if "RAMP" in d:
        cfg["deadband_ramp"] = int(float(d["RAMP"]))
    if "LIMIT" in d:
        cfg["max_pwm"] = float(d["LIMIT"])


def _parse_status_ctrl(body, cfg):
    d = dict(KV_RE.findall(body))
    if "KP2" in d:
        parts = [float(x) for x in d["KP2"].split(",")]
        if len(parts) >= 2:
            cfg["kp2_thresh_deg"], cfg["kp2_mult"] = parts[0], parts[1]
    if "TLIM" in d:
        parts = [float(x) for x in d["TLIM"].split(",")]
        if len(parts) >= 1:
            cfg["tref_limit_deg"] = parts[0]
    if "BEMF" in d:
        cfg["bemf_ff"] = float(d["BEMF"])
    if "RL" in d:
        cfg["rl_mode"] = int(float(d["RL"]))
    if "MODE" in d:
        cfg["ctrl_mode"] = int(float(d["MODE"]))
        if "RL" not in d:
            cfg["rl_mode"] = 1 if cfg["ctrl_mode"] == 3 else 0
    if "BOOST" in d:
        cfg["ppo_boost"] = float(d["BOOST"])
    if "LPF" in d:
        cfg["action_lpf_alpha"] = float(d["LPF"])
    if "RLUS" in d:
        cfg["rl_us"] = float(d["RLUS"])
    if "MAXUS" in d:
        cfg["max_rl_us"] = float(d["MAXUS"])


def _cfg_signature(cfg):
    keys = (
        "kp_angle", "ki_angle", "kd_angle", "kp_pos", "ki_pos", "kd_pos",
        "zero_deg", "deadband", "deadband_ramp", "kp2_thresh_deg", "kp2_mult",
        "tref_limit_deg", "bemf_ff", "rl_mode", "ppo_boost", "action_lpf_alpha",
    )
    return tuple((k, round(float(cfg[k]), 4)) for k in keys if k in cfg)


def parse_robot_log(log_path):
    """Đọc file log Web UI / Serial, tự tách các đoạn BALANCE theo thay đổi cấu hình và khoảng nhảy N."""
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()

    cur_cfg = {}
    has_seen_status = False
    mode_hint = None  # None | 'BALANCE' | 'STOP'
    raw_segments = []
    cur_rows = []
    cur_sig = None
    cur_cfg_snap = None
    last_n = None
    cap_active = False
    cap_cfg = {}
    cap_rows = []
    cap_prev_x_cm = None
    cap_prev_t_us = None

    def _flush_segment():
        nonlocal cur_rows, cur_sig, cur_cfg_snap
        if cur_rows:
            raw_segments.append({
                "cfg": copy.deepcopy(cur_cfg_snap) if cur_cfg_snap else {},
                "has_explicit_cfg": bool(cur_cfg_snap),
                "rows": cur_rows,
            })
        cur_rows = []
        cur_sig = None
        cur_cfg_snap = None

    def _flush_cap():
        nonlocal cap_active, cap_cfg, cap_rows, cap_prev_x_cm, cap_prev_t_us
        if cap_rows:
            merged_cfg = copy.deepcopy(cur_cfg)
            merged_cfg.update(cap_cfg)
            raw_segments.append({
                "cfg": merged_cfg,
                "has_explicit_cfg": True,
                "rows": cap_rows,
            })
        cap_active = False
        cap_cfg = {}
        cap_rows = []
        cap_prev_x_cm = None
        cap_prev_t_us = None

    for ln in lines:
        body = _strip_prefix(ln)
        if not body or _is_cmd_line(ln, body):
            continue

        if body.startswith("# CAP_BEGIN"):
            _flush_segment()
            _flush_cap()
            d_cap = dict(KV_RE.findall(body))
            cap_active = True
            cap_cfg = {}
            if "mode" in d_cap:
                m_cap = int(float(d_cap["mode"]))
                cap_cfg["ctrl_mode"] = m_cap
                cap_cfg["rl_mode"] = 1 if m_cap == 3 else 0
            if "zero" in d_cap:
                cap_cfg["zero_deg"] = float(d_cap["zero"])
            if "db" in d_cap:
                cap_cfg["deadband"] = float(d_cap["db"])
            continue

        if body.startswith("# CAP_END"):
            _flush_cap()
            continue

        if cap_active:
            m_cap_row = CAP_ROW_RE.match(body)
            if m_cap_row:
                idx_v = int(m_cap_row.group(1))
                t_us = int(m_cap_row.group(2))
                th_deg = float(m_cap_row.group(3))
                g_lpf = float(m_cap_row.group(5))
                x_mm = float(m_cap_row.group(6))
                drv_l = float(m_cap_row.group(8))
                drv_r = float(m_cap_row.group(9))
                x_cm_v = x_mm / 10.0
                if cap_prev_x_cm is not None and cap_prev_t_us is not None and t_us > cap_prev_t_us:
                    v_cms_v = (x_cm_v - cap_prev_x_cm) / ((t_us - cap_prev_t_us) * 1e-6)
                else:
                    v_cms_v = 0.0
                cap_prev_x_cm = x_cm_v
                cap_prev_t_us = t_us
                zero_cap = cap_cfg.get("zero_deg", 0.0)
                cap_rows.append({
                    "N": idx_v, "ANG": th_deg + zero_cap, "RATE": g_lpf,
                    "A": drv_l, "B": drv_r, "X": x_cm_v, "V": v_cms_v,
                    "TREF": 0.0, "src": "C",
                })
            continue

        if body.startswith("ARMED") or (body.startswith("[ARM]") and "BALANCING" in body):
            mode_hint = "BALANCE"
            continue
        if (
            body.startswith("EVENT MOTOR_OFF")
            or body.startswith("CALIB")
            or body.startswith("[STOP]")
            or body.startswith("[CALIB]")
            or (body.startswith("[ARM]") and "DISARMED" in body)
        ):
            mode_hint = "STOP"
            _flush_segment()
            last_n = None
            continue

        if body.startswith("PID="):
            prev_sig = _cfg_signature(cur_cfg)
            _parse_status_pid(body, cur_cfg)
            has_seen_status = True
            new_sig = _cfg_signature(cur_cfg)
            if cur_rows and not cur_cfg_snap:
                cur_cfg_snap = copy.deepcopy(cur_cfg)
                cur_sig = new_sig
            elif cur_rows and new_sig != prev_sig:
                _flush_segment()
            continue

        if body.startswith("CTRL"):
            prev_sig = _cfg_signature(cur_cfg)
            _parse_status_ctrl(body, cur_cfg)
            has_seen_status = True
            new_sig = _cfg_signature(cur_cfg)
            if cur_rows and (not cur_cfg_snap or set(cur_cfg_snap.keys()) < set(cur_cfg.keys())):
                cur_cfg_snap = copy.deepcopy(cur_cfg)
                cur_sig = new_sig
            elif cur_rows and new_sig != prev_sig:
                _flush_segment()
            continue

        m_fast = FAST_RE.match(body)
        if m_fast:
            n_val = int(m_fast.group(1))
            ang = float(m_fast.group(2))
            rate = float(m_fast.group(3))
            pwm_a = float(m_fast.group(4))
            pwm_b = float(m_fast.group(5))
            x_cm = float(m_fast.group(6))
            v_cms = float(m_fast.group(7))
            tref = float(m_fast.group(8))
            is_idle = (pwm_a == 0.0 and pwm_b == 0.0 and x_cm == 0.0 and v_cms == 0.0 and tref == 0.0)
            if mode_hint == "STOP" or (mode_hint is None and is_idle):
                continue
            row = {
                "N": n_val, "ANG": ang, "RATE": rate, "A": pwm_a, "B": pwm_b,
                "X": x_cm, "V": v_cms, "TREF": tref, "src": "F",
            }
        elif body.startswith("MODE="):
            d = dict(KV_RE.findall(body))
            m_name = d.get("MODE", "")
            if m_name != "BALANCE":
                mode_hint = "STOP"
                _flush_segment()
                last_n = None
                continue
            mode_hint = "BALANCE"
            try:
                n_val = int(d["N"])
                row = {
                    "N": n_val,
                    "ANG": float(d["ANG"]),
                    "RATE": float(d["RATE"]),
                    "A": float(d["A"]),
                    "B": float(d["B"]),
                    "X": float(d["X"]),
                    "V": float(d["V"]),
                    "TREF": float(d["TREF"]),
                    "src": "M",
                }
            except (KeyError, ValueError):
                continue
        else:
            continue

        if last_n is not None and (row["N"] < last_n or (row["N"] - last_n) > 1000):
            _flush_segment()

        if not cur_rows and has_seen_status:
            cur_cfg_snap = copy.deepcopy(cur_cfg)
            cur_sig = _cfg_signature(cur_cfg)
        cur_rows.append(row)
        last_n = row["N"]

    _flush_segment()
    _flush_cap()

    # Loại bỏ trường hợp LOG 1 bị in trùng 1 dòng ngay lúc gõ STATUS
    cleaned = []
    for seg in raw_segments:
        dedup = []
        seen_n = set()
        for r in seg["rows"]:
            if r["N"] not in seen_n:
                dedup.append(r)
                seen_n.add(r["N"])
        if len(dedup) >= 15:
            # Nếu đoạn F lẫn vài mẫu IDLE đầu/cuối khi chưa có nhãn MODE, cắt bớt
            if all(r["src"] == "F" for r in dedup):
                active_idx = [
                    i for i, r in enumerate(dedup)
                    if (abs(r["A"]) > 0 or abs(r["B"]) > 0 or abs(r["TREF"]) > 0 or abs(r["X"]) > 0.01)
                ]
                if not active_idx:
                    continue
                dedup = dedup[active_idx[0]:active_idx[-1] + 1]
            if len(dedup) >= 15:
                seg["rows"] = dedup
                cleaned.append(seg)
    return cleaned


def compute_fft_metrics(signal, fs):
    arr = np.asarray(signal, dtype=np.float64)
    n = arr.shape[0]
    if n < 32 or fs <= 1.0:
        return {
            "peak_freq_hz": 0.0,
            "peak_amp": 0.0,
            "hf_peak_hz": 0.0,
            "hf_peak_amp": 0.0,
            "freqs": np.array([], dtype=np.float64),
            "amps": np.array([], dtype=np.float64),
        }

    arr_ac = arr - np.mean(arr)
    win = np.hanning(n)
    spec = np.fft.rfft(arr_ac * win)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    amps = (2.0 / max(float(np.sum(win)), 1e-9)) * np.abs(spec)

    mask_all = (freqs >= 0.5) & (freqs <= 0.49 * fs)
    if np.any(mask_all):
        idx = int(np.argmax(amps[mask_all]))
        f_sub = freqs[mask_all]
        a_sub = amps[mask_all]
        peak_f, peak_a = float(f_sub[idx]), float(a_sub[idx])
    else:
        peak_f, peak_a = 0.0, 0.0

    f_hi = min(25.0, 0.49 * fs)
    mask_hf = (freqs >= 6.0) & (freqs <= f_hi)
    if np.any(mask_hf):
        idx_hf = int(np.argmax(amps[mask_hf]))
        hf_f, hf_a = float(freqs[mask_hf][idx_hf]), float(amps[mask_hf][idx_hf])
    else:
        hf_f, hf_a = 0.0, 0.0

    return {
        "peak_freq_hz": peak_f,
        "peak_amp": peak_a,
        "hf_peak_hz": hf_f,
        "hf_peak_amp": hf_a,
        "freqs": freqs,
        "amps": amps,
    }


def detect_quiet_window(t_s, v_cms, pwm, min_dur_s=5.0):
    """Tìm đoạn đứng yên dài nhất không có cú đẩy mạnh (|V| < 8 cm/s, |PWM| < 500)."""
    quiet = (np.abs(v_cms) < 8.0) & (np.abs(pwm) < 500.0)
    n = len(quiet)
    best_start, best_end, best_dur = 0, n, 0.0
    i = 0
    while i < n:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < n and quiet[j]:
            j += 1
        dur = float(t_s[j - 1] - t_s[i])
        if dur >= min_dur_s and dur > best_dur:
            best_dur = dur
            best_start, best_end = i, j
        i = j

    if best_dur <= 0.0:
        return 0, n, False

    # Cắt nhẹ 0.5s ở 2 biên tránh rìa cú đẩy
    t0 = t_s[best_start] + 0.5
    t1 = t_s[best_end - 1] - 0.5
    if t1 - t0 >= min_dur_s:
        s_idx = int(np.searchsorted(t_s, t0, side="left"))
        e_idx = int(np.searchsorted(t_s, t1, side="right"))
        if e_idx - s_idx >= 16:
            return s_idx, e_idx, True
    return best_start, best_end, True


def summarize_trace(t_s, ang_deg, rate_dps, pwm, x_cm, v_cms, tref_deg, fs, zero_cfg_deg=None):
    fft_rate = compute_fft_metrics(rate_dps, fs)
    fft_pwm = compute_fft_metrics(pwm, fs)
    hf_hi = min(25.0, 0.48 * fs)
    hf_pwm_rms = compute_band_rms(pwm, 1.0 / fs, f_low=8.0, f_high=hf_hi) if hf_hi > 8.2 else 0.0
    hf_ang_rms = compute_band_rms(ang_deg, 1.0 / fs, f_low=8.0, f_high=hf_hi) if hf_hi > 8.2 else 0.0

    ang_mean = float(np.mean(ang_deg))
    zero_err = (ang_mean - float(zero_cfg_deg)) if zero_cfg_deg is not None else 0.0
    sign_flips = float(np.mean(np.diff(np.sign(pwm)) != 0)) if len(pwm) > 1 else 0.0

    return {
        "duration_s": float(t_s[-1] - t_s[0]) if len(t_s) > 1 else 0.0,
        "samples": int(len(t_s)),
        "fs_hz": float(fs),
        "x_mean_cm": float(np.mean(x_cm)),
        "x_rms_cm": float(np.sqrt(np.mean(x_cm ** 2))),
        "x_ptp_cm": float(np.max(x_cm) - np.min(x_cm)),
        "pct_x_05": float(100.0 * np.mean(np.abs(x_cm) <= 0.5)),
        "pct_x_10": float(100.0 * np.mean(np.abs(x_cm) <= 1.0)),
        "pct_x_20": float(100.0 * np.mean(np.abs(x_cm) <= 2.0)),
        "ang_mean_deg": ang_mean,
        "ang_std_deg": float(np.std(ang_deg)),
        "zero_offset_deg": float(zero_err),
        "tref_mean_deg": float(np.mean(tref_deg)),
        "rate_rms_dps": float(np.sqrt(np.mean(rate_dps ** 2))),
        "v_rms_cms": float(np.sqrt(np.mean(v_cms ** 2))),
        "pwm_rms": float(np.sqrt(np.mean(pwm ** 2))),
        "pwm_max": float(np.max(np.abs(pwm))),
        "sign_flips": sign_flips,
        "hf_pwm_rms": float(hf_pwm_rms),
        "hf_ang_rms": float(hf_ang_rms),
        "rate_peak_hz": fft_rate["peak_freq_hz"],
        "rate_peak_amp": fft_rate["peak_amp"],
        "rate_hf_peak_hz": fft_rate["hf_peak_hz"],
        "rate_hf_peak_amp": fft_rate["hf_peak_amp"],
        "pwm_hf_peak_hz": fft_pwm["hf_peak_hz"],
        "pwm_hf_peak_amp": fft_pwm["hf_peak_amp"],
        "fft_rate": fft_rate,
        "fft_pwm": fft_pwm,
    }


def run_sim_replay(
    base_cfg,
    log_cfg,
    duration_s,
    zero_offset_deg,
    init_theta_deg=0.5,
    kick_n=0.0,
    warmup_s=12.0,
    policy_mode="pid",
    weights_path=None,
):
    cfg = copy.deepcopy(base_cfg)
    phys = cfg.setdefault("robot_physics", {})
    bpid = cfg.setdefault("baseline_pid", {})

    if "deadband" in log_cfg:
        phys["deadband"] = float(log_cfg["deadband"])
    if "deadband_ramp" in log_cfg:
        phys["deadband_ramp"] = int(log_cfg["deadband_ramp"])
    if "max_pwm" in log_cfg:
        phys["max_pwm"] = float(log_cfg["max_pwm"])
    phys["emf_ff_pwm_per_mps"] = float(log_cfg.get("bemf_ff", 0.0)) * 100.0

    if policy_mode == "ppo":
        phys["action_lpf_alpha"] = float(log_cfg.get("action_lpf_alpha", phys.get("action_lpf_alpha", 0.50)))
        phys["ppo_boost"] = float(log_cfg.get("ppo_boost", phys.get("ppo_boost", 1.00)))
    else:
        phys["action_lpf_alpha"] = 1.0
        phys["ppo_boost"] = 1.0

    for k in (
        "kp_angle", "ki_angle", "kd_angle",
        "kp_pos", "ki_pos", "kd_pos",
        "kp2_thresh_deg", "kp2_mult", "tref_limit_deg",
    ):
        if k in log_cfg:
            bpid[k] = float(log_cfg[k])

    env = SelfBalancingGymEnv(cfg, seed=42)
    if policy_mode == "ppo":
        w_path = weights_path or os.path.join(WORKSPACE_DIR, "outputs", "checkpoints", "seed_v34_100of100.npz")
        if not os.path.exists(w_path):
            sys.exit(f"[Error] Không tìm thấy file trọng số PPO: {w_path}")
        policy = NumpyMLPPolicy()
        policy.load_weights(w_path)
    else:
        policy = CascadePIDBaselinePolicy(
            kp_angle=float(bpid.get("kp_angle", 115.0)),
            ki_angle=float(bpid.get("ki_angle", 0.0)),
            kd_angle=float(bpid.get("kd_angle", 6.0)),
            kp_pos=float(bpid.get("kp_pos", 14.0)),
            ki_pos=float(bpid.get("ki_pos", 0.5)),
            kd_pos=float(bpid.get("kd_pos", 30.0)),
            tref_limit_deg=float(bpid.get("tref_limit_deg", 5.0)),
            pos_int_limit_deg=float(bpid.get("pos_int_limit_deg", 3.2)),
            tref_lpf_alpha=float(bpid.get("tref_lpf_alpha", 0.50)),
            pos_loop_divider=env.pos_loop_divider,
            ts=env.Ts,
            max_pwm=env.max_pwm,
            ppo_boost=1.0,
            obs_inv_scale=env.obs_inv_scale,
            use_com_state=bool(bpid.get("use_com_state", False)),
            com_height_m=float(bpid.get("com_height_m", env.l_nom)),
            kp2_thresh_deg=float(bpid.get("kp2_thresh_deg", 2.0)),
            kp2_mult=float(bpid.get("kp2_mult", 2.0)),
            pos_int_freeze_deg=float(bpid.get("pos_int_freeze_deg", 3.5)),
        )

    obs, _ = env.reset(seed=42, options={
        "init_theta_deg": float(init_theta_deg),
        "init_x": 0.0,
        "v_bat": float(phys.get("V_bat", 6.0)),
        "zero_offset_deg": float(zero_offset_deg),
        "fixed_physics": True,
    })

    warm_steps = max(0, int(round(float(warmup_s) / env.Ts)))
    eval_steps = max(20, int(round(duration_s / env.Ts)))
    t_arr, ang_arr, rate_arr, pwm_arr, x_arr, v_arr, tref_arr = [], [], [], [], [], [], []
    zero_nom = float(log_cfg.get("zero_deg", 0.0 if policy_mode == "ppo" else 5.20))

    for i in range(warm_steps + eval_steps):
        t_eval = (i - warm_steps) * env.Ts
        dist = float(kick_n) if (kick_n != 0.0 and 5.0 <= t_eval <= 5.10) else 0.0
        act = policy.forward(obs)
        obs, _, terminated, _, info = env.step(act, disturbance=dist)

        if i >= warm_steps:
            t_arr.append(t_eval)
            ang_arr.append(info["theta_deg"] + zero_nom)
            rate_arr.append(math.degrees(float(obs[1] / env.obs_inv_scale[1])))
            pwm_arr.append(float(info["applied_pwm"]))
            x_arr.append(info["x_pos"] * 100.0)
            v_arr.append(info["v_vel"] * 100.0)
            tref_arr.append(env.pos_int * 100.0 if policy_mode == "ppo" else policy.theta_ref_filt)
        if terminated:
            break

    return {
        "t": np.asarray(t_arr),
        "ang": np.asarray(ang_arr),
        "rate": np.asarray(rate_arr),
        "pwm": np.asarray(pwm_arr),
        "x": np.asarray(x_arr),
        "v": np.asarray(v_arr),
        "tref": np.asarray(tref_arr),
        "fallen": len(t_arr) < eval_steps,
        "env": env,
    }


def print_comparison_table(real_m, sim_m, sim200_m, log_cfg, policy_mode="pid", weights_path=None):
    def _ratio(a, b):
        if abs(b) < 1e-6:
            return "—"
        return f"{a / b:.2f}×"

    if sim_m is None:
        print("\n### PHÂN TÍCH ĐỊNH LƯỢNG THỰC TẾ (REAL ONLY)")
    else:
        print("\n### SO SÁNH ĐỊNH LƯỢNG THỰC TẾ (REAL) vs MÔ PHỎNG (SIM)")

    if policy_mode == "ppo":
        w_lbl = os.path.basename(weights_path) if weights_path else "seed_v34_100of100.npz"
        print(
            f"- Cấu hình log: `CTRL=PPO v3 (7d_int, {w_lbl})`, "
            f"`BOOST={log_cfg.get('ppo_boost', 1.00)}`, `LPF={log_cfg.get('action_lpf_alpha', 0.50)}`, "
            f"`DEAD={log_cfg.get('deadband','?')}`, `RAMP={log_cfg.get('deadband_ramp','?')}`, "
            f"`RLUS={log_cfg.get('rl_us','?')}us (max {log_cfg.get('max_rl_us','?')}us)`, "
            f"`ZERO_cfg={log_cfg.get('zero_deg','?')}°`"
        )
    else:
        print(
            f"- Cấu hình log: `PID={log_cfg.get('kp_angle','?')}/{log_cfg.get('ki_angle','?')}/{log_cfg.get('kd_angle','?')}`, "
            f"`PPID={log_cfg.get('kp_pos','?')}/{log_cfg.get('ki_pos','?')}/{log_cfg.get('kd_pos','?')}`, "
            f"`DEAD={log_cfg.get('deadband','?')}`, `RAMP={log_cfg.get('deadband_ramp','?')}`, "
            f"`KP2={log_cfg.get('kp2_thresh_deg','?')}/{log_cfg.get('kp2_mult','?')}`, "
            f"`BEMF={log_cfg.get('bemf_ff', 0.0)}`, `ZERO_cfg={log_cfg.get('zero_deg','?')}°`"
        )
    print(f"- Lệch ZERO ước lượng từ đoạn đứng yên: `{real_m['zero_offset_deg']:+.2f}°` (góc thật ≈ `{real_m['ang_mean_deg']:.2f}°`)\n")

    tref_label = "PINT mean (cm·s)" if policy_mode == "ppo" else "TREF mean (°)"
    if sim_m is None:
        rows = [
            ("Thời lượng / Số mẫu", f"{real_m['duration_s']:.1f}s ({real_m['samples']})"),
            ("Tần số lấy mẫu fs", f"{real_m['fs_hz']:.1f} Hz"),
            ("X mean (cm)", f"{real_m['x_mean_cm']:+.2f}"),
            ("X RMS (cm)", f"{real_m['x_rms_cm']:.2f}"),
            ("X ptp (cm)", f"{real_m['x_ptp_cm']:.2f}"),
            ("% |X| <= 1.0 cm", f"{real_m['pct_x_10']:.1f}%"),
            ("ANG std (°)", f"{real_m['ang_std_deg']:.3f}"),
            (tref_label, f"{real_m['tref_mean_deg']:+.2f}"),
            ("RATE RMS (°/s)", f"{real_m['rate_rms_dps']:.2f}"),
            ("V RMS (cm/s)", f"{real_m['v_rms_cms']:.2f}"),
            ("PWM RMS", f"{real_m['pwm_rms']:.1f}"),
            ("PWM sign flips/sample", f"{real_m['sign_flips']:.2f}"),
            ("RATE peak (Hz | amp)", f"{real_m['rate_peak_hz']:.2f} Hz ({real_m['rate_peak_amp']:.2f})"),
            ("RATE HF 6–25 Hz peak", f"{real_m['rate_hf_peak_hz']:.2f} Hz ({real_m['rate_hf_peak_amp']:.2f})"),
            ("HF PWM (8–25 Hz)", f"{real_m['hf_pwm_rms']:.1f}"),
        ]
        print("| Chỉ số | Thực tế (Real) |")
        print("|:---|:---:|")
        for k, r_v in rows:
            print(f"| {k} | {r_v} |")
        return

    rows = [
        ("Thời lượng / Số mẫu", f"{real_m['duration_s']:.1f}s ({real_m['samples']})", f"{sim_m['duration_s']:.1f}s ({sim_m['samples']})", "—"),
        ("Tần số lấy mẫu fs", f"{real_m['fs_hz']:.1f} Hz", f"{sim_m['fs_hz']:.1f} Hz", "—"),
        ("X mean (cm)", f"{real_m['x_mean_cm']:+.2f}", f"{sim_m['x_mean_cm']:+.2f}", f"{real_m['x_mean_cm'] - sim_m['x_mean_cm']:+.2f}"),
        ("X RMS (cm)", f"{real_m['x_rms_cm']:.2f}", f"{sim_m['x_rms_cm']:.2f}", _ratio(sim_m['x_rms_cm'], real_m['x_rms_cm'])),
        ("X ptp (cm)", f"{real_m['x_ptp_cm']:.2f}", f"{sim_m['x_ptp_cm']:.2f}", _ratio(sim_m['x_ptp_cm'], real_m['x_ptp_cm'])),
        ("% |X| <= 1.0 cm", f"{real_m['pct_x_10']:.1f}%", f"{sim_m['pct_x_10']:.1f}%", f"{sim_m['pct_x_10'] - real_m['pct_x_10']:+.1f}%"),
        ("ANG std (°)", f"{real_m['ang_std_deg']:.3f}", f"{sim_m['ang_std_deg']:.3f}", _ratio(sim_m['ang_std_deg'], real_m['ang_std_deg'])),
        (tref_label, f"{real_m['tref_mean_deg']:+.2f}", f"{sim_m['tref_mean_deg']:+.2f}", f"{sim_m['tref_mean_deg'] - real_m['tref_mean_deg']:+.2f}"),
        ("RATE RMS (°/s)", f"{real_m['rate_rms_dps']:.2f}", f"{sim_m['rate_rms_dps']:.2f}", _ratio(sim_m['rate_rms_dps'], real_m['rate_rms_dps'])),
        ("V RMS (cm/s)", f"{real_m['v_rms_cms']:.2f}", f"{sim_m['v_rms_cms']:.2f}", _ratio(sim_m['v_rms_cms'], real_m['v_rms_cms'])),
        ("PWM RMS", f"{real_m['pwm_rms']:.1f}", f"{sim_m['pwm_rms']:.1f}", _ratio(sim_m['pwm_rms'], real_m['pwm_rms'])),
        ("PWM sign flips/sample", f"{real_m['sign_flips']:.2f}", f"{sim_m['sign_flips']:.2f}", "—"),
        ("RATE peak (Hz | amp)", f"{real_m['rate_peak_hz']:.2f} Hz ({real_m['rate_peak_amp']:.2f})", f"{sim_m['rate_peak_hz']:.2f} Hz ({sim_m['rate_peak_amp']:.2f})", "—"),
        ("RATE HF 6–25 Hz peak", f"{real_m['rate_hf_peak_hz']:.2f} Hz ({real_m['rate_hf_peak_amp']:.2f})", f"{sim_m['rate_hf_peak_hz']:.2f} Hz ({sim_m['rate_hf_peak_amp']:.2f})", "—"),
        ("HF PWM (8–25 Hz)", f"{real_m['hf_pwm_rms']:.1f}", f"{sim_m['hf_pwm_rms']:.1f} (200Hz: {sim200_m['hf_pwm_rms']:.1f})", _ratio(sim_m['hf_pwm_rms'], real_m['hf_pwm_rms'])),
    ]

    print("| Chỉ số | Thực tế (Real) | Mô phỏng (Sim @ fs) | Tỉ lệ / Chênh (Sim/Real) |")
    print("|:---|:---:|:---:|:---:|")
    for k, r_v, s_v, d_v in rows:
        print(f"| {k} | {r_v} | {s_v} | {d_v} |")

    print("\n### GỢI Ý HIỆU CHỈNH MÔ PHỎNG")
    hints = []
    if real_m["fs_hz"] < 25.0:
        hints.append(
            f"- [Cảnh báo aliasing] Log hiện chỉ ở `{real_m['fs_hz']:.1f} Hz` (Nyquist `{real_m['fs_hz']/2:.1f} Hz`). "
            "Không dùng RATE_rms / HF_PWM ở tần số này để chốt tham số; hãy thu bằng `LOG 2` (50 Hz) hoặc `LOG 3` (100 Hz)."
        )
    if sim_m["x_rms_cm"] > 1.35 * max(real_m["x_rms_cm"], 0.1):
        hints.append(
            "- `Sim X_rms` lớn hơn thực tế >35%: thử giảm `kinetic_deadband` / `gear_backlash_deg` hoặc tăng nhẹ `static_deadband` nếu xe thật bám chặt hơn."
        )
    elif sim_m["x_rms_cm"] < 0.70 * max(real_m["x_rms_cm"], 0.1):
        hints.append(
            "- `Sim X_rms` nhỏ hơn thực tế >30% (sim 'quá lý tưởng'): thử tăng `static_deadband` (180..195), `gear_backlash_deg` (2.0..3.5°) hoặc `imu_noise_std_deg`."
        )
    if real_m["fs_hz"] >= 25.0:
        if sim_m["rate_hf_peak_amp"] > 1.4 * max(real_m["rate_hf_peak_amp"], 0.3):
            hints.append(
                "- `Sim` rung cao tần mạnh hơn thật: thử tăng nhẹ `motor_tau_s` (0.012→0.016) hoặc giảm `gear_backlash_deg` / `deadband_phys_scale`."
            )
        elif real_m["rate_hf_peak_amp"] > 1.4 * max(sim_m["rate_hf_peak_amp"], 0.3):
            hints.append(
                "- Xe thật rung cao tần mạnh hơn `Sim`: thử tăng `latency_steps` (2→3), `gear_backlash_deg`, hoặc tăng `gyro_noise_std_dps`."
            )
    if not hints:
        hints.append("- Các chỉ số chính giữa Sim và Real đã khớp khá sát!")
    for h in hints:
        print(h)


def save_comparison_plot(out_path, t_r, r_ang, r_x, r_pwm, real_m, t_s=None, s_ang=None, s_x=None, s_pwm=None, sim_m=None):
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    ax = axes[0, 0]
    ax.plot(t_r, r_ang, label="Real ANG (deg)", alpha=0.85, linewidth=1.1)
    if t_s is not None and s_ang is not None:
        ax.plot(t_s, s_ang, label="Sim ANG (deg)", alpha=0.85, linewidth=1.1)
    ax.set_title("Pitch Angle (deg)")
    ax.set_xlabel("Time (s)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[0, 1]
    ax.plot(t_r, r_x, label=f"Real X (RMS={real_m['x_rms_cm']:.2f} cm)", alpha=0.85, linewidth=1.2)
    if t_s is not None and s_x is not None and sim_m is not None:
        ax.plot(t_s, s_x, label=f"Sim X (RMS={sim_m['x_rms_cm']:.2f} cm)", alpha=0.85, linewidth=1.2)
    ax.set_title("Wheel Position X (cm)")
    ax.set_xlabel("Time (s)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1, 0]
    ax.plot(t_r, r_pwm, label=f"Real PWM (RMS={real_m['pwm_rms']:.0f})", alpha=0.75, linewidth=0.9)
    if t_s is not None and s_pwm is not None and sim_m is not None:
        ax.plot(t_s, s_pwm, label=f"Sim PWM (RMS={sim_m['pwm_rms']:.0f})", alpha=0.75, linewidth=0.9)
    ax.set_title("Applied Motor PWM")
    ax.set_xlabel("Time (s)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1, 1]
    f_r, a_r = real_m["fft_rate"]["freqs"], real_m["fft_rate"]["amps"]
    ax.plot(f_r, a_r, label="Real RATE FFT (°/s)", alpha=0.85, linewidth=1.2)
    if sim_m is not None:
        f_s, a_s = sim_m["fft_rate"]["freqs"], sim_m["fft_rate"]["amps"]
        ax.plot(f_s, a_s, label="Sim RATE FFT (°/s)", alpha=0.85, linewidth=1.2)
    ax.set_xlim(0.2, max(10.0, min(25.0, 0.5 * real_m["fs_hz"])))
    ax.set_title("Gyro RATE Spectrum (rFFT)")
    ax.set_xlabel("Frequency (Hz)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()
    lbl = "Real Only" if sim_m is None else "Real vs Sim"
    print(f"\n[Plot] Đã lưu đồ thị ({lbl}): {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze real STM32 log and compare against Gym simulation")
    parser.add_argument("--log", type=str, required=True, help="Path to real robot log (.txt)")
    parser.add_argument("--config", type=str, default="configs/real_6v_cad_v3.yaml", help="Base YAML config")
    parser.add_argument("--policy", type=str, default="auto", choices=["auto", "pid", "ppo"], help="Policy for sim replay")
    parser.add_argument("--weights", type=str, default=None, help="Path to PPO .npz checkpoint")
    parser.add_argument("--no-sim", action="store_true", help="Analyze real log only without Gym replay")
    parser.add_argument("--segment", type=int, default=None, help="1-based segment index (default: longest active)")
    parser.add_argument("--quiet-window", type=str, default=None, help="Optional quiet window start_s:end_s relative to segment")
    parser.add_argument("--deadband", type=float, default=None, help="Override deadband for sim replay")
    parser.add_argument("--zero-offset", type=float, default=None, help="Override zero_offset_deg for sim replay")
    parser.add_argument("--kick", type=float, default=0.0, help="Optional kick force (N) at t=5.0s in sim replay")
    parser.add_argument("--duration", type=float, default=None, help="Override sim duration (s)")
    parser.add_argument("--warmup", type=float, default=12.0, help="Warmup duration (s) before collecting steady-state sim metrics")
    parser.add_argument("--plot-out", type=str, default=None, help="Save Real vs Sim comparison PNG")
    args = parser.parse_args()

    if not os.path.exists(args.log):
        sys.exit(f"[Error] Không tìm thấy file log: {args.log}")
    if os.path.isabs(args.config) or os.path.exists(args.config):
        cfg_path = os.path.abspath(args.config)
    else:
        cfg_path = os.path.join(WORKSPACE_DIR, args.config)
    if not os.path.exists(cfg_path):
        sys.exit(f"[Error] Không tìm thấy file config: {cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    segments = parse_robot_log(args.log)
    if not segments:
        sys.exit(f"[Error] Không trích được đoạn MODE=BALANCE / F,... / CAP_BEGIN hợp lệ nào từ {args.log}")

    print(f"Tìm thấy {len(segments)} đoạn chạy trong `{os.path.basename(args.log)}`:")
    for idx, seg in enumerate(segments, start=1):
        rs = seg["rows"]
        dn = float(np.median(np.diff([r["N"] for r in rs])))
        fs_est = 200.0 / max(1.0, dn)
        dur = (rs[-1]["N"] - rs[0]["N"]) * 0.005
        sc = seg["cfg"]
        mode_tag = "PPO" if sc.get("rl_mode", 0) == 1 else "PID"
        print(
            f"  [{idx}] {mode_tag} samples={len(rs)} ({fs_est:.1f} Hz), dur={dur:.1f}s | "
            f"DEAD={sc.get('deadband','?')}, RAMP={sc.get('deadband_ramp','?')}, "
            f"BOOST={sc.get('ppo_boost','?')}, LPF={sc.get('action_lpf_alpha','?')}"
        )

    if args.segment is not None:
        if args.segment < 1 or args.segment > len(segments):
            sys.exit(f"[Error] --segment={args.segment} nằm ngoài [1..{len(segments)}]")
        chosen = segments[args.segment - 1]
    else:
        chosen = max(segments, key=lambda s: len(s["rows"]))

    rs = chosen["rows"]
    log_cfg = copy.deepcopy(chosen["cfg"])
    if args.deadband is not None:
        log_cfg["deadband"] = float(args.deadband)

    if args.policy == "auto":
        policy_mode = "ppo" if (log_cfg.get("rl_mode", 0) == 1 or args.weights is not None) else "pid"
    else:
        policy_mode = args.policy

    n_arr = np.array([r["N"] for r in rs], dtype=np.int64)
    dn_vals = np.diff(n_arr)
    dn_pos = dn_vals[dn_vals > 0]
    step_n = int(np.median(dn_pos)) if len(dn_pos) > 0 else 4
    fs = 200.0 / max(1, step_n)
    t_s = (n_arr - n_arr[0]) * 0.005

    ang = np.array([r["ANG"] for r in rs], dtype=np.float64)
    rate = np.array([r["RATE"] for r in rs], dtype=np.float64)
    pwm = np.array([0.5 * (r["A"] + r["B"]) for r in rs], dtype=np.float64)
    x_cm = np.array([r["X"] for r in rs], dtype=np.float64)
    v_cms = np.array([r["V"] for r in rs], dtype=np.float64)
    tref = np.array([r["TREF"] for r in rs], dtype=np.float64)

    if args.quiet_window:
        p0, p1 = [float(v) for v in args.quiet_window.split(":")]
        s_idx = int(np.searchsorted(t_s, p0, side="left"))
        e_idx = int(np.searchsorted(t_s, p1, side="right"))
        found_quiet = True
    else:
        s_idx, e_idx, found_quiet = detect_quiet_window(t_s, v_cms, pwm, min_dur_s=5.0)

    zero_cfg = log_cfg.get("zero_deg", None)
    real_full = summarize_trace(t_s, ang, rate, pwm, x_cm, v_cms, tref, fs, zero_cfg_deg=zero_cfg)
    real_quiet = summarize_trace(
        t_s[s_idx:e_idx] - t_s[s_idx],
        ang[s_idx:e_idx],
        rate[s_idx:e_idx],
        pwm[s_idx:e_idx],
        x_cm[s_idx:e_idx],
        v_cms[s_idx:e_idx],
        tref[s_idx:e_idx],
        fs,
        zero_cfg_deg=zero_cfg,
    )

    if found_quiet and (e_idx - s_idx) < len(t_s):
        print(
            f"\n[Window] Dùng đoạn đứng yên sạch t = {t_s[s_idx]:.1f}..{t_s[e_idx-1]:.1f}s "
            f"(dur={real_quiet['duration_s']:.1f}s) để so sánh với Sim; "
            f"toàn đoạn: X_rms={real_full['x_rms_cm']:.2f} cm."
        )
        real_cmp = real_quiet
        t_r = t_s[s_idx:e_idx] - t_s[s_idx]
        r_ang, r_x, r_pwm = ang[s_idx:e_idx], x_cm[s_idx:e_idx], pwm[s_idx:e_idx]
    else:
        real_cmp = real_full
        t_r, r_ang, r_x, r_pwm = t_s, ang, x_cm, pwm

    if args.no_sim:
        print_comparison_table(real_cmp, None, None, log_cfg, policy_mode=policy_mode, weights_path=args.weights)
        if args.plot_out:
            save_comparison_plot(args.plot_out, t_r, r_ang, r_x, r_pwm, real_cmp)
        return

    sim_dur = float(args.duration) if args.duration is not None else max(10.0, min(60.0, real_cmp["duration_s"]))
    z_off = float(args.zero_offset) if args.zero_offset is not None else real_cmp["zero_offset_deg"]

    sim = run_sim_replay(
        base_cfg, log_cfg, sim_dur, zero_offset_deg=z_off, init_theta_deg=0.5,
        kick_n=args.kick, warmup_s=args.warmup, policy_mode=policy_mode, weights_path=args.weights,
    )
    stride = max(1, step_n)
    sim_ds_m = summarize_trace(
        sim["t"][::stride],
        sim["ang"][::stride],
        sim["rate"][::stride],
        sim["pwm"][::stride],
        sim["x"][::stride],
        sim["v"][::stride],
        sim["tref"][::stride],
        200.0 / stride,
        zero_cfg_deg=zero_cfg,
    )
    sim_200_m = summarize_trace(
        sim["t"], sim["ang"], sim["rate"], sim["pwm"], sim["x"], sim["v"], sim["tref"],
        200.0, zero_cfg_deg=zero_cfg,
    )

    print_comparison_table(real_cmp, sim_ds_m, sim_200_m, log_cfg, policy_mode=policy_mode, weights_path=args.weights)

    if args.plot_out:
        save_comparison_plot(
            args.plot_out,
            t_r, r_ang, r_x, r_pwm, real_cmp,
            sim["t"][::stride], sim["ang"][::stride], sim["x"][::stride], sim["pwm"][::stride], sim_ds_m,
        )


if __name__ == "__main__":
    main()
