import os
import sys
import time
import argparse
import yaml
import numpy as np

from src.utils import (
    plot_simulation_trajectory,
    plot_controller_comparison,
    export_sb3_c_header,
    export_onnx,
)
from src.environment import SelfBalancingGymEnv
from src.models import NumpyMLPPolicy, CascadePIDBaselinePolicy
from src.evaluator import PolicyEvaluator, compute_band_rms


def _load_policy(ckpt_path, env, net_arch, allow_random=False, force_symmetric=False):
    obs_dim = int(env.observation_space.shape[0])
    policy = NumpyMLPPolicy(
        input_dim=obs_dim,
        hidden_dims=(net_arch[0], net_arch[1]),
        output_dim=1,
        obs_inv_scale=env.obs_inv_scale,
        obs_mode=env.obs_mode,
    )
    if os.path.exists(ckpt_path):
        policy.load_weights(ckpt_path)
        if force_symmetric:
            policy.odd_symmetric = True
        if policy.input_dim == obs_dim and np.allclose(policy.obs_inv_scale, 1.0) and not np.allclose(env.obs_inv_scale, 1.0):
            policy.obs_inv_scale = env.obs_inv_scale.copy()
        print(
            f"[Model] Đã nạp: {ckpt_path} "
            f"([{policy.input_dim}->{policy.h1_dim}->{policy.h2_dim}->1], "
            f"bias_free={policy.bias_free}, odd_sym={policy.odd_symmetric}, "
            f"fast_tanh={policy.fast_tanh}, out={policy.output_activation})"
        )
    elif allow_random:
        if force_symmetric:
            policy.odd_symmetric = True
        print(f"[Warning] Chạy với trọng số ngẫu nhiên (--allow-random, odd_symmetric={policy.odd_symmetric}).")
    else:
        sys.exit(f"[Error] Không tìm thấy checkpoint: {ckpt_path}. Vui lòng huấn luyện hoặc chỉ định --weights.")
    return policy


def _build_baseline_pid(config, env):
    pid_cfg = config.get('baseline_pid', {})
    return CascadePIDBaselinePolicy(
        kp_angle=float(pid_cfg.get('kp_angle', 115.0)),
        ki_angle=float(pid_cfg.get('ki_angle', 0.0)),
        kd_angle=float(pid_cfg.get('kd_angle', 5.5)),
        kp_pos=float(pid_cfg.get('kp_pos', 10.0)),
        ki_pos=float(pid_cfg.get('ki_pos', 1.0)),
        kd_pos=float(pid_cfg.get('kd_pos', 24.0)),
        tref_limit_deg=float(pid_cfg.get('tref_limit_deg', 8.0)),
        pos_int_limit_deg=float(pid_cfg.get('pos_int_limit_deg', 3.2)),
        tref_lpf_alpha=float(pid_cfg.get('tref_lpf_alpha', 0.35)),
        pos_loop_divider=env.pos_loop_divider,
        ts=env.Ts,
        max_pwm=env.max_pwm,
        ppo_boost=env.ppo_boost,
        obs_inv_scale=env.obs_inv_scale,
        use_com_state=bool(pid_cfg.get('use_com_state', False)),
        com_height_m=float(pid_cfg.get('com_height_m', env.l_nom)),
        kp2_thresh_deg=float(pid_cfg.get('kp2_thresh_deg', 0.0)),
        kp2_mult=float(pid_cfg.get('kp2_mult', 1.0)),
        pos_int_freeze_deg=float(pid_cfg.get('pos_int_freeze_deg', 0.0)),
    )


def _run_single_trajectory(
    env,
    policy,
    config,
    *,
    angle=None,
    init_x=0.0,
    kick=0.0,
    second_kick=0.0,
    second_kick_t=5.0,
    zero_offset=0.0,
    slope=0.0,
    latency=None,
    vbat=None,
    mass=None,
    duration=10.0,
    seed=42,
):
    """Chạy một kịch bản mô phỏng khép kín và trả về chuỗi thời gian + siêu dữ liệu."""
    if hasattr(policy, 'reset'):
        policy.reset()
    nom_vbat = float(vbat) if vbat is not None else float(config['robot_physics'].get('V_bat', 7.4))
    reset_opts = {'v_bat': nom_vbat, 'fixed_physics': True}
    if angle is not None:
        reset_opts['init_theta_deg'] = float(angle)
    if abs(init_x) > 1e-9:
        reset_opts['init_x'] = float(init_x)
    if abs(zero_offset) > 1e-9:
        reset_opts['zero_offset_deg'] = float(zero_offset)
    if abs(slope) > 1e-9:
        reset_opts['slope_deg'] = float(slope)
    if latency is not None:
        reset_opts['latency_steps'] = int(latency)
    if mass is not None:
        reset_opts['mass_kg'] = float(mass)

    obs, _ = env.reset(seed=seed, options=reset_opts)

    t_hist, theta_hist, x_hist = [], [], []
    pwm_hist, pwm_before_deadband_hist, effective_pwm_hist = [], [], []
    latencies = []
    fallen = False

    steps = int(duration / env.Ts)
    for step_i in range(steps):
        t = step_i * env.Ts
        dist_force = kick if (2.0 <= t <= 2.10 and abs(kick) > 1e-9) else 0.0
        if abs(second_kick) > 1e-9 and (second_kick_t <= t <= second_kick_t + 0.10):
            dist_force += second_kick

        t_start = time.perf_counter()
        action = policy.forward(obs)
        latencies.append((time.perf_counter() - t_start) * 1e6)

        obs, _, terminated, _, info = env.step(action, disturbance=dist_force)

        t_hist.append(t)
        theta_hist.append(info['theta_deg'])
        x_hist.append(info['x_pos'])
        pwm_hist.append(info['applied_pwm'])
        pwm_before_deadband_hist.append(info['u_ppo'])
        effective_pwm_hist.append(info['effective_pwm'])

        if terminated:
            fallen = True
            print(f"[Sim] Robot ngã tại t = {t:.2f}s (Góc = {info['theta_deg']:.1f}°)")
            break

    kick_windows = []
    if abs(kick) > 1e-9:
        kick_windows.append((2.0, 2.10))
    if abs(second_kick) > 1e-9:
        kick_windows.append((float(second_kick_t), float(second_kick_t) + 0.10))

    return {
        't': t_hist,
        'theta': theta_hist,
        'x': x_hist,
        'pwm': pwm_hist,
        'u_ppo': pwm_before_deadband_hist,
        'effective_pwm': effective_pwm_hist,
        'fallen': fallen,
        'latencies': latencies,
        'kick_windows': kick_windows,
    }


def run_inference():
    parser = argparse.ArgumentParser(description="Test & Evaluate RL / PID Self-Balancing Robot Controller")
    parser.add_argument("--config", type=str, default="configs/real_6v_cad_v2.yaml", help="Path to config")
    parser.add_argument("--weights", type=str, default=None, help="Custom weights .npz path")
    parser.add_argument("--baseline-pid", action="store_true", help="Evaluate STM32 Cascade PID baseline (115/0/5.5, PPID 10/1.0/24, D125 R80)")
    parser.add_argument("--compare", nargs="+", default=None, help="Compare multiple .npz checkpoints (use 'PID' token to include baseline PID)")
    parser.add_argument("--export-winner", action="store_true", help="Save A/B winner to ab_winner_policy.npz; update STM32 header only if deploy gate passes")
    parser.add_argument("--export-onnx", type=str, default=None, help="Optional .onnx path to export loaded policy for Netron")
    parser.add_argument("--deploy-gate", type=str, default="real_robot", choices=["real_robot", "no_kick", "all"], help="Gate criteria")
    parser.add_argument("--force-export-stm32", action="store_true", help="Force overwriting canonical best_policy.npz and STM32 header")
    parser.add_argument("--output-figure", type=str, default=None, help="Custom output PNG path for trajectory plot")
    parser.add_argument("--report-out", type=str, default=None, help="Optional Markdown file path to save report")
    parser.add_argument("--kick", type=float, default=0.0, help="External disturbance force in Newtons (default: 0.0)")
    parser.add_argument("--angle", type=float, default=None, help="Specific initial pitch angle in degrees")
    parser.add_argument("--init-x", type=float, default=0.0, help="Initial wheel position offset in meters")
    parser.add_argument("--second-kick", type=float, default=0.0, help="Optional second disturbance force in Newtons")
    parser.add_argument("--second-kick-t", type=float, default=5.0, help="Start time in seconds for --second-kick")
    parser.add_argument("--zero-offset", type=float, default=0.0, help="Artificial ZERO calibration offset in degrees for single-run test")
    parser.add_argument("--slope", type=float, default=0.0, help="Artificial floor slope angle in degrees for single-run test")
    parser.add_argument("--latency", type=int, default=None, help="Override fixed latency steps for single-run test")
    parser.add_argument("--vbat", type=float, default=None, help="Override battery voltage for single-run test")
    parser.add_argument("--mass", type=float, default=None, help="Override robot mass in kg for single-run test")
    parser.add_argument("--title", type=str, default=None, help="Optional custom plot title")
    parser.add_argument("--plot-suite", type=str, default=None, help="Output directory to render the full 9-figure diagnostic & PID comparison suite")
    parser.add_argument("--duration", type=float, default=10.0, help="Simulation duration in seconds (default: 10.0s)")
    parser.add_argument("--eval-matrix", action="store_true", help="Run full 98-scenario evaluation matrix")
    parser.add_argument("--symmetric", action="store_true", help="Force odd-symmetric inference")
    parser.add_argument("--allow-random", action="store_true", help="Allow running with uninitialized random weights")
    args = parser.parse_args()

    if not os.path.exists(args.config):
        sys.exit(f"[Error] Không tìm thấy file cấu hình: {args.config}")

    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    env = SelfBalancingGymEnv(config)
    net_arch = config['rl_training'].get('net_arch', [64, 64])
    evaluator = PolicyEvaluator(config)

    if args.compare:
        print("==============================================================================")
        print("      SO SÁNH CÁC CONTROLLER TRÊN CÙNG BỘ TEST ĐỘC LẬP (98 KỊCH BẢN)         ")
        print("==============================================================================")
        compared = []
        items = list(args.compare)
        if args.baseline_pid and "PID" not in [x.upper() for x in items]:
            items.append("PID")

        for path in items:
            if path.upper() == "PID":
                pol = _build_baseline_pid(config, env)
                lbl = "Cascade_PID_Baseline"
            else:
                pol = _load_policy(path, env, net_arch, allow_random=False, force_symmetric=args.symmetric)
                lbl = os.path.basename(path)
            summ = evaluator.evaluate(pol, quick_eval=False)
            compared.append((lbl, path, pol, summ))

        compared.sort(key=lambda item: item[3]['ranking_key'], reverse=True)

        md_sections = []
        md_sections.append("# BÁO CÁO SO SÁNH CONTROLLER (98 KỊCH BẢN ĐỘC LẬP)")
        md_sections.append(f"- **Config vật lý:** `{args.config}` | **Deploy Gate:** `{args.deploy_gate}`")
        md_sections.append("\n## 1. Bảng Xếp Hạng Tổng Thể (98 kịch bản)")
        overall_header = [
            "| Hạng | Controller | Ngã | Giữ VT (2s cuối) | Final X (TB / Max) | Settle TB | RMS ΔPWM | HF PWM (8–30 Hz) | Kp / Kd_eff | Cổng STM32 |",
            "|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
        ]
        overall_rows = []
        for rank, (lbl, _, _, s) in enumerate(compared, start=1):
            settle_str = f"{s['mean_settle_s']:.2f}s" if s['mean_settle_s'] is not None else "Không đạt"
            gate_ok, _ = evaluator.check_deploy_gate(s, gate_mode=args.deploy_gate)
            gains = s.get('linearized_gains') or {}
            gain_str = f"{gains.get('kp_pwm_per_deg', 0.0):.1f} / {gains.get('kd_effective_dps', 0.0):.2f}"
            overall_rows.append(
                f"| #{rank} | {lbl} | {s['fall_count']}/{s['total_runs']} ({s['fall_rate_pct']:.1f}%) | "
                f"{s['hold_count']}/{s['total_runs']} ({s['hold_rate_pct']:.1f}%) | "
                f"{evaluator._fmt_cm_pair(s, 'mean_final_x_m', 'max_final_x_m')} | "
                f"{settle_str} | {s.get('mean_rms_dpwm', 0.0):.1f} | {s.get('mean_hf_pwm_rms', 0.0):.1f} | "
                f"{gain_str} | {'ĐẠT' if gate_ok else 'CHẶN'} |"
            )
        overall_block = "\n".join(overall_header + overall_rows)
        print("\n" + overall_block)
        md_sections.append(overall_block)

        hp_entries = []
        for lbl, _, pol, _ in compared:
            hp_entries.append({
                'label': lbl,
                'hold30': evaluator.evaluate_hold30(pol),
                'push_dev': evaluator.evaluate_push_seeds(pol, seeds=range(7000, 7010)),
                'push_confirm': evaluator.evaluate_push_seeds(pol, seeds=range(7100, 7110)),
            })
        hp_block = "\n## 2. " + evaluator.format_hold_push_comparison(hp_entries).lstrip("# ")
        print("\n" + hp_block)
        md_sections.append(hp_block)

        best_lbl, best_path, best_pol, best_summ = compared[0]
        print(f"\n[Winner] Bản xếp hạng #1: {best_lbl}")
        winner_report = evaluator.format_report(best_summ, deploy_gate_mode=args.deploy_gate, policy=best_pol)
        print("\n" + winner_report + "\n")

        for rank, (lbl, _, pol, s) in enumerate(compared, start=1):
            md_sections.append(f"\n---\n## Chi Tiết Hạng #{rank}: `{lbl}`")
            md_sections.append(evaluator.format_report(s, deploy_gate_mode=args.deploy_gate, policy=pol))

        report_out = args.report_out if args.report_out else os.path.join("outputs", "reports", "ab_comparison_report.md")
        os.makedirs(os.path.dirname(os.path.abspath(report_out)), exist_ok=True)
        with open(report_out, "w", encoding="utf-8") as rf:
            rf.write("\n\n".join(md_sections) + "\n")
        print(f"[Report] Đã lưu đầy đủ bảng điểm sang: {report_out}")

        if args.export_winner:
            rl_winner_item = next((item for item in compared if isinstance(item[2], NumpyMLPPolicy)), None)
            if rl_winner_item is None:
                print("[Notice] Không có chính sách RL (NumpyMLPPolicy) nào trong --compare để xuất ab_winner.")
            else:
                rl_lbl, _, rl_pol, rl_summ = rl_winner_item
                if rl_lbl != best_lbl:
                    print(f"[Winner Export] `{best_lbl}` đứng đầu bảng tổng thể; xuất RL đứng đầu `{rl_lbl}` sang ab_winner.")
                else:
                    print(f"[Winner Export] Xuất chính sách RL #1 `{rl_lbl}` sang ab_winner.")

                ckpt_dir = config['export']['checkpoint_dir']
                hdr_dir = config['export']['header_output_dir']
                hdr_name = config['export'].get('header_filename', 'rl_sb3_stm32.h')
                stem, ext = os.path.splitext(hdr_name)
                os.makedirs(ckpt_dir, exist_ok=True)
                os.makedirs(hdr_dir, exist_ok=True)

                ab_winner_npz = os.path.join(ckpt_dir, "ab_winner_policy.npz")
                ab_winner_hdr = os.path.join(hdr_dir, f"{stem}_ab_winner{ext}")
                rl_pol.save_weights(ab_winner_npz)
                export_sb3_c_header(rl_pol, ab_winner_hdr)
                if bool(args.export_onnx or config.get('export', {}).get('export_onnx', False)):
                    onnx_dir = config.get('export', {}).get('onnx_output_dir', "outputs/onnx")
                    os.makedirs(onnx_dir, exist_ok=True)
                    export_onnx(rl_pol, os.path.join(onnx_dir, f"{stem}_ab_winner.onnx"))

                passed, reasons = evaluator.check_deploy_gate(rl_summ, gate_mode=args.deploy_gate)
                if passed or args.force_export_stm32:
                    rl_pol.save_weights(os.path.join(ckpt_dir, "best_policy.npz"))
                    export_sb3_c_header(rl_pol, os.path.join(hdr_dir, hdr_name))
                    stm32_inc = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "Project_self", "Core", "Inc", hdr_name))
                    if os.path.isdir(os.path.dirname(stm32_inc)):
                        export_sb3_c_header(rl_pol, stm32_inc)
                else:
                    print("[Gate Blocked] Bản RL thắng A/B chưa đạt cổng STM32:\n" + "\n".join(f"  {r}" for r in reasons))
        return

    if args.baseline_pid:
        policy = _build_baseline_pid(config, env)
        print(
            f"[Baseline] Đang đánh giá Cascade PID chuẩn "
            f"(PID {policy.kp_angle:.0f}/{policy.ki_angle:.0f}/{policy.kd_angle:.1f}, "
            f"PPID {policy.kp_pos:.1f}/{policy.ki_pos:.1f}/{policy.kd_pos:.1f})."
        )
    else:
        ckpt_path = args.weights if args.weights is not None else os.path.join(config['export']['checkpoint_dir'], "best_policy.npz")
        policy = _load_policy(ckpt_path, env, net_arch, allow_random=args.allow_random, force_symmetric=args.symmetric)
        if args.export_onnx:
            export_onnx(policy, args.export_onnx)

    if args.eval_matrix:
        n_ext = 30 if evaluator.extended_stress else 0
        n_total_suite = (
            (98 + len(evaluator.quick_zero_offsets_deg))
            + (len(evaluator.stress_delays) * 2 + len(evaluator.stress_zero_offsets_deg))
            + n_ext
            + 30
            + 40
        )
        print("==============================================================================")
        print(f"   CHẠY MA TRẬN ĐÁNH GIÁ TOÀN DIỆN ({n_total_suite} KỊCH BẢN ĐỘC LẬP)            ")
        print("==============================================================================")
        lbl = "Cascade_PID_Baseline" if args.baseline_pid else os.path.basename(ckpt_path)
        summary = evaluator.evaluate(policy, quick_eval=False)
        report = evaluator.format_report(summary, deploy_gate_mode=args.deploy_gate, policy=policy)
        hold30 = evaluator.evaluate_hold30(policy)
        push_dev = evaluator.evaluate_push_seeds(policy, seeds=range(7000, 7010))
        push_confirm = evaluator.evaluate_push_seeds(policy, seeds=range(7100, 7110))
        hp_report = evaluator.format_hold_push_comparison([{
            'label': lbl,
            'hold30': hold30,
            'push_dev': push_dev,
            'push_confirm': push_confirm,
        }])
        full_report = report + "\n\n" + hp_report
        print("\n" + full_report + "\n")
        if args.report_out:
            os.makedirs(os.path.dirname(os.path.abspath(args.report_out)), exist_ok=True)
            with open(args.report_out, "w", encoding="utf-8") as rf:
                rf.write(full_report + "\n")
            print(f"[Report] Đã lưu báo cáo đánh giá sang: {args.report_out}")
        if not args.plot_suite:
            return

    if args.plot_suite:
        out_dir = os.path.abspath(args.plot_suite)
        os.makedirs(out_dir, exist_ok=True)
        prefix = "v3_ppo_" if str(getattr(env, 'obs_mode', '')).lower() == '7d_int' else "rl_"
        suite_specs = [
            (
                f"{prefix}kick0p5N.png",
                "PPO v3: Kick +0.5 N (0°, 6.0V, 10s)",
                dict(angle=0.0, kick=0.5, duration=10.0),
            ),
            (
                f"{prefix}kick0p7N_3deg.png",
                "PPO v3: Initial +3.0° + Strong Kick +0.7 N (10s)",
                dict(angle=3.0, kick=0.7, duration=10.0),
            ),
            (
                f"{prefix}zero_offset_1p2deg.png",
                "PPO v3: ZERO Offset +1.2° (15s)",
                dict(angle=0.0, zero_offset=1.2, duration=15.0),
            ),
            (
                f"{prefix}combo_zero1p0_kick0p5.png",
                "PPO v3: Combo ZERO +1.0° + Kick +0.5 N (12s)",
                dict(angle=0.0, zero_offset=1.0, kick=0.5, duration=12.0),
            ),
            (
                f"{prefix}slope_1p0deg.png",
                "PPO v3: Floor Slope +1.0° (12s)",
                dict(angle=0.0, slope=1.0, duration=12.0),
            ),
            (
                f"{prefix}recenter_10cm.png",
                "PPO v3: Recenter from x = +10 cm (10s)",
                dict(angle=0.0, init_x=0.10, duration=10.0),
            ),
            (
                f"{prefix}double_kick.png",
                "PPO v3: Double Kick (+0.5 N @ 2s, -0.5 N @ 5s, 10s)",
                dict(angle=0.0, kick=0.5, second_kick=-0.5, second_kick_t=5.0, duration=10.0),
            ),
            (
                f"{prefix}delay20ms_kick0p5N.png",
                "PPO v3: Hardware Latency 20 ms + Kick +0.5 N (10s)",
                dict(angle=0.0, kick=0.5, latency=4, duration=10.0),
            ),
        ]

        print("\n==============================================================================")
        print(f"      XUẤT BỘ 9 ĐỒ THỊ CHẨN ĐOÁN & SO SÁNH ({out_dir})")
        print("==============================================================================")
        print("| Kịch bản | Max |θ| | Max |x| | Final |x| | Giữ VT | HF PWM |")
        print("|:---|:---:|:---:|:---:|:---:|:---:|")

        saved_trajs = {}
        for fname, title, kw in suite_specs:
            tr = _run_single_trajectory(env, policy, config, seed=42, **kw)
            saved_trajs[fname] = (tr, kw)
            fig_path = os.path.join(out_dir, fname)
            plot_simulation_trajectory(
                tr['t'], tr['theta'], tr['x'], tr['pwm'], fig_path,
                pwm_before_deadband=tr['u_ppo'],
                effective_pwm=tr['effective_pwm'],
                title=title,
                kick_windows=tr['kick_windows'],
                hold_angle_deg=evaluator.hold_angle_deg,
                hold_pos_m=evaluator.hold_pos_m,
            )
            dur = float(kw['duration'])
            held, _ = evaluator.compute_hold_metrics(tr['t'], tr['theta'], tr['x'], tr['fallen'], dur)
            hf = compute_band_rms(tr['pwm'], env.Ts, f_low=8.0, f_high=30.0)
            max_deg = float(np.max(np.abs(tr['theta'])))
            max_x = float(np.max(np.abs(tr['x'])))
            fin_x = float(abs(tr['x'][-1]))
            print(f"| {title} | {max_deg:.2f}° | {max_x*100:.2f} cm | {fin_x*100:.2f} cm | {'ĐẠT' if held else 'CHƯA'} | {hf:.1f} |")

        pid_pol = _build_baseline_pid(config, env)
        tr_rl_kick, kw_kick = saved_trajs[f"{prefix}kick0p5N.png"]
        tr_pid_kick = _run_single_trajectory(env, pid_pol, config, seed=42, **kw_kick)
        tr_rl_zero, kw_zero = saved_trajs[f"{prefix}zero_offset_1p2deg.png"]
        tr_pid_zero = _run_single_trajectory(env, pid_pol, config, seed=42, **kw_zero)

        compare_specs = [
            {
                'title': "Kick +0.5 N (0°, 6.0V, 10s)",
                'kick_windows': tr_rl_kick['kick_windows'],
                'rl': tr_rl_kick,
                'pid': tr_pid_kick,
            },
            {
                'title': "ZERO Offset +1.2° (15s)",
                'kick_windows': tr_rl_zero['kick_windows'],
                'rl': tr_rl_zero,
                'pid': tr_pid_zero,
            },
        ]
        compare_path = os.path.join(out_dir, f"{prefix}vs_pid_compare.png")
        plot_controller_comparison(compare_specs, compare_path)
        return

    # Chạy đơn kịch bản và vẽ đồ thị
    print("==============================================================================")
    print("      CHẠY MÔ PHỎNG ĐỒNG BỘ CAO ĐỘ (SIM-TO-REAL RESPONSE)                     ")
    print(f"      Disturbance Kick Force: {args.kick:.2f} N (t = 2.0s to 2.1s)            ")
    print(f"      Thời gian mô phỏng:     {args.duration:.1f} s                            ")
    print("==============================================================================")

    tr = _run_single_trajectory(
        env, policy, config,
        angle=args.angle,
        init_x=args.init_x,
        kick=args.kick,
        second_kick=args.second_kick,
        second_kick_t=args.second_kick_t,
        zero_offset=args.zero_offset,
        slope=args.slope,
        latency=args.latency,
        vbat=args.vbat,
        mass=args.mass,
        duration=args.duration,
        seed=42,
    )
    t_hist = tr['t']
    theta_hist = tr['theta']
    x_hist = tr['x']
    pwm_hist = tr['pwm']
    pwm_before_deadband_hist = tr['u_ppo']
    effective_pwm_hist = tr['effective_pwm']
    fallen = tr['fallen']
    latencies = tr['latencies']

    fig_dir = config['export']['figures_dir']
    fig_path = args.output_figure if args.output_figure else os.path.join(fig_dir, "rl_inference_test.png")
    fig_path_abs = os.path.abspath(fig_path)
    os.makedirs(os.path.dirname(fig_path_abs), exist_ok=True)
    plot_simulation_trajectory(
        t_hist, theta_hist, x_hist, pwm_hist, fig_path_abs,
        pwm_before_deadband=pwm_before_deadband_hist,
        effective_pwm=effective_pwm_hist,
        title=args.title,
        kick_windows=tr['kick_windows'],
        hold_angle_deg=evaluator.hold_angle_deg,
        hold_pos_m=evaluator.hold_pos_m,
    )

    avg_lat = float(np.mean(latencies))
    max_lat = float(np.max(latencies))
    max_deg = float(np.max(np.abs(theta_hist)))
    max_x = float(np.max(np.abs(x_hist)))
    final_x = float(abs(x_hist[-1]))
    final_deg = float(abs(theta_hist[-1]))
    rms_pwm = float(np.sqrt(np.mean(np.square(pwm_hist))))
    rms_dpwm = float(np.sqrt(np.mean(np.square(np.diff(pwm_hist))))) if len(pwm_hist) > 1 else 0.0
    hf_pwm_rms = compute_band_rms(pwm_hist, env.Ts, f_low=8.0, f_high=30.0)
    survive_s = t_hist[-1] if fallen else args.duration
    pos_held, settle_t = evaluator.compute_hold_metrics(t_hist, theta_hist, x_hist, fallen, args.duration)
    hold_str = f"ĐẠT (ổn định từ {settle_t:.2f}s)" if pos_held else "KHÔNG ĐẠT"
    gains = policy.compute_linearized_gains(max_pwm=env.max_pwm, ppo_boost=env.ppo_boost)

    print("\n------------------- KẾT QUẢ HIỆU NĂNG -------------------")
    print(f"  Thời gian cân bằng sống sót : {survive_s:.2f} / {args.duration:.2f} s")
    print(f"  Độ lệch góc lớn nhất        : {max_deg:.2f}° (Cuối: {final_deg:.2f}° | Ngưỡng ngã: {env.cfg['gym_env']['fall_angle_deg']}°)")
    print(f"  Độ lệch vị trí lớn nhất     : {max_x*100:.2f} cm (Cuối: {final_x*100:.2f} cm)")
    print(f"  Giữ vị trí 2s cuối (≤2 cm)  : {hold_str}")
    print(f"  RMS PWM / RMS ΔPWM          : {rms_pwm:.1f} / {rms_dpwm:.1f}")
    print(f"  Phổ rung 8–30 Hz (HF PWM)   : {hf_pwm_rms:.1f}")
    print(f"  Độ lợi tại gốc (Kp / Kd)    : {gains['kp_pwm_per_deg']:.2f} PWM/° | {gains['kd_effective_dps']:.2f} PWM/(°/s)")
    if 'ki_x_pwm_per_cm_s' in gains:
        print(f"  Độ lợi tích phân (Ki_x)     : {gains['ki_x_pwm_per_cm_s']:.2f} PWM/(cm·s)")
    print(f"  Độ trễ suy luận Python TB   : {avg_lat:.2f} µs (Cực đại: {max_lat:.2f} µs)")
    print("---------------------------------------------------------")


if __name__ == "__main__":
    run_inference()
