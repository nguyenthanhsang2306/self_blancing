import math
import numpy as np
from src.environment import SelfBalancingGymEnv


def compute_band_rms(signal, ts, f_low=8.0, f_high=30.0):
    """Tính RMS phổ tín hiệu trong dải tần [f_low, f_high] Hz bằng rFFT (bắt dao động 15 Hz)."""
    arr = np.asarray(signal, dtype=np.float64)
    n = arr.shape[0]
    if n < 16:
        return 0.0
    arr_ac = arr - np.mean(arr)
    spec = np.fft.rfft(arr_ac)
    freqs = np.fft.rfftfreq(n, d=ts)
    pwr = np.abs(spec) ** 2
    weights = np.full_like(pwr, 2.0, dtype=np.float64)
    weights[0] = 1.0
    if n % 2 == 0 and len(weights) > 1:
        weights[-1] = 1.0
    mask = (freqs >= f_low) & (freqs <= f_high)
    if not np.any(mask):
        return 0.0
    band_mean_sq = float(np.sum(weights[mask] * pwr[mask])) / float(n * n)
    return math.sqrt(max(0.0, band_mean_sq))


class PolicyEvaluator:
    """
    Bộ đánh giá độc lập toàn diện cho Controller (RL / Cascade PID):
      - Ma trận chuẩn 10s (90 ca mặc định): 6 góc x 5 mức đẩy x 3 mức pin.
      - Các ca đẩy từ 0° (2 ca, cấu hình qua `evaluation.zero_kicks`).
      - Các ca dài 20–30s (6 ca) bắt trôi vị trí chậm.
      - Chỉ số chống rung 15 Hz: RMS(ΔPWM), HF_PWM (8–30 Hz), HF_Theta (8–30 Hz),
        và độ lợi tuyến tính hóa (Kp_deg, Kd_eff).
      - Stress-test bổ sung (tùy chọn): trễ phần cứng 10/20/30 ms và lệch góc ZERO ±1°.
    """

    def __init__(self, config=None):
        if config is None:
            config = {}
        self.config = config
        eval_cfg = config.get('evaluation', {})
        phys_cfg = config.get('robot_physics', {})

        self.ts = float(phys_cfg.get('Ts', config.get('system', {}).get('Ts', 0.005)))
        self.max_pwm = float(phys_cfg.get('max_pwm', 999.0))
        self.ppo_boost = float(phys_cfg.get('ppo_boost', 1.30))

        self.test_angles = [float(a) for a in eval_cfg.get('test_angles', [-5.0, -3.0, -1.0, 1.0, 3.0, 5.0])]
        self.test_kicks = [float(k) for k in eval_cfg.get('test_kicks', [0.0, 1.0, -1.0, 2.0, -2.0])]
        self.test_vbats = [float(v) for v in eval_cfg.get('test_vbats', [7.2, 7.4, 8.4])]
        self.nominal_vbat = float(eval_cfg.get(
            'nominal_vbat',
            phys_cfg.get('V_bat', self.test_vbats[1] if len(self.test_vbats) >= 2 else self.test_vbats[0]),
        ))
        v_min = self.test_vbats[0]
        v_max = self.test_vbats[-1]
        self.duration = float(eval_cfg.get('duration_s', 10.0))
        self.hold_window_s = float(eval_cfg.get('hold_window_s', 2.0))
        self.hold_angle_deg = float(eval_cfg.get('hold_angle_deg', 0.50))
        self.hold_pos_m = float(eval_cfg.get('hold_pos_m', 0.020))

        self.zero_kicks = [float(k) for k in eval_cfg.get('zero_kicks', [1.5, -1.5])]
        self.zero_deg_kick_scenarios = [
            (0.0, float(zk), self.nominal_vbat, self.duration)
            for zk in self.zero_kicks
        ]

        long_kick = float(eval_cfg.get('long_kick', 1.0))
        self.long_scenarios = [
            (-5.0, 0.0, self.nominal_vbat, 25.0),
            (+5.0, 0.0, self.nominal_vbat, 25.0),
            (-3.0, -long_kick, self.nominal_vbat, 20.0),
            (+3.0, +long_kick, self.nominal_vbat, 20.0),
            (-1.0, 0.0, v_min, 30.0),
            (+1.0, 0.0, v_max, 30.0),
        ]

        self.stress_delays = [int(d) for d in eval_cfg.get('stress_delays', [])]
        self.stress_zero_offsets_deg = [float(z) for z in eval_cfg.get('stress_zero_offsets_deg', [])]
        self.stress_firmware_profiles = list(eval_cfg.get('stress_firmware_profiles', []))
        self.quick_zero_offsets_deg = [float(z) for z in eval_cfg.get('quick_zero_offsets_deg', [])]
        self.extended_stress = bool(eval_cfg.get('extended_stress', False))
        self.max_kd_dps = eval_cfg.get('max_kd_dps', None)
        if self.max_kd_dps is not None:
            self.max_kd_dps = float(self.max_kd_dps)
        self.max_hf_pwm_rms = eval_cfg.get('max_hf_pwm_rms', None)
        if self.max_hf_pwm_rms is not None:
            self.max_hf_pwm_rms = float(self.max_hf_pwm_rms)
        self.gate_20ms_hf = bool(eval_cfg.get('gate_20ms_hf', False))
        default_hf_20ms = self.max_hf_pwm_rms if self.max_hf_pwm_rms is not None else 100.0
        self.max_hf_20ms_rms = float(eval_cfg.get('max_hf_20ms_rms', default_hf_20ms))

    def compute_hold_metrics(self, t_hist, theta_hist, x_hist, fallen, duration):
        """
        Chỉ tính là giữ vị trí ĐẠT khi xe không ngã và duy trì đồng thời
        |theta| <= hold_angle_deg và |x| <= hold_pos_m trong trọn vẹn hold_window_s cuối.
        """
        hold_steps = max(1, int(round(min(self.hold_window_s, duration) / self.ts)))
        position_held = False
        settling_time = None
        if not fallen and len(t_hist) >= hold_steps:
            in_bounds = [
                (abs(th) <= self.hold_angle_deg and abs(pos) <= self.hold_pos_m)
                for th, pos in zip(theta_hist, x_hist)
            ]
            if all(in_bounds[-hold_steps:]):
                position_held = True
                last_violation_idx = -1
                for i in range(len(in_bounds) - 1, -1, -1):
                    if not in_bounds[i]:
                        last_violation_idx = i
                        break
                settling_time = 0.0 if last_violation_idx == -1 else float(t_hist[last_violation_idx + 1])
        return position_held, settling_time

    def evaluate_single_run(
        self,
        policy,
        init_theta_deg,
        kick_n,
        vbat_v,
        duration=10.0,
        eval_seed=1001,
        init_x_m=0.0,
        latency_steps=None,
        zero_offset_deg=None,
        slope_deg=None,
        mass_kg=None,
        deadband_phys_scale=None,
        deadband=None,
        action_lpf_alpha=None,
        second_kick_n=0.0,
        second_kick_t=5.0,
    ):
        env = SelfBalancingGymEnv(self.config, seed=eval_seed)
        steps = int(duration / env.Ts)

        if hasattr(policy, 'reset'):
            policy.reset()

        reset_opts = {
            'init_theta_deg': init_theta_deg,
            'init_x': init_x_m,
            'v_bat': vbat_v,
            'fixed_physics': True,
        }
        if latency_steps is not None:
            reset_opts['latency_steps'] = int(latency_steps)
        if zero_offset_deg is not None:
            reset_opts['zero_offset_deg'] = float(zero_offset_deg)
        if slope_deg is not None:
            reset_opts['slope_deg'] = float(slope_deg)
        if mass_kg is not None:
            reset_opts['mass_kg'] = float(mass_kg)
        if deadband_phys_scale is not None:
            reset_opts['deadband_phys_scale'] = float(deadband_phys_scale)
        if deadband is not None:
            reset_opts['deadband'] = float(deadband)
        if action_lpf_alpha is not None:
            reset_opts['action_lpf_alpha'] = float(action_lpf_alpha)

        obs, _ = env.reset(seed=eval_seed, options=reset_opts)

        t_hist = []
        theta_hist = []
        x_hist = []
        pwm_hist = []
        fallen = False

        for step_i in range(steps):
            t = step_i * env.Ts
            dist_force = kick_n if (2.0 <= t <= 2.10) else 0.0
            if second_kick_n != 0.0 and (second_kick_t <= t <= second_kick_t + 0.10):
                dist_force += second_kick_n

            if hasattr(policy, 'forward'):
                action = policy.forward(obs)
            elif hasattr(policy, 'predict'):
                action, _ = policy.predict(obs, deterministic=True)
            elif callable(policy):
                action = policy(obs)
            else:
                raise ValueError("Policy không hỗ trợ phương thức forward hoặc predict.")

            obs, reward, terminated, truncated, info = env.step(action, disturbance=dist_force)

            t_hist.append(t)
            theta_hist.append(info['theta_deg'])
            x_hist.append(info['x_pos'])
            pwm_hist.append(info['applied_pwm'])

            if terminated:
                fallen = True
                break

        survive_time = t_hist[-1] if fallen else duration
        max_deg = float(np.max(np.abs(theta_hist)))
        max_x = float(np.max(np.abs(x_hist)))
        final_deg = float(abs(theta_hist[-1]))
        final_x = float(abs(x_hist[-1]))
        rms_pwm = float(np.sqrt(np.mean(np.square(pwm_hist))))

        tail_steps = min(len(pwm_hist), max(1, int(round(4.0 / env.Ts))))
        pwm_tail = np.asarray(pwm_hist[-tail_steps:], dtype=np.float64)
        th_tail = np.asarray(theta_hist[-tail_steps:], dtype=np.float64)
        rms_dpwm = float(np.sqrt(np.mean(np.square(np.diff(pwm_tail))))) if len(pwm_tail) > 1 else 0.0
        hf_pwm_rms = compute_band_rms(pwm_tail, env.Ts, f_low=8.0, f_high=30.0)
        hf_theta_deg_rms = compute_band_rms(th_tail, env.Ts, f_low=8.0, f_high=30.0)

        hold_steps = max(1, int(round(min(self.hold_window_s, duration) / env.Ts)))
        max_x_2s = float(np.max(np.abs(x_hist[-hold_steps:])))
        max_deg_2s = float(np.max(np.abs(theta_hist[-hold_steps:])))

        position_held, settling_time = self.compute_hold_metrics(t_hist, theta_hist, x_hist, fallen, duration)

        return {
            'init_theta': init_theta_deg,
            'init_x': init_x_m,
            'kick': kick_n,
            'vbat': vbat_v,
            'duration': duration,
            'is_long': duration > self.duration + 1e-6,
            'latency_steps': latency_steps,
            'zero_offset_deg': zero_offset_deg,
            'fallen': fallen,
            'position_held': position_held,
            'survive_time': survive_time,
            'max_deg': max_deg,
            'max_deg_2s': max_deg_2s,
            'final_deg': final_deg,
            'max_x': max_x,
            'max_x_2s': max_x_2s,
            'final_x': final_x,
            'settling_time': settling_time,
            'rms_pwm': rms_pwm,
            'rms_dpwm': rms_dpwm,
            'hf_pwm_rms': hf_pwm_rms,
            'hf_theta_deg_rms': hf_theta_deg_rms,
        }

    def _summarize_subset(self, runs):
        total_runs = len(runs)
        fall_count = sum(1 for r in runs if r['fallen'])
        fall_rate = (fall_count / total_runs) * 100.0 if total_runs else 0.0
        hold_count = sum(1 for r in runs if r['position_held'])
        hold_rate = (hold_count / total_runs) * 100.0 if total_runs else 0.0

        survived_runs = [r for r in runs if not r['fallen']]
        held_runs = [r for r in runs if r['position_held']]
        mean_survive_s = float(np.mean([r['survive_time'] for r in runs])) if runs else 0.0

        if survived_runs:
            mean_max_x = float(np.mean([r['max_x'] for r in survived_runs]))
            max_x_worst = float(np.max([r['max_x'] for r in survived_runs]))
            mean_max_x_2s = float(np.mean([r.get('max_x_2s', r['final_x']) for r in survived_runs]))
            worst_max_x_2s = float(np.max([r.get('max_x_2s', r['final_x']) for r in survived_runs]))
            mean_final_x = float(np.mean([r['final_x'] for r in survived_runs]))
            max_final_x = float(np.max([r['final_x'] for r in survived_runs]))
            mean_rms_pwm = float(np.mean([r['rms_pwm'] for r in survived_runs]))
            mean_rms_dpwm = float(np.mean([r.get('rms_dpwm', 0.0) for r in survived_runs]))
            mean_hf_pwm_rms = float(np.mean([r.get('hf_pwm_rms', 0.0) for r in survived_runs]))
            max_hf_pwm_rms = float(np.max([r.get('hf_pwm_rms', 0.0) for r in survived_runs]))
            mean_hf_theta_deg_rms = float(np.mean([r.get('hf_theta_deg_rms', 0.0) for r in survived_runs]))
        else:
            mean_max_x = 1.0
            max_x_worst = 1.0
            mean_max_x_2s = 1.0
            worst_max_x_2s = 1.0
            mean_final_x = 1.0
            max_final_x = 1.0
            mean_rms_pwm = 999.0
            mean_rms_dpwm = 999.0
            mean_hf_pwm_rms = 999.0
            max_hf_pwm_rms = 999.0
            mean_hf_theta_deg_rms = 99.0

        mean_settle = float(np.mean([r['settling_time'] for r in held_runs])) if held_runs else None

        return {
            'total_runs': total_runs,
            'survived_count': len(survived_runs),
            'has_survivors': bool(survived_runs),
            'fall_count': fall_count,
            'fall_rate_pct': fall_rate,
            'hold_count': hold_count,
            'hold_rate_pct': hold_rate,
            'mean_max_x_m': mean_max_x,
            'max_x_worst_m': max_x_worst,
            'mean_max_x_2s_m': mean_max_x_2s,
            'worst_max_x_2s_m': worst_max_x_2s,
            'mean_final_x_m': mean_final_x,
            'max_final_x_m': max_final_x,
            'mean_settle_s': mean_settle,
            'mean_survive_s': mean_survive_s,
            'mean_rms_pwm': mean_rms_pwm,
            'mean_rms_dpwm': mean_rms_dpwm,
            'mean_hf_pwm_rms': mean_hf_pwm_rms,
            'max_hf_pwm_rms': max_hf_pwm_rms,
            'mean_hf_theta_deg_rms': mean_hf_theta_deg_rms,
        }

    def _build_summary(self, results, policy=None):
        """Tổng hợp chỉ số tổng thể, theo nhóm, độ lợi tuyến tính hóa và khóa xếp hạng."""
        overall = self._summarize_subset(results)

        no_kick_runs = [r for r in results if (not r['is_long']) and abs(r['kick']) < 1e-6]
        with_kick_runs = [r for r in results if (not r['is_long']) and abs(r['kick']) >= 1e-6]
        long_drift_runs = [r for r in results if r['is_long']]

        group_summaries = {
            'no_kick': self._summarize_subset(no_kick_runs),
            'with_kick': self._summarize_subset(with_kick_runs),
            'long_drift': self._summarize_subset(long_drift_runs),
        }

        linearized_gains = None
        if policy is not None and hasattr(policy, 'compute_linearized_gains'):
            try:
                linearized_gains = policy.compute_linearized_gains(
                    max_pwm=self.max_pwm,
                    ppo_boost=self.ppo_boost,
                )
            except Exception:
                linearized_gains = None

        smooth_ok = True
        if self.max_hf_pwm_rms is not None and overall['mean_hf_pwm_rms'] > self.max_hf_pwm_rms:
            smooth_ok = False
        if self.max_kd_dps is not None and linearized_gains is not None:
            if abs(float(linearized_gains.get('kd_effective_dps', 0.0))) > self.max_kd_dps:
                smooth_ok = False

        hf_20ms_max = None
        fall_20ms = False
        if self.gate_20ms_hf and policy is not None:
            r_neg = self.evaluate_single_run(
                policy, -3.0, 0.0, self.nominal_vbat,
                duration=8.0, eval_seed=6511, latency_steps=4,
            )
            r_pos = self.evaluate_single_run(
                policy, +3.0, 0.0, self.nominal_vbat,
                duration=8.0, eval_seed=6512, latency_steps=4,
            )
            hf_20ms_max = max(float(r_neg['hf_pwm_rms']), float(r_pos['hf_pwm_rms']))
            fall_20ms = bool(r_neg['fallen'] or r_pos['fallen'])
            if fall_20ms or hf_20ms_max > self.max_hf_20ms_rms:
                smooth_ok = False

        ranking_key = (
            1 if smooth_ok else 0,
            -overall['fall_count'],
            overall['hold_count'],
            -round(overall['mean_final_x_m'], 6),
            round(overall['mean_survive_s'], 4),
            -round(overall['mean_hf_pwm_rms'], 2),
            -round(overall['mean_rms_pwm'], 2),
        )

        return {
            **overall,
            'smooth_ok': smooth_ok,
            'hf_20ms_max': hf_20ms_max,
            'fall_20ms': fall_20ms,
            'group_summaries': group_summaries,
            'linearized_gains': linearized_gains,
            'ranking_key': ranking_key,
            'detailed_results': results,
        }

    def evaluate(self, policy, quick_eval=False, include_long=True):
        """
        Đánh giá độc lập với bộ Seed cố định:
          - quick_eval=True: 18 ca 6s (6 góc x 3 mức đẩy @ pin danh định)
          - quick_eval=False: 98 ca (90 ca ma trận 10s + 2 ca 0° + 6 ca dài 20–30s)
        """
        if quick_eval:
            angles = self.test_angles
            qk = max(abs(k) for k in self.zero_kicks) if self.zero_kicks else 1.5
            kicks = [0.0, qk, -qk]
            vbats = [self.nominal_vbat]
            duration = 6.0
        else:
            angles = self.test_angles
            kicks = self.test_kicks
            vbats = self.test_vbats
            duration = self.duration

        results = []
        test_case_id = 0
        for v in vbats:
            for k in kicks:
                for th in angles:
                    test_case_id += 1
                    case_seed = 5000 + test_case_id
                    res = self.evaluate_single_run(policy, th, k, v, duration=duration, eval_seed=case_seed)
                    results.append(res)

        if quick_eval and self.quick_zero_offsets_deg:
            for idx, z_deg in enumerate(self.quick_zero_offsets_deg, start=1):
                res = self.evaluate_single_run(
                    policy, 0.0, 0.0, self.nominal_vbat,
                    duration=self.duration, eval_seed=5800 + idx, zero_offset_deg=z_deg,
                )
                results.append(res)

        if not quick_eval:
            for idx, (th, k, v, dur) in enumerate(self.zero_deg_kick_scenarios, start=1):
                case_seed = 5500 + idx
                res = self.evaluate_single_run(policy, th, k, v, duration=dur, eval_seed=case_seed)
                results.append(res)
            for idx, z_deg in enumerate(self.quick_zero_offsets_deg, start=1):
                res = self.evaluate_single_run(
                    policy, 0.0, 0.0, self.nominal_vbat,
                    duration=self.duration, eval_seed=5800 + idx, zero_offset_deg=z_deg,
                )
                results.append(res)

        if not quick_eval and include_long:
            for idx, (th, k, v, long_dur) in enumerate(self.long_scenarios, start=1):
                case_seed = 6000 + idx
                res = self.evaluate_single_run(policy, th, k, v, duration=long_dur, eval_seed=case_seed)
                results.append(res)

        return self._build_summary(results, policy=policy)

    def evaluate_no_kick_screen(self, policy):
        """Sàng lọc giai đoạn 2 (22 ca không nhiễu: 18 ca 10s + 4 ca dài 25–30s)."""
        results = []
        test_case_id = 0
        for v in self.test_vbats:
            for k in self.test_kicks:
                for th in self.test_angles:
                    test_case_id += 1
                    if abs(k) < 1e-6:
                        case_seed = 5000 + test_case_id
                        res = self.evaluate_single_run(
                            policy, th, k, v, duration=self.duration, eval_seed=case_seed
                        )
                        results.append(res)

        for idx, (th, k, v, long_dur) in enumerate(self.long_scenarios, start=1):
            if abs(k) < 1e-6:
                case_seed = 6000 + idx
                res = self.evaluate_single_run(
                    policy, th, k, v, duration=long_dur, eval_seed=case_seed
                )
                results.append(res)

        for idx, z_deg in enumerate(self.quick_zero_offsets_deg, start=1):
            res = self.evaluate_single_run(
                policy, 0.0, 0.0, self.nominal_vbat,
                duration=self.duration, eval_seed=5800 + idx, zero_offset_deg=z_deg,
            )
            results.append(res)

        return self._build_summary(results, policy=policy)

    def evaluate_robustness_stress(self, policy):
        """
        Kiểm tra sức bền Sim-to-Real theo cấu hình `stress_delays` (10/20/30 ms)
        và `stress_zero_offsets_deg` (±1°).
        """
        runs = []
        seed_idx = 8000
        for d_steps in self.stress_delays:
            for th in (-3.0, 3.0):
                seed_idx += 1
                res = self.evaluate_single_run(
                    policy, th, 0.0, self.nominal_vbat,
                    duration=self.duration, eval_seed=seed_idx,
                    latency_steps=d_steps,
                )
                res['stress_label'] = f"Trễ {d_steps * self.ts * 1000:.0f} ms ({th:+.0f}°)"
                runs.append(res)

        for z_deg in self.stress_zero_offsets_deg:
            seed_idx += 1
            res = self.evaluate_single_run(
                policy, 0.0, 0.0, self.nominal_vbat,
                duration=self.duration, eval_seed=seed_idx,
                zero_offset_deg=z_deg,
            )
            res['stress_label'] = f"Lệch ZERO {z_deg:+.1f}°"
            runs.append(res)

        for prof in self.stress_firmware_profiles:
            seed_idx += 1
            res = self.evaluate_single_run(
                policy,
                float(prof.get('init_theta_deg', 0.0)),
                float(prof.get('kick_n', 0.0)),
                float(prof.get('vbat_v', self.nominal_vbat)),
                duration=float(prof.get('duration', self.duration)),
                eval_seed=seed_idx,
                latency_steps=prof.get('latency_steps', None),
                zero_offset_deg=prof.get('zero_offset_deg', None),
                deadband=prof.get('deadband', None),
                action_lpf_alpha=prof.get('action_lpf_alpha', None),
            )
            res['stress_label'] = str(prof.get(
                'label',
                f"FW DEAD={prof.get('deadband', '?')} LPF={prof.get('action_lpf_alpha', '?')}",
            ))
            runs.append(res)

        summary = self._summarize_subset(runs)
        summary['runs'] = runs
        return summary

    def evaluate_extended_stress(self, policy):
        """
        30 kịch bản kiểm chứng mở rộng sát thực tế:
          - Dốc sàn (4 ca): ±1.0°, ±0.5° (12s)
          - Lệch vị trí ban đầu Recenter (6 ca): ±10 cm, ±5 cm (10s) và ±15 cm (12s)
          - Đẩy kép liên tiếp t=2s & t=5s (4 ca): +0.5/-0.5, -0.5/+0.5, +0.5/+0.5, -0.5/-0.5 N
          - Đẩy cực đại (2 ca): ±0.85 N (10s)
          - Biến thiên phần cứng (6 ca): Khối lượng ±11%, Ma sát ±15%, Pin 5.4V/6.5V (kèm đẩy +0.4 N)
          - Phối hợp khắc nghiệt & chạy dài (8 ca): ZERO + đẩy, ZERO + dốc, Trễ 20ms + đẩy/ZERO, Pin yếu + tải nặng, Ma sát + dốc, Chạy dài 30s + ZERO
        """
        specs = [
            ("Dốc sàn -1.0°", dict(init_theta_deg=0.0, kick_n=0.0, vbat_v=self.nominal_vbat, duration=12.0, slope_deg=-1.0)),
            ("Dốc sàn -0.5°", dict(init_theta_deg=0.0, kick_n=0.0, vbat_v=self.nominal_vbat, duration=12.0, slope_deg=-0.5)),
            ("Dốc sàn +0.5°", dict(init_theta_deg=0.0, kick_n=0.0, vbat_v=self.nominal_vbat, duration=12.0, slope_deg=+0.5)),
            ("Dốc sàn +1.0°", dict(init_theta_deg=0.0, kick_n=0.0, vbat_v=self.nominal_vbat, duration=12.0, slope_deg=+1.0)),
            ("Recenter x=-10 cm", dict(init_theta_deg=0.0, kick_n=0.0, vbat_v=self.nominal_vbat, duration=10.0, init_x_m=-0.10)),
            ("Recenter x=-5 cm", dict(init_theta_deg=0.0, kick_n=0.0, vbat_v=self.nominal_vbat, duration=10.0, init_x_m=-0.05)),
            ("Recenter x=+5 cm", dict(init_theta_deg=0.0, kick_n=0.0, vbat_v=self.nominal_vbat, duration=10.0, init_x_m=+0.05)),
            ("Recenter x=+10 cm", dict(init_theta_deg=0.0, kick_n=0.0, vbat_v=self.nominal_vbat, duration=10.0, init_x_m=+0.10)),
            ("Đẩy kép (+0.5 / -0.5 N)", dict(init_theta_deg=0.0, kick_n=+0.5, vbat_v=self.nominal_vbat, duration=10.0, second_kick_n=-0.5, second_kick_t=5.0)),
            ("Đẩy kép (-0.5 / +0.5 N)", dict(init_theta_deg=0.0, kick_n=-0.5, vbat_v=self.nominal_vbat, duration=10.0, second_kick_n=+0.5, second_kick_t=5.0)),
            ("Đẩy kép (+0.5 / +0.5 N)", dict(init_theta_deg=0.0, kick_n=+0.5, vbat_v=self.nominal_vbat, duration=10.0, second_kick_n=+0.5, second_kick_t=5.0)),
            ("Đẩy kép (-0.5 / -0.5 N)", dict(init_theta_deg=0.0, kick_n=-0.5, vbat_v=self.nominal_vbat, duration=10.0, second_kick_n=-0.5, second_kick_t=5.0)),
            ("Mass 0.31 kg (-11%) +0.4N", dict(init_theta_deg=0.0, kick_n=+0.4, vbat_v=self.nominal_vbat, duration=10.0, mass_kg=0.31)),
            ("Mass 0.39 kg (+11%) +0.4N", dict(init_theta_deg=0.0, kick_n=+0.4, vbat_v=self.nominal_vbat, duration=10.0, mass_kg=0.39)),
            ("Ma sát 0.85x (-15%) +0.4N", dict(init_theta_deg=0.0, kick_n=+0.4, vbat_v=self.nominal_vbat, duration=10.0, deadband_phys_scale=0.85)),
            ("Ma sát 1.15x (+15%) +0.4N", dict(init_theta_deg=0.0, kick_n=+0.4, vbat_v=self.nominal_vbat, duration=10.0, deadband_phys_scale=1.15)),
            ("Pin yếu 5.4V +0.4N", dict(init_theta_deg=0.0, kick_n=+0.4, vbat_v=5.4, duration=10.0)),
            ("Pin đầy 6.5V +0.4N", dict(init_theta_deg=0.0, kick_n=+0.4, vbat_v=6.5, duration=10.0)),
            ("Combo ZERO +1.0° & Đẩy +0.5N", dict(init_theta_deg=0.0, kick_n=+0.5, vbat_v=self.nominal_vbat, duration=12.0, zero_offset_deg=+1.0)),
            ("Combo ZERO -1.0° & Đẩy -0.5N", dict(init_theta_deg=0.0, kick_n=-0.5, vbat_v=self.nominal_vbat, duration=12.0, zero_offset_deg=-1.0)),
            ("Combo ZERO +1.0° & Dốc -0.5°", dict(init_theta_deg=0.0, kick_n=0.0, vbat_v=self.nominal_vbat, duration=12.0, zero_offset_deg=+1.0, slope_deg=-0.5)),
            ("Combo Trễ 20ms & Đẩy +0.5N", dict(init_theta_deg=0.0, kick_n=+0.5, vbat_v=self.nominal_vbat, duration=10.0, latency_steps=4)),
            ("Đẩy mạnh +0.85 N", dict(init_theta_deg=0.0, kick_n=+0.85, vbat_v=self.nominal_vbat, duration=10.0)),
            ("Đẩy mạnh -0.85 N", dict(init_theta_deg=0.0, kick_n=-0.85, vbat_v=self.nominal_vbat, duration=10.0)),
            ("Recenter xa x=-15 cm", dict(init_theta_deg=0.0, kick_n=0.0, vbat_v=self.nominal_vbat, duration=12.0, init_x_m=-0.15)),
            ("Recenter xa x=+15 cm", dict(init_theta_deg=0.0, kick_n=0.0, vbat_v=self.nominal_vbat, duration=12.0, init_x_m=+0.15)),
            ("Combo Pin yếu 5.4V + Mass +11% + Đẩy +0.5N", dict(init_theta_deg=0.0, kick_n=+0.5, vbat_v=5.4, mass_kg=0.39, duration=10.0)),
            ("Combo Trễ 20ms & ZERO +1.0°", dict(init_theta_deg=0.0, kick_n=0.0, vbat_v=self.nominal_vbat, duration=12.0, latency_steps=4, zero_offset_deg=+1.0)),
            ("Combo Ma sát +15% + Dốc +0.5° + Đẩy +0.4N", dict(init_theta_deg=0.0, kick_n=+0.4, vbat_v=self.nominal_vbat, duration=12.0, deadband_phys_scale=1.15, slope_deg=+0.5)),
            ("Chạy dài 30s & Lệch ZERO +1.0°", dict(init_theta_deg=0.0, kick_n=0.0, vbat_v=self.nominal_vbat, duration=30.0, zero_offset_deg=+1.0)),
        ]
        runs = []
        for idx, (label, kw) in enumerate(specs, start=1):
            res = self.evaluate_single_run(policy, eval_seed=9000 + idx, **kw)
            res['stress_label'] = label
            runs.append(res)

        summary = self._summarize_subset(runs)
        summary['runs'] = runs
        return summary

    def select_top_candidates(self, candidates, top_full=2):
        """Chọn checkpoint 2 bước: Sàng lọc 22 ca không nhiễu -> Chấm đủ 98 ca cho Top-K."""
        screened = []
        for cand in candidates:
            rec = dict(cand)
            rec['screen_summary'] = self.evaluate_no_kick_screen(cand['policy'])
            screened.append(rec)

        screened.sort(key=lambda r: r['screen_summary']['ranking_key'], reverse=True)

        top_full_records = []
        for rec in screened[:max(1, top_full)]:
            full_rec = dict(rec)
            full_rec['full_summary'] = self.evaluate(rec['policy'], quick_eval=False)
            top_full_records.append(full_rec)

        top_full_records.sort(key=lambda r: r['full_summary']['ranking_key'], reverse=True)
        return screened, top_full_records

    def _is_zero_kick_run(self, r):
        if r.get('is_long') or abs(r['init_theta']) >= 1e-6:
            return False
        return any(abs(r['kick'] - zk) < 1e-6 for zk in self.zero_kicks)

    def check_deploy_gate(self, summary, gate_mode='real_robot'):
        """Kiểm tra điều kiện an toàn (gồm chống rung 15 Hz nếu cấu hình) trước khi xuất STM32."""
        reasons = []
        results = summary.get('detailed_results', [])
        if summary.get('total_runs', 0) < 90:
            return False, ["[✗] Thiếu dữ liệu ma trận đánh giá đầy đủ (chỉ có quick_eval)."]

        groups = summary.get('group_summaries', {})
        no_kick_sum = groups.get('no_kick', self._summarize_subset([]))
        long_no_kick = [r for r in results if r.get('is_long') and abs(r['kick']) < 1e-6]
        long_no_kick_sum = self._summarize_subset(long_no_kick)
        zero_kick = [r for r in results if self._is_zero_kick_run(r)]
        zero_kick_sum = self._summarize_subset(zero_kick)

        passed = True
        if gate_mode in ('real_robot', 'no_kick'):
            nk_ok = (no_kick_sum['total_runs'] > 0 and no_kick_sum['fall_count'] == 0 and no_kick_sum['hold_count'] == no_kick_sum['total_runs'])
            reasons.append(
                f"[{'✓' if nk_ok else '✗'}] Không nhiễu 10s: ngã {no_kick_sum['fall_count']}/{no_kick_sum['total_runs']}, "
                f"giữ VT {no_kick_sum['hold_count']}/{no_kick_sum['total_runs']}"
            )
            passed = passed and nk_ok

            lnk_ok = (long_no_kick_sum['total_runs'] > 0 and long_no_kick_sum['fall_count'] == 0 and long_no_kick_sum['hold_count'] == long_no_kick_sum['total_runs'])
            reasons.append(
                f"[{'✓' if lnk_ok else '✗'}] Chạy dài không nhiễu (25–30s): ngã {long_no_kick_sum['fall_count']}/{long_no_kick_sum['total_runs']}, "
                f"giữ VT {long_no_kick_sum['hold_count']}/{long_no_kick_sum['total_runs']}"
            )
            passed = passed and lnk_ok

            if gate_mode == 'real_robot':
                zk_ok = (zero_kick_sum['total_runs'] > 0 and zero_kick_sum['fall_count'] == 0 and zero_kick_sum['hold_count'] == zero_kick_sum['total_runs'])
                zk_final_txt = (
                    f"Final X max {zero_kick_sum['max_final_x_m']*100:.2f} cm"
                    if zero_kick_sum.get('has_survivors') else "Ngã hết"
                )
                zk_lbl = "/".join(f"{k:+.2g}" for k in self.zero_kicks)
                reasons.append(
                    f"[{'✓' if zk_ok else '✗'}] Cú đẩy 0° ({zk_lbl} N): ngã {zero_kick_sum['fall_count']}/{zero_kick_sum['total_runs']}, "
                    f"giữ VT {zero_kick_sum['hold_count']}/{zero_kick_sum['total_runs']} ({zk_final_txt})"
                )
                passed = passed and zk_ok
        elif gate_mode == 'all':
            all_ok = (summary['fall_count'] == 0 and summary['hold_rate_pct'] >= 80.0)
            reasons.append(
                f"[{'✓' if all_ok else '✗'}] Toàn bộ 98 ca: ngã {summary['fall_count']}/{summary['total_runs']}, "
                f"giữ VT {summary['hold_count']}/{summary['total_runs']} ({summary['hold_rate_pct']:.1f}%)"
            )
            passed = all_ok
        else:
            raise ValueError(f"Chế độ deploy gate không hợp lệ: {gate_mode}")

        gains = summary.get('linearized_gains')
        if self.max_kd_dps is not None and gains is not None:
            kd_eff = abs(float(gains.get('kd_effective_dps', 0.0)))
            kd_ok = kd_eff <= self.max_kd_dps
            reasons.append(
                f"[{'✓' if kd_ok else '✗'}] Anti-15Hz Kd_eff: {kd_eff:.2f} <= {self.max_kd_dps:.1f} PWM/(°/s)"
            )
            passed = passed and kd_ok

        if self.max_hf_pwm_rms is not None:
            hf_val = float(summary.get('mean_hf_pwm_rms', 0.0))
            hf_ok = hf_val <= self.max_hf_pwm_rms
            reasons.append(
                f"[{'✓' if hf_ok else '✗'}] Anti-15Hz HF_PWM (8–30 Hz): {hf_val:.1f} <= {self.max_hf_pwm_rms:.1f}"
            )
            passed = passed and hf_ok

        if self.gate_20ms_hf and summary.get('hf_20ms_max') is not None:
            hf20_val = float(summary['hf_20ms_max'])
            hf20_ok = (not bool(summary.get('fall_20ms', False))) and (hf20_val <= self.max_hf_20ms_rms)
            reasons.append(
                f"[{'✓' if hf20_ok else '✗'}] Anti-20ms HF_PWM (trễ 20 ms): {hf20_val:.1f} <= {self.max_hf_20ms_rms:.1f}"
            )
            passed = passed and hf20_ok

        return passed, reasons

    @staticmethod
    def _fmt_cm_pair(subset_sum, metric_mean_key, metric_max_key):
        if not subset_sum.get('has_survivors', True):
            return "Ngã hết"
        return f"{subset_sum[metric_mean_key]*100:.2f} / {subset_sum[metric_max_key]*100:.2f} cm"

    def format_report(self, summary, deploy_gate_mode='real_robot', policy=None):
        r = summary
        std_count = sum(1 for res in r['detailed_results'] if not res.get('is_long', False))
        long_results = [res for res in r['detailed_results'] if res.get('is_long', False)]
        settle_str = f"{r['mean_settle_s']:.2f} s" if r['mean_settle_s'] is not None else "Không đạt"

        gate_passed, gate_reasons = self.check_deploy_gate(r, gate_mode=deploy_gate_mode)
        gate_badge = "ĐẠT (Đủ điều kiện xuất STM32)" if gate_passed else "CHƯA ĐẠT (Chặn ghi đè STM32)"

        lines = []
        lines.append("### BÁO CÁO ĐÁNH GIÁ ĐỘC LẬP CHÙM BÀI TEST TOÀN DIỆN")
        lines.append(
            f"- **Tổng số ca kiểm thử:** {r['total_runs']} kịch bản "
            f"({std_count} ca {self.duration:.0f}s + {len(long_results)} ca dài 20–30s, Seed cố định)"
        )
        lines.append(f"- **Cổng kiểm tra STM32 (`{deploy_gate_mode}`):** **{gate_badge}**")
        for reason in gate_reasons:
            lines.append(f"  - {reason}")
        lines.append(f"- **Tỷ lệ ngã (Fall Rate):** {r['fall_rate_pct']:.1f}% ({r['fall_count']}/{r['total_runs']} bài ngã)")
        lines.append(
            f"- **Giữ vị trí đạt (|θ| ≤ {self.hold_angle_deg:.1f}°, |x| ≤ {self.hold_pos_m*100:.0f} cm trong {self.hold_window_s:.0f}s cuối):** "
            f"{r['hold_count']}/{r['total_runs']} ca ({r['hold_rate_pct']:.1f}%)"
        )
        lines.append(
            f"- **Sai số vị trí cuối (các ca sống sót):** TB {r['mean_final_x_m']*100:.2f} cm "
            f"(Xấu nhất: {r['max_final_x_m']*100:.2f} cm)"
        )
        lines.append(f"- **Độ lệch vị trí cực đại TB:** {r['mean_max_x_m']*100:.2f} cm (Xấu nhất: {r['max_x_worst_m']*100:.2f} cm)")
        lines.append(f"- **Thời gian ổn định TB (trên ca đạt):** {settle_str}")
        lines.append(
            f"- **Độ mượt & Chống rung 15 Hz:** RMS PWM = {r['mean_rms_pwm']:.1f} | "
            f"RMS ΔPWM = {r.get('mean_rms_dpwm', 0.0):.1f} | "
            f"HF PWM (8–30 Hz) = {r.get('mean_hf_pwm_rms', 0.0):.1f} (Max: {r.get('max_hf_pwm_rms', 0.0):.1f}) | "
            f"HF θ = {r.get('mean_hf_theta_deg_rms', 0.0):.3f}°"
        )
        gains = r.get('linearized_gains')
        if gains is not None:
            ki_part = (
                f", `Ki_x = {gains['ki_x_pwm_per_cm_s']:.2f} PWM/(cm·s)`"
                if 'ki_x_pwm_per_cm_s' in gains else ""
            )
            lines.append(
                f"- **Độ lợi tuyến tính hóa tại gốc (`obs=0`):** "
                f"`Kp = {gains['kp_pwm_per_deg']:.2f} PWM/°`, "
                f"`Kd_eff = {gains['kd_effective_dps']:.2f} PWM/(°/s)` "
                f"(curr={gains['kd_pwm_per_dps']:.2f}, prev={gains['kd_prev_pwm_per_dps']:.2f}), "
                f"`Kx = {gains['kx_pwm_per_cm']:.2f} PWM/cm`{ki_part}, "
                f"`PWM(0) = {gains['pwm_at_zero']:+.3f}`"
            )

        groups = r.get('group_summaries', {})
        if groups:
            lines.append("\n#### Phân Tích Theo Nhóm Kịch Bản (Không nhiễu / Có nhiễu / Chạy dài 20–30s)")
            lines.append("| Nhóm kịch bản | Số ca | Ngã | Giữ VT (2s cuối) | Max X (TB / Xấu nhất) | Final X (TB / Xấu nhất) | HF PWM (8–30 Hz) | Settle TB |")
            lines.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
            group_labels = [
                ('no_kick', 'Không nhiễu 10s (kick = 0 N)'),
                ('with_kick', 'Có nhiễu 10s'),
                ('long_drift', 'Chạy dài 20–30s (bắt trôi chậm)'),
            ]
            for gkey, gtitle in group_labels:
                gs = groups.get(gkey)
                if not gs or gs['total_runs'] == 0:
                    continue
                g_settle = f"{gs['mean_settle_s']:.2f}s" if gs['mean_settle_s'] is not None else "Không đạt"
                lines.append(
                    f"| {gtitle} | {gs['total_runs']} | "
                    f"{gs['fall_count']}/{gs['total_runs']} ({gs['fall_rate_pct']:.1f}%) | "
                    f"{gs['hold_count']}/{gs['total_runs']} ({gs['hold_rate_pct']:.1f}%) | "
                    f"{self._fmt_cm_pair(gs, 'mean_max_x_m', 'max_x_worst_m')} | "
                    f"{self._fmt_cm_pair(gs, 'mean_final_x_m', 'max_final_x_m')} | "
                    f"{gs.get('mean_hf_pwm_rms', 0.0):.1f} | "
                    f"{g_settle} |"
                )

        lines.append(f"\n#### Các kịch bản 10s tại điện áp danh định {self.nominal_vbat:.1f}V")
        lines.append("| Góc đầu | Nhiễu (N) | Pin | Sống sót | Max Theta | Max X | Final X | Giữ VT | HF PWM | RMS ΔPWM |")
        lines.append("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")

        sample_results = [
            res for res in r['detailed_results']
            if (not res.get('is_long', False)) and abs(res['vbat'] - self.nominal_vbat) < 1e-6
        ]
        for res in sample_results:
            status = f"{res['survive_time']:.1f}s" if not res['fallen'] else f"NGÃ ({res['survive_time']:.2f}s)"
            hold_txt = "ĐẠT" if res['position_held'] else "KHÔNG ĐẠT"
            z_off = res.get('zero_offset_deg')
            ang_lbl = (
                f"{res['init_theta']:+4.1f}° (Z{z_off:+.1f}°)"
                if z_off is not None and abs(z_off) > 1e-6
                else f"{res['init_theta']:+4.1f}°"
            )
            lines.append(
                f"| {ang_lbl} | {res['kick']:+5.2f} N | {res['vbat']:.1f}V | "
                f"{status} | {res['max_deg']:.2f}° | {res['max_x']*100:.1f} cm | "
                f"{res['final_x']*100:.2f} cm | {hold_txt} | {res['hf_pwm_rms']:.1f} | {res['rms_dpwm']:.1f} |"
            )

        if long_results:
            lines.append("\n#### Các kịch bản dài 20–30s (Kiểm tra trôi vị trí chậm)")
            lines.append("| Thời lượng | Góc đầu | Nhiễu (N) | Pin | Sống sót | Max Theta | Max X | Final X | Giữ VT | HF PWM |")
            lines.append("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
            for res in long_results:
                status = f"{res['survive_time']:.1f}s" if not res['fallen'] else f"NGÃ ({res['survive_time']:.2f}s)"
                hold_txt = "ĐẠT" if res['position_held'] else "KHÔNG ĐẠT"
                lines.append(
                    f"| {res['duration']:.0f}s | {res['init_theta']:+4.1f}° | {res['kick']:+4.1f} N | {res['vbat']:.1f}V | "
                    f"{status} | {res['max_deg']:.2f}° | {res['max_x']*100:.1f} cm | "
                    f"{res['final_x']*100:.2f} cm | {hold_txt} | {res['hf_pwm_rms']:.1f} |"
                )

        if policy is not None and (self.stress_delays or self.stress_zero_offsets_deg or self.stress_firmware_profiles):
            stress = self.evaluate_robustness_stress(policy)
            lines.append("\n#### Kiểm Chứng Sức Bền Sim-to-Real (Trễ 10–30 ms & Lệch ZERO)")
            lines.append("| Kịch bản Stress | Sống sót | Max Theta | Final X | Giữ VT | HF PWM (8–30 Hz) |")
            lines.append("|:---|:---:|:---:|:---:|:---:|:---:|")
            for sr in stress['runs']:
                st = f"{sr['survive_time']:.1f}s" if not sr['fallen'] else f"NGÃ ({sr['survive_time']:.2f}s)"
                ht = "ĐẠT" if sr['position_held'] else "KHÔNG ĐẠT"
                lines.append(
                    f"| {sr['stress_label']} | {st} | {sr['max_deg']:.2f}° | "
                    f"{sr['final_x']*100:.2f} cm | {ht} | {sr['hf_pwm_rms']:.1f} |"
                )
            lines.append(
                f"\n*Tổng kết Stress cơ bản:* Đạt **{stress['hold_count']}/{stress['total_runs']}**, "
                f"Ngã **{stress['fall_count']}/{stress['total_runs']}**."
            )

        if policy is not None and self.extended_stress:
            ext = self.evaluate_extended_stress(policy)
            lines.append(
                f"\n#### Kiểm Chứng Mở Rộng Thực Tế ({ext['total_runs']} ca: "
                "Dốc sàn, Recenter, Đẩy kép, Biến thiên tải/ma sát/pin & Phối hợp)"
            )
            lines.append("| Kịch bản Mở rộng | Sống sót | Max Theta | Max X | Final X | Giữ VT | HF PWM (8–30 Hz) |")
            lines.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|")
            for er in ext['runs']:
                st = f"{er['survive_time']:.1f}s" if not er['fallen'] else f"NGÃ ({er['survive_time']:.2f}s)"
                ht = "ĐẠT" if er['position_held'] else "KHÔNG ĐẠT"
                lines.append(
                    f"| {er['stress_label']} | {st} | {er['max_deg']:.2f}° | "
                    f"{er['max_x']*100:.1f} cm | {er['final_x']*100:.2f} cm | {ht} | {er['hf_pwm_rms']:.1f} |"
                )
            lines.append(
                f"\n*Tổng kết {ext['total_runs']} ca mở rộng:* Ngã **{ext['fall_count']}/{ext['total_runs']}**, "
                f"Giữ VT **{ext['hold_count']}/{ext['total_runs']}** ({ext['hold_rate_pct']:.1f}%), "
                f"Final X TB **{ext['mean_final_x_m']*100:.2f} cm**, "
                f"HF PWM TB **{ext['mean_hf_pwm_rms']:.1f}**."
            )

        return "\n".join(lines)

    def format_two_stage_report(self, screened_records, full_records, deploy_gate_mode='real_robot'):
        """Định dạng bảng chọn checkpoint 2 bước: Giai đoạn 2 (không nhiễu) -> Top-K (ma trận đầy đủ)."""
        n_screen = screened_records[0]['screen_summary']['total_runs'] if screened_records else 22
        n_full = full_records[0]['full_summary']['total_runs'] if full_records else 98
        n_top = len(full_records)
        lines = []
        lines.append(f"### CHỌN CHECKPOINT 2 BƯỚC (SÀNG LỌC {n_screen} CA KHÔNG NHIỄU -> TOP {n_top} TRÊN {n_full} CA)")
        lines.append(f"#### Giai đoạn 2: Sàng lọc trên {n_screen} ca không nhiễu (10s + dài 25–30s" + (" + ZERO)" if n_screen > 22 else ")"))
        lines.append(f"| Hạng {n_screen} ca | Checkpoint | Quick 6s (Ngã / Giữ VT) | {n_screen} ca Ngã | {n_screen} ca Giữ VT | Final X TB ({n_screen} ca) | HF PWM (8–30 Hz) |")
        lines.append("|:---:|:---|:---:|:---:|:---:|:---:|:---:|")
        for rank, rec in enumerate(screened_records, start=1):
            ss = rec['screen_summary']
            qs = rec.get('quick_summary')
            quick_txt = f"{qs['fall_count']}/{qs['total_runs']} | {qs['hold_count']}/{qs['total_runs']}" if qs else "N/A"
            lines.append(
                f"| #{rank} | {rec['label']} | {quick_txt} | "
                f"{ss['fall_count']}/{ss['total_runs']} | {ss['hold_count']}/{ss['total_runs']} | "
                f"{self._fmt_cm_pair(ss, 'mean_final_x_m', 'max_final_x_m')} | "
                f"{ss.get('mean_hf_pwm_rms', 0.0):.1f} |"
            )

        lines.append(f"\n#### Giai đoạn 3: Chấm đủ {n_full} ca cho các bản đứng đầu")
        lines.append(f"| Hạng {n_full} ca | Checkpoint | Ngã ({n_full} ca) | Giữ VT ({n_full} ca) | Final X TB / Max | HF PWM (8–30 Hz) | Không nhiễu 10s | Cổng STM32 |")
        lines.append("|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|")
        for rank, rec in enumerate(full_records, start=1):
            fs = rec['full_summary']
            fg = fs.get('group_summaries', {})
            nk = fg.get('no_kick', {})
            gate_ok, _ = self.check_deploy_gate(fs, gate_mode=deploy_gate_mode)
            lines.append(
                f"| #{rank} | {rec['label']} | "
                f"{fs['fall_count']}/{fs['total_runs']} ({fs['fall_rate_pct']:.1f}%) | "
                f"{fs['hold_count']}/{fs['total_runs']} ({fs['hold_rate_pct']:.1f}%) | "
                f"{self._fmt_cm_pair(fs, 'mean_final_x_m', 'max_final_x_m')} | "
                f"{fs.get('mean_hf_pwm_rms', 0.0):.1f} | "
                f"Ngã {nk.get('fall_count', 0)}/{nk.get('total_runs', 0)}, Giữ {nk.get('hold_count', 0)}/{nk.get('total_runs', 0)} | "
                f"{'ĐẠT' if gate_ok else 'CHƯA ĐẠT'} |"
            )

        return "\n".join(lines)

    def evaluate_hold30(self, policy, offsets_cm=(-10, -5, -2, 2, 5, 10), offset_seed=5001):
        """Bộ 30 ca giữ vị trí chuẩn: 6 ca lệch gốc + 18 ca không nhiễu 10s + 6 ca dài."""
        offset_runs = []
        for x0_cm in offsets_cm:
            res = self.evaluate_single_run(
                policy, 0.0, 0.0, self.nominal_vbat, duration=self.duration, eval_seed=offset_seed, init_x_m=x0_cm / 100.0
            )
            offset_runs.append(res)

        no_kick_10s = []
        cid = 0
        for v in self.test_vbats:
            for k in self.test_kicks:
                for th in self.test_angles:
                    cid += 1
                    if abs(k) < 1e-6:
                        res = self.evaluate_single_run(
                            policy, th, 0.0, v, duration=self.duration, eval_seed=5000 + cid
                        )
                        no_kick_10s.append(res)

        long_runs = []
        for idx, (th, k, v, long_dur) in enumerate(self.long_scenarios, start=1):
            res = self.evaluate_single_run(policy, th, k, v, duration=long_dur, eval_seed=6000 + idx)
            long_runs.append(res)

        all_runs = offset_runs + no_kick_10s + long_runs
        summary = self._build_summary(all_runs, policy=policy)
        summary['subgroups'] = {
            'offset_6': self._summarize_subset(offset_runs),
            'no_kick_18': self._summarize_subset(no_kick_10s),
            'long_6': self._summarize_subset(long_runs),
        }
        return summary

    def evaluate_push_seeds(self, policy, seeds=range(7000, 7010), kicks=None, vbat=None, duration=10.0):
        """Chấm bộ ca cú đẩy ở 0° trên dải seed cố định."""
        if kicks is None:
            kicks = tuple(self.zero_kicks)
        if vbat is None:
            vbat = self.nominal_vbat
        results = []
        by_kick = {}
        for k in kicks:
            k_runs = []
            for s in seeds:
                res = self.evaluate_single_run(policy, 0.0, float(k), vbat, duration=duration, eval_seed=int(s))
                res['seed'] = int(s)
                k_runs.append(res)
                results.append(res)
            by_kick[float(k)] = self._summarize_subset(k_runs)

        summary = self._build_summary(results, policy=policy)
        summary['by_kick'] = by_kick
        return summary

    def format_hold_push_comparison(self, entries, title="Đối Chiếu Giữ Vị Trí (30 ca) & Cú Đẩy Đa Seed (20+20 ca)"):
        lines = [
            f"### {title}",
            "| Checkpoint | 30 ca giữ VT (`offset/18/6`) | 30 ca `max|x|_{2s}` (TB/Max) | Đẩy 7000–7009 (20 ca) | Đẩy 7000–7009 `max|x|_{2s}` | Seed mới 7100–7109 (20 ca) | Seed mới `max|x|_{2s}` |",
            "|:---|:---:|:---:|:---:|:---:|:---:|:---:|",
        ]
        k_pos, k_neg = self.zero_kicks[0], self.zero_kicks[1] if len(self.zero_kicks) > 1 else -self.zero_kicks[0]
        for ent in entries:
            h30 = ent['hold30']
            sg = h30['subgroups']
            pd = ent['push_dev']
            pc = ent['push_confirm']
            lines.append(
                f"| {ent['label']} | "
                f"**{h30['hold_count']}/30** ({sg['offset_6']['hold_count']}/6, {sg['no_kick_18']['hold_count']}/18, {sg['long_6']['hold_count']}/6) | "
                f"{self._fmt_cm_pair(h30, 'mean_max_x_2s_m', 'worst_max_x_2s_m')} | "
                f"**{pd['hold_count']}/20** ({k_pos:+.2g}:{pd['by_kick'][float(k_pos)]['hold_count']}/10, {k_neg:+.2g}:{pd['by_kick'][float(k_neg)]['hold_count']}/10) | "
                f"{self._fmt_cm_pair(pd, 'mean_max_x_2s_m', 'worst_max_x_2s_m')} | "
                f"**{pc['hold_count']}/20** ({k_pos:+.2g}:{pc['by_kick'][float(k_pos)]['hold_count']}/10, {k_neg:+.2g}:{pc['by_kick'][float(k_neg)]['hold_count']}/10) | "
                f"{self._fmt_cm_pair(pc, 'mean_max_x_2s_m', 'worst_max_x_2s_m')} |"
            )
        return "\n".join(lines)
