import os
import sys
import math
import copy
import glob
import argparse
import yaml
import numpy as np

from src.utils import set_seed, export_sb3_c_header, export_onnx
from src.environment import SelfBalancingGymEnv
from src.models import (
    NumpyMLPPolicy,
    OddSymmetricActorCriticPolicy,
    BiasFreeOddActorCriticPolicy,
    BiasFreeSACPolicy,
)
from src.evaluator import PolicyEvaluator
from verify_export import (
    verify_policy_parity,
    find_one_branch_saturation_vectors,
    simulate_c_inference,
)


def deep_merge_dict(base, overrides):
    merged = copy.deepcopy(base)
    for k, v in (overrides or {}).items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = deep_merge_dict(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def make_lr_schedule(lr_start, lr_end=None):
    """Tạo hàm lịch trình LR tuyến tính (constant nếu lr_end=None)."""
    start = float(lr_start)
    if lr_end is None or abs(float(lr_end) - start) < 1e-12:
        return lambda _progress_remaining: start
    end = float(lr_end)
    return lambda progress_remaining: end + (start - end) * float(progress_remaining)


def make_env_fn(config, env_rank, base_seed):
    def _init():
        return SelfBalancingGymEnv(config, env_rank=env_rank, seed=base_seed + env_rank * 1009)
    return _init


def resolve_training_hparams(config, timesteps=None, learning_rate=None, eval_freq=None):
    rl_cfg = config.get('rl_training', {})
    resolved_timesteps = int(timesteps) if timesteps is not None else int(rl_cfg.get('total_timesteps', 400000))
    resolved_lr = float(learning_rate) if learning_rate is not None else float(rl_cfg.get('learning_rate', 0.0003))
    resolved_eval_freq = int(eval_freq) if eval_freq is not None else int(rl_cfg.get('eval_freq', 20000))
    if resolved_timesteps < 1:
        raise ValueError(f"total_timesteps phải >= 1, nhận {resolved_timesteps}")
    if resolved_lr <= 0.0:
        raise ValueError(f"learning_rate phải > 0, nhận {resolved_lr}")
    if resolved_eval_freq < 1:
        raise ValueError(f"eval_freq phải >= 1, nhận {resolved_eval_freq}")
    return resolved_timesteps, resolved_lr, resolved_eval_freq


def load_init_actor_policy(weights_path, expected_input_dim, expected_hidden_dims=(64, 64)):
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Không tìm thấy checkpoint khởi tạo actor: {weights_path}")
    pol = NumpyMLPPolicy(
        input_dim=expected_input_dim,
        hidden_dims=expected_hidden_dims,
        output_dim=1,
    )
    pol.load_weights(weights_path)
    h1, h2 = int(expected_hidden_dims[0]), int(expected_hidden_dims[1])
    expected_shapes = {
        'w1': (h1, expected_input_dim),
        'b1': (h1,),
        'w2': (h2, h1),
        'b2': (h2,),
        'w3': (1, h2),
        'b3': (1,),
    }
    for name, exp_shape in expected_shapes.items():
        arr = getattr(pol, name)
        if arr.shape != exp_shape:
            raise ValueError(f"Kích thước {name} trong {weights_path} là {arr.shape}, kỳ vọng {exp_shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Trọng số {name} trong {weights_path} chứa NaN/Inf")
    return pol


def init_sb3_actor_from_numpy(sb3_model, numpy_policy, torch_module):
    policy_net = sb3_model.policy.mlp_extractor.policy_net
    action_net = sb3_model.policy.action_net
    lin_layers = [m for m in policy_net if hasattr(m, "weight")]
    pairs = [
        (lin_layers[0].weight, numpy_policy.w1),
        (lin_layers[0].bias, numpy_policy.b1),
        (lin_layers[1].weight, numpy_policy.w2),
        (lin_layers[1].bias, numpy_policy.b2),
        (action_net.weight, numpy_policy.w3),
        (action_net.bias, numpy_policy.b3),
    ]
    with torch_module.no_grad():
        for dst, src in pairs:
            if dst is None:
                continue
            src_arr = np.asarray(src, dtype=np.float32)
            if tuple(dst.shape) != tuple(src_arr.shape):
                raise ValueError(f"Shape actor không khớp khi nạp vào SB3: dst={tuple(dst.shape)} vs src={tuple(src_arr.shape)}")
            dst.copy_(torch_module.as_tensor(src_arr, device=dst.device, dtype=dst.dtype))


def select_finetune_winner(full_records, step0_full=None):
    """Chỉ thay thế step 0 khi checkpoint mới cải thiện thực sự mà không tụt an toàn/ngã."""
    if not full_records:
        raise ValueError("Danh sách full_records rỗng, không thể chọn checkpoint thắng.")

    step0_rec = next((r for r in full_records if r.get('step') == 0), None)
    if step0_full is None and step0_rec is not None:
        step0_full = step0_rec['full_summary']

    sorted_all = sorted(full_records, key=lambda r: r['full_summary']['ranking_key'], reverse=True)
    if step0_full is None:
        winner = sorted_all[0]
        runner_up = sorted_all[1] if len(sorted_all) >= 2 else None
        return winner, runner_up, False, "Không dùng init-weights; chọn theo ranking_key chuẩn."

    step0_hold = int(step0_full['hold_count'])
    step0_fall = int(step0_full['fall_count'])
    step0_smooth = bool(step0_full.get('smooth_ok', True))
    step0_rk = step0_full['ranking_key']
    min_hold_when_curing_smooth = max(0, step0_hold - 5)

    qualifying = []
    for r in sorted_all:
        if r.get('step', -1) == 0:
            continue
        fs = r['full_summary']
        cand_hold = int(fs['hold_count'])
        cand_fall = int(fs['fall_count'])
        cand_smooth = bool(fs.get('smooth_ok', True))
        if cand_fall > step0_fall:
            continue

        improves_hold = (cand_hold > step0_hold) and (cand_smooth or not step0_smooth)
        cures_smooth = (cand_smooth and not step0_smooth) and (cand_hold >= min_hold_when_curing_smooth)
        ties_better = (cand_hold == step0_hold) and (cand_smooth == step0_smooth) and (fs['ranking_key'] > step0_rk)

        if improves_hold or cures_smooth or ties_better:
            qualifying.append(r)

    if qualifying:
        winner = qualifying[0]
        others = [r for r in sorted_all if r is not winner]
        runner_up = others[0] if others else None
        ws = winner['full_summary']
        hf20_txt = f", HF20={ws['hf_20ms_max']:.1f}" if ws.get('hf_20ms_max') is not None else ""
        step0_hf20_txt = f", HF20={step0_full['hf_20ms_max']:.1f}" if step0_full.get('hf_20ms_max') is not None else ""
        msg = (
            f"[Guard Passed] Bản mới `{winner['label']}` vượt mốc step 0: "
            f"Giữ VT {ws['hold_count']}/{ws['total_runs']} (mốc {step0_hold}), "
            f"Ngã {ws['fall_count']}/{ws['total_runs']} (<= {step0_fall}), "
            f"smooth_ok={ws.get('smooth_ok', True)}{hf20_txt} (mốc: smooth_ok={step0_smooth}{step0_hf20_txt})."
        )
        return winner, runner_up, False, msg

    non_zero = [r for r in sorted_all if r.get('step', -1) != 0]
    runner_up = non_zero[0] if non_zero else None
    winner = step0_rec
    step0_hf20_txt = f", HF20={step0_full['hf_20ms_max']:.1f}" if step0_full.get('hf_20ms_max') is not None else ""
    msg = (
        f"[Guard Active] Không có checkpoint mới nào đạt chuẩn vượt mốc step 0 "
        f"(mốc Giữ VT={step0_hold}, Ngã<={step0_fall}, smooth_ok={step0_smooth}{step0_hf20_txt}). Giữ nguyên checkpoint step 0."
    )
    return winner, runner_up, True, msg


def format_real_robot_gate_gaps(evaluator, summary, header_title="Chi tiết các ca cổng STM32 (`real_robot`)"):
    results = summary.get('detailed_results', [])
    no_kick_10s = [r for r in results if (not r.get('is_long')) and abs(r['kick']) < 1e-6]
    long_no_kick = [r for r in results if r.get('is_long') and abs(r['kick']) < 1e-6]
    zero_kick = [r for r in results if evaluator._is_zero_kick_run(r)]

    subsets = [
        ("Không nhiễu 10s", no_kick_10s),
        ("Chạy dài không nhiễu (25–30s)", long_no_kick),
        ("Cú đẩy 0°", zero_kick),
    ]
    total_gate = sum(len(items) for _, items in subsets)
    passed_gate = sum(
        1 for _, items in subsets for r in items if (not r['fallen']) and r['position_held']
    )

    lines = [f"### {header_title}: {passed_gate}/{total_gate} ca đạt"]
    failing_lines = []
    for sub_name, items in subsets:
        for r in items:
            if r['fallen'] or not r['position_held']:
                status_txt = f"NGÃ @ {r['survive_time']:.2f}s" if r['fallen'] else "CHƯA GIỮ VT"
                failing_lines.append(
                    f"- [{sub_name}] {r['vbat']:.1f}V, {r['init_theta']:+.1f}°, "
                    f"kick {r['kick']:+.2f} N, {r['duration']:.0f}s: **{status_txt}** "
                    f"(final|x|={r['final_x']*100:.2f} cm, max|x|={r['max_x']*100:.2f} cm, "
                    f"max|θ|={r['max_deg']:.2f}°)"
                )
    if failing_lines:
        lines.append(f"Còn thiếu {len(failing_lines)}/{total_gate} ca:")
        lines.extend(failing_lines)
    else:
        lines.append(f"Đã đạt đủ {total_gate}/{total_gate} ca cổng STM32 `real_robot`!")
    return "\n".join(lines)


def _check_tensorboard_dir(tb_dir):
    if not tb_dir:
        return None
    try:
        import tensorboard  # noqa: F401
        os.makedirs(tb_dir, exist_ok=True)
        return tb_dir
    except ImportError:
        print("[Notice] Chưa cài `tensorboard`; bỏ qua ghi log TensorBoard.")
        return None


def _build_sb3_model(
    algo_name,
    train_env,
    config,
    learning_rate,
    seed,
    tb_log_dir,
    use_bias_free,
    use_odd_sym,
    torch_module,
):
    from stable_baselines3 import PPO, SAC, TD3, A2C

    rl_cfg = config.get('rl_training', {})
    net_arch = [int(x) for x in rl_cfg.get('net_arch', [64, 64])]
    n_envs = max(1, int(rl_cfg.get('n_envs', 8)))
    gamma = float(rl_cfg.get('gamma', 0.99))

    if algo_name in ('PPO', 'A2C'):
        if use_bias_free:
            if BiasFreeOddActorCriticPolicy is None:
                sys.exit("[Error] BiasFreeOddActorCriticPolicy không khả dụng.")
            policy_cls = BiasFreeOddActorCriticPolicy
        elif use_odd_sym:
            if OddSymmetricActorCriticPolicy is None:
                sys.exit("[Error] OddSymmetricActorCriticPolicy không khả dụng.")
            policy_cls = OddSymmetricActorCriticPolicy
        else:
            policy_cls = "MlpPolicy"

        policy_kwargs = dict(
            activation_fn=torch_module.nn.Tanh,
            net_arch=dict(pi=net_arch, vf=net_arch),
        )
        if algo_name == 'PPO':
            default_n_steps = max(256, int(2048 / n_envs)) if n_envs > 1 else 2048
            n_steps = int(rl_cfg.get('n_steps', default_n_steps))
            ppo_kwargs = dict(
                learning_rate=learning_rate,
                gamma=gamma,
                gae_lambda=float(rl_cfg.get('gae_lambda', 0.95)),
                n_steps=n_steps,
                batch_size=int(rl_cfg.get('batch_size', 64)),
                ent_coef=float(rl_cfg.get('ent_coef', 0.001)),
                clip_range=float(rl_cfg.get('clip_range', 0.2)),
                n_epochs=int(rl_cfg.get('n_epochs', 10)),
                use_sde=bool(rl_cfg.get('use_sde', False)),
                sde_sample_freq=int(rl_cfg.get('sde_sample_freq', -1)),
                policy_kwargs=policy_kwargs,
                tensorboard_log=tb_log_dir,
                seed=seed,
                verbose=1,
            )
            if rl_cfg.get('target_kl', None) is not None:
                ppo_kwargs['target_kl'] = float(rl_cfg['target_kl'])
            return PPO(policy_cls, train_env, **ppo_kwargs)
        else:
            a2c_n_steps = int(rl_cfg.get('a2c_n_steps', 64))
            a2c_lr = learning_rate if callable(learning_rate) else float(learning_rate)
            return A2C(
                policy_cls,
                train_env,
                learning_rate=a2c_lr,
                gamma=gamma,
                n_steps=a2c_n_steps,
                gae_lambda=float(rl_cfg.get('a2c_gae_lambda', 0.95)),
                vf_coef=float(rl_cfg.get('a2c_vf_coef', 0.5)),
                max_grad_norm=float(rl_cfg.get('a2c_max_grad_norm', 0.5)),
                normalize_advantage=bool(rl_cfg.get('a2c_normalize_advantage', True)),
                use_rms_prop=bool(rl_cfg.get('a2c_use_rms_prop', True)),
                ent_coef=float(rl_cfg.get('a2c_ent_coef', rl_cfg.get('ent_coef', 0.001))),
                policy_kwargs=policy_kwargs,
                tensorboard_log=tb_log_dir,
                seed=seed,
                verbose=1,
            )

    if algo_name == 'SAC':
        if use_bias_free:
            if BiasFreeSACPolicy is None:
                sys.exit("[Error] BiasFreeSACPolicy không khả dụng.")
            policy_cls = BiasFreeSACPolicy
        else:
            policy_cls = "MlpPolicy"
        policy_kwargs = dict(
            activation_fn=torch_module.nn.Tanh,
            net_arch=dict(pi=net_arch, qf=[256, 256]),
        )
        te_cfg = rl_cfg.get('target_entropy', 'auto')
        target_entropy = float(te_cfg) if isinstance(te_cfg, (int, float)) else str(te_cfg)
        return SAC(
            policy_cls,
            train_env,
            learning_rate=learning_rate,
            gamma=gamma,
            buffer_size=int(rl_cfg.get('buffer_size', 200000)),
            learning_starts=int(rl_cfg.get('learning_starts', 4000)),
            batch_size=int(rl_cfg.get('batch_size', 256)),
            tau=float(rl_cfg.get('tau', 0.005)),
            train_freq=int(rl_cfg.get('train_freq', 1)),
            gradient_steps=int(rl_cfg.get('gradient_steps', 1)),
            ent_coef=rl_cfg.get('ent_coef', 'auto'),
            target_entropy=target_entropy,
            policy_kwargs=policy_kwargs,
            tensorboard_log=tb_log_dir,
            seed=seed,
            verbose=1,
        )

    if algo_name == 'TD3':
        from stable_baselines3.common.noise import NormalActionNoise
        action_noise = NormalActionNoise(
            mean=np.zeros(1, dtype=np.float32),
            sigma=float(rl_cfg.get('action_noise_sigma', 0.1)) * np.ones(1, dtype=np.float32),
        )
        policy_kwargs = dict(
            activation_fn=torch_module.nn.Tanh,
            net_arch=dict(pi=net_arch, qf=[256, 256]),
        )
        return TD3(
            "MlpPolicy",
            train_env,
            learning_rate=learning_rate,
            gamma=gamma,
            buffer_size=int(rl_cfg.get('buffer_size', 200000)),
            learning_starts=int(rl_cfg.get('learning_starts', 4000)),
            batch_size=int(rl_cfg.get('batch_size', 256)),
            tau=float(rl_cfg.get('tau', 0.005)),
            action_noise=action_noise,
            policy_kwargs=policy_kwargs,
            tensorboard_log=tb_log_dir,
            seed=seed,
            verbose=1,
        )

    sys.exit(f"[Error] Thuật toán không hỗ trợ: {algo_name} (chọn PPO, SAC, TD3 hoặc A2C).")


def train():
    parser = argparse.ArgumentParser(description="Train RL Self-Balancing Robot via Stable-Baselines3 (PPO/SAC/TD3/A2C)")
    parser.add_argument("--config", type=str, default="configs/real_6v_cad_v2.yaml", help="Path to YAML config")
    parser.add_argument("--algo", type=str, default=None, choices=["ppo", "sac", "td3", "a2c"], help="Override rl_training.algorithm")
    parser.add_argument("--timesteps", type=int, default=None, help="Override training timesteps")
    parser.add_argument("--learning-rate", type=float, default=None, help="Override rl_training.learning_rate")
    parser.add_argument("--learning-rate-end", type=float, default=None, help="Optional linear-decay end LR for single-stage fine-tuning")
    parser.add_argument("--eval-freq", type=int, default=None, help="Override rl_training.eval_freq")
    parser.add_argument("--init-weights", type=str, default=None, help="Path to .npz actor checkpoint for warm-start")
    parser.add_argument("--resume-sb3", type=str, default=None, help="Path to full SB3 .zip checkpoint to resume (preserves Critic + log_std)")
    parser.add_argument("--init-log-std", type=float, default=-1.5, help="Initial log_std when warm-starting PPO/A2C from .npz")
    parser.add_argument("--critic-warmup-steps", type=int, default=16384, help="Freeze actor steps to warm up Critic when using --init-weights")
    parser.add_argument("--w-pos", type=float, default=None, help="Override reward_weights.w_pos")
    parser.add_argument("--near-vel-max", type=float, default=None, help="Override reward_weights.near_origin_vel_max")
    parser.add_argument("--recenter-prob", type=float, default=None, help="Override gym_env.recenter_init_prob")
    parser.add_argument("--tag", type=str, default=None, help="Suffix tag for outputs")
    parser.add_argument("--top-k", type=int, default=5, help="Top quick-eval checkpoints to keep for Stage-2")
    parser.add_argument("--tb-log", type=str, default=None, help="Optional TensorBoard log directory")
    parser.add_argument("--export-onnx", action="store_true", help="Also export .onnx model for Netron / onnx2tf")

    cur_group = parser.add_mutually_exclusive_group()
    cur_group.add_argument("--curriculum", dest="use_curriculum", action="store_true", help="Enable curriculum stages from config")
    cur_group.add_argument("--no-curriculum", dest="use_curriculum", action="store_false", help="Disable curriculum stages")
    parser.set_defaults(use_curriculum=None)

    sym_group = parser.add_mutually_exclusive_group()
    sym_group.add_argument("--symmetric", dest="odd_symmetric", action="store_true", help="Enable 2-pass odd-symmetric actor")
    sym_group.add_argument("--no-symmetric", dest="odd_symmetric", action="store_false", help="Disable 2-pass odd-symmetric actor")
    parser.set_defaults(odd_symmetric=None)

    parser.add_argument("--deploy-gate", type=str, default="real_robot", choices=["real_robot", "no_kick", "all"], help="Gate criteria")
    parser.add_argument("--update-stm32-header", action="store_true", help="Explicitly sync canonical STM32 header if gate passes")
    parser.add_argument("--demo-sample", action="store_true", help="Generate mock weights & sample C header without training")
    args = parser.parse_args()

    if not os.path.exists(args.config):
        sys.exit(f"[Error] Không tìm thấy file cấu hình: {args.config}")

    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    if args.top_k < 1:
        parser.error("--top-k must be >= 1")
    if args.algo is not None:
        config.setdefault('rl_training', {})['algorithm'] = args.algo.upper()
    if args.w_pos is not None:
        config.setdefault('reward_weights', {})['w_pos'] = float(args.w_pos)
    if args.near_vel_max is not None:
        config.setdefault('reward_weights', {})['near_origin_vel_max'] = float(args.near_vel_max)
    if args.recenter_prob is not None:
        config.setdefault('gym_env', {})['recenter_init_prob'] = float(args.recenter_prob)

    seed = int(config['system']['seed'])
    set_seed(seed)

    env = SelfBalancingGymEnv(config, env_rank=0, seed=seed)
    obs_dim = int(env.observation_space.shape[0])
    rl_cfg = config['rl_training']
    total_timesteps, learning_rate, eval_freq = resolve_training_hparams(
        config,
        timesteps=args.timesteps,
        learning_rate=args.learning_rate,
        eval_freq=args.eval_freq,
    )

    algo_name = str(rl_cfg.get('algorithm', 'PPO')).upper()
    net_arch = [int(x) for x in rl_cfg.get('net_arch', [64, 64])]
    use_bias_free = bool(rl_cfg.get('bias_free', False))
    use_odd_sym = bool(rl_cfg.get('odd_symmetric', False)) if args.odd_symmetric is None else bool(args.odd_symmetric)
    use_fast_tanh = bool(rl_cfg.get('fast_tanh', False))
    out_act = "tanh" if algo_name in ('SAC', 'TD3') else "clip"

    print("==============================================================================")
    print(f"      RL SELF-BALANCING ROBOT ({algo_name} | {obs_dim}D -> {net_arch[0]} -> {net_arch[1]} -> 1)      ")
    print(f"      Mode: bias_free={use_bias_free}, odd_sym={use_odd_sym}, fast_tanh={use_fast_tanh}       ")
    print(
        f"      Physics: deadband={env.deadband:.0f}, ramp={env.deadband_ramp}, "
        f"back_emf={env.back_emf_nom:.1f}, 2wheel={env.use_wheel_reaction_torque}, smooth_db={env.smooth_stribeck}"
    )
    print("==============================================================================")

    numpy_policy = NumpyMLPPolicy(
        input_dim=obs_dim,
        hidden_dims=(net_arch[0], net_arch[1]),
        output_dim=1,
        odd_symmetric=use_odd_sym,
        bias_free=use_bias_free,
        output_activation=out_act,
        obs_inv_scale=env.obs_inv_scale,
        fast_tanh=use_fast_tanh,
        obs_mode=env.obs_mode,
        pos_int_limit=env.pos_int_limit,
        pos_int_freeze_deg=math.degrees(env.pos_int_freeze_rad),
        ts=env.Ts,
    )
    evaluator = PolicyEvaluator(config)

    init_np_policy = None
    if args.init_weights is not None:
        try:
            init_np_policy = load_init_actor_policy(
                args.init_weights,
                expected_input_dim=obs_dim,
                expected_hidden_dims=(net_arch[0], net_arch[1]),
            )
        except (FileNotFoundError, ValueError) as err:
            sys.exit(f"[Error] {err}")
        print(f"[Init] Đã đọc sẵn actor từ: {args.init_weights}")

    if args.demo_sample:
        print("[Notice] Chế độ --demo-sample: Tạo trọng số & xuất thử C Header (KHÔNG phải model đã train).")
        ckpt_dir = config['export']['checkpoint_dir']
        hdr_dir = config['export']['header_output_dir']
        os.makedirs(ckpt_dir, exist_ok=True)
        os.makedirs(hdr_dir, exist_ok=True)
        demo_npz = os.path.join(ckpt_dir, "demo_sample_policy.npz")
        demo_hdr = os.path.join(hdr_dir, "demo_sample_rl_sb3_stm32.h")
        numpy_policy.save_weights(demo_npz)
        export_sb3_c_header(numpy_policy, demo_hdr)
        gains = numpy_policy.compute_linearized_gains(max_pwm=env.max_pwm, ppo_boost=env.ppo_boost)
        print(f"[Demo] Đã lưu: {demo_npz} & {demo_hdr}")
        print(f"[Demo Gains] Kp={gains['kp_pwm_per_deg']:.2f} PWM/°, Kd_eff={gains['kd_effective_dps']:.2f} PWM/(°/s), PWM(0)={gains['pwm_at_zero']:+.3f}")
        return

    try:
        import torch
        from stable_baselines3 import PPO, SAC, TD3, A2C
        from stable_baselines3.common.vec_env import DummyVecEnv
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.utils import get_schedule_fn
    except ImportError as e:
        print("\n" + "=" * 78)
        print("[ERROR] Thiếu thư viện huấn luyện Reinforcement Learning:")
        print(f"        {e}")
        print("Cài đặt: pip install torch stable-baselines3 gymnasium")
        print("Hoặc chạy trên Google Colab qua train_colab.ipynb.")
        print("=" * 78 + "\n")
        sys.exit(1)

    run_label = args.tag if args.tag else "candidate"
    run_suffix = f"_{run_label}"
    tb_dir_cfg = args.tb_log if args.tb_log else config.get('export', {}).get('tensorboard_dir', "outputs/tensorboard")
    tb_log_dir = _check_tensorboard_dir(tb_dir_cfg)

    n_envs = max(1, int(rl_cfg.get('n_envs', 8))) if algo_name in ('PPO', 'A2C') else max(1, int(rl_cfg.get('offpolicy_n_envs', 4)))

    def _build_vec_env(stage_cfg, stage_seed):
        fns = [make_env_fn(stage_cfg, i, stage_seed) for i in range(n_envs)]
        return DummyVecEnv(fns)

    curriculum_cfg = config.get('curriculum', [])
    use_curriculum = bool(curriculum_cfg) if args.use_curriculum is None else (args.use_curriculum and bool(curriculum_cfg))

    if use_curriculum:
        stages = []
        base_lr_cfg = max(1e-8, float(rl_cfg.get('learning_rate', learning_rate)))
        a2c_lr_scale = 1.0
        if algo_name == 'A2C' and args.learning_rate is None and 'a2c_learning_rate' in rl_cfg:
            a2c_lr_scale = float(rl_cfg['a2c_learning_rate']) / base_lr_cfg
        for idx, st in enumerate(curriculum_cfg):
            st_cfg = deep_merge_dict(config, st.get('env_overrides', {}))
            st_steps = int(st.get('timesteps', total_timesteps // max(1, len(curriculum_cfg))))
            st_lr = float(st.get('learning_rate', learning_rate)) * a2c_lr_scale
            st_lr_end_raw = st.get('learning_rate_end', None)
            st_lr_end = (float(st_lr_end_raw) * a2c_lr_scale) if st_lr_end_raw is not None else None
            st_name = str(st.get('name', f"stage_{idx + 1}"))
            stages.append((st_name, st_cfg, st_steps, st_lr, st_lr_end))
    else:
        single_lr = float(rl_cfg['a2c_learning_rate']) if (algo_name == 'A2C' and args.learning_rate is None and 'a2c_learning_rate' in rl_cfg) else learning_rate
        stages = [("single", config, total_timesteps, single_lr, args.learning_rate_end)]

    # Xây dựng môi trường & model ở giai đoạn đầu
    first_name, first_cfg, first_steps, first_lr, first_lr_end = stages[0]
    first_lr_arg = make_lr_schedule(first_lr, first_lr_end) if first_lr_end is not None else first_lr
    train_env = _build_vec_env(first_cfg, seed)

    if args.resume_sb3:
        if not os.path.exists(args.resume_sb3):
            sys.exit(f"[Error] Không tìm thấy --resume-sb3: {args.resume_sb3}")
        cls_map = {'PPO': PPO, 'SAC': SAC, 'TD3': TD3, 'A2C': A2C}
        model = cls_map[algo_name].load(args.resume_sb3, env=train_env, tensorboard_log=tb_log_dir)
        print(f"[Resume] Đã nạp toàn bộ SB3 {algo_name} (Actor + Critic + Optimizer) từ: {args.resume_sb3}")
    else:
        model = _build_sb3_model(
            algo_name, train_env, first_cfg, first_lr_arg, seed, tb_log_dir,
            use_bias_free=use_bias_free, use_odd_sym=use_odd_sym, torch_module=torch,
        )

    if init_np_policy is not None and algo_name in ('PPO', 'A2C'):
        init_sb3_actor_from_numpy(model, init_np_policy, torch)
        if hasattr(model.policy, 'log_std'):
            with torch.no_grad():
                model.policy.log_std.data.fill_(float(args.init_log_std))
        print(f"[Init] Đã nạp Actor từ {args.init_weights} và đặt log_std={args.init_log_std:.2f}.")

    def _sync_policy_meta(pol):
        pol.fast_tanh = use_fast_tanh
        pol.obs_inv_scale = env.obs_inv_scale
        pol.obs_mode = env.obs_mode
        pol.pos_int_limit = env.pos_int_limit
        pol.pos_int_freeze_deg = math.degrees(env.pos_int_freeze_rad)
        pol.ts = env.Ts

    numpy_policy.load_from_sb3(model, odd_symmetric=use_odd_sym)
    _sync_policy_meta(numpy_policy)

    if use_odd_sym and not use_bias_free and algo_name in ('PPO', 'A2C'):
        zero_obs = np.zeros(obs_dim, dtype=np.float32)
        probe_obs = np.linspace(-0.08, 0.08, obs_dim, dtype=np.float32)
        sb3_zero = float(np.asarray(model.predict(zero_obs, deterministic=True)[0]).item())
        sb3_pos = float(np.asarray(model.predict(probe_obs, deterministic=True)[0]).item())
        sb3_neg = float(np.asarray(model.predict(-probe_obs, deterministic=True)[0]).item())
        assert abs(sb3_zero) < 1e-6 and abs(sb3_pos + sb3_neg) < 1e-6

    ckpt_dir = config['export']['checkpoint_dir']
    os.makedirs(ckpt_dir, exist_ok=True)
    hdr_dir = config['export']['header_output_dir']
    base_hdr = config['export'].get('header_filename', 'rl_sb3_stm32.h')
    stem, ext = os.path.splitext(base_hdr)
    best_npz_path = os.path.join(ckpt_dir, f"best_policy{run_suffix}.npz" if args.tag else "candidate_best_policy.npz")
    runner_up_npz_path = os.path.join(ckpt_dir, f"runner_up_policy{run_suffix}.npz" if args.tag else "candidate_runner_up_policy.npz")
    final_npz_path = os.path.join(ckpt_dir, f"final_policy{run_suffix}.npz" if args.tag else "candidate_final_policy.npz")
    final_sb3_path = os.path.join(ckpt_dir, f"{algo_name.lower()}_final_model{run_suffix}.zip")
    final_hdr_path = os.path.join(hdr_dir, f"{stem}_{run_label}_final{ext}")
    cand_glob = os.path.join(ckpt_dir, f"cand{run_suffix}_step*.npz")

    for stale_path in [best_npz_path, runner_up_npz_path] + glob.glob(cand_glob):
        if os.path.exists(stale_path):
            os.remove(stale_path)

    def _fmt_eval_line(step_label, summary):
        settle_str = f"{summary['mean_settle_s']:.2f}s" if summary['mean_settle_s'] is not None else "N/A"
        gains = summary.get('linearized_gains') or {}
        kd_eff = gains.get('kd_effective_dps', 0.0)
        kp_deg = gains.get('kp_pwm_per_deg', 0.0)
        ki_txt = f", Ki_x={gains['ki_x_pwm_per_cm_s']:.2f}" if 'ki_x_pwm_per_cm_s' in gains else ""
        hf_pwm = summary.get('mean_hf_pwm_rms', 0.0)
        hf20_txt = f" | HF20: {summary['hf_20ms_max']:.1f}" if summary.get('hf_20ms_max') is not None else ""
        return (
            f"[{step_label}] Ngã: {summary['fall_count']}/{summary['total_runs']} ({summary['fall_rate_pct']:.1f}%) | "
            f"Giữ VT: {summary['hold_count']}/{summary['total_runs']} | "
            f"Final X: {summary['mean_final_x_m']*100:.2f}cm | Settle: {settle_str} | "
            f"HF_PWM: {hf_pwm:.1f}{hf20_txt} | Kp={kp_deg:.1f}, Kd={kd_eff:.2f}{ki_txt}"
        )

    step0_cand_path = None
    step0_quick = None
    step0_full = None
    step0_gate_gaps_md = ""
    if init_np_policy is not None:
        step0_cand_path = os.path.join(ckpt_dir, f"cand{run_suffix}_step0.npz")
        numpy_policy.save_weights(step0_cand_path)
        step0_quick = evaluator.evaluate(numpy_policy, quick_eval=True)
        print(_fmt_eval_line("Init Quick Step 0", step0_quick))
        step0_full = evaluator.evaluate(numpy_policy, quick_eval=False)
        print(_fmt_eval_line(f"Init Full Step 0 ({step0_full['total_runs']} ca)", step0_full))
        step0_gate_gaps_md = format_real_robot_gate_gaps(
            evaluator,
            step0_full,
            header_title="Mốc Step 0 — Chi tiết các ca cổng STM32 (`real_robot`)",
        )

        # Warm-up Critic khi init từ .npz (khóa Actor + log_std để không làm hỏng chính sách ban đầu)
        if algo_name in ('PPO', 'A2C') and args.critic_warmup_steps > 0:
            print(f"[Critic Warmup] Đóng băng Actor & log_std {args.critic_warmup_steps} bước để train Critic trước...")
            actor_params = list(model.policy.mlp_extractor.policy_net.parameters()) + list(model.policy.action_net.parameters())
            log_std_param = getattr(model.policy, 'log_std', None)
            log_std_was_grad = False
            for p_a in actor_params:
                p_a.requires_grad = False
            if isinstance(log_std_param, torch.nn.Parameter):
                log_std_was_grad = bool(log_std_param.requires_grad)
                log_std_param.requires_grad = False
            model.lr_schedule = get_schedule_fn(max(2e-4, float(first_lr)))
            model.learn(total_timesteps=args.critic_warmup_steps, reset_num_timesteps=False)
            for p_a in actor_params:
                p_a.requires_grad = True
            if isinstance(log_std_param, torch.nn.Parameter):
                log_std_param.requires_grad = log_std_was_grad
            model.lr_schedule = make_lr_schedule(first_lr, first_lr_end) if first_lr_end is not None else get_schedule_fn(first_lr)
            print("[Critic Warmup] Đã mở khóa Actor & log_std, sẵn sàng tinh chỉnh.")

    class TopKQuickCheckpointCallback(BaseCallback):
        def __init__(self, eval_freq_steps=20000, top_k=3, verbose=1):
            super().__init__(verbose)
            self.eval_freq = max(1, eval_freq_steps // n_envs)
            self.top_k = max(1, top_k)
            self.top_entries = []

        def _on_step(self) -> bool:
            if self.n_calls % self.eval_freq == 0:
                numpy_policy.load_from_sb3(self.model, odd_symmetric=use_odd_sym)
                _sync_policy_meta(numpy_policy)

                summary = evaluator.evaluate(numpy_policy, quick_eval=True)
                rank_key = (summary['ranking_key'], self.num_timesteps)

                if self.logger is not None:
                    self.logger.record("eval_quick/fall_count", summary['fall_count'])
                    self.logger.record("eval_quick/hold_count", summary['hold_count'])
                    self.logger.record("eval_quick/hf_pwm_rms", summary.get('mean_hf_pwm_rms', 0.0))
                    if summary.get('hf_20ms_max') is not None:
                        self.logger.record("eval_quick/hf_20ms_max", float(summary['hf_20ms_max']))
                    gains = summary.get('linearized_gains') or {}
                    self.logger.record("eval_quick/kp_pwm_per_deg", gains.get('kp_pwm_per_deg', 0.0))
                    self.logger.record("eval_quick/kd_effective_dps", gains.get('kd_effective_dps', 0.0))
                    if 'ki_x_pwm_per_cm_s' in gains:
                        self.logger.record("eval_quick/ki_x_pwm_per_cm_s", gains.get('ki_x_pwm_per_cm_s', 0.0))

                if self.verbose > 0:
                    print("\n" + _fmt_eval_line(f"Eval @ Step {self.num_timesteps}", summary))

                qualifies = (len(self.top_entries) < self.top_k) or (rank_key > self.top_entries[-1]['rank_key'])
                if qualifies:
                    cand_path = os.path.join(ckpt_dir, f"cand{run_suffix}_step{self.num_timesteps}.npz")
                    numpy_policy.save_weights(cand_path)
                    self.top_entries = [e for e in self.top_entries if e['step'] != self.num_timesteps]
                    self.top_entries.append({
                        'label': f"step_{self.num_timesteps} (quick)",
                        'step': int(self.num_timesteps),
                        'path': cand_path,
                        'rank_key': rank_key,
                        'quick_summary': summary,
                    })
                    self.top_entries.sort(key=lambda e: e['rank_key'], reverse=True)

                    while len(self.top_entries) > self.top_k:
                        evicted = self.top_entries.pop()
                        if evicted['path'] not in {e['path'] for e in self.top_entries} and os.path.exists(evicted['path']):
                            os.remove(evicted['path'])

                    if self.verbose > 0:
                        steps_str = ", ".join(f"{e['step']} (ngã {e['quick_summary']['fall_count']})" for e in self.top_entries)
                        print(f"  >>> [TOP-{self.top_k} QUICK] Danh sách giữ lại: [{steps_str}]\n")
            return True

    eval_callback = TopKQuickCheckpointCallback(eval_freq_steps=eval_freq, top_k=args.top_k, verbose=1)

    # Huấn luyện đơn giai đoạn hoặc Curriculum nhiều giai đoạn
    for stage_idx, (st_name, st_cfg, st_steps, st_lr, st_lr_end) in enumerate(stages):
        lr_msg = f"lr={st_lr:.2e} -> {st_lr_end:.2e}" if st_lr_end is not None else f"lr={st_lr:.2e}"
        print(f"\n[Curriculum {stage_idx + 1}/{len(stages)}] Giai đoạn `{st_name}`: {st_steps} steps, {lr_msg}")
        if stage_idx > 0:
            new_vec_env = _build_vec_env(st_cfg, seed + stage_idx * 100)
            model.set_env(new_vec_env)
            model.lr_schedule = make_lr_schedule(st_lr, st_lr_end)

        model.learn(
            total_timesteps=st_steps,
            callback=eval_callback,
            reset_num_timesteps=(stage_idx == 0 and args.resume_sb3 is None and init_np_policy is None),
            tb_log_name=f"{algo_name}_{run_label}" if tb_log_dir else "run",
        )
        if len(stages) > 1:
            st_zip = os.path.join(ckpt_dir, f"{algo_name.lower()}_{run_label}_{st_name}.zip")
            model.save(st_zip)
            print(f"[Curriculum] Đã lưu checkpoint giai đoạn `{st_name}`: {st_zip}")

    final_step = int(model.num_timesteps)
    model.save(final_sb3_path)
    numpy_policy.load_from_sb3(model, odd_symmetric=use_odd_sym)
    _sync_policy_meta(numpy_policy)
    numpy_policy.save_weights(final_npz_path)
    export_sb3_c_header(numpy_policy, final_hdr_path)
    print(f"\n[Checkpoint] Đã lưu model cuối (step {final_step}) sang: {final_npz_path} & {final_hdr_path}")
    verify_policy_parity(numpy_policy, f"trained_final_{run_label}", sb3_model=model, header_path=final_hdr_path)

    final_quick = evaluator.evaluate(numpy_policy, quick_eval=True)
    print(_fmt_eval_line(f"Eval @ Final ({final_step})", final_quick))

    def _load_policy(weights_path):
        pol = NumpyMLPPolicy(input_dim=obs_dim, hidden_dims=(net_arch[0], net_arch[1]), output_dim=1)
        pol.load_weights(weights_path)
        return pol

    candidates = []
    if step0_cand_path is not None and os.path.exists(step0_cand_path):
        candidates.append({
            'label': f"step_0 (init:{os.path.basename(args.init_weights)})",
            'step': 0,
            'path': step0_cand_path,
            'policy': _load_policy(step0_cand_path),
            'quick_summary': step0_quick,
        })

    merged_final = False
    for entry in eval_callback.top_entries:
        if entry['step'] == final_step:
            candidates.append({
                'label': f"step_{entry['step']} (quick+final)",
                'step': entry['step'],
                'path': final_npz_path,
                'policy': _load_policy(final_npz_path),
                'quick_summary': final_quick,
            })
            merged_final = True
        elif os.path.exists(entry['path']):
            candidates.append({
                'label': entry['label'],
                'step': entry['step'],
                'path': entry['path'],
                'policy': _load_policy(entry['path']),
                'quick_summary': entry['quick_summary'],
            })

    if not merged_final:
        candidates.append({
            'label': f"step_{final_step} (final)",
            'step': final_step,
            'path': final_npz_path,
            'policy': _load_policy(final_npz_path),
            'quick_summary': final_quick,
        })

    top_full_n = min(len(candidates), 4 if init_np_policy is not None else 3)
    n_screen_cases = 22 + len(evaluator.quick_zero_offsets_deg)
    n_full_cases = 98 + len(evaluator.quick_zero_offsets_deg)
    print("\n" + "=" * 78)
    print(f"   CHỌN CHECKPOINT 2 BƯỚC ({len(candidates)} ỨNG VIÊN -> {n_screen_cases} CA KHÔNG NHIỄU -> TOP {top_full_n} / {n_full_cases} CA)")
    print("=" * 78)
    screened_records, full_records = evaluator.select_top_candidates(candidates, top_full=top_full_n)

    if step0_full is not None and not any(r.get('step') == 0 for r in full_records):
        step0_screen = next((r for r in screened_records if r.get('step') == 0), None)
        if step0_screen is not None:
            full_records.append({**step0_screen, 'full_summary': step0_full})

    full_records.sort(key=lambda r: r['full_summary']['ranking_key'], reverse=True)
    two_stage_report = evaluator.format_two_stage_report(
        screened_records, full_records, deploy_gate_mode=args.deploy_gate
    )
    print("\n" + two_stage_report + "\n")

    winner_rec, runner_up_rec, guard_active, guard_msg = select_finetune_winner(
        full_records, step0_full=step0_full
    )
    print(guard_msg)
    summary = winner_rec['full_summary']
    numpy_policy = winner_rec['policy']
    numpy_policy.save_weights(best_npz_path)
    print(f"[Final Selection] #1 đã chọn ({winner_rec['label']}): -> {best_npz_path}")

    if runner_up_rec is not None:
        runner_up_rec['policy'].save_weights(runner_up_npz_path)
        runner_up_hdr_path = os.path.join(hdr_dir, f"{stem}_{run_label}_runner_up{ext}")
        export_sb3_c_header(runner_up_rec['policy'], runner_up_hdr_path)

    for cand_tmp in glob.glob(cand_glob):
        if os.path.exists(cand_tmp):
            os.remove(cand_tmp)

    winner_report = evaluator.format_report(summary, deploy_gate_mode=args.deploy_gate, policy=numpy_policy)
    winner_gate_gaps_md = format_real_robot_gate_gaps(
        evaluator,
        summary,
        header_title=f"Checkpoint #1 (`{winner_rec['label']}`) — Chi tiết các ca cổng STM32 (`real_robot`)",
    )
    print("\n" + winner_report + "\n")
    print(winner_gate_gaps_md + "\n")

    report_sections = [two_stage_report, f"**Quyết định chọn checkpoint:** {guard_msg}"]
    if step0_gate_gaps_md:
        report_sections.append(step0_gate_gaps_md)
    report_sections.extend([winner_gate_gaps_md, winner_report])

    report_path = os.path.join("outputs", "reports", f"eval_report_{run_label}.md")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as rf:
        rf.write("\n\n---\n\n".join(report_sections) + "\n")
    print(f"[Report] Đã lưu báo cáo sang: {report_path}")

    scoped_hdr_name = f"{stem}_{run_label}{ext}"
    scoped_hdr_path = os.path.join(hdr_dir, scoped_hdr_name)
    export_sb3_c_header(numpy_policy, scoped_hdr_path)

    do_onnx = bool(args.export_onnx or config.get('export', {}).get('export_onnx', False))
    if do_onnx:
        onnx_dir = config.get('export', {}).get('onnx_output_dir', "outputs/onnx")
        onnx_path = os.path.join(onnx_dir, f"{stem}_{run_label}.onnx")
        export_onnx(numpy_policy, onnx_path)

    if args.tag:
        print(f"[Tag Mode] Đã xuất bản có nhãn tại {best_npz_path} & {scoped_hdr_path}. Giữ nguyên rl_sb3_stm32.h và Project_self.")
    else:
        passed, reasons = evaluator.check_deploy_gate(summary, gate_mode=args.deploy_gate)
        if passed:
            best_dst = os.path.join(ckpt_dir, "best_policy.npz")
            numpy_policy.save_weights(best_dst)
            canonical_hdr_path = os.path.join(hdr_dir, base_hdr)
            export_sb3_c_header(numpy_policy, canonical_hdr_path)
            print(f"[Deploy Gate PASSED] Đã cập nhật {best_dst} và {canonical_hdr_path}.")
            stm32_inc = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "Project_self", "Core", "Inc", base_hdr))
            if os.path.isdir(os.path.dirname(stm32_inc)) and args.update_stm32_header:
                export_sb3_c_header(numpy_policy, stm32_inc)
                print(f"[Sync] Đã đồng bộ file C Header sang STM32 Project: {stm32_inc}")
        else:
            print(
                f"[Gate Blocked] Model ứng viên CHƯA ĐẠT tiêu chí xuất STM32 (gate='{args.deploy_gate}'):\n"
                + "\n".join(f"  {r}" for r in reasons)
            )

    print("[Done] Huấn luyện, đánh giá độc lập và xuất mô hình hoàn tất 100%!")


if __name__ == "__main__":
    train()
