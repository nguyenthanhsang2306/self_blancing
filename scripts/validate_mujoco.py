import os
import sys
import math
import argparse
import yaml
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models import NumpyMLPPolicy
from src.evaluator import compute_band_rms


def quat_to_pitch_rad(qw, qx, qy, qz):
    sinp = 2.0 * (qw * qy - qz * qx)
    sinp = max(-1.0, min(1.0, sinp))
    return math.asin(sinp)


def main():
    parser = argparse.ArgumentParser(description="MuJoCo 3D Sim-to-Sim validation using CAD model (balance_robot_cad.xml)")
    parser.add_argument("--config", type=str, default="configs/real_6v_cad_v2.yaml")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained .npz policy")
    parser.add_argument("--xml", type=str, default="models/balance_robot_cad.xml")
    parser.add_argument("--angle", type=float, default=3.0, help="Initial pitch angle (deg)")
    parser.add_argument("--duration", type=float, default=10.0, help="Validation duration (s)")
    args = parser.parse_args()

    try:
        import mujoco
    except ImportError:
        print("[Notice] Chưa cài `mujoco` trên máy hiện tại.")
        print("Để chạy kiểm chứng chéo 3D Sim-to-Sim trên MuJoCo (ví dụ trên Colab hoặc PC):")
        print("  pip install mujoco")
        print(f"  python scripts/validate_mujoco.py --config {args.config} --weights {args.weights}")
        sys.exit(0)

    if not os.path.exists(args.xml):
        sys.exit(f"[Error] Không tìm thấy file MJCF: {args.xml}")
    if not os.path.exists(args.weights):
        sys.exit(f"[Error] Không tìm thấy checkpoint: {args.weights}")

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    p = config.get("robot_physics", {})
    env_cfg = config.get("gym_env", {})
    ts = float(p.get("Ts", 0.005))
    r = float(p.get("r", 0.022))
    km = float(p.get("Km", 0.28))
    v_bat = float(p.get("V_bat", 6.0))
    back_emf = float(p.get("back_emf_v_per_mps", 18.0))
    max_pwm = float(p.get("max_pwm", 999.0))
    ppo_boost = float(p.get("ppo_boost", 1.0))
    deadband = float(p.get("deadband", 125.0))
    ramp = max(1, int(p.get("deadband_ramp", 80)))
    static_db_l = float(p.get("static_deadband_left", deadband))
    static_db_r = float(p.get("static_deadband_right", deadband))
    kinetic_db_l = float(p.get("kinetic_deadband_left", deadband))
    kinetic_db_r = float(p.get("kinetic_deadband_right", deadband))
    stiction_vel = float(p.get("stiction_vel_mps", 0.008))
    lpf_alpha = float(p.get("action_lpf_alpha", 0.60))
    left_gain = float(p.get("left_motor_gain", 0.91))
    right_gain = float(p.get("right_motor_gain", 1.09))

    policy = NumpyMLPPolicy()
    policy.load_weights(args.weights)

    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)
    substeps = max(1, int(round(ts / model.opt.timestep)))

    # Đặt góc nghiêng ban đầu theo pitch quanh trục Y
    th0 = math.radians(args.angle)
    data.qpos[3] = math.cos(0.5 * th0)
    data.qpos[4] = 0.0
    data.qpos[5] = math.sin(0.5 * th0)
    data.qpos[6] = 0.0
    mujoco.mj_forward(model, data)

    u_prev = 0.0
    prev_a = 0.0
    prev_a2 = 0.0
    prev_obs4 = np.zeros(4, dtype=np.float32)

    steps = int(args.duration / ts)
    theta_hist, x_hist, pwm_hist = [], [], []
    fallen = False

    for step_i in range(steps):
        qw, qx, qy, qz = data.qpos[3:7]
        theta = quat_to_pitch_rad(qw, qx, qy, qz)
        dtheta = float(data.qvel[4])
        x = float(data.qpos[0])
        v = float(data.qvel[0])

        if policy.input_dim == 9:
            raw_obs = np.array([
                theta, dtheta, x, v,
                prev_obs4[0], prev_obs4[1], prev_obs4[2], prev_obs4[3], prev_a
            ], dtype=np.float32)
            prev_obs4 = np.array([theta, dtheta, x, v], dtype=np.float32)
        elif policy.input_dim == 6:
            raw_obs = np.array([theta, dtheta, x, v, prev_a, prev_a2], dtype=np.float32)
        else:
            raw_obs = np.array([theta, dtheta, x, v], dtype=np.float32)

        obs = (raw_obs * policy.obs_inv_scale).astype(np.float32)
        action = policy.forward(obs)

        u_raw = action * max_pwm * ppo_boost
        u_ppo = float(np.clip(lpf_alpha * u_raw + (1.0 - lpf_alpha) * u_prev, -max_pwm, max_pwm))
        u_prev = u_ppo
        pwm_int = int(np.round(u_ppo))
        mag = abs(pwm_int)
        if mag <= 2:
            fw_pwm = 0.0
        else:
            db = (int(deadband) * mag) // ramp if mag < ramp else int(deadband)
            fw_pwm = math.copysign(min(max_pwm, mag + db), pwm_int)

        # Bù Stribeck + phương trình back-EMF GA12-N20 @ 6.0V sang mô-men mỗi bánh
        v_ratio = abs(v) / max(stiction_vel, 1e-4)
        exp_st = math.exp(-(v_ratio * v_ratio))
        db_l = kinetic_db_l + (static_db_l - kinetic_db_l) * exp_st
        db_r = kinetic_db_r + (static_db_r - kinetic_db_r) * exp_st
        fw_mag = abs(fw_pwm)
        eff_l = math.copysign((fw_mag - db_l) * (max_pwm / max(1.0, max_pwm - db_l)), fw_pwm) * left_gain if fw_mag >= db_l else 0.0
        eff_r = math.copysign((fw_mag - db_r) * (max_pwm / max(1.0, max_pwm - db_r)), fw_pwm) * right_gain if fw_mag >= db_r else 0.0
        v_rel = v - r * dtheta
        data.ctrl[0] = 0.5 * km * (v_bat * (eff_l / max_pwm) - back_emf * v_rel) * r
        data.ctrl[1] = 0.5 * km * (v_bat * (eff_r / max_pwm) - back_emf * v_rel) * r

        for _ in range(substeps):
            mujoco.mj_step(model, data)

        prev_a2 = prev_a
        prev_a = action
        theta_hist.append(math.degrees(theta))
        x_hist.append(x)
        pwm_hist.append(fw_pwm)

        if abs(theta) > math.radians(float(env_cfg.get("fall_angle_deg", 15.0))):
            fallen = True
            print(f"[MuJoCo] Robot ngã tại t = {step_i * ts:.2f}s (Góc = {math.degrees(theta):.1f}°)")
            break

    hf_pwm = compute_band_rms(pwm_hist, ts, 8.0, 30.0)
    print(
        f"[MuJoCo Sim-to-Sim] Sống sót: {len(theta_hist)*ts:.2f}/{args.duration:.1f}s | "
        f"Max|θ|={max(abs(x) for x in theta_hist):.2f}° | Final|x|={abs(x_hist[-1])*100:.2f} cm | "
        f"HF_PWM(8-30Hz)={hf_pwm:.1f} | Fallen={fallen}"
    )


if __name__ == "__main__":
    main()
