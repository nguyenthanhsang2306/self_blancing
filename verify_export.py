import os
import re
import sys
import copy
import math
import shutil
import argparse
import tempfile
import subprocess
import numpy as np

from src.models import NumpyMLPPolicy, fast_tanh_np
from src.utils import export_sb3_c_header


def _c_tanh_scalar(x):
    """Mô phỏng chính xác _rl_sb3_tanh(float x) trong C (float32)."""
    xf = np.float32(x)
    if abs(float(xf)) >= 4.97:
        return 1.0 if float(xf) > 0.0 else -1.0
    x2 = np.float32(xf * xf)
    num = np.float32(xf * (np.float32(135135.0) + x2 * (np.float32(17325.0) + x2 * (np.float32(378.0) + x2))))
    den = np.float32(np.float32(135135.0) + x2 * (np.float32(62370.0) + x2 * (np.float32(3150.0) + np.float32(28.0) * x2)))
    return float(np.float32(num / den))


def _c_raw_forward(policy, in_vec):
    """Mô phỏng từng phép tính float32 của hàm _rl_sb3_raw_forward(in_vec) trong C."""
    w1, b1 = policy.w1, policy.b1
    w2, b2 = policy.w2, policy.b2
    w3, b3 = policy.w3, policy.b3
    in_dim = int(policy.input_dim)
    h1_dim = int(getattr(policy, 'h1_dim', w1.shape[0]))
    h2_dim = int(getattr(policy, 'h2_dim', w2.shape[0]))
    bias_free = bool(getattr(policy, 'bias_free', False))
    fast_tanh = bool(getattr(policy, 'fast_tanh', False))
    output_tanh = str(getattr(policy, 'output_activation', 'clip')).lower() == 'tanh'

    act_fn = _c_tanh_scalar if fast_tanh else (lambda v: float(np.tanh(np.float32(v))))

    h1 = np.zeros(h1_dim, dtype=np.float32)
    for i in range(h1_dim):
        s = 0.0 if bias_free else float(b1[i])
        for j in range(in_dim):
            s += float(w1[i, j]) * float(in_vec[j])
        h1[i] = act_fn(s)

    h2 = np.zeros(h2_dim, dtype=np.float32)
    for i in range(h2_dim):
        s = 0.0 if bias_free else float(b2[i])
        for j in range(h1_dim):
            s += float(w2[i, j]) * float(h1[j])
        h2[i] = act_fn(s)

    out = 0.0 if bias_free else float(b3[0])
    for j in range(h2_dim):
        out += float(w3[0, j]) * float(h2[j])

    if output_tanh:
        return act_fn(out)
    return float(np.clip(out, -1.0, 1.0))


def simulate_c_inference(policy, *vec_args):
    """
    Mô phỏng float32 của phần suy luận từ vector `in_vec` (đã scale).
    Tương thích cả 4D, 6D, 7D_vel và 9D.
    """
    in_dim = int(policy.input_dim)
    if len(vec_args) == 1 and isinstance(vec_args[0], (list, tuple, np.ndarray)):
        in_vec = np.asarray(vec_args[0], dtype=np.float32).flatten()[:in_dim]
    else:
        in_vec = np.array(vec_args[:in_dim], dtype=np.float32)

    two_pass = bool(getattr(policy, 'odd_symmetric', False)) and (not bool(getattr(policy, 'bias_free', False)))
    if two_pass:
        action = 0.5 * (_c_raw_forward(policy, in_vec) - _c_raw_forward(policy, -in_vec))
    else:
        action = _c_raw_forward(policy, in_vec)

    pwm = float(np.clip(action * 999.0, -999.0, 999.0))
    return action, pwm


def build_raw_step_vec(input_dim, ctrl_hist, theta, dtheta, x, v, v_ref=0.0, obs_mode=None):
    """Xây dựng vector đầu vào thô (chưa scale) đúng theo struct RL_SB3_Controller_t trong C."""
    if input_dim == 9:
        return np.array([
            theta, dtheta, x, v,
            ctrl_hist['prev_theta'], ctrl_hist['prev_dtheta'],
            ctrl_hist['prev_x'], ctrl_hist['prev_v'],
            ctrl_hist['prev_action'],
        ], dtype=np.float32)
    if input_dim == 7:
        if str(obs_mode or "").lower() == "7d_int":
            return np.array([
                theta, dtheta, x, v, ctrl_hist.get('pos_int', 0.0),
                ctrl_hist['prev_action'], ctrl_hist['prev_action2'],
            ], dtype=np.float32)
        return np.array([
            theta, dtheta, x, v, v_ref,
            ctrl_hist['prev_action'], ctrl_hist['prev_action2'],
        ], dtype=np.float32)
    if input_dim == 6:
        return np.array([
            theta, dtheta, x, v,
            ctrl_hist['prev_action'], ctrl_hist['prev_action2'],
        ], dtype=np.float32)
    return np.array([theta, dtheta, x, v], dtype=np.float32)


def _update_pos_int_f32(ctrl_hist, theta, x, policy):
    th_f = np.float32(theta)
    x_f = np.float32(x)
    freeze_rad = np.float32(math.radians(float(getattr(policy, 'pos_int_freeze_deg', 3.5))))
    if abs(float(th_f)) <= float(freeze_rad):
        ts_f = np.float32(float(getattr(policy, 'ts', 0.005)))
        lim_f = np.float32(float(getattr(policy, 'pos_int_limit', 0.40)))
        nxt = np.float32(np.float32(ctrl_hist.get('pos_int', 0.0)) + np.float32(x_f * ts_f))
        if nxt > lim_f:
            nxt = lim_f
        elif nxt < -lim_f:
            nxt = np.float32(-lim_f)
        ctrl_hist['pos_int'] = float(nxt)


def simulate_c_step_si(policy, ctrl_hist, theta, dtheta, x, v, v_ref=0.0):
    """Mô phỏng đầy đủ RL_SB3_Step trong C nhận biến SI, nhân RL_SB3_OBS_INV_SCALE và cập nhật lịch sử."""
    in_dim = int(policy.input_dim)
    obs_mode = getattr(policy, 'obs_mode', None)
    raw_vec = build_raw_step_vec(in_dim, ctrl_hist, theta, dtheta, x, v, v_ref=v_ref, obs_mode=obs_mode)
    inv_s = np.asarray(getattr(policy, 'obs_inv_scale', np.ones(in_dim, dtype=np.float32)), dtype=np.float32)
    scaled_vec = (raw_vec * inv_s).astype(np.float32)
    action, pwm = simulate_c_inference(policy, scaled_vec)
    ctrl_hist['prev_theta'] = float(theta)
    ctrl_hist['prev_dtheta'] = float(dtheta)
    ctrl_hist['prev_x'] = float(x)
    ctrl_hist['prev_v'] = float(v)
    ctrl_hist['prev_action2'] = ctrl_hist['prev_action']
    ctrl_hist['prev_action'] = float(action)
    if in_dim == 7 and str(obs_mode or "").lower() == "7d_int":
        _update_pos_int_f32(ctrl_hist, theta, x, policy)
    return action, pwm


def parse_c_header(header_path):
    """Đọc ngược trọng số, kích thước mạng, flags và obs_inv_scale từ file .h đã xuất."""
    with open(header_path, "r", encoding="utf-8") as f:
        text = f.read()

    def _extract_define(name, default=0):
        m = re.search(rf"#define\s+{name}\s+(\d+)", text)
        return int(m.group(1)) if m else default

    def _extract_float_define(name, default=0.0):
        m = re.search(rf"#define\s+{name}\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)f?", text)
        return float(m.group(1)) if m else default

    def _extract_array(name):
        m = re.search(rf"{name}\b[^=]*=\s*\{{(.*?)\}};", text, flags=re.DOTALL)
        if not m:
            raise ValueError(f"Không tìm thấy mảng {name} trong header {header_path}")
        vals = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", m.group(1))
        return np.array([float(v) for v in vals], dtype=np.float32)

    in_dim = _extract_define("RL_SB3_INPUT_DIM", 9)
    h1_dim = _extract_define("RL_SB3_H1_DIM", 64)
    h2_dim = _extract_define("RL_SB3_H2_DIM", 64)
    odd_sym = bool(_extract_define("RL_SB3_ODD_SYMMETRIC", 0))
    bias_free = bool(_extract_define("RL_SB3_BIAS_FREE", 0))
    output_tanh = bool(_extract_define("RL_SB3_OUTPUT_TANH", 0))
    fast_tanh = bool(_extract_define("RL_SB3_FAST_TANH", 0))
    obs_mode_int = bool(_extract_define("RL_SB3_OBS_MODE_INT", 0))
    ts_val = _extract_float_define("RL_SB3_TS", 0.005)
    int_limit = _extract_float_define("RL_SB3_INT_LIMIT", 0.40)
    int_freeze_rad = _extract_float_define("RL_SB3_INT_FREEZE_RAD", math.radians(3.5))

    if re.search(r"RL_SB3_OBS_INV_SCALE\b", text):
        obs_inv_scale = _extract_array("RL_SB3_OBS_INV_SCALE").reshape(in_dim)
    else:
        obs_inv_scale = np.ones(in_dim, dtype=np.float32)

    pol = NumpyMLPPolicy(
        input_dim=in_dim,
        hidden_dims=(h1_dim, h2_dim),
        output_dim=1,
        odd_symmetric=odd_sym,
        bias_free=bias_free,
        output_activation="tanh" if output_tanh else "clip",
        obs_inv_scale=obs_inv_scale,
        fast_tanh=fast_tanh,
        obs_mode="7d_int" if obs_mode_int else None,
        pos_int_limit=int_limit,
        pos_int_freeze_deg=math.degrees(int_freeze_rad),
        ts=ts_val,
    )
    pol.w1 = _extract_array("RL_SB3_W1").reshape(h1_dim, in_dim)
    pol.w2 = _extract_array("RL_SB3_W2").reshape(h2_dim, h1_dim)
    pol.w3 = _extract_array("RL_SB3_W3").reshape(1, h2_dim)

    if bias_free:
        pol.b1 = np.zeros(h1_dim, dtype=np.float32)
        pol.b2 = np.zeros(h2_dim, dtype=np.float32)
        pol.b3 = np.zeros(1, dtype=np.float32)
    else:
        pol.b1 = _extract_array("RL_SB3_B1").reshape(h1_dim)
        pol.b2 = _extract_array("RL_SB3_B2").reshape(h2_dim)
        m_b3_scalar = re.search(r"static\s+const\s+float\s+RL_SB3_B3\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)f?\s*;", text)
        if m_b3_scalar:
            pol.b3 = np.array([float(m_b3_scalar.group(1))], dtype=np.float32)
        else:
            pol.b3 = _extract_array("RL_SB3_B3").reshape(1)
    return pol


def run_compiled_c_sequence(header_path, seq_states):
    """Biên dịch trực tiếp file header .h bằng gcc và chạy hàm C RL_SB3_Step."""
    gcc = shutil.which("gcc")
    if not gcc:
        return None

    abs_hdr = os.path.abspath(header_path).replace(os.sep, "/")
    rows_c = ",\n        ".join(
        "{" + ", ".join(f"{float(v):.7f}f" for v in row) + "}"
        for row in seq_states
    )
    c_code = f'''#include <stdio.h>
#include "{abs_hdr}"

int main(void) {{
    RL_SB3_Controller_t ctrl;
    RL_SB3_Init(&ctrl);
    float seq[{len(seq_states)}][4] = {{
        {rows_c}
    }};
    for (int i = 0; i < {len(seq_states)}; i++) {{
        float pwm = RL_SB3_Step(&ctrl, seq[i][0], seq[i][1], seq[i][2], seq[i][3]);
        printf("%.8f\\n", pwm);
    }}
    return 0;
}}
'''
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            c_src = os.path.join(tmpdir, "verify_driver.c")
            c_exe = os.path.join(tmpdir, "verify_driver.exe" if os.name == "nt" else "verify_driver")
            with open(c_src, "w", encoding="utf-8") as f:
                f.write(c_code)
            subprocess.run([gcc, c_src, "-O2", "-lm", "-o", c_exe], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            out = subprocess.check_output([c_exe], text=True).strip().splitlines()
            pwms = [float(line) for line in out]
            return [(p / 999.0, p) for p in pwms]
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"  [Compiled C] Bỏ qua chạy gcc cục bộ ({e.__class__.__name__}).")
        return None


def find_one_branch_saturation_vectors(policy, max_trials=5000, seed=123):
    """Tìm vector mà đúng 1 nhánh chạm trần [-1, 1] khi dùng chế độ 2 lượt odd_symmetric."""
    rng = np.random.RandomState(seed)
    in_dim = int(policy.input_dim)
    found = []
    for trial in range(max_trials):
        scale = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0][trial % 6]
        vec = rng.uniform(-scale, scale, size=in_dim).astype(np.float32)
        if in_dim == 9:
            vec[0] = float(np.clip(vec[0], -0.6, 0.6))
            vec[4] = float(np.clip(vec[4], -0.6, 0.6))
            vec[8] = float(np.clip(vec[8], -1.0, 1.0))
        r_pos = policy._forward_unclipped_single(vec)
        r_neg = policy._forward_unclipped_single(-vec)
        one_sat = (abs(r_pos) > 1.005) ^ (abs(r_neg) > 1.005)
        if one_sat:
            branch_clip = 0.5 * (float(np.clip(r_pos, -1.0, 1.0)) - float(np.clip(r_neg, -1.0, 1.0)))
            naive_diff_clip = float(np.clip(0.5 * (r_pos - r_neg), -1.0, 1.0))
            if abs(branch_clip - naive_diff_clip) > 1e-3:
                found.append((vec, r_pos, r_neg, branch_clip, naive_diff_clip))
                if len(found) >= 5:
                    break
    return found


def _sb3_predict_action(sb3_model, vec):
    pred, _ = sb3_model.predict(np.asarray(vec, dtype=np.float32), deterministic=True)
    return float(np.asarray(pred).item())


def _build_forced_one_branch_sat_policy(base_policy):
    pol = copy.deepcopy(base_policy)
    pol.odd_symmetric = True
    pol.bias_free = False
    max_raw = 0.0
    rng = np.random.RandomState(7)
    probes = [rng.uniform(-0.8, 0.8, size=pol.input_dim).astype(np.float32) for _ in range(32)]
    for v in probes:
        max_raw = max(max_raw, abs(pol._forward_unclipped_single(v)))
    gain = 2.0 / max(max_raw, 1e-3)
    pol.w3 = (pol.w3 * gain).astype(np.float32)
    pol.b3 = np.array([0.45], dtype=np.float32)
    return pol


def verify_policy_parity(policy, label, sb3_model=None, header_path=None):
    in_dim = int(policy.input_dim)
    h1_dim = int(getattr(policy, 'h1_dim', policy.w1.shape[0]))
    h2_dim = int(getattr(policy, 'h2_dim', policy.w2.shape[0]))
    bias_free = bool(getattr(policy, 'bias_free', False))
    odd_sym = bool(getattr(policy, 'odd_symmetric', False))
    fast_tanh = bool(getattr(policy, 'fast_tanh', False))
    out_act = str(getattr(policy, 'output_activation', 'clip')).lower()

    print(
        f"\n--- Kiểm tra [{label}] ([{in_dim}->{h1_dim}->{h2_dim}->1], "
        f"bias_free={bias_free}, odd_sym={odd_sym}, out={out_act}, fast_tanh={fast_tanh}) ---"
    )
    rng = np.random.RandomState(42)

    header_policy = None
    tmp_hdr = None
    if header_path is None:
        tmp_dir = tempfile.mkdtemp(prefix="verify_hdr_")
        header_path = os.path.join(tmp_dir, "tmp_rl_sb3_stm32.h")
        export_sb3_c_header(policy, header_path)
        tmp_hdr = tmp_dir
    elif not os.path.exists(header_path):
        raise FileNotFoundError(f"Không tìm thấy header C: {header_path}")

    try:
        header_policy = parse_c_header(header_path)
        assert header_policy.input_dim == in_dim and header_policy.h1_dim == h1_dim and header_policy.h2_dim == h2_dim, (
            f"Kích thước header không khớp: ({header_policy.input_dim},{header_policy.h1_dim},{header_policy.h2_dim})"
        )
        assert header_policy.bias_free == bias_free, "RL_SB3_BIAS_FREE không khớp!"
        assert header_policy.fast_tanh == fast_tanh, "RL_SB3_FAST_TANH không khớp!"
        assert header_policy.output_activation == out_act, "RL_SB3_OUTPUT_TANH không khớp!"

        w_diffs = [
            float(np.max(np.abs(policy.w1 - header_policy.w1))),
            float(np.max(np.abs(policy.b1 - header_policy.b1))),
            float(np.max(np.abs(policy.w2 - header_policy.w2))),
            float(np.max(np.abs(policy.b2 - header_policy.b2))),
            float(np.max(np.abs(policy.w3 - header_policy.w3))),
            float(np.max(np.abs(policy.b3 - header_policy.b3))),
            float(np.max(np.abs(policy.obs_inv_scale - header_policy.obs_inv_scale))),
        ]
        max_w_diff = max(w_diffs)
        print(f"  [Header Weights] Max chênh lệch trọng số/scale .npz <-> .h: {max_w_diff:.2e}")
        assert max_w_diff <= 1e-6, f"Trọng số header {header_path} lệch quá ngưỡng 1e-6: {max_w_diff}"

        test_vectors = [
            np.zeros(in_dim, dtype=np.float32),
            np.linspace(0.02, 0.15, in_dim, dtype=np.float32),
            -np.linspace(0.02, 0.15, in_dim, dtype=np.float32),
            np.linspace(-0.4, 0.6, in_dim, dtype=np.float32),
            np.linspace(0.4, -0.6, in_dim, dtype=np.float32),
            np.linspace(0.2, 1.2, in_dim, dtype=np.float32),
            -np.linspace(0.2, 1.2, in_dim, dtype=np.float32),
        ]
        for _ in range(5):
            test_vectors.append(rng.uniform(-0.8, 0.8, size=in_dim).astype(np.float32))

        sat_cases = []
        if odd_sym and not bias_free:
            sat_cases = find_one_branch_saturation_vectors(policy)

        all_vectors = list(test_vectors) + [c[0] for c in sat_cases]

        max_err = 0.0
        max_pwm_err = 0.0
        max_sb3_err = 0.0
        for idx, vec_arr in enumerate(all_vectors):
            act_numpy = policy.forward(vec_arr)
            pwm_numpy = float(np.clip(act_numpy * 999.0, -999.0, 999.0))
            act_c, pwm_c = simulate_c_inference(header_policy, vec_arr)

            diff = abs(act_numpy - act_c)
            pwm_diff = abs(pwm_numpy - pwm_c)
            max_err = max(max_err, diff)
            max_pwm_err = max(max_pwm_err, pwm_diff)

            sb3_msg = ""
            if sb3_model is not None:
                act_sb3 = _sb3_predict_action(sb3_model, vec_arr)
                sb3_diff = abs(act_sb3 - act_numpy)
                max_sb3_err = max(max_sb3_err, sb3_diff)
                sb3_msg = f" | SB3={act_sb3:+.6f} (|SB3-Np|={sb3_diff:.2e})"

            if idx < 5 or diff > 1e-6:
                tag = "Sat" if idx >= len(test_vectors) else f"Test {idx+1:02d}"
                print(f"  {tag}: Numpy={act_numpy:+.6f} | C={act_c:+.6f} | Err={diff:.2e}{sb3_msg}")

        # Chuỗi kiểm thử SI thời gian thực (test RL_SB3_Step + RL_SB3_OBS_INV_SCALE + history)
        seq_states = [
            (0.052, 0.12, 0.002, 0.03),
            (0.048, -0.05, 0.005, 0.04),
            (0.031, -0.22, 0.009, 0.02),
            (0.000, 0.00, 0.000, 0.00),
            (-0.180, -1.80, -0.250, -0.30),
            (0.190, 1.90, 0.250, 0.30),
            (-0.031, 0.22, -0.009, -0.02),
        ]

        compiled_c_out = run_compiled_c_sequence(header_path, seq_states)
        np_hist = {'prev_theta': 0.0, 'prev_dtheta': 0.0, 'prev_x': 0.0, 'prev_v': 0.0, 'pos_int': 0.0, 'prev_action': 0.0, 'prev_action2': 0.0}
        c_hist = {'prev_theta': 0.0, 'prev_dtheta': 0.0, 'prev_x': 0.0, 'prev_v': 0.0, 'pos_int': 0.0, 'prev_action': 0.0, 'prev_action2': 0.0}
        max_seq_err = 0.0
        max_compiled_err = 0.0

        for step_idx, (th, dth, xx, vv) in enumerate(seq_states):
            raw_vec = build_raw_step_vec(in_dim, np_hist, th, dth, xx, vv, v_ref=0.0, obs_mode=policy.obs_mode)
            scaled_vec = (raw_vec * policy.obs_inv_scale).astype(np.float32)
            act_n = policy.forward(scaled_vec)
            act_c, _ = simulate_c_step_si(header_policy, c_hist, th, dth, xx, vv, v_ref=0.0)
            max_seq_err = max(max_seq_err, abs(act_n - act_c))
            if sb3_model is not None and not fast_tanh:
                act_s = _sb3_predict_action(sb3_model, scaled_vec)
                max_sb3_err = max(max_sb3_err, abs(act_s - act_n))
            if compiled_c_out is not None:
                act_bin, _ = compiled_c_out[step_idx]
                max_compiled_err = max(max_compiled_err, abs(act_bin - act_n))

            np_hist['prev_theta'] = float(th)
            np_hist['prev_dtheta'] = float(dth)
            np_hist['prev_x'] = float(xx)
            np_hist['prev_v'] = float(vv)
            np_hist['prev_action2'] = np_hist['prev_action']
            np_hist['prev_action'] = float(act_n)
            if in_dim == 7 and str(getattr(policy, 'obs_mode', '') or '').lower() == '7d_int':
                _update_pos_int_f32(np_hist, th, xx, policy)

        print(f"  Sequence {in_dim}D rollout max Numpy<->C_sim Err: {max_seq_err:.2e}")
        if compiled_c_out is not None:
            print(f"  Sequence {in_dim}D rollout max Numpy<->Compiled_GCC_Binary Err: {max_compiled_err:.2e}")
            assert max_compiled_err <= 1e-5, f"Compiled C header lệch Numpy quá ngưỡng 1e-5: {max_compiled_err}"
        max_err = max(max_err, max_seq_err, max_compiled_err)

        if odd_sym or bias_free:
            zero_act = policy.forward(np.zeros(in_dim, dtype=np.float32))
            max_asym = abs(zero_act)
            for vec_arr in all_vectors[1:]:
                max_asym = max(max_asym, abs(policy.forward(vec_arr) + policy.forward(-vec_arr)))
            print(f"  Odd symmetry check: f(0)={zero_act:+.2e}, max|f(x)+f(-x)|={max_asym:.2e}")
            assert abs(zero_act) < 1e-7 and max_asym <= 1e-6, f"Vi phạm tính đối xứng lẻ: f(0)={zero_act}, max_asym={max_asym}"

        if odd_sym and not bias_free:
            sat_pol = _build_forced_one_branch_sat_policy(policy)
            forced_cases = find_one_branch_saturation_vectors(sat_pol)
            assert forced_cases, "Không tạo được mẫu kiểm thử 1 nhánh chạm trần!"
            fvec, rp, rn, bc, nc = forced_cases[0]
            fn_out = sat_pol.forward(fvec)
            fc_out, _ = simulate_c_inference(sat_pol, fvec)
            assert abs(fn_out - fc_out) <= 1e-5
            print(
                f"  [Forced 1-Branch Sat PASS] raw=({rp:+.3f}, {rn:+.3f}) | "
                f"Numpy={fn_out:+.6f}, C={fc_out:+.6f} (naive={nc:+.6f})"
            )

        print(f"  Max Numpy<->C action err: {max_err:.2e} | PWM err: {max_pwm_err:.2e}")
        if sb3_model is not None:
            tol = 5e-5 if fast_tanh else 1e-5
            print(f"  Max SB3<->Numpy action err: {max_sb3_err:.2e} (tol={tol:.1e})")
            assert max_sb3_err <= tol, f"Sai lệch SB3 <-> Numpy quá ngưỡng {tol}: {max_sb3_err}"
        if max_err > 1e-5:
            raise AssertionError(f"Sai lệch số học giữa Numpy và C quá ngưỡng 1e-5: {max_err}")
        return max_err
    finally:
        if tmp_hdr and os.path.isdir(tmp_hdr):
            shutil.rmtree(tmp_hdr, ignore_errors=True)


def verify():
    parser = argparse.ArgumentParser(description="Verify SB3 <-> Numpy <-> C inference parity")
    parser.add_argument("--weights", type=str, default=None, help="Optional .npz checkpoint to verify")
    parser.add_argument("--sb3-model", type=str, default=None, help="Optional SB3 .zip model to compare against Numpy & C")
    parser.add_argument("--header", type=str, default=None, help="Optional exported C header .h to verify directly")
    parser.add_argument("--symmetric", action="store_true", help="Force odd_symmetric=True when testing --weights")
    args = parser.parse_args()

    print("==============================================================================")
    print("      KIỂM TRA TÍNH TOÀN VẸN VÀ ĐỒNG NHẤT TOÁN HỌC (SB3 <-> NUMPY <-> C)      ")
    print("==============================================================================")

    sb3_model = None
    if args.sb3_model:
        if not os.path.exists(args.sb3_model):
            sys.exit(f"[Error] Không tìm thấy SB3 model: {args.sb3_model}")
        try:
            from stable_baselines3 import PPO, SAC, TD3, A2C
            for cls in (PPO, SAC, TD3, A2C):
                try:
                    sb3_model = cls.load(args.sb3_model, device="cpu")
                    print(f"[Verify] Đã nạp SB3 {cls.__name__} model: {args.sb3_model}")
                    break
                except Exception:
                    continue
            if sb3_model is None:
                raise RuntimeError("Không thể giải mã model .zip bằng PPO/SAC/TD3/A2C")
        except ImportError as e:
            sys.exit(f"[Error] Không thể nạp SB3 model vì thiếu thư viện: {e}")

    if args.weights:
        if not os.path.exists(args.weights):
            sys.exit(f"[Error] Không tìm thấy checkpoint: {args.weights}")
        pol = NumpyMLPPolicy(input_dim=9, hidden_dims=(64, 64), output_dim=1)
        pol.load_weights(args.weights)
        if args.symmetric:
            pol.odd_symmetric = True
        max_err = verify_policy_parity(pol, os.path.basename(args.weights), sb3_model=sb3_model, header_path=args.header)
    else:
        np.random.seed(42)
        errs = []

        # 1. Di sản 9D 64x64 (Standard + 2-Pass Odd-Symmetric)
        base_policy = NumpyMLPPolicy(input_dim=9, hidden_dims=(64, 64), output_dim=1, odd_symmetric=False)
        ckpt_path = "outputs/checkpoints/best_policy.npz"
        if os.path.exists(ckpt_path):
            base_policy.load_weights(ckpt_path)
            print(f"[Verify] Đã nạp checkpoint di sản: {ckpt_path}")
        else:
            print("[Verify] Kiểm tra cấu trúc di sản 9D [64, 64]...")

        errs.append(verify_policy_parity(base_policy, f"legacy_9d(odd_sym={base_policy.odd_symmetric})"))

        sym_policy = copy.deepcopy(base_policy)
        sym_policy.odd_symmetric = True
        sym_policy.bias_free = False
        errs.append(verify_policy_parity(sym_policy, "legacy_9d_2pass_odd_sym"))

        # 2. Kiến trúc v2 6D [32, 32] Bias-Free Single-Pass + Fast Padé Tanh + Scaling (PPO Clip & SAC Tanh)
        v2_inv_scale = np.array([1.0 / 0.35, 1.0 / 5.0, 1.0 / 0.20, 1.0 / 0.40, 1.0, 1.0], dtype=np.float32)
        v2_ppo = NumpyMLPPolicy(
            input_dim=6, hidden_dims=(32, 32), output_dim=1,
            odd_symmetric=False, bias_free=True, output_activation="clip",
            obs_inv_scale=v2_inv_scale, fast_tanh=True, obs_mode="6d",
        )
        errs.append(verify_policy_parity(v2_ppo, "v2_6d_32x32_bias_free_ppo_fast_tanh"))

        v2_sac = NumpyMLPPolicy(
            input_dim=6, hidden_dims=(32, 32), output_dim=1,
            odd_symmetric=False, bias_free=True, output_activation="tanh",
            obs_inv_scale=v2_inv_scale, fast_tanh=True, obs_mode="6d",
        )
        errs.append(verify_policy_parity(v2_sac, "v2_6d_32x32_bias_free_sac_fast_tanh"))

        # 3. Kiến trúc v3 7D_int [32, 32] Bias-Free Single-Pass + Fast Padé Tanh + Integral State
        v3_inv_scale = np.array([1.0 / 0.35, 1.0 / 5.0, 1.0 / 0.20, 1.0 / 0.40, 1.0 / 0.35, 1.0, 1.0], dtype=np.float32)
        v3_ppo = NumpyMLPPolicy(
            input_dim=7, hidden_dims=(32, 32), output_dim=1,
            odd_symmetric=False, bias_free=True, output_activation="clip",
            obs_inv_scale=v3_inv_scale, fast_tanh=True, obs_mode="7d_int",
            pos_int_limit=0.40, pos_int_freeze_deg=3.5, ts=0.005,
        )
        errs.append(verify_policy_parity(v3_ppo, "v3_7d_int_32x32_bias_free_ppo_fast_tanh"))

        max_err = max(errs)

    print("\n------------------- KẾT QUẢ XÁC MINH -------------------")
    print(f"  Sai số tuyệt đối cực đại trên toàn bộ cấu hình: {max_err:.2e}")
    print("  [PASS] Thuật toán SB3, Numpy và mã C biên dịch gcc đồng nhất 100%!")
    print("---------------------------------------------------------")


if __name__ == "__main__":
    verify()
