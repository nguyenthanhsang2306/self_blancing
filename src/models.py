import math
import numpy as np


def fast_tanh_np(x):
    """
    Xấp xỉ hữu tỉ Padé bậc 7 lẻ cho tanh(x) trên float32 (khớp bit-exact với C _rl_sb3_tanh):
      - Đảm bảo đối xứng lẻ tuyệt đối: fast_tanh(-x) == -fast_tanh(x)
      - Sai số cực đại < 5e-6 trên toàn trục thực.
    """
    arr = np.asarray(x, dtype=np.float32)
    x2 = arr * arr
    num = arr * (
        np.float32(135135.0)
        + x2 * (np.float32(17325.0) + x2 * (np.float32(378.0) + x2))
    )
    den = np.float32(135135.0) + x2 * (
        np.float32(62370.0) + x2 * (np.float32(3150.0) + np.float32(28.0) * x2)
    )
    y = num / den
    return np.where(np.abs(arr) >= np.float32(4.97), np.sign(arr), y).astype(np.float32)


class NumpyMLPPolicy:
    """
    Bộ suy luận mạng nơ-ron thuần Numpy (Zero-Dependency) tương thích với:
      - PPO / A2C (MlpPolicy, OddSymmetricActorCriticPolicy, BiasFreeOddActorCriticPolicy)
      - SAC / TD3 (Actor MLP -> Tanh)
    Hỗ trợ kích thước động (input_dim, [h1, h2]), chuẩn hóa đầu vào `obs_inv_scale`,
    mạng không bias đối xứng lẻ nội tại (`bias_free=True`, chạy 1 lượt duy nhất),
    chế độ 2 lượt (`odd_symmetric=True`), và `fast_tanh=True` (Padé bậc 7).
    """

    def __init__(
        self,
        input_dim=9,
        hidden_dims=(64, 64),
        output_dim=1,
        odd_symmetric=False,
        bias_free=False,
        output_activation="clip",
        obs_inv_scale=None,
        fast_tanh=False,
        obs_mode=None,
        pos_int_limit=0.40,
        pos_int_freeze_deg=3.5,
        ts=0.005,
    ):
        self.input_dim = int(input_dim)
        self.h1_dim = int(hidden_dims[0])
        self.h2_dim = int(hidden_dims[1])
        self.output_dim = int(output_dim)
        self.odd_symmetric = bool(odd_symmetric)
        self.bias_free = bool(bias_free)
        self.output_activation = str(output_activation).lower()
        self.fast_tanh = bool(fast_tanh)
        self.obs_mode = obs_mode
        self.pos_int_limit = float(pos_int_limit)
        self.pos_int_freeze_deg = float(pos_int_freeze_deg)
        self.ts = float(ts)

        if obs_inv_scale is not None:
            arr_s = np.asarray(obs_inv_scale, dtype=np.float32).flatten()
            if arr_s.shape[0] != self.input_dim:
                raise ValueError(f"obs_inv_scale dài {arr_s.shape[0]} != input_dim {self.input_dim}")
            self.obs_inv_scale = arr_s
        else:
            self.obs_inv_scale = np.ones(self.input_dim, dtype=np.float32)

        # Khởi tạo trọng số (Xavier)
        self.w1 = np.random.randn(self.h1_dim, self.input_dim).astype(np.float32) * np.sqrt(2.0 / (self.input_dim + self.h1_dim))
        self.b1 = np.zeros(self.h1_dim, dtype=np.float32)

        self.w2 = np.random.randn(self.h2_dim, self.h1_dim).astype(np.float32) * np.sqrt(2.0 / (self.h1_dim + self.h2_dim))
        self.b2 = np.zeros(self.h2_dim, dtype=np.float32)

        self.w3 = np.random.randn(self.output_dim, self.h2_dim).astype(np.float32) * np.sqrt(2.0 / (self.h2_dim + self.output_dim))
        self.b3 = np.zeros(self.output_dim, dtype=np.float32)

    def _act(self, z):
        return fast_tanh_np(z) if self.fast_tanh else np.tanh(z)

    def _forward_unclipped_single(self, x):
        x_arr = np.asarray(x, dtype=np.float32).flatten()
        if self.bias_free:
            h1 = self._act(np.dot(self.w1, x_arr))
            h2 = self._act(np.dot(self.w2, h1))
            out = np.dot(self.w3, h2)
        else:
            h1 = self._act(np.dot(self.w1, x_arr) + self.b1)
            h2 = self._act(np.dot(self.w2, h1) + self.b2)
            out = np.dot(self.w3, h2) + self.b3
        return float(out[0])

    def _forward_raw_single(self, x):
        raw = self._forward_unclipped_single(x)
        if self.output_activation == "tanh":
            return float(fast_tanh_np(np.float32(raw))) if self.fast_tanh else float(np.tanh(raw))
        return float(np.clip(raw, -1.0, 1.0))

    def forward(self, obs):
        """
        Suy luận hành động [-1.0, 1.0] từ vector quan sát (đã scale theo environment).
        """
        x = np.asarray(obs, dtype=np.float32).flatten()
        if self.odd_symmetric and not self.bias_free:
            return 0.5 * (self._forward_raw_single(x) - self._forward_raw_single(-x))
        return self._forward_raw_single(x)

    def compute_linearized_gains(self, max_pwm=999.0, ppo_boost=1.30, eps=1e-4):
        """
        Tuyến tính hóa mạng nơ-ron quanh obs = 0 bằng sai phân trung tâm để kiểm định
        độ lợi tương đương (Kp_deg, Kd_dps, Kx_cm, Kv_mps) trước khi nạp STM32.
        """
        zero = np.zeros(self.input_dim, dtype=np.float32)
        a0 = self.forward(zero)
        jac = np.zeros(self.input_dim, dtype=np.float32)
        for i in range(self.input_dim):
            d = np.zeros(self.input_dim, dtype=np.float32)
            d[i] = eps
            ap = self.forward(zero + d)
            am = self.forward(zero - d)
            jac[i] = (ap - am) / (2.0 * eps)

        scale_pwm = float(max_pwm) * float(ppo_boost)
        inv_s = self.obs_inv_scale if len(self.obs_inv_scale) == self.input_dim else np.ones(self.input_dim, dtype=np.float32)
        # Đạo hàm theo biến SI = (da/d_scaled) * (d_scaled/d_SI) = jac * inv_s
        grads_si = jac * inv_s * scale_pwm

        deg_to_rad = math.pi / 180.0
        kp_deg = float(grads_si[0] * deg_to_rad) if self.input_dim >= 1 else 0.0
        kd_dps = float(grads_si[1] * deg_to_rad) if self.input_dim >= 2 else 0.0
        kx_cm = float(grads_si[2] * 0.01) if self.input_dim >= 3 else 0.0
        kv_mps = float(grads_si[3]) if self.input_dim >= 4 else 0.0

        # Nếu là mạng 9D di sản: cộng thêm thành phần prev_theta (idx 4) và prev_dtheta (idx 5)
        kd_prev_dps = 0.0
        if self.input_dim == 9:
            kp_deg += float(grads_si[4] * deg_to_rad)
            kd_prev_dps = float(grads_si[5] * deg_to_rad)
            kx_cm += float(grads_si[6] * 0.01)
            kv_mps += float(grads_si[7])

        res = {
            "action_at_zero": float(a0),
            "pwm_at_zero": float(a0 * scale_pwm),
            "kp_pwm_per_deg": kp_deg,
            "kd_pwm_per_dps": kd_dps,
            "kd_prev_pwm_per_dps": kd_prev_dps,
            "kd_effective_dps": kd_dps + kd_prev_dps,
            "kx_pwm_per_cm": kx_cm,
            "kv_pwm_per_mps": kv_mps,
        }
        if str(self.obs_mode or "").lower() == "7d_int" and self.input_dim == 7:
            res["ki_x_pwm_per_cm_s"] = float(grads_si[4] * 0.01)
        return res

    def load_from_sb3(self, model, odd_symmetric=None):
        """Trích xuất trọng số Actor từ Stable-Baselines3 (PPO, A2C, SAC, TD3)."""
        try:
            pol = model.policy
            if hasattr(pol, "mlp_extractor") and hasattr(pol, "action_net"):
                policy_net = pol.mlp_extractor.policy_net
                action_net = pol.action_net
                lin_layers = [m for m in policy_net if hasattr(m, "weight")]
                if len(lin_layers) < 2:
                    raise ValueError(f"Actor policy_net có {len(lin_layers)} tầng Linear (< 2)")
                l1, l2, l3 = lin_layers[0], lin_layers[1], action_net
                self.output_activation = "clip"
            elif hasattr(pol, "actor") and hasattr(pol.actor, "latent_pi") and hasattr(pol.actor, "mu"):
                lin_layers = [m for m in pol.actor.latent_pi if hasattr(m, "weight")]
                if len(lin_layers) < 2:
                    raise ValueError(f"SAC actor.latent_pi có {len(lin_layers)} tầng Linear (< 2)")
                l1, l2, l3 = lin_layers[0], lin_layers[1], pol.actor.mu
                self.output_activation = "tanh"
            elif hasattr(pol, "actor") and hasattr(pol.actor, "mu"):
                lin_layers = [m for m in pol.actor.mu if hasattr(m, "weight")]
                if len(lin_layers) < 3:
                    raise ValueError(f"TD3 actor.mu có {len(lin_layers)} tầng Linear (< 3)")
                l1, l2, l3 = lin_layers[0], lin_layers[1], lin_layers[2]
                self.output_activation = "tanh"
            else:
                raise ValueError(f"Không nhận diện được cấu trúc policy SB3: {type(pol)}")

            w1 = l1.weight.detach().cpu().numpy().astype(np.float32).copy()
            b1 = l1.bias.detach().cpu().numpy().astype(np.float32).copy() if l1.bias is not None else np.zeros(w1.shape[0], dtype=np.float32)

            w2 = l2.weight.detach().cpu().numpy().astype(np.float32).copy()
            b2 = l2.bias.detach().cpu().numpy().astype(np.float32).copy() if l2.bias is not None else np.zeros(w2.shape[0], dtype=np.float32)

            w3 = l3.weight.detach().cpu().numpy().astype(np.float32).copy()
            b3 = l3.bias.detach().cpu().numpy().astype(np.float32).copy() if l3.bias is not None else np.zeros(w3.shape[0], dtype=np.float32)

            is_bias_free = (l1.bias is None) and (l2.bias is None) and (l3.bias is None)
            self.bias_free = bool(is_bias_free)

            for name, arr in [("w1", w1), ("b1", b1), ("w2", w2), ("b2", b2), ("w3", w3), ("b3", b3)]:
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"Trọng số {name} chứa giá trị NaN hoặc Inf!")

            if w2.shape[1] != w1.shape[0] or w3.shape[1] != w2.shape[0] or w3.shape[0] != 1:
                raise ValueError(f"Kích thước mạng không khớp: w1={w1.shape}, w2={w2.shape}, w3={w3.shape}")

            self.w1, self.b1 = w1, b1
            self.w2, self.b2 = w2, b2
            self.w3, self.b3 = w3, b3
            self.input_dim = int(w1.shape[1])
            self.h1_dim = int(w1.shape[0])
            self.h2_dim = int(w2.shape[0])
            if odd_symmetric is not None:
                self.odd_symmetric = bool(odd_symmetric)
            if self.obs_inv_scale is None or len(self.obs_inv_scale) != self.input_dim:
                self.obs_inv_scale = np.ones(self.input_dim, dtype=np.float32)

            print(
                f"[Model] Trích xuất thành công: [{self.input_dim} -> {self.h1_dim} -> {self.h2_dim} -> 1] | "
                f"out={self.output_activation}, bias_free={self.bias_free}, odd_sym={self.odd_symmetric}"
            )
            return True
        except Exception as e:
            print(f"[Error] Lỗi trích xuất SB3: {e}")
            return False

    def save_weights(self, path):
        np.savez(
            path,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
            w3=self.w3,
            b3=self.b3,
            input_dim=int(self.input_dim),
            h1_dim=int(self.h1_dim),
            h2_dim=int(self.h2_dim),
            odd_symmetric=np.bool_(self.odd_symmetric),
            bias_free=np.bool_(self.bias_free),
            output_activation=np.str_(self.output_activation),
            fast_tanh=np.bool_(self.fast_tanh),
            obs_inv_scale=np.asarray(self.obs_inv_scale, dtype=np.float32),
            obs_mode=np.str_(self.obs_mode if self.obs_mode is not None else ""),
            pos_int_limit=np.float32(self.pos_int_limit),
            pos_int_freeze_deg=np.float32(self.pos_int_freeze_deg),
            ts=np.float32(self.ts),
        )

    def load_weights(self, path):
        data = np.load(path, allow_pickle=True)
        if isinstance(data, np.lib.npyio.NpzFile):
            self.w1 = data['w1'].astype(np.float32)
            self.b1 = data['b1'].astype(np.float32)
            self.w2 = data['w2'].astype(np.float32)
            self.b2 = data['b2'].astype(np.float32)
            self.w3 = data['w3'].astype(np.float32)
            self.b3 = data['b3'].astype(np.float32)
            self.input_dim = int(data['input_dim']) if 'input_dim' in data else int(self.w1.shape[1])
            self.h1_dim = int(data['h1_dim']) if 'h1_dim' in data else int(self.w1.shape[0])
            self.h2_dim = int(data['h2_dim']) if 'h2_dim' in data else int(self.w2.shape[0])
            self.odd_symmetric = bool(data['odd_symmetric']) if 'odd_symmetric' in data else False
            self.bias_free = bool(data['bias_free']) if 'bias_free' in data else False
            self.output_activation = str(data['output_activation']) if 'output_activation' in data else "clip"
            self.fast_tanh = bool(data['fast_tanh']) if 'fast_tanh' in data else False
            if 'obs_inv_scale' in data:
                self.obs_inv_scale = np.asarray(data['obs_inv_scale'], dtype=np.float32).flatten()
            else:
                self.obs_inv_scale = np.ones(self.input_dim, dtype=np.float32)
            obs_m = str(data['obs_mode']) if 'obs_mode' in data else ""
            self.obs_mode = obs_m if obs_m else None
            self.pos_int_limit = float(data['pos_int_limit']) if 'pos_int_limit' in data else 0.40
            self.pos_int_freeze_deg = float(data['pos_int_freeze_deg']) if 'pos_int_freeze_deg' in data else 3.5
            self.ts = float(data['ts']) if 'ts' in data else 0.005
        else:
            d = data.item()
            self.w1 = d['w1'].astype(np.float32)
            self.b1 = d['b1'].astype(np.float32)
            self.w2 = d['w2'].astype(np.float32)
            self.b2 = d['b2'].astype(np.float32)
            self.w3 = d['w3'].astype(np.float32)
            self.b3 = d['b3'].astype(np.float32)
            self.input_dim = int(self.w1.shape[1])
            self.h1_dim = int(self.w1.shape[0])
            self.h2_dim = int(self.w2.shape[0])
            self.odd_symmetric = bool(d.get('odd_symmetric', False))
            self.bias_free = bool(d.get('bias_free', False))
            self.output_activation = str(d.get('output_activation', 'clip'))
            self.fast_tanh = bool(d.get('fast_tanh', False))
            self.obs_inv_scale = np.asarray(d.get('obs_inv_scale', np.ones(self.input_dim)), dtype=np.float32)
            self.obs_mode = d.get('obs_mode', None)
            self.pos_int_limit = float(d.get('pos_int_limit', 0.40))
            self.pos_int_freeze_deg = float(d.get('pos_int_freeze_deg', 3.5))
            self.ts = float(d.get('ts', 0.005))


class CascadePIDBaselinePolicy:
    """
    Bộ điều khiển Cascade PID tham chiếu chuẩn theo firmware STM32 thực tế
    (chốt thực nghiệm 09:29: PID 115/0/5.5 @ 200 Hz, PPID 10/1.0/24 @ 50 Hz, DEAD 125, RAMP 80)
    dùng để đối chứng công bằng với RL trên cùng môi trường mô phỏng.
    """

    def __init__(
        self,
        kp_angle=115.0,
        ki_angle=0.0,
        kd_angle=5.5,
        kp_pos=10.0,
        ki_pos=1.0,
        kd_pos=24.0,
        tref_limit_deg=8.0,
        pos_int_limit_deg=3.2,
        tref_lpf_alpha=0.35,
        pos_loop_divider=4,
        ts=0.005,
        max_pwm=999.0,
        ppo_boost=1.0,
        obs_inv_scale=None,
        use_com_state=False,
        com_height_m=0.0329,
        kp2_thresh_deg=0.0,
        kp2_mult=1.0,
        pos_int_freeze_deg=0.0,
    ):
        self.kp_angle = float(kp_angle)
        self.ki_angle = float(ki_angle)
        self.kd_angle = float(kd_angle)
        self.kp_pos = float(kp_pos)
        self.ki_pos = float(ki_pos)
        self.kd_pos = float(kd_pos)
        self.tref_limit_deg = float(tref_limit_deg)
        self.pos_int_limit_deg = float(pos_int_limit_deg)
        self.tref_lpf_alpha = float(tref_lpf_alpha)
        self.pos_loop_divider = max(1, int(pos_loop_divider))
        self.ts = float(ts)
        self.max_pwm = float(max_pwm)
        self.ppo_boost = max(1e-6, float(ppo_boost))
        self.obs_inv_scale = obs_inv_scale
        self.use_com_state = bool(use_com_state)
        self.com_height_m = float(com_height_m)
        self.kp2_thresh_deg = float(kp2_thresh_deg)
        self.kp2_mult = float(kp2_mult)
        self.pos_int_freeze_deg = float(pos_int_freeze_deg)
        self.reset()

    def reset(self):
        self.pos_counter = 0
        self.pos_integral = 0.0
        self.angle_integral = 0.0
        self.theta_ref = 0.0
        self.theta_ref_filt = 0.0

    def forward(self, obs):
        x_obs = np.asarray(obs, dtype=np.float32).flatten()
        if self.obs_inv_scale is not None and len(self.obs_inv_scale) >= 4:
            raw = x_obs[:4] / np.asarray(self.obs_inv_scale[:4], dtype=np.float32)
        else:
            raw = x_obs[:4]

        theta_rad = float(raw[0])
        dtheta_rad = float(raw[1])
        theta_deg = math.degrees(theta_rad)
        dtheta_dps = math.degrees(dtheta_rad)
        x_m = float(raw[2])
        v_mps = float(raw[3])
        if self.use_com_state:
            x_ctrl = x_m + self.com_height_m * math.sin(theta_rad)
            v_ctrl = v_mps + self.com_height_m * dtheta_rad * math.cos(theta_rad)
        else:
            x_ctrl = x_m
            v_ctrl = v_mps

        # Vòng ngoài 50 Hz giữ vị trí x = 0 (khối tâm nếu use_com_state=True)
        self.pos_counter += 1
        if self.pos_counter >= self.pos_loop_divider:
            self.pos_counter = 0
            dt_p = self.ts * self.pos_loop_divider
            if self.ki_pos > 1e-6:
                if self.pos_int_freeze_deg <= 0.0 or abs(theta_deg) <= self.pos_int_freeze_deg:
                    self.pos_integral += x_ctrl * dt_p
                    max_int = self.pos_int_limit_deg / self.ki_pos
                    self.pos_integral = float(np.clip(self.pos_integral, -max_int, max_int))
            else:
                self.pos_integral = 0.0
            tref = -(self.kp_pos * x_ctrl + self.ki_pos * self.pos_integral + self.kd_pos * v_ctrl)
            self.theta_ref = float(np.clip(tref, -self.tref_limit_deg, self.tref_limit_deg))

        self.theta_ref_filt += self.tref_lpf_alpha * (self.theta_ref - self.theta_ref_filt)

        # Vòng trong 200 Hz giữ góc nghiêng
        err_deg = theta_deg - self.theta_ref_filt
        p_term = self.kp_angle * err_deg
        if self.kp2_mult > 1.0 and abs(err_deg) > self.kp2_thresh_deg:
            p_term += self.kp_angle * (self.kp2_mult - 1.0) * math.copysign(
                abs(err_deg) - self.kp2_thresh_deg, err_deg
            )
        if self.ki_angle > 1e-6:
            self.angle_integral += err_deg * self.ts
            self.angle_integral = float(np.clip(self.angle_integral, -20.0, 20.0))
        pwm = p_term + self.ki_angle * self.angle_integral + self.kd_angle * dtheta_dps

        action = pwm / (self.max_pwm * self.ppo_boost)
        return float(np.clip(action, -1.0, 1.0))

    def compute_linearized_gains(self, max_pwm=999.0, ppo_boost=1.0, eps=1e-4):
        return {
            "action_at_zero": 0.0,
            "pwm_at_zero": 0.0,
            "kp_pwm_per_deg": self.kp_angle,
            "kd_pwm_per_dps": self.kd_angle,
            "kd_prev_pwm_per_dps": 0.0,
            "kd_effective_dps": self.kd_angle,
            "kx_pwm_per_cm": self.kp_angle * self.kp_pos * 0.01,
            "kv_pwm_per_mps": self.kp_angle * self.kd_pos,
        }


try:
    import torch as _torch
    from stable_baselines3.common.policies import ActorCriticPolicy as _SB3ActorCriticPolicy

    class OddSymmetricActorCriticPolicy(_SB3ActorCriticPolicy):
        """
        Actor đối xứng lẻ 2 lượt (tương thích ngược di sản):
            a(obs) = 0.5 * (clamp(raw(obs), -1, 1) - clamp(raw(-obs), -1, 1))
        """

        def _extract_pi_vf_features(self, obs):
            features = self.extract_features(obs)
            if isinstance(features, tuple):
                return features
            return features, features

        def _odd_sym_distribution(self, pi_features):
            raw_pos = _torch.clamp(self.action_net(self.mlp_extractor.forward_actor(pi_features)), -1.0, 1.0)
            raw_neg = _torch.clamp(self.action_net(self.mlp_extractor.forward_actor(-pi_features)), -1.0, 1.0)
            mean_actions = 0.5 * (raw_pos - raw_neg)
            return self.action_dist.proba_distribution(mean_actions, self.log_std)

        def forward(self, obs, deterministic=False):
            pi_features, vf_features = self._extract_pi_vf_features(obs)
            latent_vf = self.mlp_extractor.forward_critic(vf_features)
            values = self.value_net(latent_vf)
            distribution = self._odd_sym_distribution(pi_features)
            actions = distribution.get_actions(deterministic=deterministic)
            log_prob = distribution.log_prob(actions)
            actions = actions.reshape((-1, *self.action_space.shape))
            return actions, values, log_prob

        def get_distribution(self, obs):
            pi_features, _ = self._extract_pi_vf_features(obs)
            return self._odd_sym_distribution(pi_features)

        def evaluate_actions(self, obs, actions):
            pi_features, vf_features = self._extract_pi_vf_features(obs)
            latent_vf = self.mlp_extractor.forward_critic(vf_features)
            distribution = self._odd_sym_distribution(pi_features)
            log_prob = distribution.log_prob(actions)
            values = self.value_net(latent_vf)
            entropy = distribution.entropy()
            return values, log_prob, entropy

    class BiasFreeOddActorCriticPolicy(_SB3ActorCriticPolicy):
        """
        Actor đối xứng lẻ nội tại CHỈ 1 LƯỢT FORWARD cho PPO/A2C:
          - Tất cả tầng Linear của Actor (policy_net + action_net) dùng bias=False + kích hoạt Tanh.
          - Vì tanh(-z) = -tanh(z), chỉ cần 1 lượt forward đã bảo đảm tuyệt đối f(0)=0 và f(-x)=-f(x).
          - Critic (vf + value_net) vẫn giữ bias chuẩn để ước lượng V(s) chính xác.
        """

        def _build(self, lr_schedule) -> None:
            super()._build(lr_schedule)
            new_layers = []
            for layer in self.mlp_extractor.policy_net:
                if isinstance(layer, _torch.nn.Linear):
                    new_layers.append(_torch.nn.Linear(layer.in_features, layer.out_features, bias=False))
                else:
                    new_layers.append(layer)
            self.mlp_extractor.policy_net = _torch.nn.Sequential(*new_layers)
            self.action_net = _torch.nn.Linear(
                self.action_net.in_features, self.action_net.out_features, bias=False
            )
            if getattr(self, "ortho_init", True):
                self.mlp_extractor.policy_net.apply(lambda m: self.init_weights(m, gain=np.sqrt(2)))
                self.action_net.apply(lambda m: self.init_weights(m, gain=0.01))
            self.optimizer = self.optimizer_class(
                self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
            )

except ImportError:
    OddSymmetricActorCriticPolicy = None
    BiasFreeOddActorCriticPolicy = None

try:
    import torch as _torch
    from stable_baselines3.sac.policies import SACPolicy as _SB3SACPolicy

    class BiasFreeSACPolicy(_SB3SACPolicy):
        """
        Actor không bias cho SAC (Tanh -> Tanh -> mu -> Tanh):
        Đảm bảo deterministic policy đối xứng lẻ 100% chỉ với 1 lượt forward.
        """

        def make_actor(self, features_extractor=None):
            actor = super().make_actor(features_extractor)
            new_layers = []
            for layer in actor.latent_pi:
                if isinstance(layer, _torch.nn.Linear):
                    new_layers.append(_torch.nn.Linear(layer.in_features, layer.out_features, bias=False))
                else:
                    new_layers.append(layer)
            actor.latent_pi = _torch.nn.Sequential(*new_layers)
            actor.mu = _torch.nn.Linear(actor.mu.in_features, actor.mu.out_features, bias=False)
            return actor

except ImportError:
    BiasFreeSACPolicy = None
