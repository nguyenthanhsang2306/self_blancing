import math
import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    HAS_GYMNASIUM = True
except ImportError:
    HAS_GYMNASIUM = False
    class gym:
        class Env:
            pass
    class spaces:
        class Box:
            def __init__(self, low, high, shape=None, dtype=np.float32):
                self.low = np.array(low, dtype=dtype)
                self.high = np.array(high, dtype=dtype)
                self.shape = shape if shape is not None else self.low.shape
                self.dtype = dtype
        class Discrete:
            def __init__(self, n):
                self.n = n


class SelfBalancingGymEnv(gym.Env):
    """
    Môi trường Gymnasium mô phỏng xe 2 bánh tự cân bằng đồng bộ phần cứng STM32L476RG:
      - Tích phân phi tuyến Runge-Kutta 2 (Midpoint) tại 200 Hz (Ts = 5 ms).
      - Hỗ trợ các không gian quan sát: "9d" (di sản), "4d", "6d" (chống nhiễu vi phân 15 Hz), "7d_vel".
      - Hỗ trợ chuẩn hóa đầu vào cố định `obs_scale` để đồng nhất PyTorch <-> NumPy <-> C.
      - Mô phỏng đầy đủ đặc tính GA12-N20 @ 6.0V: vùng chết Stribeck bất đối xứng (step hoặc mượt),
        `deadband_ramp` cấu hình được (mặc định 15 cho di sản, 80 cho phần cứng 09:29),
        back-EMF, phản lực mô-men 2 bánh (`use_wheel_reaction_torque`), trễ điện cơ motor bậc 1 (`motor_tau_s`),
        độ rơ hộp số (`gear_backlash_deg`), bù feedforward back-EMF (`emf_ff_pwm_per_mps`),
        lọc gyro (`gyro_lpf_alpha`) và trễ hành động ngẫu nhiên (`latency_steps_range`).
      - Hỗ trợ hàm thưởng `"legacy"` (giữ nguyên mốc cũ) và `"smooth"` (triệt tiêu dao động 15 Hz).
    """
    metadata = {"render_modes": ["human"], "render_fps": 200}

    def __init__(self, config=None, env_rank=0, seed=None):
        super().__init__()

        if config is None:
            config = {}

        self.cfg = config
        self.env_rank = env_rank
        init_seed = seed if seed is not None else (42 + env_rank * 1009)
        self.rng = np.random.RandomState(init_seed)

        p = config.get('robot_physics', {})
        self.M_nom = float(p.get('M', 0.360))
        self.m = float(p.get('m', 0.030))
        self.l_nom = float(p.get('l', 0.031))
        self.l = self.l_nom
        self.r = float(p.get('r', 0.022))
        self.J_nom = float(p.get('J', 0.00072))
        self.b_nom = float(p.get('b', 0.050))
        self.Km = float(p.get('Km', 0.28))
        self.V_bat_nom = float(p.get('V_bat', 7.4))

        self.deadband_nom = float(p.get('deadband', 80.0))
        self.deadband = self.deadband_nom
        self.deadband_ramp = max(1, int(p.get('deadband_ramp', 15)))
        phys_db = float(p.get('physical_deadband', self.deadband))
        self.static_db_left_nom = float(p.get('static_deadband_left', phys_db))
        self.static_db_right_nom = float(p.get('static_deadband_right', phys_db))
        self.kinetic_db_left_nom = float(p.get('kinetic_deadband_left', phys_db))
        self.kinetic_db_right_nom = float(p.get('kinetic_deadband_right', phys_db))
        self.static_db_left = self.static_db_left_nom
        self.static_db_right = self.static_db_right_nom
        self.kinetic_db_left = self.kinetic_db_left_nom
        self.kinetic_db_right = self.kinetic_db_right_nom
        self.stiction_vel_mps = float(p.get('stiction_vel_mps', 0.008))
        self.left_motor_gain = float(p.get('left_motor_gain', 1.0))
        self.right_motor_gain = float(p.get('right_motor_gain', 1.0))

        self.back_emf_nom = float(p.get('back_emf_v_per_mps', 0.0))
        self.back_emf_v_per_mps = self.back_emf_nom
        self.use_wheel_reaction_torque = bool(p.get('use_wheel_reaction_torque', False))
        self.smooth_stribeck = bool(p.get('smooth_stribeck', False))
        self.emf_ff_pwm_per_mps = float(p.get('emf_ff_pwm_per_mps', 0.0))
        self.emf_ff_max_pwm = float(p.get('emf_ff_max_pwm', 580.0))
        self.emf_ff_alpha = float(p.get('emf_ff_alpha', 0.18))
        self.motor_tau_nom = float(p.get('motor_tau_s', 0.0))
        self.motor_tau_s = self.motor_tau_nom
        self.gear_backlash_deg = float(p.get('gear_backlash_deg', 0.0))
        self.half_backlash_m = 0.5 * self.r * math.radians(max(0.0, self.gear_backlash_deg))
        self.action_lpf_alpha_nom = float(p.get('action_lpf_alpha', 0.60))
        self.action_lpf_alpha = self.action_lpf_alpha_nom
        self.gyro_lpf_alpha = float(p.get('gyro_lpf_alpha', 1.0))

        self.Ts = float(p.get('Ts', 0.005))
        self.max_pwm = float(p.get('max_pwm', 999.0))
        self.ppo_boost = float(p.get('ppo_boost', 1.30))
        self.base_latency_steps = max(1, int(p.get('latency_steps', 1)))
        self.g = 9.81

        # Cấu hình Encoder & Bộ lọc vận tốc
        self.enc_cpr = float(p.get('enc_cpr', 1400.0))
        self.tick_m = (2.0 * math.pi * self.r) / self.enc_cpr
        self.pos_loop_divider = max(1, int(p.get('pos_loop_divider', 4)))
        self.vel_filter_n = float(p.get('vel_filter_n', 10.0))
        self.dt_p = self.Ts * self.pos_loop_divider
        self.alpha_vel = self.dt_p / (self.dt_p + 1.0 / self.vel_filter_n)

        env_cfg = config.get('gym_env', {})
        self.obs_mode = str(env_cfg.get('obs_mode', '9d')).lower()
        self.pos_int_limit = float(env_cfg.get('pos_int_limit_ms', 0.40))
        self.pos_int_freeze_rad = math.radians(float(env_cfg.get('pos_int_freeze_deg', 3.5)))
        self.action_mode = env_cfg.get('action_mode', 'continuous')
        self.discrete_levels = np.array(
            env_cfg.get('discrete_actions', [-1.0, -0.3, -0.1, 0.0, 0.1, 0.3, 1.0]),
            dtype=np.float32,
        )
        self.max_steps = int(env_cfg.get('max_episode_steps', 1000))
        self.fall_angle = math.radians(float(env_cfg.get('fall_angle_deg', 15.0)))
        self.pos_limit = float(env_cfg.get('position_limit_m', 1.0))
        self.target_x = float(env_cfg.get('target_position', 0.0))
        self.recenter_prob = float(env_cfg.get('recenter_init_prob', 0.30))
        self.init_theta_max_deg = float(env_cfg.get('init_theta_max_deg', 5.2))
        self.kick_prob = float(env_cfg.get('kick_prob', 0.40))
        self.kick_force_range = [float(v) for v in env_cfg.get('kick_force_range', [0.8, 2.2])]
        self.v_ref_range = [float(v) for v in env_cfg.get('v_ref_range', [0.0, 0.0])]

        # Domain Randomization
        dr = config.get('domain_randomization', {})
        self.dr_enabled = bool(dr.get('enabled', True))
        self.mass_range = dr.get('mass_range', [0.34, 0.38])
        self.slope_range_deg = dr.get('slope_range_deg', [0.0, 0.0])
        self.friction_range = dr.get('friction_range', [0.045, 0.065])
        self.vbat_range = dr.get('battery_voltage_range', [7.2, 8.4])
        self.imu_noise_std = math.radians(float(dr.get('imu_noise_std_deg', 0.02)))
        self.gyro_noise_std = math.radians(float(dr.get('gyro_noise_std_dps', 0.20)))
        self.latency_steps_range = dr.get('latency_steps_range', None)
        self.motor_tau_range = dr.get('motor_tau_range', None)
        self.back_emf_scale_range = dr.get('back_emf_scale_range', None)
        self.com_height_range = dr.get('com_height_range', None)
        self.inertia_scale_range = dr.get('inertia_scale_range', None)
        self.deadband_phys_scale_range = dr.get('deadband_phys_scale_range', None)
        self.zero_offset_range_deg = dr.get('zero_offset_range_deg', None)
        self.gyro_bias_range_dps = dr.get('gyro_bias_range_dps', None)
        self.firmware_deadband_range = dr.get('firmware_deadband_range', None)
        self.action_lpf_alpha_range = dr.get('action_lpf_alpha_range', None)

        # Hàm thưởng
        rw = config.get('reward_weights', {})
        self.reward_mode = str(rw.get('reward_mode', 'legacy')).lower()
        self.r_alive = float(rw.get('r_alive', 1.0))
        self.r_hold_bonus = float(rw.get('r_hold_bonus', 0.0))
        self.w_theta = float(rw.get('w_theta', 35.0))
        self.w_dtheta = float(rw.get('w_dtheta', 3.50))
        self.w_pos = float(rw.get('w_pos', 0.12))
        self.w_vel = float(rw.get('w_vel', 1.20))
        self.w_action = float(rw.get('w_action', 0.015))
        self.w_action_diff = float(rw.get('w_action_diff', 1.50))
        self.w_action_jerk = float(rw.get('w_action_jerk', 0.0))
        self.w_pwm_diff = float(rw.get('w_pwm_diff', 0.0))
        self.sigma_theta_rad = math.radians(max(0.2, float(rw.get('sigma_theta_deg', 4.0))))
        self.sigma_pos_m = max(0.01, float(rw.get('sigma_pos_m', 0.12)))
        self.fall_penalty = float(rw.get('fall_penalty', 100.0))

        self.near_origin_vel_max = float(rw.get('near_origin_vel_max', 0.0))
        self.near_origin_pos_m = float(rw.get('near_origin_pos_m', 0.05))
        self.near_origin_theta_rad = math.radians(float(rw.get('near_origin_theta_deg', 2.0)))
        self.near_origin_vel_mps = float(rw.get('near_origin_vel_mps', 0.03))

        # Observation Space & Fixed Scaling
        if self.obs_mode == '9d':
            raw_high = np.array([
                self.fall_angle * 1.5, 15.0, self.pos_limit * 1.5, 10.0,
                self.fall_angle * 1.5, 15.0, self.pos_limit * 1.5, 10.0,
                1.0,
            ], dtype=np.float32)
        elif self.obs_mode == '6d':
            raw_high = np.array([
                self.fall_angle * 1.5, 15.0, self.pos_limit * 1.5, 10.0, 1.0, 1.0,
            ], dtype=np.float32)
        elif self.obs_mode == '7d_vel':
            raw_high = np.array([
                self.fall_angle * 1.5, 15.0, self.pos_limit * 1.5, 10.0, 2.0, 1.0, 1.0,
            ], dtype=np.float32)
        elif self.obs_mode == '7d_int':
            raw_high = np.array([
                self.fall_angle * 1.5, 15.0, self.pos_limit * 1.5, 10.0,
                self.pos_int_limit * 1.5, 1.0, 1.0,
            ], dtype=np.float32)
        else:
            raw_high = np.array([
                self.fall_angle * 1.5, 15.0, self.pos_limit * 1.5, 10.0,
            ], dtype=np.float32)

        obs_dim = int(raw_high.shape[0])
        obs_scale_cfg = env_cfg.get('obs_scale', None)
        if obs_scale_cfg is not None:
            scale_arr = np.asarray(obs_scale_cfg, dtype=np.float32).flatten()
            if scale_arr.shape[0] != obs_dim:
                raise ValueError(
                    f"obs_scale có độ dài {scale_arr.shape[0]} không khớp obs_mode='{self.obs_mode}' ({obs_dim}D)"
                )
            if np.any(scale_arr <= 0.0):
                raise ValueError("Mọi phần tử trong obs_scale phải > 0.")
            self.obs_inv_scale = (1.0 / scale_arr).astype(np.float32)
        else:
            self.obs_inv_scale = np.ones(obs_dim, dtype=np.float32)

        scaled_high = (raw_high * self.obs_inv_scale).astype(np.float32)
        self.observation_space = spaces.Box(low=-scaled_high, high=scaled_high, dtype=np.float32)

        # Action Space
        if self.action_mode == 'discrete':
            self.action_space = spaces.Discrete(len(self.discrete_levels))
        else:
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        self.M = self.M_nom
        self.J = self.J_nom
        self.b = self.b_nom
        self.V_bat = self.V_bat_nom
        self.slope_rad = 0.0
        self.zero_offset_rad = 0.0
        self.gyro_bias_rad = 0.0
        self.M_tot = self.M + 1.5 * self.m

        self.state = np.zeros(4, dtype=np.float32)
        self.enc_x = 0.0
        self.enc_x_prev = 0.0
        self.enc_v = 0.0
        self.x_wheel_fast_prev = 0.0
        self.v_wheel_fast = 0.0
        self.pos_counter = 0

        self.u_prev = 0.0
        self.prev_action = 0.0
        self.prev_action2 = 0.0
        self.prev_firmware_pwm = 0.0
        self.motor_pwm_state = 0.0
        self.gyro_filt = 0.0
        self.backlash_pos = 0.0
        self.v_ref = 0.0
        self.pos_int = 0.0
        self.last_meas_theta = 0.0
        self.last_meas_x = 0.0
        self.step_count = 0
        self.total_env_steps = 0
        self.cur_latency_steps = self.base_latency_steps
        self.latency_buffer = [0.0] * self.cur_latency_steps
        self.prev_obs = np.zeros(4, dtype=np.float32)

    def _get_meas_state(self):
        """Đo góc nghiêng (IMU), vận tốc góc (Gyro LPF + bias) và vị trí/vận tốc (Encoder 20 ms)."""
        noise_th = self.rng.normal(0.0, self.imu_noise_std) if self.dr_enabled else 0.0
        noise_dth = self.rng.normal(0.0, self.gyro_noise_std) if self.dr_enabled else 0.0

        meas_theta = float(self.state[0]) + self.zero_offset_rad + noise_th
        raw_gyro = float(self.state[1]) + self.gyro_bias_rad + noise_dth
        if self.gyro_lpf_alpha < 0.9999:
            self.gyro_filt += self.gyro_lpf_alpha * (raw_gyro - self.gyro_filt)
            meas_dtheta = self.gyro_filt
        else:
            meas_dtheta = raw_gyro

        return np.array([meas_theta, meas_dtheta, self.enc_x, self.enc_v], dtype=np.float32)

    def _get_obs(self):
        meas_s = self._get_meas_state()
        self.last_meas_theta = float(meas_s[0])
        self.last_meas_x = float(meas_s[2])

        if self.obs_mode == '9d':
            raw_obs = np.array([
                meas_s[0], meas_s[1], meas_s[2], meas_s[3],
                self.prev_obs[0], self.prev_obs[1], self.prev_obs[2], self.prev_obs[3],
                self.prev_action,
            ], dtype=np.float32)
            self.prev_obs = meas_s.copy()
        elif self.obs_mode == '6d':
            raw_obs = np.array([
                meas_s[0], meas_s[1], meas_s[2], meas_s[3],
                self.prev_action, self.prev_action2,
            ], dtype=np.float32)
        elif self.obs_mode == '7d_vel':
            raw_obs = np.array([
                meas_s[0], meas_s[1], meas_s[2] - self.target_x, meas_s[3],
                self.v_ref, self.prev_action, self.prev_action2,
            ], dtype=np.float32)
        elif self.obs_mode == '7d_int':
            raw_obs = np.array([
                meas_s[0], meas_s[1], meas_s[2] - self.target_x, meas_s[3],
                self.pos_int, self.prev_action, self.prev_action2,
            ], dtype=np.float32)
        else:
            raw_obs = meas_s.astype(np.float32)

        return (raw_obs * self.obs_inv_scale).astype(np.float32)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.RandomState(seed)

        if options is None:
            options = {}

        fixed_phys = 'fixed_physics' in options
        if self.dr_enabled and not fixed_phys:
            self.M = float(self.rng.uniform(self.mass_range[0], self.mass_range[1]))
            if self.com_height_range is not None:
                self.l = float(self.rng.uniform(self.com_height_range[0], self.com_height_range[1]))
            else:
                self.l = self.l_nom
            inertia_scale = (
                float(self.rng.uniform(self.inertia_scale_range[0], self.inertia_scale_range[1]))
                if self.inertia_scale_range is not None
                else 1.0
            )
            self.J = self.J_nom * (self.M / self.M_nom) * inertia_scale
            self.b = float(self.rng.uniform(self.friction_range[0], self.friction_range[1]))
            self.V_bat = float(self.rng.uniform(self.vbat_range[0], self.vbat_range[1]))
            self.slope_rad = math.radians(float(self.rng.uniform(self.slope_range_deg[0], self.slope_range_deg[1])))
            self.back_emf_v_per_mps = self.back_emf_nom * (
                float(self.rng.uniform(self.back_emf_scale_range[0], self.back_emf_scale_range[1]))
                if self.back_emf_scale_range is not None
                else 1.0
            )
            self.motor_tau_s = (
                float(self.rng.uniform(self.motor_tau_range[0], self.motor_tau_range[1]))
                if self.motor_tau_range is not None
                else self.motor_tau_nom
            )
            db_scale = (
                float(self.rng.uniform(self.deadband_phys_scale_range[0], self.deadband_phys_scale_range[1]))
                if self.deadband_phys_scale_range is not None
                else 1.0
            )
            self.static_db_left = self.static_db_left_nom * db_scale
            self.static_db_right = self.static_db_right_nom * db_scale
            self.kinetic_db_left = self.kinetic_db_left_nom * db_scale
            self.kinetic_db_right = self.kinetic_db_right_nom * db_scale
            self.zero_offset_rad = (
                math.radians(float(self.rng.uniform(self.zero_offset_range_deg[0], self.zero_offset_range_deg[1])))
                if self.zero_offset_range_deg is not None
                else 0.0
            )
            self.gyro_bias_rad = (
                math.radians(float(self.rng.uniform(self.gyro_bias_range_dps[0], self.gyro_bias_range_dps[1])))
                if self.gyro_bias_range_dps is not None
                else 0.0
            )
            if self.latency_steps_range is not None:
                lo_lat = max(1, int(self.latency_steps_range[0]))
                hi_lat = max(lo_lat, int(self.latency_steps_range[1]))
                self.cur_latency_steps = int(self.rng.randint(lo_lat, hi_lat + 1))
            else:
                self.cur_latency_steps = self.base_latency_steps
            self.deadband = (
                float(self.rng.uniform(self.firmware_deadband_range[0], self.firmware_deadband_range[1]))
                if self.firmware_deadband_range is not None
                else self.deadband_nom
            )
            self.action_lpf_alpha = (
                float(self.rng.uniform(self.action_lpf_alpha_range[0], self.action_lpf_alpha_range[1]))
                if self.action_lpf_alpha_range is not None
                else self.action_lpf_alpha_nom
            )
        else:
            self.M = float(options.get('mass_kg', self.M_nom))
            self.l = float(options.get('com_height_m', self.l_nom))
            self.J = self.J_nom * (self.M / self.M_nom)
            self.b = self.b_nom
            self.V_bat = float(options.get('v_bat', self.V_bat_nom))
            self.slope_rad = math.radians(float(options.get('slope_deg', 0.0)))
            self.back_emf_v_per_mps = self.back_emf_nom
            self.motor_tau_s = float(options.get('motor_tau_s', self.motor_tau_nom))
            db_scale = float(options.get('deadband_phys_scale', 1.0))
            self.static_db_left = self.static_db_left_nom * db_scale
            self.static_db_right = self.static_db_right_nom * db_scale
            self.kinetic_db_left = self.kinetic_db_left_nom * db_scale
            self.kinetic_db_right = self.kinetic_db_right_nom * db_scale
            self.zero_offset_rad = math.radians(float(options.get('zero_offset_deg', 0.0)))
            self.gyro_bias_rad = 0.0
            self.cur_latency_steps = max(1, int(options.get('latency_steps', self.base_latency_steps)))
            self.deadband = float(options.get('deadband', self.deadband_nom))
            self.action_lpf_alpha = float(options.get('action_lpf_alpha', self.action_lpf_alpha_nom))

        self.M_tot = self.M + 1.5 * self.m

        if 'init_theta_deg' in options:
            init_theta = math.radians(float(options['init_theta_deg']))
        else:
            top_deg = max(1.0, self.init_theta_max_deg)
            mid_deg = min(3.0, top_deg)
            dice = self.rng.rand()
            if dice < 0.40:
                max_deg = top_deg
            elif dice < 0.75:
                max_deg = mid_deg
            else:
                max_deg = min(1.0, top_deg)
            init_theta = self.rng.uniform(-math.radians(max_deg), math.radians(max_deg))

        init_x = float(options.get('init_x', self.rng.uniform(-0.005, 0.005)))
        if self.recenter_prob > 0.0 and not options and self.rng.rand() < self.recenter_prob:
            init_theta = math.radians(self.rng.uniform(-1.0, 1.0))
            offset = self.rng.uniform(0.02, 0.10)
            init_x = float(self.rng.choice([-1.0, 1.0]) * offset)
        self.state = np.array([init_theta, 0.0, init_x, 0.0], dtype=np.float32)

        if 'v_ref' in options:
            self.v_ref = float(options['v_ref'])
        elif self.v_ref_range[0] != 0.0 or self.v_ref_range[1] != 0.0:
            self.v_ref = float(self.rng.uniform(self.v_ref_range[0], self.v_ref_range[1]))
        else:
            self.v_ref = 0.0

        self.enc_x = round(init_x / self.tick_m) * self.tick_m
        self.enc_x_prev = self.enc_x
        self.enc_v = 0.0
        self.x_wheel_fast_prev = self.enc_x
        self.v_wheel_fast = 0.0
        self.pos_counter = 0

        self.u_prev = 0.0
        self.prev_action = 0.0
        self.prev_action2 = 0.0
        self.prev_firmware_pwm = 0.0
        self.motor_pwm_state = 0.0
        self.gyro_filt = 0.0
        self.backlash_pos = 0.0
        self.pos_int = 0.0
        self.last_meas_theta = 0.0
        self.last_meas_x = 0.0
        self.step_count = 0
        self.latency_buffer = [0.0] * self.cur_latency_steps

        self.episode_kick_step = -1
        self.episode_kick_force = 0.0
        self.episode_kick_len = 0
        if self.dr_enabled and not fixed_phys and self.kick_prob > 0.0 and self.rng.rand() < self.kick_prob:
            lo_step = min(200, max(20, self.max_steps // 4))
            hi_step = max(lo_step + 1, min(700, int(self.max_steps * 0.7)))
            self.episode_kick_step = int(self.rng.randint(lo_step, hi_step))
            kick_dir = float(self.rng.choice([-1.0, 1.0]))
            self.episode_kick_force = kick_dir * float(self.rng.uniform(self.kick_force_range[0], self.kick_force_range[1]))
            self.episode_kick_len = int(self.rng.randint(10, 25))

        meas_s = self._get_meas_state()
        self.prev_obs = meas_s.copy()

        return self._get_obs(), {}

    def _wheel_effective(self, firmware_pwm, db_static, db_kinetic):
        """Tính xung hiệu dụng của một bánh theo vùng chết tĩnh (lúc đứng yên) và vùng chết lăn."""
        firm_mag = abs(firmware_pwm)
        v_abs = abs(float(self.state[3]))
        if self.smooth_stribeck:
            v_ratio = v_abs / max(self.stiction_vel_mps, 1e-4)
            db = db_kinetic + (db_static - db_kinetic) * math.exp(-(v_ratio * v_ratio))
        else:
            db = db_static if v_abs < self.stiction_vel_mps else db_kinetic
        if firm_mag < db:
            return 0.0
        denom = max(1.0, self.max_pwm - db)
        effective = math.copysign((firm_mag - db) * (self.max_pwm / denom), firmware_pwm)
        return float(np.clip(effective, -self.max_pwm, self.max_pwm))

    def _apply_deadband_and_motor(self, firmware_pwm):
        """Mô hình vùng chết Stribeck 2 bánh, lệch lực L/R, trễ bậc 1 và độ rơ hộp số."""
        eff_l = self._wheel_effective(firmware_pwm, self.static_db_left, self.kinetic_db_left) * self.left_motor_gain
        eff_r = self._wheel_effective(firmware_pwm, self.static_db_right, self.kinetic_db_right) * self.right_motor_gain
        raw_eff = float(np.clip(0.5 * (eff_l + eff_r), -self.max_pwm, self.max_pwm))

        if self.motor_tau_s > 0.0:
            alpha_m = self.Ts / (self.motor_tau_s + self.Ts)
            self.motor_pwm_state += alpha_m * (raw_eff - self.motor_pwm_state)
            lagged_eff = self.motor_pwm_state
        else:
            lagged_eff = raw_eff

        if self.half_backlash_m > 1e-8:
            if abs(lagged_eff) > 1.0:
                v_free = (self.V_bat / max(self.back_emf_v_per_mps, 1.0)) if self.back_emf_v_per_mps > 0.0 else 0.35
                slip_speed = math.copysign(v_free, lagged_eff) * (abs(lagged_eff) / self.max_pwm)
                next_pos = self.backlash_pos + slip_speed * self.Ts
                if next_pos >= self.half_backlash_m and lagged_eff > 0.0:
                    self.backlash_pos = self.half_backlash_m
                    return lagged_eff
                if next_pos <= -self.half_backlash_m and lagged_eff < 0.0:
                    self.backlash_pos = -self.half_backlash_m
                    return lagged_eff
                self.backlash_pos = float(np.clip(next_pos, -self.half_backlash_m, self.half_backlash_m))
                return lagged_eff * 0.25
            return 0.0

        return lagged_eff

    def _dynamics(self, s, effective_pwm, disturbance=0.0):
        theta, dtheta, x, v = s

        v_applied = self.V_bat * (effective_pwm / self.max_pwm)
        v_rel = (v - self.r * dtheta) if self.use_wheel_reaction_torque else v
        v_net = v_applied - self.back_emf_v_per_mps * v_rel
        F_motor = self.Km * v_net

        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        den = self.M_tot * (self.J + self.M * (self.l**2)) - (self.M * self.l * cos_t)**2
        if abs(den) < 1e-7:
            den = 1e-7

        g_slope_torque = self.M * self.g * self.l * math.sin(theta - self.slope_rad)
        f_slope_gravity = -self.M_tot * self.g * math.sin(self.slope_rad)

        f_coulomb = 0.02 * math.tanh(v * 20.0)
        F_net = F_motor + f_slope_gravity - self.b * v - f_coulomb + self.M * self.l * (dtheta**2) * sin_t
        reaction_torque = (-F_motor * self.r) if self.use_wheel_reaction_torque else 0.0
        tau = g_slope_torque + reaction_torque + disturbance * self.l * cos_t

        a = ((self.J + self.M * (self.l**2)) * F_net - (self.M * self.l * cos_t) * tau) / den
        ddtheta = (self.M_tot * tau - (self.M * self.l * cos_t) * F_net) / den

        return np.array([dtheta, ddtheta, v, a], dtype=np.float32)

    def step(self, action, disturbance=0.0):
        self.step_count += 1
        self.total_env_steps += 1

        if self.action_mode == 'discrete':
            act_idx = int(action)
            action_val = float(self.discrete_levels[act_idx])
        else:
            if isinstance(action, (np.ndarray, list)):
                action_val = float(action[0])
            else:
                action_val = float(action)
            action_val = float(np.clip(action_val, -1.0, 1.0))

        # === 1. TÍNH TOÁN PWM ĐỒNG BỘ VỚI FIRMWARE STM32 ===
        u_raw = action_val * self.max_pwm * self.ppo_boost
        if self.action_lpf_alpha < 0.9999:
            u_ppo = self.action_lpf_alpha * u_raw + (1.0 - self.action_lpf_alpha) * self.u_prev
        else:
            u_ppo = u_raw
        u_ppo = float(np.clip(u_ppo, -self.max_pwm, self.max_pwm))
        self.u_prev = u_ppo

        pwm_int = int(np.round(u_ppo))

        mag = abs(pwm_int)
        if mag <= 2:
            firmware_pwm = 0
        else:
            db = (int(self.deadband) * mag) // self.deadband_ramp if mag < self.deadband_ramp else int(self.deadband)
            firmware_pwm = int(math.copysign(min(int(self.max_pwm), mag + db), pwm_int))

        if self.emf_ff_pwm_per_mps > 0.0:
            x_w_now = round(float(self.state[2]) / self.tick_m) * self.tick_m
            raw_v_fast = (x_w_now - self.x_wheel_fast_prev) / self.Ts
            self.x_wheel_fast_prev = x_w_now
            self.v_wheel_fast += self.emf_ff_alpha * (raw_v_fast - self.v_wheel_fast)
            ff_pwm = int(np.clip(
                round(self.emf_ff_pwm_per_mps * self.v_wheel_fast),
                -self.emf_ff_max_pwm,
                self.emf_ff_max_pwm,
            ))
            firmware_pwm = int(np.clip(firmware_pwm + ff_pwm, -int(self.max_pwm), int(self.max_pwm)))

        self.latency_buffer.append(firmware_pwm)
        applied_firmware_pwm = self.latency_buffer.pop(0)
        effective_pwm = self._apply_deadband_and_motor(applied_firmware_pwm)

        # === 2. MÔ PHỎNG ĐỘNG LỰC HỌC TẠI 200 HZ (5 MS) ===
        applied_dist = disturbance
        if applied_dist == 0.0 and self.episode_kick_step > 0:
            if self.episode_kick_step <= self.step_count < (self.episode_kick_step + self.episode_kick_len):
                applied_dist = self.episode_kick_force

        k1 = self._dynamics(self.state, effective_pwm, applied_dist)
        state_mid = self.state + 0.5 * self.Ts * k1
        k2 = self._dynamics(state_mid, effective_pwm, applied_dist)
        self.state = self.state + self.Ts * k2

        theta, dtheta, x, v = self.state

        # === 3. VÒNG ENCODER CẬP NHẬT MỖI 20 MS (POS_LOOP_DIVIDER = 4) ===
        self.pos_counter += 1
        if self.pos_counter >= self.pos_loop_divider:
            self.pos_counter = 0
            self.enc_x = round(x / self.tick_m) * self.tick_m
            raw_v = (self.enc_x - self.enc_x_prev) / self.dt_p
            self.enc_x_prev = self.enc_x
            self.enc_v += self.alpha_vel * (raw_v - self.enc_v)

        is_fallen = abs(theta) > self.fall_angle
        is_out_of_bounds = abs(x) > self.pos_limit
        terminated = bool(is_fallen or is_out_of_bounds)
        truncated = bool(self.step_count >= self.max_steps)

        # === 4. HÀM THƯỞNG ===
        action_diff = action_val - self.prev_action
        action_jerk = action_val - 2.0 * self.prev_action + self.prev_action2
        pwm_diff = float(firmware_pwm - self.prev_firmware_pwm)
        pwm_diff_norm = pwm_diff / max(1.0, self.max_pwm)
        dx = x - self.target_x
        dv = v - self.v_ref

        if self.reward_mode == 'smooth':
            alive_reward = (
                self.r_alive
                * math.exp(-((theta / self.sigma_theta_rad) ** 2))
                * (0.7 + 0.3 * math.exp(-((dx / self.sigma_pos_m) ** 2)))
            )
        else:
            alive_reward = self.r_alive if abs(theta) < math.radians(6.0) else 0.0

        hold_bonus = (
            self.r_hold_bonus
            if (abs(theta) <= math.radians(0.5) and abs(dx) <= 0.02 and abs(v) <= 0.01)
            else 0.0
        )

        near_vel_penalty = 0.0
        if self.near_origin_vel_max > 0.0:
            pos_gate = math.exp(-((dx / max(self.near_origin_pos_m, 1e-6)) ** 2))
            theta_gate = math.exp(-((theta / max(self.near_origin_theta_rad, 1e-6)) ** 2))
            vel_factor = math.tanh(abs(v) / max(self.near_origin_vel_mps, 1e-6))
            near_vel_penalty = self.near_origin_vel_max * pos_gate * theta_gate * vel_factor

        reward = (
            alive_reward
            + hold_bonus
            - near_vel_penalty
            - self.w_theta * (theta ** 2)
            - self.w_dtheta * (dtheta ** 2)
            - self.w_pos * (dx ** 2)
            - self.w_vel * (dv ** 2)
            - self.w_action * (action_val ** 2)
            - self.w_action_diff * (action_diff ** 2)
            - self.w_action_jerk * (action_jerk ** 2)
            - self.w_pwm_diff * (pwm_diff_norm ** 2)
        )

        if terminated:
            reward -= self.fall_penalty

        self.prev_action2 = self.prev_action
        self.prev_action = action_val
        self.prev_firmware_pwm = float(firmware_pwm)

        if abs(self.last_meas_theta) <= self.pos_int_freeze_rad:
            self.pos_int = float(np.clip(
                self.pos_int + (self.last_meas_x - self.target_x) * self.Ts,
                -self.pos_int_limit,
                self.pos_int_limit,
            ))

        info = {
            "theta_deg": math.degrees(theta),
            "dtheta_dps": math.degrees(dtheta),
            "x_pos": x,
            "v_vel": v,
            "enc_x": self.enc_x,
            "enc_v": self.enc_v,
            "pos_int": self.pos_int,
            "u_ppo": u_ppo,
            "firmware_pwm": firmware_pwm,
            "applied_pwm": applied_firmware_pwm,
            "effective_pwm": effective_pwm,
            "pwm_diff": pwm_diff,
            "latency_steps": self.cur_latency_steps,
            "zero_offset_deg": math.degrees(self.zero_offset_rad),
            "step": self.step_count,
            "slope_deg": math.degrees(self.slope_rad),
            "mass_kg": self.M,
            "v_bat": self.V_bat,
            "deadband": self.deadband,
            "action_lpf_alpha": self.action_lpf_alpha,
        }

        return self._get_obs(), float(reward), terminated, truncated, info
