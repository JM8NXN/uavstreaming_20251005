import math
import warnings
from statistics import NormalDist
from typing import Optional
import numpy as np
import gym
from gym import spaces 

from onpolicy.envs.uav.bitrate_tables import get_tile_bitrate_table

from .scheduler import apply_schedule
from .variant_spec import ALLOCATION_SHARE_ATTR, VariantSpec, normalize_share_attr


def _require_namespace_attrs(args, names, owner):
    missing = [name for name in names if not hasattr(args, name)]
    if missing:
        missing_csv = ", ".join(missing)
        raise AttributeError(
            f"{owner} requires the following args attributes to be set explicitly: {missing_csv}."
        )


class UAVStreamCoreEnv(gym.Env):
    def __init__(
        self,
        args,
        variant_spec: VariantSpec,
        **kwargs
    ):
        """
        Initialize the UAV Streaming Environment.
        """
        self.variant_spec = variant_spec
        _require_namespace_attrs(
            args,
            (
                "time_allocation_mode",
                "relay_mode",
                "tile_split_mode",
                "link_selection_mode",
                "num_agents",
                "episode_length",
                "movement_mode",
                "area_side",
                "carrier_frequency",
                "total_bandwidth",
                "uav_tx_psd_mw_per_mhz",
                "scenario_name",
                "bitrate_profile",
                "min_rate_margin",
                "weight_temp_jit",
                "weight_space_jit",
                "stall_penalty",
                "uav_speed_mps",
                "theta_H_deg",
                "phi_S_deg",
                "phi_N_deg",
            ),
            owner=self.__class__.__name__,
        )

        share_mode = variant_spec.share_mode
        fixed_alpha = 1.0 if share_mode == "equal" else -1.0 if share_mode == "maxmin" else None
        share_attr = normalize_share_attr(variant_spec.share_attr, warn=True)
        relay_enabled = variant_spec.relay_enabled
        encoding_mode = variant_spec.encoding_mode

        # Runtime override from CLI parameters.
        time_allocation_mode = args.time_allocation_mode
        if time_allocation_mode is not None:
            if time_allocation_mode == "equal":
                share_mode = "alpha_fixed"
                fixed_alpha = 1.0
            elif time_allocation_mode == "maxmin":
                share_mode = "alpha_fixed"
                fixed_alpha = -1.0
            elif time_allocation_mode == "dirichlet":
                share_mode = "equal"
                fixed_alpha = None
            else:
                raise ValueError(f"Unsupported time_allocation_mode: {time_allocation_mode}")
            share_attr = ALLOCATION_SHARE_ATTR

        relay_mode = args.relay_mode
        if relay_mode is not None:
            if relay_mode == "on":
                relay_enabled = True
            elif relay_mode == "off":
                relay_enabled = False
            else:
                raise ValueError(f"Unsupported relay_mode: {relay_mode}")

        tile_split_mode = args.tile_split_mode
        if tile_split_mode is not None:
            if tile_split_mode == "split":
                encoding_mode = "tile_split"
            elif tile_split_mode == "no_split":
                encoding_mode = "single_qp"
            else:
                raise ValueError(f"Unsupported tile_split_mode: {tile_split_mode}")

        obs_mode = variant_spec.obs_mode
        if not relay_enabled:
            # When relay is disabled, hide relay-candidate geometry from observations.
            obs_mode = "compact"

        self.share_mode = share_mode
        self.fixed_alpha = fixed_alpha
        self.relay_enabled = relay_enabled
        self.encoding_mode = encoding_mode
        self.obs_mode = obs_mode
        self.share_attr = normalize_share_attr(share_attr, warn=True)
        self.link_selection_mode = args.link_selection_mode
        self.debug = False
        self.eps = 1e-12
        self._deprecation_warnings_issued = set()

        self.n_uavs = args.num_agents
        self.episode_limit = args.episode_length
        self.movement_mode = args.movement_mode
        self.delta_t = 1.0
        self.resource_model = getattr(args, "resource_model", "ofdma_share_relaxed")
        if self.resource_model != "ofdma_share_relaxed":
            raise ValueError(
                f"Unsupported resource_model for UAV env: {self.resource_model}."
            )
        self.area_length = args.area_side
        self.area_width = args.area_side
        self.z_UAV_low = 90.0
        self.z_UAV_upper = 110.0
        self.uav_altitude_sweep = 100.0
        self.m_tiles = 18  # 動画の縦方向のタイル数
        self.n_tiles = 36  # 動画の横方向のタイル数
        self.n_all_tiles = self.m_tiles * self.n_tiles
        self.fov_m_tiles = 10
        self.fov_n_tiles = 10
        self.all_fov_tiles = self.fov_n_tiles * self.fov_m_tiles

        # Resource abstraction:
        # - OFDMA-based system model
        # - continuous share relaxation over the total bandwidth
        # - no explicit RB-level scheduling or frequency selectivity
        self.n_agent_subcarriers = 1
        self.n_subcarriers = self.n_agent_subcarriers * self.n_uavs  # サブキャリアの数

        # LOS/NLOS時のシャドウイング用パラメータ
        self.mean_eta_los = 1.6
        self.variance_eta_los = 3.0
        self.mean_eta_nlos = 23.0
        self.variance_eta_nlos = 8.0
        self.a_param= 12.08
        self.b_param= 0.11
        self.f_c = args.carrier_frequency  # Hz
        self.c_0 = 3.0e8    # m/s
        self.d_min = 10.0
        # self.total_bandwidth = 20.0e6
        self.thermal_noise_psd_w_per_hz = (1.38e-23) * 290

        # Noise figure for each link type [dB]
        self.nf_a2a_db = 9.0   # UAV-UAV (A2A)
        self.nf_a2g_db = 5.0   # UAV-pilot (A2G)

        # Linear scale noise figure
        self.nf_a2a_lin = 10 ** (self.nf_a2a_db / 10.0)
        self.nf_a2g_lin = 10 ** (self.nf_a2g_db / 10.0)

        self.total_bandwidth = float(args.total_bandwidth)
        if self.total_bandwidth <= 0.0:
            raise ValueError(f"total_bandwidth must be positive, got {self.total_bandwidth}.")
        self.tx_psd_w_per_hz = float(args.uav_tx_psd_mw_per_mhz) * 1e-9
        if self.tx_psd_w_per_hz <= 0.0:
            raise ValueError(
                "uav_tx_psd_mw_per_mhz must be positive, "
                f"got {args.uav_tx_psd_mw_per_mhz}."
            )
        self.noise_psd_w_per_hz = self.thermal_noise_psd_w_per_hz
        self.noise_psd_a2g_w_per_hz = self.noise_psd_w_per_hz * self.nf_a2g_lin
        self.noise_psd_a2a_w_per_hz = self.noise_psd_w_per_hz * self.nf_a2a_lin

        self._c0_db = 20.0 * math.log10(self.f_c) + 20.0 * math.log10(4.0 * math.pi / self.c_0)

        self.los_corr_dist_m = 50.0  # 相関距離 [m]（既定=50）
        self.los_state_p2u = np.zeros((self.n_uavs, self.n_uavs), dtype=bool)  # [sender i -> pilot j]
        self._last_uav_positions = None       
        self._pi_prev = None 

        # Shadowing correlation distance [m]
        self.sf_corr_dist_los_m  = 37.0  # LoS
        self.sf_corr_dist_nlos_m = 50.0  # NLoS

        self.sf_u2u_db = np.zeros((self.n_uavs, self.n_uavs))        # UAV→UAV（LoS想定）
        self.sf_p2u_db = np.zeros((self.n_uavs, self.n_uavs))        # UAV→pilot           

        self.pilot_positions = np.zeros((self.n_uavs, 3)) 
        self.uav_positions = np.zeros((self.n_uavs, 3))
        self.uav_heading = np.zeros((self.n_uavs, 2), dtype=float) 
        self.uav_velocities = np.zeros((self.n_uavs, 3))
        self.uav_destination = np.zeros((self.n_uavs, 3))

        self.previous_fov_bitrate_mean = np.zeros(self.n_uavs) # 1ステップ前のFoV内の平均動画品質

        # self.bitrate_for_video_quality = [1028, 2497, 3748, 4940, 6208]  # 各品質レベルに対するタイルのビットレート，35, 40, 45, 50QP
        # [0, 0.44, 0.82, 1.17, 1.49], [4.62]
        self.scenario_name = args.scenario_name
        self.bitrate_profile = args.bitrate_profile
        # self.bitrate_for_video_quality = self._select_bitrate_array(self.scenario_name)

        self.qp_min = 30
        self.qp_max = 50
        self.qp_levels = self.qp_max - self.qp_min + 1

        # Keep both action conventions for compatibility across variants.
        self.n_qp_in_actions = self.qp_levels
        self.n_qp_out_actions = self.qp_levels
        self.n_qp_actions = self.qp_levels
        self.tile_share = 1.0 / (self.m_tiles * self.n_tiles)

        self._tile_br_table = get_tile_bitrate_table(
            self.bitrate_profile,
            self.n_all_tiles,
            qp_min=self.qp_min,
            qp_max=self.qp_max,
        )

        # 参照ビットレート（FoV対数効用の分母）：最大QP（=最も粗い画質）に合わせておく
        self.reference_qp = self.qp_max
        self.reference_bitrate = float(self._tile_br_table[self.reference_qp - self.qp_min])

        # ---- log(tile_bitrate/reference_bitrate) table for spatial jitter ----
        self._log_tile_over_ref = np.log(
            (self._tile_br_table + self.eps) / (self.reference_bitrate + self.eps)
        )
        self._util_table = self._log_tile_over_ref.copy()

        base_min_bps = float(self._tile_br_table[self.qp_max - self.qp_min]) * float(self.n_all_tiles)
        self.min_rate_margin = args.min_rate_margin
        self.R_min_bps = self.min_rate_margin * base_min_bps

        self.qp_in = np.zeros(self.n_uavs, dtype=int)
        self.qp_out = np.zeros(self.n_uavs, dtype=int)
        self.qp = np.zeros(self.n_uavs, dtype=int)

        self.stats_fov_in_ratio_sum = 0.0  # sum of (#(FoV ∩ in) / #FoV)
        self.stats_fov_in_ratio_cnt = 0    # number of measured steps (usually non-stall steps)

        self.theta_H = np.deg2rad(float(args.theta_H_deg))  # [rad]
        phi_S_mag = float(args.phi_S_deg)
        self.phi_S = -np.deg2rad(abs(phi_S_mag))  # lower is negative, φS ∈ [-π/2, 0]
        self.phi_N =  np.deg2rad(float(args.phi_N_deg))      # upper is positive

        # Mixture probability in Eq.(6): P(vertical follows heading exactly)
        self.p_phi = 0.2

        # Eq.(5): 95% interval within ±θH => sigma = θH/1.96
        self.theta_sigma = self.theta_H / 1.96

        # Eq.(6): sigma = |φN-φS|/3.92 (since 95% span = 3.92σ)
        self.phi_sigma = abs(self.phi_N - self.phi_S) / 3.92

        # Vertical bias shift term (φN+φS)/2 (negative if |φS| > φN)
        self.phi_bias = 0.5 * (self.phi_N + self.phi_S)

        # Initialize "in-region" center using expected viewing mean at heading=0
        self._init_in_center_from_means()

        # self.W_peak = 10

        self.prev_quality_log_obs = np.zeros(self.n_uavs, dtype=np.float64)
        self.prev_stall_flag_obs  = np.zeros(self.n_uavs, dtype=np.float64)  # 0.0 or 1.0
        self.los_state_p2u_prev = np.zeros((self.n_uavs, self.n_uavs), dtype=bool)
        self._link_capacity_pred_last = np.zeros(self.n_uavs, dtype=np.float64)



        self.prev_util_obs = np.zeros(self.n_uavs, dtype=np.float64)
        self.weight_utility_reward = 1.0
        self.weight_temporal_jitter = args.weight_temp_jit
        self.weight_spatial_jitter_penalty = args.weight_space_jit
        self.stall_penalty = args.stall_penalty

        self.reward = np.zeros(self.n_uavs, dtype=np.float64)

        self.shared_reward = False
        self.steps = 0

        self.obs_num_agent = 9 if self.obs_mode == "full" else 5
        obs_space = spaces.Box(low=-np.inf, high=np.inf,
                            shape=(self.obs_num_agent,), dtype=np.float32)
        self.observation_space = [obs_space for _ in range(self.n_uavs)]
        share_obs_dim = self._get_share_obs_size()
        self.share_observation_space = [
            spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(share_obs_dim,), dtype=np.float32
            )
            for _ in range(self.n_uavs)
        ]
        self.width_vertical_upper = np.zeros(self.n_uavs, dtype=int)
        self.width_vertical_lower = np.zeros(self.n_uavs, dtype=int)  

        M = self.m_tiles
        N = self.n_tiles
        self.n_width_horizon = N // 2 + 1         # wh=0..N//2
        self.n_width_vertical_upper = M // 2 + 1       # wn=0..M
        self.n_width_vertical_lower = M // 2 + 1       # ws=0..M

        if self.encoding_mode == "single_qp":
            self.action_space = [
                spaces.MultiDiscrete([self.n_qp_actions])
                for _ in range(self.n_uavs)
            ]
        else:
            self.action_space = [
                spaces.MultiDiscrete([
                    self.n_qp_in_actions,
                    self.n_qp_out_actions,
                    self.n_width_horizon,
                    self.n_width_vertical_upper,
                    self.n_width_vertical_lower
                ])
                for _ in range(self.n_uavs)
            ]


        self.n_a2a_sbcr_relay = np.zeros((self.n_uavs, self.n_uavs), dtype=int)
        self.n_a2g_sbcr_relay = np.zeros((self.n_uavs, self.n_uavs), dtype=int)

        # n_gh = 12
        # self.x_gh, self.w_gh = hermgauss(n_gh)
        # n_lg = 12
        # self.x_lg, self.w_lg = laggauss(n_lg)

        self.total_transmission_rate        = np.zeros(self.n_uavs, dtype=np.float64)
        self.total_transmission_rate_obs   = np.zeros(self.n_uavs, dtype=np.float64)

        # Effective achieved rates [bit/s] after applying the OFDMA-based
        # bandwidth-time resource share to each selected link.
        self._link_capacity_last = np.zeros(self.n_uavs, dtype=np.float64)
        default_share = np.full(self.n_uavs, 1.0 / float(max(self.n_uavs, 1)), dtype=np.float64)
        self._set_allocation_share(default_share)
        self.relay_tdd_beta = np.zeros(self.n_uavs, dtype=np.float64)

        self.p2u_distance_prev = np.zeros((self.n_uavs, self.n_uavs), dtype=np.float64)
        self.u2u_distance_prev = np.zeros((self.n_uavs, self.n_uavs), dtype=np.float64)
        self.sf_p2u_db_prev    = np.zeros((self.n_uavs, self.n_uavs), dtype=np.float64)
        self.sf_u2u_db_prev    = np.zeros((self.n_uavs, self.n_uavs), dtype=np.float64)
        self.agent_relay_flag   = np.zeros(self.n_uavs, dtype=bool)
        self.relay_actions      = np.zeros(self.n_uavs, dtype=int)
        self.relay_uav          = np.zeros(self.n_uavs, dtype=int)
        n_relay_options = max(self.n_uavs - 1, 1)
        self.relay_candidates = np.tile(
            np.arange(self.n_uavs, dtype=int).reshape(-1, 1),
            (1, n_relay_options),
        )
        self.relay_uav_candidate = self.relay_uav.reshape(-1, 1)
        self.link_option_pred = np.zeros((self.n_uavs, self.n_uavs), dtype=np.float64)
        self.link_option_real = np.zeros((self.n_uavs, self.n_uavs), dtype=np.float64)
        self.greedy_link_idx = np.zeros(self.n_uavs, dtype=int)
        self.selected_link_idx = np.zeros(self.n_uavs, dtype=int)
        self._uav_indices = np.arange(self.n_uavs, dtype=np.int64)
        self.width_horizon      = np.zeros(self.n_uavs, dtype=int)
        self.width_vertical     = np.zeros(self.n_uavs, dtype=int)

        self.scale_distance = args.area_side
        self.scale_degree = 90.0
        self.scale_transmission_rate = 2.0e6

        self.uav_speed_mps = args.uav_speed_mps  # 1ステップ=1秒想定の単位[m/step]
        self.sweep_lane_x  = np.zeros(self.n_uavs, dtype=float)  # 各UAVのレーンx
        self.sweep_dir_up  = np.ones (self.n_uavs, dtype=bool)   # True: +y（上向き）        
        self.uav_destination = np.zeros((self.n_uavs, 3))

        self.hotspot_types   = None        # 各UAVのパターン種別 "ES" / "Contour"
        self.hotspot_centers = None        # (n_uavs, 2)
        self.hotspot_traj    = None        # (episode_limit+1, n_uavs, 2)
        self._hotspot_t_idx  = 0           # precomputed traj の時間インデックス
        self._base_seed = 1
        self._episode_seed = None
        self._world_rng = np.random.default_rng(self._base_seed)
        self._channel_rng = np.random.default_rng(self._base_seed + 1)
        self._gaze_rng = np.random.default_rng(self._base_seed + 2)
        self._gaze_theta_noise = np.zeros((self.episode_limit, self.n_uavs), dtype=np.float64)
        self._gaze_phi_mix = np.zeros((self.episode_limit, self.n_uavs), dtype=np.float64)
        self._gaze_phi_unit = np.zeros((self.episode_limit, self.n_uavs), dtype=np.float64)
        self._tile_split_in_center_uv_cache = None
        self._tile_split_fov_rect_cache = None





    def _set_allocation_share(self, share):
        share_arr = np.asarray(share, dtype=np.float64).copy()
        # Share over the orthogonal bandwidth-time resource area. It is not
        # tied to a pure TDMA or pure FDMA interpretation.
        self.allocation_share_last = share_arr
        # Backward-compatible aliases
        self.tdma_share_last = self.allocation_share_last
        self.rb_share_last = self.allocation_share_last

    def _warn_deprecated_once(self, key: str, message: str):
        if key in self._deprecation_warnings_issued:
            return
        warnings.warn(message, DeprecationWarning, stacklevel=3)
        self._deprecation_warnings_issued.add(key)

    def seed(self, seed=None):
        seed_value = 1 if seed is None else int(seed)
        self._base_seed = seed_value
        self._episode_seed = None
        self._reset_rng_streams(seed_value)
        return [seed_value]

    def _reset_rng_streams(self, seed_value: int):
        seed_seq = np.random.SeedSequence(int(seed_value))
        world_seq, channel_seq, gaze_seq = seed_seq.spawn(3)
        self._world_rng = np.random.default_rng(world_seq)
        self._channel_rng = np.random.default_rng(channel_seq)
        self._gaze_rng = np.random.default_rng(gaze_seq)

    def set_episode_seed(self, seed):
        if seed is None:
            return None
        seed_value = int(seed)
        self._episode_seed = seed_value
        self._reset_rng_streams(seed_value)
        return seed_value

    def _prepare_episode_noise_tables(self):
        self._gaze_theta_noise = self._gaze_rng.standard_normal((self.episode_limit, self.n_uavs))
        self._gaze_phi_mix = self._gaze_rng.random((self.episode_limit, self.n_uavs))
        self._gaze_phi_unit = self._gaze_rng.random((self.episode_limit, self.n_uavs))

    @staticmethod
    def _heading_angles_from_velocity_array(velocities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vel = np.asarray(velocities, dtype=np.float64)
        vx = vel[:, 0]
        vy = vel[:, 1]
        vz = vel[:, 2]
        theta = np.where(
            (np.abs(vx) + np.abs(vy)) > 1e-12,
            np.arctan2(vy, vx),
            0.0,
        )
        horiz = np.sqrt(vx * vx + vy * vy)
        phi = np.where(
            (horiz + np.abs(vz)) > 1e-12,
            np.arctan2(vz, horiz),
            0.0,
        )
        return np.asarray(theta, dtype=np.float64), np.asarray(phi, dtype=np.float64)

    def _in_center_uv_from_heading_angles(self, theta_u: float, phi_u: float) -> tuple[float, float]:
        low = max(-math.pi / 2.0, float(phi_u + self.phi_S))
        high = min(math.pi / 2.0, float(phi_u + self.phi_N))
        phi_c = float(np.clip(phi_u, low, high))
        return self._angles_to_uv(float(theta_u), phi_c)

    def _fov_rect_from_heading_angles(self, theta_u: float, phi_u: float, step_idx: int, uav_index: int) -> tuple[int, int, int, int]:
        theta_noise = float(self._gaze_theta_noise[step_idx, uav_index])
        theta_p = self._wrap_angle_rad(float(theta_u + self.theta_sigma * theta_noise))

        if float(self._gaze_phi_mix[step_idx, uav_index]) < self.p_phi:
            phi_p = float(phi_u)
        else:
            mean_phi = float(phi_u + self.phi_bias)
            std_phi = float(self.phi_sigma)
            low = max(-math.pi / 2.0, float(phi_u + self.phi_S))
            high = min(math.pi / 2.0, float(phi_u + self.phi_N))
            phi_p = self._sample_trunc_normal_from_unit(
                mean=mean_phi,
                std=std_phi,
                low=low,
                high=high,
                unit=float(self._gaze_phi_unit[step_idx, uav_index]),
            )

        u, v = self._angles_to_uv(theta_p, phi_p)
        return self._fov_rect_from_uv(u, v)

    def _reset_episode_stats(self):
        self.steps = 0
        self.prev_quality_log_obs[:] = 0.0
        self.prev_stall_flag_obs[:]  = 0.0
        self.previous_fov_bitrate_mean.fill(0.0)
        self.n_relay_stats = 0
        self.stats_transmission_rate = 0
        self.stats_in_qp  = 0
        self.stats_out_qp = 0
        self.stats_qp = 0
        self.stats_in_out_same = 0
        self.stats_n_sent_tiles = 0
        self.stats_n_sent_in_tiles  = 0
        self.stats_n_sent_out_tiles = 0        
        self.stats_bitrate_reward = 0
        self.stats_temporal_jitter_penalty = 0
        self.stats_spatial_jitter_penalty = 0
        self.stats_stall_penalty = 0
        self.stats_horizon_action = 0
        self.stats_vertical_upper_action = 0
        self.stats_vertical_lower_action = 0

    def _initialize_episode_positions(self):
        if self.movement_mode == "sweep":
            idx = np.arange(self.n_uavs, dtype=float)
            self.sweep_lane_x = (idx + 1.0) / (self.n_uavs + 1.0) * float(self.area_length)

            self.pilot_positions[:, 0] = self.area_length / 2.0
            self.pilot_positions[:, 1] = 0.0
            self.pilot_positions[:, 2] = 0.0

            self.uav_positions[:, 0] = self.sweep_lane_x
            self.uav_positions[:, 1] = self._world_rng.uniform(
                0.0, self.area_width, size=self.n_uavs
            )
            self.uav_positions[:, 2] = self._world_rng.uniform(
                self.z_UAV_low, self.z_UAV_upper, size=self.n_uavs
            )

            self.sweep_dir_up[:]      = True
            self.uav_velocities[:, 0] = 0.0
            self.uav_velocities[:, 1] = float(self.uav_speed_mps)
            self.uav_velocities[:, 2] = 0.0
        else:
            self.pilot_positions[:, 0] = self._world_rng.uniform(0, self.area_length, size=self.n_uavs)
            self.pilot_positions[:, 1] = self._world_rng.uniform(0, self.area_width, size=self.n_uavs)
            self.pilot_positions[:, 2] = 0.0
            self._init_hotspot_paths()   

            self.uav_positions[:, 0] = self.hotspot_traj[0, :, 0]
            self.uav_positions[:, 1] = self.hotspot_traj[0, :, 1]
            self.uav_positions[:, 2] = self._world_rng.uniform(self.z_UAV_low, self.z_UAV_upper, size=self.n_uavs)

            delta = self.hotspot_traj[1, :, :] - self.hotspot_traj[0, :, :]
            self.uav_velocities[:, 0] = delta[:, 0] / self.delta_t
            self.uav_velocities[:, 1] = delta[:, 1] / self.delta_t
            self.uav_velocities[:, 2] = 0.0

            vnorm = np.linalg.norm(self.uav_velocities[:, :2], axis=1, keepdims=True)
            safe  = np.where(vnorm > 0, vnorm, 1.0)
            self.uav_heading = self.uav_velocities[:, :2] / safe

            self._hotspot_t_idx = 0

    def _sync_prev_channel_state(self):
        self.p2u_distance_prev = self.p2u_distance.copy()
        self.u2u_distance_prev = self.u2u_distance.copy()
        self.sf_p2u_db_prev = self.sf_p2u_db.copy()
        self.sf_u2u_db_prev = self.sf_u2u_db.copy()
        self.los_state_p2u_prev = self.los_state_p2u.copy()
        self._last_uav_positions = self.uav_positions.copy()

    def _reset_episode_state(self, seed=None):
        if seed is not None:
            self.set_episode_seed(seed)
        else:
            self._episode_seed = None
        self._reset_episode_stats()
        self._initialize_episode_positions()

        self._update_distances_angles()
        self._init_los_markov()
        self._init_shadowing()
        self._sync_prev_channel_state()
        self._prepare_episode_noise_tables()
        self._build_tile_split_geometry_cache()

    def _build_tile_split_geometry_cache(self):
        self._tile_split_in_center_uv_cache = None
        self._tile_split_fov_rect_cache = None
        if self.encoding_mode == "single_qp":
            return

        n_steps = int(max(self.episode_limit, 0))
        if n_steps <= 0:
            self._tile_split_in_center_uv_cache = np.zeros((0, self.n_uavs, 2), dtype=np.float64)
            self._tile_split_fov_rect_cache = np.zeros((0, self.n_uavs, 4), dtype=np.int16)
            return

        center_cache = np.zeros((n_steps, self.n_uavs, 2), dtype=np.float64)
        fov_cache = np.zeros((n_steps, self.n_uavs, 4), dtype=np.int16)

        sim_positions = self.uav_positions.copy()
        sim_velocities = self.uav_velocities.copy()

        if self.movement_mode == "sweep":
            sim_sweep_dir_up = self.sweep_dir_up.copy()
        else:
            sim_hotspot_t_idx = int(self._hotspot_t_idx)

        for step_idx in range(n_steps):
            theta_u, phi_u = self._heading_angles_from_velocity_array(sim_velocities)
            for uav_index in range(self.n_uavs):
                center_cache[step_idx, uav_index] = self._in_center_uv_from_heading_angles(
                    float(theta_u[uav_index]),
                    float(phi_u[uav_index]),
                )
                fov_cache[step_idx, uav_index] = self._fov_rect_from_heading_angles(
                    float(theta_u[uav_index]),
                    float(phi_u[uav_index]),
                    step_idx,
                    uav_index,
                )

            if self.movement_mode == "sweep":
                v_step = float(self.uav_speed_mps)
                sim_positions[:, 0] = self.sweep_lane_x
                sim_velocities[:, 0] = 0.0
                sim_velocities[:, 1] = np.where(sim_sweep_dir_up, v_step, -v_step)
                sim_velocities[:, 2] = 0.0
                sim_positions += sim_velocities

                hit_upper = sim_positions[:, 1] >= self.area_width
                hit_lower = sim_positions[:, 1] <= 0.0
                if np.any(hit_upper):
                    sim_positions[hit_upper, 1] = float(self.area_width)
                    sim_sweep_dir_up[hit_upper] = False
                if np.any(hit_lower):
                    sim_positions[hit_lower, 1] = 0.0
                    sim_sweep_dir_up[hit_lower] = True
            else:
                next_idx = min(sim_hotspot_t_idx + 1, self.hotspot_traj.shape[0] - 1)
                old_pos_xy = sim_positions[:, :2].copy()
                new_pos_xy = self.hotspot_traj[next_idx, :, :]
                sim_positions[:, 0] = new_pos_xy[:, 0]
                sim_positions[:, 1] = new_pos_xy[:, 1]
                delta = new_pos_xy - old_pos_xy
                sim_velocities[:, 0] = delta[:, 0] / self.delta_t
                sim_velocities[:, 1] = delta[:, 1] / self.delta_t
                sim_velocities[:, 2] = 0.0
                sim_hotspot_t_idx = next_idx

        self._tile_split_in_center_uv_cache = center_cache
        self._tile_split_fov_rect_cache = fov_cache

    def reset(self, seed=None):
        self._reset_episode_state(seed=seed)
        self._schedule_variant_default()
        self.total_transmission_rate     = self._link_capacity_last.copy()
        self.total_transmission_rate_obs = self._link_capacity_pred_last.copy()

        return self._get_obs()

    def _begin_qp_step(self, transmission_rate=None):
        self.n_relay_stats += int(self.agent_relay_flag.sum())
        if transmission_rate is None:
            transmission_rate = self._link_capacity_last.copy()
        self.total_transmission_rate = np.asarray(transmission_rate, dtype=np.float64).copy()
        self.stats_transmission_rate += float(np.sum(self.total_transmission_rate))
        self.reward.fill(0.0)

    def _apply_qp_actions(self, actions):
        stall_flags_qp = np.zeros(self.n_uavs, dtype=np.float32)

        if self.encoding_mode == "single_qp":
            acts = np.asarray(actions, dtype=np.int64)
            if acts.ndim == 1:
                acts = acts.reshape(self.n_uavs, -1)
            qp = acts[:, 0] + self.qp_min
            self.qp[:] = qp
            self.stats_qp += int(qp.sum())

            idx = qp - self.qp_min
            br_tile = self._tile_br_table[idx]
            required = br_tile * float(self.n_all_tiles)

            stall = self.total_transmission_rate < required
            stall_flags_qp = stall.astype(np.float32, copy=False)
            if np.any(stall):
                self.reward[stall] -= self.stall_penalty
                self.stats_stall_penalty += float(np.count_nonzero(stall)) * float(self.stall_penalty)
                self.prev_stall_flag_obs[stall] = 1.0
                self.prev_quality_log_obs[stall] = 0.0
                self.previous_fov_bitrate_mean[stall] = 0.0

            success = ~stall
            if np.any(success):
                util = self._util_table[idx[success]]
                self.reward[success] += util * self.weight_utility_reward
                self.stats_bitrate_reward += float(util.sum()) * float(self.weight_utility_reward)

                if self.weight_temporal_jitter > 0.0:
                    prev_q = self.prev_quality_log_obs[success]
                    prev_stalled = self.prev_stall_flag_obs[success] > 0.5
                    pen = np.abs(util - prev_q) * self.weight_temporal_jitter
                    pen[prev_stalled] = 0.0
                    self.reward[success] -= pen
                    self.stats_temporal_jitter_penalty += float(pen.sum())

                self.prev_quality_log_obs[success] = util
                self.prev_stall_flag_obs[success] = 0.0
                self.previous_fov_bitrate_mean[success] = br_tile[success]
                self.stats_n_sent_tiles += int(np.count_nonzero(success))
        else:
            acts = np.asarray(actions, dtype=np.int64)
            if acts.ndim == 1:
                acts = acts.reshape(self.n_uavs, -1)

            self.qp_in[:] = acts[:, 0] + self.qp_min
            self.qp_out[:] = acts[:, 1] + self.qp_min
            self.width_horizon[:] = acts[:, 2]
            self.width_vertical_upper[:] = acts[:, 3]
            self.width_vertical_lower[:] = acts[:, 4]

            self.stats_in_qp += int(np.sum(self.qp_in))
            self.stats_out_qp += int(np.sum(self.qp_out))
            self.stats_horizon_action += int(np.sum(self.width_horizon))
            self.stats_vertical_upper_action += int(np.sum(self.width_vertical_upper))
            self.stats_vertical_lower_action += int(np.sum(self.width_vertical_lower))

            self.stats_in_out_same += int(np.sum(self.qp_in == self.qp_out))
            fov_tile_count = int(self.all_fov_tiles)
            width_h = np.asarray(self.width_horizon, dtype=np.int64)
            width_n = np.asarray(self.width_vertical_upper, dtype=np.int64)
            width_s = np.asarray(self.width_vertical_lower, dtype=np.int64)
            ncols = np.where(width_h <= 0, 1, np.minimum(2 * width_h, self.n_tiles))
            vspan = width_n + width_s
            nrows = np.where(vspan <= 0, 1, np.minimum(vspan, self.m_tiles))
            n_tiles_in = nrows * ncols
            n_tiles_out = self.n_all_tiles - n_tiles_in

            idx_in = self.qp_in - self.qp_min
            idx_out = self.qp_out - self.qp_min
            br_tile_in = self._tile_br_table[idx_in]
            br_tile_out = self._tile_br_table[idx_out]
            total_required_bitrate = br_tile_in * n_tiles_in + br_tile_out * n_tiles_out

            stall = self.total_transmission_rate < total_required_bitrate
            stall_flags_qp = stall.astype(np.float32, copy=False)
            if np.any(stall):
                self.previous_fov_bitrate_mean[stall] = 0.0
                self.reward[stall] -= self.stall_penalty
                self.stats_stall_penalty += float(np.count_nonzero(stall)) * float(self.stall_penalty)
                self.prev_stall_flag_obs[stall] = 1.0
                self.prev_quality_log_obs[stall] = 0.0

            success = ~stall
            self.stats_n_sent_tiles += int(np.count_nonzero(success))
            den = float(max(fov_tile_count, 1))
            log_tile_in = self._log_tile_over_ref[idx_in]
            log_tile_out = self._log_tile_over_ref[idx_out]

            if np.any(success):
                step_idx = min(max(int(self.steps), 0), max(self.episode_limit - 1, 0))
                n_fov_in = self._tile_split_fov_overlap_counts(
                    step_idx,
                    self.width_horizon,
                    self.width_vertical_upper,
                    self.width_vertical_lower,
                ).astype(np.float64, copy=False)
                p = n_fov_in / den
                current_bitrate_mean = (
                    n_fov_in * br_tile_in + (fov_tile_count - n_fov_in) * br_tile_out
                ) / den
                util = np.log(current_bitrate_mean / self.reference_bitrate)

                self.stats_fov_in_ratio_sum += float(np.sum(p[success]))
                self.stats_fov_in_ratio_cnt += int(np.count_nonzero(success))

                reward_gain = util * self.weight_utility_reward
                self.reward[success] += reward_gain[success]
                self.stats_bitrate_reward += float(np.sum(reward_gain[success]))

                if self.weight_temporal_jitter > 0.0:
                    prev_q = self.prev_quality_log_obs[success]
                    prev_stalled = self.prev_stall_flag_obs[success] > 0.5
                    temp_pen = np.abs(util[success] - prev_q) * self.weight_temporal_jitter
                    temp_pen[prev_stalled] = 0.0
                    self.reward[success] -= temp_pen
                    self.stats_temporal_jitter_penalty += float(np.sum(temp_pen))

                self.prev_quality_log_obs[success] = util[success]
                self.prev_stall_flag_obs[success] = 0.0

                mean_log = p * log_tile_in + (1.0 - p) * log_tile_out
                var_log = p * np.square(log_tile_in) + (1.0 - p) * np.square(log_tile_out) - np.square(mean_log)
                var_log = np.maximum(var_log, 0.0)
                spc_pen = var_log * self.weight_spatial_jitter_penalty
                self.reward[success] -= spc_pen[success]
                self.stats_spatial_jitter_penalty += float(np.sum(spc_pen[success]))

                self.previous_fov_bitrate_mean[success] = current_bitrate_mean[success]

        if self.shared_reward == True:
            reward_mean = np.mean(self.reward)
            self.reward = np.full_like(self.reward, reward_mean)

        return stall_flags_qp

    def _finalize_qp_step(self, stall_flags_qp):
        reward_n = np.asarray(self.reward, dtype=np.float32).reshape(self.n_uavs, 1)
        self.steps += 1 
        episode_finished = bool(self.steps >= self.episode_limit)
        done_n = self._get_done()
        stall_rate_qp = float(np.mean(stall_flags_qp)) if self.n_uavs > 0 else 0.0
        info_n = {
            "individual_reward": self.reward.copy(),      # shape (n_agents,)
            "episode_done": episode_finished,
            "episode_seed": self._episode_seed,
            "stall_flags_qp": stall_flags_qp.copy(),
            "stall_rate_qp": stall_rate_qp,
        }
        if episode_finished:
            info_n["stats"] = self.get_stats()

        return reward_n, np.array(done_n), info_n

    def _advance_channel_state(self):
        self._sync_prev_channel_state()
        self._move_uavs()
        self._update_distances_angles()
        self._update_los_markov_step()
        self._update_shadowing_step()

    def step(self, actions):
        self._begin_qp_step()
        stall_flags_qp = self._apply_qp_actions(actions)
        reward_n, done_n, info_n = self._finalize_qp_step(stall_flags_qp)
        self._advance_channel_state()
        self._schedule_variant_default()
        self.total_transmission_rate_obs = self._link_capacity_pred_last.copy()

        obs_n = self._get_obs()
        return obs_n, reward_n, done_n, info_n
    

    def _update_distances_angles(self) -> None:
        """
        Update the following member arrays in-place
            self.u2u_distance : (n_uavs, n_uavs)  UAV ↔ UAV 距離
            self.p2u_distance : (n_uavs, n_uavs)  Pilot ↔ UAV 距離
            self.angles_deg   : (n_uavs, n_uavs)  Pilot ↔ UAV 仰角（度）

        前提:
            - self.uav_positions   : (n_uavs, 3)
            - self.pilot_positions : (n_uavs, 3)
        ※ 自動で配列を再確保するが、毎ステップ同じ形状なので
          __init__ で事前に zeros 生成し out=… で再利用しても良い。
        """
        # --- UAV ↔ UAV -------------------------------------------------
        diff_u2u = self.uav_positions[:, None, :] - self.uav_positions[None, :, :]
        self.u2u_distance = np.linalg.norm(diff_u2u, axis=-1)          # shape (n,n)

        # --- Pilot ↔ UAV ----------------------------------------------
        diff_p2u = self.pilot_positions[:, None, :] - self.uav_positions[None, :, :]
        self.p2u_distance = np.linalg.norm(diff_p2u, axis=-1)          # shape (n,n)

        # --- 仰角 (Pilot→UAV) -----------------------------------------
        delta      = self.uav_positions[None, :, :] - self.pilot_positions[:, None, :]
        delta_z    = delta[:, :, 2]
        horiz_dist = np.linalg.norm(delta[:, :, :2], axis=-1)

        angles_rad = np.arctan2(delta_z, horiz_dist)
        self.angles_deg = np.degrees(angles_rad)                       # shape (n,n)

    def _init_los_markov(self):
        if not hasattr(self, "_calc_los_prob_vec"):
            self._build_los_vectorizer()
        D = np.linalg.norm(self.pilot_positions[None,:,:] - self.uav_positions[:,None,:], axis=-1)  # (uav, pilot)
        pi0 = self._calc_los_prob_vec(self.uav_positions, self.pilot_positions, D)   
        self.los_state_p2u = (self._channel_rng.random(pi0.shape) < pi0)
        self._pi_prev = pi0.copy()
        self._last_uav_positions = self.uav_positions.copy()

    def _update_los_markov_step(self):
        # 直前→現在の移動距離（送信側UAV i 単位）
        disp = np.linalg.norm(self.uav_positions - self._last_uav_positions, axis=1)  # (N,)
        rho = np.exp(-disp / float(self.los_corr_dist_m))[:, None]  # (N,1)→(N,N)

        if not hasattr(self, "_calc_los_prob_vec"):
            self._build_los_vectorizer()
        D = np.linalg.norm(self.pilot_positions[None,:,:] - self.uav_positions[:,None,:], axis=-1)  # (uav, pilot)
        pi_cur = self._calc_los_prob_vec(self.uav_positions, self.pilot_positions, D)  


        # 方向性（近づく/遠ざかる）の反映：区間平均 π̄
        pi_bar = 0.5 * (self._pi_prev + pi_cur)

        # 2状態マルコフ遷移：0=NLoS, 1=LoS
        # p01 = (1-ρ) π̄,  p11 = ρ + (1-ρ) π̄
        p01 = (1.0 - rho) * pi_bar
        p11 = rho + (1.0 - rho) * pi_bar

        U = self._channel_rng.random(pi_cur.shape)
        curr = self.los_state_p2u
        next_state = np.where(curr, U < p11, U < p01)

        self.los_state_p2u = next_state
        self._pi_prev = pi_cur  # 次回用に保持

    def _init_shadowing(self):
        """初期ステップの“測定済み”シャドウイング[dB]をサンプル"""
        N = self.n_uavs
        muL, sigL = self.mean_eta_los,  np.sqrt(self.variance_eta_los)
        muN, sigN = self.mean_eta_nlos, np.sqrt(self.variance_eta_nlos)

        # U2U: make symmetric shadowing (i->j == j->i)
        tmp = self._channel_rng.normal(muL, sigL, size=(N, N))
        self.sf_u2u_db = 0.5 * (tmp + tmp.T)
        np.fill_diagonal(self.sf_u2u_db, 0.0)

        # P2U は LoS状態で切替
        mean_mat = np.where(self.los_state_p2u, muL, muN)
        std_mat  = np.where(self.los_state_p2u, sigL, sigN)
        self.sf_p2u_db = self._channel_rng.normal(mean_mat, std_mat)

    def _update_shadowing_step(self):
        """
        Update "measured" shadowing [dB] by one step.

        Markov-switching AR(1) (MS-AR1):
        eta_t = mu_{s_t} + rho * (eta_{t-1} - mu_{s_{t-1}})
                + sqrt(1-rho^2) * sigma_{s_t} * Z

        - The LoS/NLoS state s_t is updated in _update_los_markov_step() BEFORE this function.
        - We use los_state_p2u_prev (saved at the end of the previous step) as s_{t-1}.
        """
        N = self.n_uavs
        muL, sigL = self.mean_eta_los,  np.sqrt(self.variance_eta_los)
        muN, sigN = self.mean_eta_nlos, np.sqrt(self.variance_eta_nlos)

        # Per-TX UAV displacement (N,)
        disp = np.linalg.norm(self.uav_positions - self._last_uav_positions, axis=1)

        # ---- P2U: correlation distance depends on CURRENT state (s_t) ----
        corr_dist_p2u = np.where(
            self.los_state_p2u,
            self.sf_corr_dist_los_m,   # LoS
            self.sf_corr_dist_nlos_m,  # NLoS
        )  # (N, N) with indices [tx_uav, pilot]

        rho_p = np.exp(-disp[:, None] / corr_dist_p2u)  # (N, N)

        # Previous LoS state (s_{t-1}) for MS-AR1 mean centering
        los_prev = getattr(self, "los_state_p2u_prev", None)
        if los_prev is None:
            # Fallback (should not happen if reset()/step() keep it updated)
            los_prev = self.los_state_p2u

        mean_prev = np.where(los_prev,          muL, muN)  # mu_{s_{t-1}}
        mean_cur  = np.where(self.los_state_p2u, muL, muN)  # mu_{s_t}
        sig_cur   = np.where(self.los_state_p2u, sigL, sigN)  # sigma_{s_t}

        Z = self._channel_rng.normal(size=(N, N))

        # MS-AR1 update: keep correlation of (eta - mu_prev), then shift to mu_cur
        self.sf_p2u_db = mean_cur \
            + rho_p * (self.sf_p2u_db - mean_prev) \
            + np.sqrt(np.maximum(1.0 - rho_p**2, 0.0)) * sig_cur * Z

        # ---- U2U (LoS assumption): dual mobility product correlation + reciprocity ----
        rho_u = np.exp(-disp / self.sf_corr_dist_los_m)      # (N,)
        rho_u2u = rho_u[:, None] * rho_u[None, :]           # (N, N)

        Zu = self._channel_rng.normal(size=(N, N))
        Zu = np.triu(Zu, 1)
        Zu = Zu + Zu.T
        np.fill_diagonal(Zu, 0.0)

        self.sf_u2u_db = muL \
            + rho_u2u * (self.sf_u2u_db - muL) \
            + np.sqrt(np.maximum(1.0 - rho_u2u**2, 0.0)) * sigL * Zu

        # Enforce exact symmetry (recommended)
        self.sf_u2u_db = 0.5 * (self.sf_u2u_db + self.sf_u2u_db.T)
        np.fill_diagonal(self.sf_u2u_db, 0.0)

    def _snr_p2u(self, i_uav: int, j_pilot: int, use_prev: bool = False) -> float:
        """
        Compute link SNR for P2U: tx UAV i_uav -> pilot j_pilot.

        Args:
            i_uav: transmitter UAV index
            j_pilot: pilot index (associated with flow j)
            use_prev: if True, use delayed shadowing (t-1); otherwise current (t)

        Returns:
            snr (float): linear-scale SNR
        """
        # Distance matrix is (pilot, uav)
        d = float(max(self.p2u_distance[j_pilot, i_uav], self.d_min))

        # Shadowing matrix is (uav, pilot)
        sf_db = float(self.sf_p2u_db_prev[i_uav, j_pilot]) if use_prev else float(self.sf_p2u_db[i_uav, j_pilot])

        # Path loss [dB]
        pl_db = 20.0 * math.log10(d) + self._c0_db + sf_db

        path_gain = 10.0 ** (-pl_db / 10.0)
        snr = (self.tx_psd_w_per_hz * path_gain) / self.noise_psd_a2g_w_per_hz
        return max(float(snr), self.eps)

    def _snr_u2u(self, i_tx: int, j_rx: int, use_prev: bool = False) -> float:
        """
        Compute link SNR for U2U: tx UAV i_tx -> rx UAV j_rx.

        Args:
            i_tx: transmitter UAV index
            j_rx: receiver UAV index
            use_prev: if True, use delayed shadowing (t-1); otherwise current (t)

        Returns:
            snr (float): linear-scale SNR
        """
        d = float(max(self.u2u_distance[i_tx, j_rx], self.d_min))
        sf_db = float(self.sf_u2u_db_prev[i_tx, j_rx]) if use_prev else float(self.sf_u2u_db[i_tx, j_rx])

        pl_db = 20.0 * math.log10(d) + self._c0_db + sf_db

        path_gain = 10.0 ** (-pl_db / 10.0)
        snr = (self.tx_psd_w_per_hz * path_gain) / self.noise_psd_a2a_w_per_hz
        return max(float(snr), self.eps)

    # Backward-compatible SNR names (deprecated)
    def _snr_p2u_1rb(self, i_uav: int, j_pilot: int, use_prev: bool = False) -> float:
        self._warn_deprecated_once(
            "_snr_p2u_1rb",
            "_snr_p2u_1rb() is deprecated; use _snr_p2u() instead.",
        )
        return self._snr_p2u(i_uav=i_uav, j_pilot=j_pilot, use_prev=use_prev)

    def _snr_u2u_1rb(self, i_tx: int, j_rx: int, use_prev: bool = False) -> float:
        self._warn_deprecated_once(
            "_snr_u2u_1rb",
            "_snr_u2u_1rb() is deprecated; use _snr_u2u() instead.",
        )
        return self._snr_u2u(i_tx=i_tx, j_rx=j_rx, use_prev=use_prev)

    def _move_uavs(self):
        """
        1ステップ分だけUAV群の位置を更新するユーティリティ。
        既存ロジックの完全移植（挙動は不変）:
        - sweep  : レーンx上でy方向に等速。端で方向反転＆座標クリップ。
        - es/ts/mix: precomputed hotspot trajectory を1ステップ進める。
        変更する属性:
        - self.uav_positions
        - self.uav_velocities（sweep時にy速度を都度セット）
        - self.sweep_dir_up   （sweep時に端到達で反転）
        """
        if self.movement_mode == "sweep":
            v = float(self.uav_speed_mps)

            # 1) レーンxに吸着＆その向きのy速度を設定
            self.uav_positions[:, 0] = self.sweep_lane_x  # xは常にレーン上に固定
            for i in range(self.n_uavs):
                self.uav_velocities[i, 0] = 0.0
                self.uav_velocities[i, 1] = (v if self.sweep_dir_up[i] else -v)
                self.uav_velocities[i, 2] = 0.0

            # 2) 位置を更新
            self.uav_positions += self.uav_velocities

            # 3) 端で反転＆クリップ（次ステップから向きが変わる）
            for i in range(self.n_uavs):
                y = float(self.uav_positions[i, 1])
                if y >= self.area_width:
                    self.uav_positions[i, 1] = float(self.area_width)
                    self.sweep_dir_up[i] = False
                elif y <= 0.0:
                    self.uav_positions[i, 1] = 0.0
                    self.sweep_dir_up[i] = True
            return

        else:
            """
            precomputed な self.hotspot_traj をなぞるだけ。
            reset() 時点で traj[0] にいて、そこで _move_uavs() を呼ぶと traj[1] へ、
            以降 step() ごとに 1 ステップ先へ進むイメージ。
            """
            n_steps_traj = self.hotspot_traj.shape[0]  # = episode_limit + 1

            # 次のインデックス（最後を超えたら末尾で止める）
            next_idx = min(self._hotspot_t_idx + 1, n_steps_traj - 1)

            old_pos = self.uav_positions[:, 0:2].copy()
            new_pos = self.hotspot_traj[next_idx, :, :]

            # 位置更新（2D）
            self.uav_positions[:, 0] = new_pos[:, 0]
            self.uav_positions[:, 1] = new_pos[:, 1]
            # 高度はそのまま

            # 速度・ヘディング更新（解析用）
            delta = new_pos - old_pos
            self.uav_velocities[:, 0] = delta[:, 0] / self.delta_t
            self.uav_velocities[:, 1] = delta[:, 1] / self.delta_t
            self.uav_velocities[:, 2] = 0.0

            vnorm = np.linalg.norm(self.uav_velocities[:, :2], axis=1, keepdims=True)
            safe  = np.where(vnorm > 0, vnorm, 1.0)
            self.uav_heading = np.where(vnorm > 0, self.uav_velocities[:, :2] / safe,
                                        self.uav_heading)

            self._hotspot_t_idx = next_idx
            return

    def _hotspot_in_bounds(self, path_2d: np.ndarray) -> bool:
        """全点が [0, area_length]×[0, area_width] 内にあるかチェック"""
        return (
            np.all(path_2d[:, 0] >= 0.0) and
            np.all(path_2d[:, 0] <= self.area_length) and
            np.all(path_2d[:, 1] >= 0.0) and
            np.all(path_2d[:, 1] <= self.area_width)
        )

    def _unit_from_angle(self, theta: float) -> np.ndarray:
        return np.array([math.cos(theta), math.sin(theta)], dtype=float)

    def _max_travel_until_boundary(self, p: np.ndarray, u: np.ndarray) -> float:
        """
        p + t*u が領域境界に当たるまでの最大 t>=0 を返す。
        u は単位ベクトル想定。
        """
        t_candidates = []
        Lx = float(self.area_length)
        Ly = float(self.area_width)

        # x方向
        if u[0] > 0:
            t_candidates.append((Lx - p[0]) / u[0])
        elif u[0] < 0:
            t_candidates.append((0.0 - p[0]) / u[0])
        # y方向
        if u[1] > 0:
            t_candidates.append((Ly - p[1]) / u[1])
        elif u[1] < 0:
            t_candidates.append((0.0 - p[1]) / u[1])

        t_candidates = [t for t in t_candidates if t > 0]
        return min(t_candidates) if t_candidates else 0.0

    def _generate_es_path(self, center: np.ndarray,
                          n_steps: int,
                          step_len: float = None) -> np.ndarray:
        """
        Expanding Square（粗め）を生成。
        1ステップあたり step_len [m] だけ進む。
        デフォルトでは 3×uav_speed_mps = 30m/step。
        """
        if step_len is None:
            step_len = float(self.uav_speed_mps)

        pos = np.array(center, dtype=float)
        path = [pos.copy()]

        directions = [
            np.array([1.0, 0.0]),   # 東
            np.array([0.0, 1.0]),   # 北
            np.array([-1.0, 0.0]),  # 西
            np.array([0.0, -1.0]),  # 南
        ]

        segment_len = step_len
        dir_idx = 0

        while len(path) < n_steps:
            # 各辺長を2回ずつ使ってから増加（クラシックな ES）
            for _ in range(2):
                dvec = directions[dir_idx % 4]
                steps_seg = max(1, int(round(segment_len / step_len)))
                for _ in range(steps_seg):
                    if len(path) >= n_steps:
                        break
                    pos = pos + dvec * step_len
                    path.append(pos.copy())
                dir_idx += 1
                if len(path) >= n_steps:
                    break
            segment_len += step_len

        return np.vstack(path)

    def _generate_ts_path(self, n_steps: int, speed: float = None) -> np.ndarray:
        """
        Trackline Search (TS):
        - vertical or horizontal line chosen randomly
        - choose a random coordinate on the orthogonal axis in [0, area_side]
        - start from one boundary and move straight to the opposite boundary
        - after reaching boundary, stay there

        Returns:
            path: (n_steps, 2)
        """
        if speed is None:
            speed = float(self.uav_speed_mps)

        Lx = float(self.area_length)
        Ly = float(self.area_width)

        # Decide orientation
        vertical = (self._world_rng.random() < 0.5)

        if vertical:
            # fixed x, move along y
            x0 = self._world_rng.uniform(0.0, Lx)
            if self._world_rng.random() < 0.5:
                start = np.array([x0, 0.0], dtype=float)
                dvec  = np.array([0.0, 1.0], dtype=float)  # up
                max_len = Ly
            else:
                start = np.array([x0, Ly], dtype=float)
                dvec  = np.array([0.0, -1.0], dtype=float) # down
                max_len = Ly
        else:
            # fixed y, move along x
            y0 = self._world_rng.uniform(0.0, Ly)
            if self._world_rng.random() < 0.5:
                start = np.array([0.0, y0], dtype=float)
                dvec  = np.array([1.0, 0.0], dtype=float)  # right
                max_len = Lx
            else:
                start = np.array([Lx, y0], dtype=float)
                dvec  = np.array([-1.0, 0.0], dtype=float) # left
                max_len = Lx

        if n_steps <= 0:
            return np.zeros((0, 2), dtype=float)

        distances = np.minimum(np.arange(n_steps, dtype=np.float64) * float(speed), float(max_len))
        path = start[None, :] + distances[:, None] * dvec[None, :]
        path[:, 0] = np.clip(path[:, 0], 0.0, Lx)
        path[:, 1] = np.clip(path[:, 1], 0.0, Ly)
        return np.asarray(path, dtype=float)

    def _generate_90deg_contour_path(self, start: np.ndarray,
                                     n_steps: int,
                                     turn_step: int = None,
                                     speed: float = None,
                                     max_trials: int = 200) -> np.ndarray:
        """
        Contour 用 2-leg パス:
          - 0〜turn_step までは一直線
          - turn_step で ±90° 回頭して再び一直線
        speed は通常 self.uav_speed_mps = 10[m/s]。
        """
        if speed is None:
            speed = float(self.uav_speed_mps)
        if turn_step is None:
            turn_step = n_steps // 2

        assert 0 < turn_step < n_steps
        leg1_steps = turn_step
        leg2_steps = (n_steps - 1) - turn_step  # 残り

        start = np.array(start, dtype=float)

        for _ in range(max_trials):
            theta1 = self._world_rng.uniform(0.0, 2.0 * math.pi)
            u1 = self._unit_from_angle(theta1)
            len1 = leg1_steps * speed
            len2 = leg2_steps * speed

            # 第1レグが枠内に収まるか確認
            if self._max_travel_until_boundary(start, u1) < len1:
                continue

            turn_pt = start + u1 * len1

            # ±90° 候補
            theta2_candidates = [theta1 + math.pi / 2.0,
                                 theta1 - math.pi / 2.0]
            good_u2 = []
            for th2 in theta2_candidates:
                u2 = self._unit_from_angle(th2)
                if self._max_travel_until_boundary(turn_pt, u2) >= len2:
                    good_u2.append(u2)

            if not good_u2:
                continue

            u2 = good_u2[int(self._world_rng.integers(len(good_u2)))]

            # 実際のパスを離散的に構成
            path = np.zeros((n_steps, 2), dtype=float)
            path[0] = start
            # leg1
            for k in range(1, leg1_steps + 1):
                path[k] = path[k - 1] + u1 * speed
            # leg2
            for k in range(leg1_steps + 1, n_steps):
                path[k] = path[k - 1] + u2 * speed

            if self._hotspot_in_bounds(path):
                return path

        # どうしてもダメな場合は start 固定の退避パス
        return np.tile(start[None, :], (n_steps, 1))

    def _sample_hotspot_center(self, pattern_type: str,
                               margin_es: float = 250.0,
                               margin_contour: float = 120.0) -> np.ndarray:
        """
        ES はたくさん広がるので margin_es を大きめに、
        Contour はやや小さめの margin_contour にしている。
        """
        if pattern_type == "ES":
            margin = margin_es
        else:
            margin = margin_contour

        x = self._world_rng.uniform(margin, self.area_length - margin)
        y = self._world_rng.uniform(margin, self.area_width  - margin)
        return np.array([x, y], dtype=float)

    def _init_hotspot_paths(self, max_trials: int = 200) -> None:
        """
        Each UAV:
          - choose pattern type according to self.hotspot_pattern_mode
              "es"  -> ES only
              "ts"  -> TS only
              "mix" -> ES/TS random per UAV
          - generate 2D trajectory for whole episode (episode_limit + 1 points)
        """
        n_steps = self.episode_limit + 1

        self.hotspot_traj    = np.zeros((n_steps, self.n_uavs, 2), dtype=float)
        self.hotspot_types   = np.empty(self.n_uavs, dtype=object)
        self.hotspot_centers = np.zeros((self.n_uavs, 2), dtype=float)

        mode = self.movement_mode
        valid_modes = ("es", "ts", "mix")
        if mode not in valid_modes:
            raise ValueError(
                f"Unsupported movement_mode '{mode}' for hotspot path generation. "
                f"Expected one of: {', '.join(valid_modes)}."
            )

        for i in range(self.n_uavs):
            # Decide ES / TS
            if mode == "es":
                ptype = "ES"
            elif mode == "ts":
                ptype = "TS"
            else:
                ptype = "ES" if (self._world_rng.random() < 0.5) else "TS"

            self.hotspot_types[i] = ptype

            path2d = None
            center = None

            if ptype == "TS":
                # TS is axis-aligned from a boundary to the opposite boundary, so it is always in bounds.
                path2d = self._generate_ts_path(n_steps=n_steps, speed=self.uav_speed_mps)
                center = path2d[0].copy()
            else:
                for _ in range(max_trials):
                    center = self._sample_hotspot_center("ES")
                    path2d = self._generate_es_path(center, n_steps=n_steps)

                    if self._hotspot_in_bounds(path2d):
                        break
                    path2d = None

            if path2d is None:
                # Fallback: stay at center
                center = np.array([0.5 * self.area_length,
                                   0.5 * self.area_width], dtype=float)
                path2d = np.tile(center[None, :], (n_steps, 1))

            self.hotspot_centers[i, :] = center
            self.hotspot_traj[:, i, :] = path2d

        self._hotspot_t_idx = 0
        
    def _apply_schedule(
        self,
        share_mode: str,
        relay_enabled: bool,
        share_attr: str,
        fixed_alpha: Optional[float] = None,
    ):
        canonical_share_attr = normalize_share_attr(share_attr, warn=True)
        (
            share,
            achieved_r,
            feasible,
            best_relay,
            relay_mode,
            pred,
            relay_candidates,
            link_option_pred,
            link_option_real,
            greedy_link_idx,
        ) = apply_schedule(
            n_uavs=int(self.n_uavs),
            total_bandwidth=float(self.total_bandwidth),
            eps=float(self.eps),
            share_mode=share_mode,
            fixed_alpha=fixed_alpha,
            relay_enabled=relay_enabled,
            snr_p2u=self._snr_p2u,
            snr_u2u=self._snr_u2u,
            return_link_options=True,
        )

        if not relay_enabled:
            relay_mode[:] = 0
            best_relay[:] = np.arange(int(self.n_uavs), dtype=int)

        self._link_capacity_pred_last = pred.astype(np.float64)
        self._link_capacity_last = achieved_r.astype(np.float64)
        self.agent_relay_flag[:] = relay_mode == 1
        self.relay_uav[:] = best_relay
        self.relay_actions[:] = relay_mode
        self.relay_candidates[:] = relay_candidates
        self.link_option_pred[:] = link_option_pred
        self.link_option_real[:] = link_option_real
        self.greedy_link_idx[:] = greedy_link_idx
        self.selected_link_idx[:] = greedy_link_idx
        self.relay_uav_candidate = best_relay.reshape(-1, 1)

        self.share_attr = canonical_share_attr
        self._set_allocation_share(share)

        return share, self._link_capacity_last.copy(), feasible, best_relay, relay_mode

    def _schedule_variant_default(self):
        return self._apply_schedule(
            share_mode=self.share_mode,
            relay_enabled=self.relay_enabled,
            share_attr=self.share_attr,
            fixed_alpha=self.fixed_alpha,
        )

    def allocate_alpha_with_relay(self, alpha: float):
        return self._apply_schedule("alpha_fixed", True, ALLOCATION_SHARE_ATTR, fixed_alpha=alpha)

    def allocate_maxmin_with_relay(self):
        return self.allocate_alpha_with_relay(-1.0)

    def allocate_equal_with_relay(self):
        return self.allocate_alpha_with_relay(1.0)

    def allocate_equal_without_relay(self):
        return self._apply_schedule("equal", False, ALLOCATION_SHARE_ATTR)

    # ---- Compatibility wrappers kept for existing callers ----
    def greedy_rb_allocation_with_relay(self, n_rb: int):
        _ = n_rb
        self._warn_deprecated_once(
            "greedy_rb_allocation_with_relay",
            "greedy_rb_allocation_with_relay() is deprecated; use allocate_maxmin_with_relay() instead.",
        )
        return self.allocate_maxmin_with_relay()

    def allocate_tdma_equal_with_relay(self):
        self._warn_deprecated_once(
            "allocate_tdma_equal_with_relay",
            "allocate_tdma_equal_with_relay() is deprecated; use allocate_equal_with_relay() instead.",
        )
        return self.allocate_equal_with_relay()

    def greedy_rb_allocation(self, n_rb: int):
        _ = n_rb
        self._warn_deprecated_once(
            "greedy_rb_allocation",
            "greedy_rb_allocation() is deprecated; use allocate_equal_without_relay() instead.",
        )
        return self.allocate_equal_without_relay()

    def greedy_rb_equal_allocation_with_relay(self, n_rb: int):
        _ = n_rb
        self._warn_deprecated_once(
            "greedy_rb_equal_allocation_with_relay",
            "greedy_rb_equal_allocation_with_relay() is deprecated; use allocate_equal_with_relay() instead.",
        )
        return self.allocate_equal_with_relay()

    def _build_los_vectorizer(self):
        def calc(tx_pos, rx_pos, dist):
            delta_z = np.abs(rx_pos[None,:,2] - tx_pos[:,None,2])
            # 安定化: 0除算対策 + 入力域を[0,1]にクリップ
            ratio = np.divide(delta_z, dist, out=np.ones_like(dist), where=(dist > 0))
            ratio = np.clip(ratio, 0.0, 1.0)
            elev = np.degrees(np.arcsin(ratio))
            p_los = 1.0 / (1.0 + self.a_param * np.exp(-self.b_param * (elev - self.a_param)))
            return p_los
        self._calc_los_prob_vec = calc

    def _angles_to_uv(self, theta: float, phi: float) -> tuple[float, float]:
        """Convert yaw/pitch [rad] to normalized equirectangular coords (u,v)."""
        # wrap yaw to [-pi, pi)
        theta = (theta + math.pi) % (2.0 * math.pi) - math.pi
        # clamp pitch to [-pi/2, pi/2]
        phi = max(-math.pi / 2.0, min(math.pi / 2.0, phi))

        u = (theta + math.pi) / (2.0 * math.pi)   # [0,1)
        v = (math.pi / 2.0 - phi) / math.pi       # [0,1]
        u = u % 1.0
        v = min(max(v, 0.0), 1.0)
        return float(u), float(v)

    def _fov_mask_from_uv(self, u: float, v: float) -> np.ndarray:
        """
        Fixed-count FoV selection:
        Always returns exactly (fov_m_tiles x fov_n_tiles) tiles.
        """
        return self._rect_mask_from_spec(*self._fov_rect_from_uv(u, v))

    @staticmethod
    def _interval_overlap_len(start_a: int, len_a: int, start_b: int, len_b: int) -> int:
        end_a = int(start_a) + int(len_a)
        end_b = int(start_b) + int(len_b)
        return max(0, min(end_a, end_b) - max(int(start_a), int(start_b)))

    @staticmethod
    def _split_wrapped_interval(start: int, length: int, size: int):
        start = int(start)
        length = int(length)
        size = int(size)
        if length <= 0:
            return ()
        if length >= size:
            return ((0, size),)

        wrapped_start = start % size
        end = wrapped_start + length
        if end <= size:
            return ((wrapped_start, length),)
        return ((wrapped_start, size - wrapped_start), (0, end - size))

    def _wrapped_interval_overlap_len(self, start_a: int, len_a: int, start_b: int, len_b: int, size: int) -> int:
        total = 0
        for seg_a_start, seg_a_len in self._split_wrapped_interval(start_a, len_a, size):
            for seg_b_start, seg_b_len in self._split_wrapped_interval(start_b, len_b, size):
                total += self._interval_overlap_len(seg_a_start, seg_a_len, seg_b_start, seg_b_len)
        return total

    def _rect_mask_from_spec(self, r_start: int, nrows: int, c_start: int, ncols: int) -> np.ndarray:
        M, N = self.m_tiles, self.n_tiles
        rows = np.arange(int(r_start), int(r_start) + int(nrows), dtype=int)
        cols = (int(c_start) + np.arange(int(ncols), dtype=int)) % N
        mask = np.zeros((M, N), dtype=bool)
        mask[np.ix_(rows, cols)] = True
        return mask

    def _fov_rect_from_uv(self, u: float, v: float) -> tuple[int, int, int, int]:
        M, N = self.m_tiles, self.n_tiles
        vh, hw = self.fov_m_tiles, self.fov_n_tiles
        du = hw / float(N)
        dv = vh / float(M)
        u0 = (u - 0.5 * du) % 1.0
        v0 = max(0.0, min(1.0 - dv, v - 0.5 * dv))
        r_start = int(math.floor((v0 + self.eps) * M))
        r_start = max(0, min(M - vh, r_start))
        c_start = int(math.floor((u0 + self.eps) * N)) % N
        return int(r_start), int(vh), int(c_start), int(hw)

    def _fov_rect_for_uav(self, uav_index: int) -> tuple[int, int, int, int]:
        theta_u, phi_u = self._uav_heading_angles_rad(uav_index)
        step_idx = min(max(int(self.steps), 0), max(self.episode_limit - 1, 0))
        return self._fov_rect_from_heading_angles(theta_u, phi_u, step_idx, uav_index)

    def _count_rect_overlap(self, rect_a: tuple[int, int, int, int], rect_b: tuple[int, int, int, int]) -> int:
        row_a, nrows_a, col_a, ncols_a = rect_a
        row_b, nrows_b, col_b, ncols_b = rect_b
        row_overlap = self._interval_overlap_len(row_a, nrows_a, row_b, nrows_b)
        if row_overlap <= 0:
            return 0
        col_overlap = self._wrapped_interval_overlap_len(col_a, ncols_a, col_b, ncols_b, self.n_tiles)
        return int(row_overlap * col_overlap)

    def generate_fov_matrix(self, uav_index: int):
        """
        Aerial pilot viewing model:
          Eq.(5): θP ~ N(θU, (θH/1.96)^2)
          Eq.(6): φP = φU w.p. pφ, else φP ~ N(φU + (φN+φS)/2, (|φN-φS|/3.92)^2)
        We additionally truncate vertical samples to [φU+φS, φU+φN] and physical [-pi/2, pi/2].
        """
        return self._rect_mask_from_spec(*self._fov_rect_for_uav(uav_index))
    
    def _wrap_angle_rad(self, x: float) -> float:
        """Wrap angle to [-pi, pi)."""
        return float((x + math.pi) % (2.0 * math.pi) - math.pi)

    def _uav_heading_angles_rad(self, uav_index: int) -> tuple[float, float]:
        """
        Returns (theta_u, phi_u) in radians:
          theta_u: horizontal heading angle (yaw) from UAV velocity/heading in XY
          phi_u  : vertical heading angle (pitch). In this env it is usually 0.
        """
        vx, vy, vz = float(self.uav_velocities[uav_index, 0]), float(self.uav_velocities[uav_index, 1]), float(self.uav_velocities[uav_index, 2])
        theta_u = math.atan2(vy, vx) if (abs(vx) + abs(vy)) > 1e-12 else 0.0
        horiz = math.sqrt(vx * vx + vy * vy)
        phi_u = math.atan2(vz, horiz) if (horiz + abs(vz)) > 1e-12 else 0.0
        return theta_u, phi_u

    def _init_in_center_from_means(self) -> None:
        M, N = self.m_tiles, self.n_tiles
        theta_u = 0.0
        phi_u = 0.0
        theta_mean = theta_u
        phi_mean = phi_u + (1.0 - self.p_phi) * self.phi_bias

        # まず u,v を保存（←追加）
        u, v = self._angles_to_uv(theta_mean, phi_mean)
        self._in_center_u = u
        self._in_center_v = v

        # 互換のため残すなら row/col も計算してOK（ただし「旧中心系」）
        degree_h0 = (math.pi + theta_mean) / (2.0 * math.pi)
        degree_v0 = (math.pi / 2.0 - phi_mean) / math.pi
        self._in_center_col_f = degree_h0 * (N - 1)
        self._in_center_row_f = degree_v0 * (M - 1)

    def _update_in_center_from_heading(self, uav_index: int) -> None:
        # Use UAV heading itself as the allocation center (NOT the gaze expectation).
        theta_u, phi_u = self._uav_heading_angles_rad(uav_index)
        u, v = self._in_center_uv_from_heading_angles(theta_u, phi_u)
        self._in_center_u = u
        self._in_center_v = v

    def _sample_trunc_normal_from_unit(self, mean, std, low, high, unit):
        # Guard: invalid interval
        if low >= high:
            raise ValueError(f"low variable should be lower than high variable")
        if std <= self.eps:
            return float(np.clip(mean, low, high))

        dist = NormalDist(mu=float(mean), sigma=float(std))
        cdf_low = dist.cdf(low)
        cdf_high = dist.cdf(high)
        if cdf_high <= cdf_low + self.eps:
            return float(np.clip(mean, low, high))

        p = cdf_low + float(np.clip(unit, 0.0, 1.0)) * (cdf_high - cdf_low)
        p = min(max(p, 1e-12), 1.0 - 1e-12)
        return float(dist.inv_cdf(p))


    def _compute_in_mask(
        self,
        u: float,
        v: float,
        width_horizon: int,
        width_v_upper: int,
        width_v_lower: int,
    ) -> np.ndarray:
        """
        Build in-mask centered at heading direction in (u,v).
        - Horizontal: wrap
        - Vertical  : no wrap (clipped)
        - For wh>0: grid-line centered (even #tiles)
        - For wh=0: tile-centered (1 tile)
        """
        return self._rect_mask_from_spec(
            *self._in_rect_from_uv(u, v, width_horizon, width_v_upper, width_v_lower)
        )

    def _in_rect_from_uv(
        self,
        u: float,
        v: float,
        width_horizon: int,
        width_v_upper: int,
        width_v_lower: int,
    ) -> tuple[int, int, int, int]:
        M, N = self.m_tiles, self.n_tiles
        wh = int(width_horizon)
        wn = int(width_v_upper)
        ws = int(width_v_lower)

        # --- decide window sizes in tiles
        if wh <= 0:
            ncols = 1
            left_tiles = 0
            tile_centered_h = True
        else:
            ncols = min(2 * wh, N)      # even count
            left_tiles = ncols // 2     # = wh unless capped
            tile_centered_h = False

        if (wn + ws) <= 0:
            nrows = 1
            up_tiles = 0
            tile_centered_v = True
        else:
            nrows = min(wn + ws, M)     # boundary-centered vertically
            up_tiles = min(wn, nrows)   # safety if capped
            tile_centered_v = False

        dv = nrows / float(M)

        # --- compute start position in normalized coords (like FoV)
        # Horizontal (wrap)
        if tile_centered_h:
            u0 = (u - 0.5 * (1.0 / N)) % 1.0
        else:
            u0 = (u - (left_tiles / float(N))) % 1.0

        # Vertical (no wrap)
        if tile_centered_v:
            v0 = v - 0.5 * (1.0 / M)
        else:
            v0 = v - (up_tiles / float(M))

        # Clip vertical start so the window stays inside [0,1]
        v0 = max(0.0, min(1.0 - dv, v0))

        c_start = int(math.floor((u0 + self.eps) * N)) % N
        r_start = int(math.floor((v0 + self.eps) * M))
        r_start = max(0, min(M - nrows, r_start))
        return int(r_start), int(nrows), int(c_start), int(ncols)

    def _current_in_rect(self, width_horizon, width_v_upper, width_v_lower) -> tuple[int, int, int, int]:
        u = (self._in_center_u % 1.0)
        v = min(max(self._in_center_v, 0.0), 1.0)
        return self._in_rect_from_uv(u, v, width_horizon, width_v_upper, width_v_lower)

    def _current_in_rects_from_cache(self, step_idx, width_horizon, width_v_upper, width_v_lower):
        if self._tile_split_in_center_uv_cache is None:
            return None

        centers = np.asarray(self._tile_split_in_center_uv_cache[step_idx], dtype=np.float64)
        width_h = np.asarray(width_horizon, dtype=np.int64)
        width_u = np.asarray(width_v_upper, dtype=np.int64)
        width_l = np.asarray(width_v_lower, dtype=np.int64)

        M = self.m_tiles
        N = self.n_tiles

        ncols = np.where(width_h <= 0, 1, np.minimum(2 * width_h, N)).astype(np.int64, copy=False)
        left_tiles = ncols // 2
        tile_centered_h = width_h <= 0

        vspan = width_u + width_l
        nrows = np.where(vspan <= 0, 1, np.minimum(vspan, M)).astype(np.int64, copy=False)
        up_tiles = np.minimum(width_u, nrows).astype(np.int64, copy=False)
        tile_centered_v = vspan <= 0

        u = np.mod(centers[:, 0], 1.0)
        v = np.clip(centers[:, 1], 0.0, 1.0)
        u0 = np.where(
            tile_centered_h,
            np.mod(u - 0.5 * (1.0 / N), 1.0),
            np.mod(u - (left_tiles / float(N)), 1.0),
        )
        v0 = np.where(
            tile_centered_v,
            v - 0.5 * (1.0 / M),
            v - (up_tiles / float(M)),
        )
        dv = nrows / float(M)
        v0 = np.minimum(np.maximum(0.0, v0), 1.0 - dv)

        c_start = np.floor((u0 + self.eps) * N).astype(np.int64) % N
        r_start = np.floor((v0 + self.eps) * M).astype(np.int64)
        r_start = np.minimum(np.maximum(r_start, 0), M - nrows)
        return (
            r_start.astype(np.int64, copy=False),
            nrows,
            c_start.astype(np.int64, copy=False),
            ncols,
        )

    @staticmethod
    def _interval_overlap_len_vectorized(start_a, len_a, start_b, len_b):
        start_a = np.asarray(start_a, dtype=np.int64)
        len_a = np.asarray(len_a, dtype=np.int64)
        start_b = np.asarray(start_b, dtype=np.int64)
        len_b = np.asarray(len_b, dtype=np.int64)
        end_a = start_a + len_a
        end_b = start_b + len_b
        return np.maximum(0, np.minimum(end_a, end_b) - np.maximum(start_a, start_b))

    @staticmethod
    def _wrapped_interval_segments_vectorized(start, length, size):
        start = np.asarray(start, dtype=np.int64)
        length = np.asarray(length, dtype=np.int64)
        size = int(size)

        full_cover = length >= size
        wrapped_start = np.mod(start, size)
        end = wrapped_start + length
        wraps = (~full_cover) & (end > size)

        seg1_start = np.where(full_cover, 0, wrapped_start)
        seg1_len = np.where(full_cover, size, np.where(wraps, size - wrapped_start, length))
        seg2_start = np.zeros_like(seg1_start)
        seg2_len = np.where(wraps, end - size, 0)
        return seg1_start, seg1_len, seg2_start, seg2_len

    def _count_rect_overlap_vectorized(self, rect_a, rect_b):
        row_a, nrows_a, col_a, ncols_a = rect_a
        row_b, nrows_b, col_b, ncols_b = rect_b

        row_overlap = self._interval_overlap_len_vectorized(row_a, nrows_a, row_b, nrows_b)
        if not np.any(row_overlap > 0):
            return np.zeros_like(row_overlap, dtype=np.int64)

        a1_start, a1_len, a2_start, a2_len = self._wrapped_interval_segments_vectorized(col_a, ncols_a, self.n_tiles)
        b1_start, b1_len, b2_start, b2_len = self._wrapped_interval_segments_vectorized(col_b, ncols_b, self.n_tiles)

        col_overlap = (
            self._interval_overlap_len_vectorized(a1_start, a1_len, b1_start, b1_len)
            + self._interval_overlap_len_vectorized(a1_start, a1_len, b2_start, b2_len)
            + self._interval_overlap_len_vectorized(a2_start, a2_len, b1_start, b1_len)
            + self._interval_overlap_len_vectorized(a2_start, a2_len, b2_start, b2_len)
        )
        return row_overlap.astype(np.int64, copy=False) * col_overlap.astype(np.int64, copy=False)

    def _tile_split_fov_overlap_counts(self, step_idx, width_horizon, width_v_upper, width_v_lower):
        rect_a = self._current_in_rects_from_cache(step_idx, width_horizon, width_v_upper, width_v_lower)
        if rect_a is None or self._tile_split_fov_rect_cache is None:
            overlap = np.zeros(self.n_uavs, dtype=np.int64)
            for uav_index in range(self.n_uavs):
                self._update_in_center_from_heading(uav_index)
                in_rect = self._current_in_rect(
                    width_horizon[uav_index],
                    width_v_upper[uav_index],
                    width_v_lower[uav_index],
                )
                fov_rect = self._fov_rect_for_uav(uav_index)
                overlap[uav_index] = self._count_rect_overlap(in_rect, fov_rect)
            return overlap

        fov_rect = np.asarray(self._tile_split_fov_rect_cache[step_idx], dtype=np.int64)
        rect_b = (
            fov_rect[:, 0],
            fov_rect[:, 1],
            fov_rect[:, 2],
            fov_rect[:, 3],
        )
        return self._count_rect_overlap_vectorized(rect_a, rect_b)

    def get_in_out_masks(self, width_horizon, width_v_upper, width_v_lower, wrap_horizontal=True):
        # center is the expected mean you already compute in _update_in_center_from_heading
        # so convert that mean angles to (u,v) once and store, or recompute here.
        _ = wrap_horizontal
        in_mask = self._rect_mask_from_spec(
            *self._current_in_rect(width_horizon, width_v_upper, width_v_lower)
        )
        out_mask = ~in_mask
        return in_mask, out_mask


    def _get_obs(self):
        """
        全エージェントの観測をベクトル形式でまとめて返す。
        Returns:
            np.ndarray: shape (n_uavs, obs_dim)
        """
        direct_p2u = np.asarray(np.diag(self.p2u_distance), dtype=np.float64) / self.scale_distance
        direct_angle = np.asarray(np.diag(self.angles_deg), dtype=np.float64) / self.scale_degree
        throughput = np.asarray(self.total_transmission_rate_obs, dtype=np.float64) / self.scale_transmission_rate
        quality = np.asarray(self.prev_quality_log_obs, dtype=np.float64)
        stall_flag = np.asarray(self.prev_stall_flag_obs, dtype=np.float64)
        success_flag = 1.0 - stall_flag

        if self.obs_mode == "compact":
            return np.stack(
                [direct_p2u, direct_angle, throughput, quality, success_flag],
                axis=1,
            ).astype(np.float32, copy=False)

        relay_active = np.asarray(self.relay_actions, dtype=np.float64)
        relay_partner = np.asarray(self.relay_uav_candidate[:, 0], dtype=np.int64)

        relay_p2u = (
            np.asarray(self.p2u_distance[self._uav_indices, relay_partner], dtype=np.float64) / self.scale_distance
        )
        relay_u2u = (
            np.asarray(self.u2u_distance[self._uav_indices, relay_partner], dtype=np.float64) / self.scale_distance
        )
        relay_angle = (
            np.asarray(self.angles_deg[self._uav_indices, relay_partner], dtype=np.float64) / self.scale_degree
        )

        obs = np.stack(
            [
                np.where(relay_active > 0.5, 0.0, direct_p2u),
                np.where(relay_active > 0.5, 0.0, direct_angle),
                relay_active,
                throughput,
                quality,
                success_flag,
                np.where(relay_active > 0.5, relay_p2u, 0.0),
                np.where(relay_active > 0.5, relay_u2u, 0.0),
                np.where(relay_active > 0.5, relay_angle, 0.0),
            ],
            axis=1,
        )
        return obs.astype(np.float32, copy=False)

    def _get_obs_agent(self, agent_number):
        obs = []
        # los_flag = 1.0 if self.los_state_p2u[agent_number, agent_number] else 0.0
        stall_flag = float(self.prev_stall_flag_obs[agent_number])
        success_flag = 1.0 - stall_flag
        relay_active = bool(self.relay_actions[agent_number])
        if self.obs_mode == "compact":
            obs.extend([
                self.p2u_distance[agent_number][agent_number] / self.scale_distance,
                self.angles_deg[agent_number][agent_number] / self.scale_degree,
                self.total_transmission_rate_obs[agent_number] / self.scale_transmission_rate,
                float(self.prev_quality_log_obs[agent_number]),
                float(success_flag),
            ])
            return obs

        obs.extend([
            0.0 if relay_active else self.p2u_distance[agent_number][agent_number] / self.scale_distance,
            0.0 if relay_active else self.angles_deg[agent_number][agent_number] / self.scale_degree,
            float(self.relay_actions[agent_number]),
            self.total_transmission_rate_obs[agent_number] / self.scale_transmission_rate,
            float(self.prev_quality_log_obs[agent_number]),
            float(success_flag),
        ])
        if not relay_active:
            obs.extend([0.0, 0.0, 0.0])
            return obs
        for relay_uav in self.relay_uav_candidate[agent_number]:
            obs.extend([
                self.p2u_distance[agent_number][relay_uav] / self.scale_distance,
                self.u2u_distance[agent_number][relay_uav] / self.scale_distance,
                self.angles_deg[agent_number][relay_uav] / self.scale_degree,
            ])
        return obs

    def _get_done(self):
        done_flag = self.steps >= self.episode_limit
        return np.full((self.n_uavs,), done_flag, dtype=bool) 

    def _get_reward(self):
        if self.shared_reward:
            # Average reward
            reward_avg = np.sum(self.reward) / self.n_uavs
            return np.full((self.n_uavs, 1), reward_avg, dtype=np.float32)
        else:
            return np.asarray(self.reward, dtype=np.float32).reshape(self.n_uavs, 1)

    def _get_share_obs_size(self):
        return self.obs_num_agent * self.n_uavs
        
    def get_stats(self):
        def normalize(val):
            return val / self.episode_limit / self.n_uavs

        def compute_qoe():            
            qoe_sum = (
                self.stats_bitrate_reward 
                - self.stats_spatial_jitter_penalty 
                - self.stats_temporal_jitter_penalty
                - self.stats_stall_penalty
                )
            qoe = qoe_sum / self.episode_limit / self.n_uavs
            return qoe                

        if self.encoding_mode == "single_qp":
            return {
                "relay_count": normalize(self.n_relay_stats),
                "transmission_rate": normalize(self.stats_transmission_rate),
                "qp": normalize(self.stats_qp),
                "sent_completion_count": normalize(self.stats_n_sent_tiles),
                "bitrate_reward": normalize(self.stats_bitrate_reward),
                "spatial_jitter_penalty": normalize(self.stats_spatial_jitter_penalty),
                "temporal_jitter_penalty": normalize(self.stats_temporal_jitter_penalty),
                "stall_penalty": normalize(self.stats_stall_penalty),
                "QoE": compute_qoe(),
                "steps": self.steps,
            }

        fov_in_ratio_success = (
            self.stats_fov_in_ratio_sum / float(max(self.stats_fov_in_ratio_cnt, 1))
        )

        return {
            "relay_count": normalize(self.n_relay_stats),
            "transmission_rate": normalize(self.stats_transmission_rate),
            "qp_in": normalize(self.stats_in_qp),
            "qp_out": normalize(self.stats_out_qp),
            "in_out_same": normalize(self.stats_in_out_same),
            "fov_in_ratio_success": fov_in_ratio_success,
            "width_horizon": normalize(self.stats_horizon_action),
            "width_upper": normalize(self.stats_vertical_upper_action),
            "width_lower": normalize(self.stats_vertical_lower_action),
            "sent_completion_count": normalize(self.stats_n_sent_tiles),
            "bitrate_reward": normalize(self.stats_bitrate_reward),
            "spatial_jitter_penalty": normalize(self.stats_spatial_jitter_penalty),
            "temporal_jitter_penalty": normalize(self.stats_temporal_jitter_penalty),
            "stall_penalty": normalize(self.stats_stall_penalty),
            "QoE": compute_qoe(),
            "steps": self.steps,
        }

    def render(self):
        raise NotImplementedError

    def close(self):
        pass
