import math
import numpy as np
import argparse
import os
import csv
from typing import Dict, List, Any


class UAVStreamGreedyEnv():
    def __init__(
        self,
        args,
        **kwargs
    ):
        """
        Initialize the UAV Streaming Environment.
        """
        self.debug = False
        self.eps = 1e-12

        self.n_uavs = args.num_agents
        self.episode_limit = args.episode_length
        self.movement_mode = args.movement_mode
        self.delta_t = 1.0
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

        # サブキャリア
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
        self.noise_power = (1.38e-23)*290

        # Noise figure for each link type [dB]
        self.nf_a2a_db = 9.0   # UAV-UAV (A2A)
        self.nf_a2g_db = 5.0   # UAV-pilot (A2G)

        # Linear scale noise figure
        self.nf_a2a_lin = 10 ** (self.nf_a2a_db / 10.0)
        self.nf_a2g_lin = 10 ** (self.nf_a2g_db / 10.0)

        self.psd_limit_w_per_mhz = 10e-3           # 10 mW/MHz
        psd_w_per_hz = self.psd_limit_w_per_mhz / 1e6

        # RB bandwidth [Hz]
        # self.rb_bandwidth = 180.0e3
        self.rb_bandwidth = 180.0e3

        # TX power per RB [W]
        self.tx_power_per_rb = psd_w_per_hz * self.rb_bandwidth

        # number of RBs
        self.n_rb = 50
        if self.n_uavs != 4:
            self.n_rb *= self.n_uavs / 4

        # Free-space path-loss constant term [dB]
        self._fspl_c0_db = 20.0 * np.log10(self.f_c) + 20.0 * np.log10(4.0 * np.pi / self.c_0)
        self._c0_db = float(self._fspl_c0_db)

        # Per-RB TX power (cached)
        self._p_rb = float(self.tx_power_per_rb)

        # Noise power per link type (per RB)
        self._noise_a2g = float(self.noise_power * self.rb_bandwidth * self.nf_a2g_lin)
        self._noise_a2a = float(self.noise_power * self.rb_bandwidth * self.nf_a2a_lin)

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
        # self.bitrate_for_video_quality = self._select_bitrate_array(self.scenario_name)

        self.qp_min = 30
        self.qp_max = 50
        self.qp_levels = self.qp_max - self.qp_min + 1

        # 既存互換：必要なら video_quality_max を41にしておく（離散モードfallback用）
        self.n_qp_actions  = self.qp_levels
        self.tile_share = 1.0 / (self.m_tiles * self.n_tiles)

        if self.scenario_name.lower() == "chicago":
            self._qp_A = 3.31e3
            self._qp_B = 0.163
            self._qp_C = 4.26e2
            self._qp_D = 0.940
        elif self.scenario_name.lower() == "miami":
            self._qp_A = 5.52e3
            self._qp_B = 0.191
            self._qp_C = 1.73e3
            self._qp_D = 0.191
        else:
            raise NameError

        base_min_bps = self._bitrate_full_mbps(self.qp_max) * 1e6  # [bit/s]

        self.qp  = np.zeros(self.n_uavs, dtype=int)

        # --- Precompute per-QP tile bitrate table (QP=30..50) ---
        qps = np.arange(self.qp_min, self.qp_max + 1, dtype=np.float64)

        # full-frame bitrate [Mbps] from your fitted model (vectorized)
        full_mbps = (self._qp_A * np.exp(-self._qp_B * qps) +
                    self._qp_C * np.exp(-self._qp_D * qps))

        # tile bitrate [bps]
        self._tile_br_table = full_mbps * 1e6 * self.tile_share  # shape (21,)

        # reference tile bitrate is QP_max (coarsest)
        self.reference_qp = self.qp_max
        self.reference_bitrate = float(self._tile_br_table[self.reference_qp - self.qp_min])

        # util table: log(tile_bitrate / reference_bitrate)
        self._util_table = np.log((self._tile_br_table + self.eps) / (self.reference_bitrate + self.eps))

        self.theta_H = np.deg2rad(float(getattr(args, "theta_H_deg", 100.0)))  # [rad]
        phi_S_mag = float(getattr(args, "phi_S_deg", 70.0))
        self.phi_S = -np.deg2rad(abs(phi_S_mag))  # south is negative, φS ∈ [-π/2, 0]
        self.phi_N =  np.deg2rad(float(getattr(args, "phi_N_deg", 10.0)))      # north is positive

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

        # Prediction error history (signed: pred - real) over steps
        self.pred_error_hist = []

        M = self.m_tiles
        N = self.n_tiles

        self.n_a2a_sbcr_relay = np.zeros((self.n_uavs, self.n_uavs), dtype=int)
        self.n_a2g_sbcr_relay = np.zeros((self.n_uavs, self.n_uavs), dtype=int)

        # n_gh = 12
        # self.x_gh, self.w_gh = hermgauss(n_gh)
        # n_lg = 12
        # self.x_lg, self.w_lg = laggauss(n_lg)

        self.total_transmission_rate        = np.zeros(self.n_uavs, dtype=np.float64)
        self.total_transmission_rate_obs   = np.zeros(self.n_uavs, dtype=np.float64)

        self._link_capacity_last = np.zeros(self.n_uavs, dtype=np.float64)
        self.relay_tdd_beta = np.zeros(self.n_uavs, dtype=np.float64)

        self.p2u_distance_prev = np.zeros((self.n_uavs, self.n_uavs), dtype=np.float64)
        self.u2u_distance_prev = np.zeros((self.n_uavs, self.n_uavs), dtype=np.float64)
        self.sf_p2u_db_prev    = np.zeros((self.n_uavs, self.n_uavs), dtype=np.float64)
        self.sf_u2u_db_prev    = np.zeros((self.n_uavs, self.n_uavs), dtype=np.float64)
        self.agent_relay_flag   = np.zeros(self.n_uavs, dtype=bool)
        self.relay_actions      = np.zeros(self.n_uavs, dtype=int)
        self.relay_uav          = np.zeros(self.n_uavs, dtype=int)

        self.scale_distance = args.area_side
        self.scale_degree = 90.0
        self.scale_transmission_rate = 2.0e6

        self.uav_speed_mps = 5.0  # 1ステップ=1秒想定の単位[m/step]
        self.sweep_lane_x  = np.zeros(self.n_uavs, dtype=float)  # 各UAVのレーンx
        self.sweep_dir_up  = np.ones (self.n_uavs, dtype=bool)   # True: +y（上向き）
        self.uav_destination = np.zeros((self.n_uavs, 3))
        self._shuffle_speed = np.zeros(self.n_uavs)

        self.hotspot_types   = None        # 各UAVのパターン種別 "ES" / "Contour"
        self.hotspot_centers = None        # (n_uavs, 2)
        self.hotspot_traj    = None        # (episode_limit+1, n_uavs, 2)
        self._hotspot_t_idx  = 0           # precomputed traj の時間インデックス

        self.safety_param = args.safety_param

    def seed(self, seed=None):
        if seed is None:
            np.random.seed(1)
        else:
            np.random.seed(seed)

    def reset(self):
        # initialize episode
        self.steps = 0
        self.prev_quality_log_obs[:] = 0.0
        self.prev_stall_flag_obs[:]  = 0.0
        self.previous_fov_bitrate_mean.fill(0.0) # 1ステップ前のFoV内の平均動画品質
        self.n_relay_stats = 0
        self.stats_transmission_rate = 0
        self.stats_qp  = 0
        self.stats_n_sent_tiles = 0
        self.stats_bitrate_reward = 0
        self.stats_temporal_jitter_penalty = 0
        self.stats_spatial_jitter_penalty = 0
        self.stats_stall_penalty = 0
        self.stats_horizon_action = 0
        self.stats_vertical_north_action = 0
        self.stats_vertical_south_action = 0
        self.pred_error_hist = []
        # self.util_hist = [[-1e9]*self.W_peak for _ in range(self.n_uavs)]
        # self.u_peak = np.zeros(self.n_uavs)

        if self.movement_mode == "sweep":
            # --- 既存: スイープモード（従来コードのまま） ---
            idx = np.arange(self.n_uavs, dtype=float)
            self.sweep_lane_x = (idx + 1.0) / (self.n_uavs + 1.0) * float(self.area_length)

            self.pilot_positions[:, 0] = self.area_length / 2.0
            self.pilot_positions[:, 1] = 0.0
            self.pilot_positions[:, 2] = 0.0

            self.uav_positions[:, 0] = self.sweep_lane_x
            self.uav_positions[:, 1] = np.random.uniform(
                0.0, self.area_width, size=self.n_uavs
            )
            self.uav_positions[:, 2] = np.random.uniform(
                self.z_UAV_low, self.z_UAV_upper, size=self.n_uavs
            )

            self.sweep_dir_up[:]      = True
            self.uav_velocities[:, 0] = 0.0
            self.uav_velocities[:, 1] = float(self.uav_speed_mps)
            self.uav_velocities[:, 2] = 0.0
        else:
            # --- Hotspot SAR: ES + 90° Contour mix ---
            # パイロットは全員 (500, 0, 0) （= area_side/2, 0）
            self.pilot_positions[:, 0] = np.random.uniform(0, self.area_length, size=self.n_uavs)
            self.pilot_positions[:, 1] = np.random.uniform(0, self.area_width, size=self.n_uavs)
            self.pilot_positions[:, 2] = 0.0

            # 事前に 2D トラジェクトリを全エピソード分生成
            self._init_hotspot_paths()

            # t=0 の位置
            self.uav_positions[:, 0] = self.hotspot_traj[0, :, 0]
            self.uav_positions[:, 1] = self.hotspot_traj[0, :, 1]
            self.uav_positions[:, 2] = np.random.uniform(self.z_UAV_low, self.z_UAV_upper, size=self.n_uavs)

            # t=0→1 の速度を設定
            delta = self.hotspot_traj[1, :, :] - self.hotspot_traj[0, :, :]
            self.uav_velocities[:, 0] = delta[:, 0] / self.delta_t
            self.uav_velocities[:, 1] = delta[:, 1] / self.delta_t
            self.uav_velocities[:, 2] = 0.0

            vnorm = np.linalg.norm(self.uav_velocities[:, :2], axis=1, keepdims=True)
            safe  = np.where(vnorm > 0, vnorm, 1.0)
            self.uav_heading = self.uav_velocities[:, :2] / safe

            self._hotspot_t_idx = 0  # いま traj[0] にいる想定

        # まず t=0 の位置でチャネルを初期化
        self._update_distances_angles()
        self._init_los_markov()
        self._init_shadowing()

        # t=0 のチャネルを「ひとつ前」として保存
        # self.p2u_distance_prev = self.p2u_distance.copy()
        # self.u2u_distance_prev = self.u2u_distance.copy()
        # --- "prev" を t=0 で初期化（遅延CSIの初期値） ---
        self.p2u_distance_prev = self.p2u_distance.copy()
        self.u2u_distance_prev = self.u2u_distance.copy()
        self.sf_p2u_db_prev    = self.sf_p2u_db.copy()
        self.sf_u2u_db_prev    = self.sf_u2u_db.copy()
        self.los_state_p2u_prev = self.los_state_p2u.copy()
        self._last_uav_positions = self.uav_positions.copy()

        # --- reset直後のスロット(t=0)のスループット推定/実現を作る ---
        self.greedy_rb_equal_allocation_with_relay(self.n_rb)
        self.total_transmission_rate     = self._link_capacity_last.copy()
        self.total_transmission_rate_obs = self._link_capacity_pred_last.copy()

        return

    def step(self):
        # relay stats (this uses last step's relay decision)
        self.n_relay_stats += int(self.agent_relay_flag.sum())

        # realized throughput from last scheduling (this slot's realized)
        self.total_transmission_rate = self._link_capacity_last.copy()
        self.stats_transmission_rate += float(np.sum(self.total_transmission_rate))

        # ---- Greedy QP selection using predicted throughput (this slot's prediction) ----
        # NOTE: total_transmission_rate_obs was set at the end of the previous step
        eta = self.safety_param  # you can store from args
        qp = self._select_qp_greedy_from_pred_rate(self.total_transmission_rate_obs, eta)
        self.qp[:] = qp
        self.stats_qp += int(qp.sum())

        idx = qp - self.qp_min
        br_tile = self._tile_br_table[idx]
        required = br_tile * float(self.n_all_tiles)

        rate = self.total_transmission_rate
        stall = rate < required

        self.reward.fill(0.0)

        if np.any(stall):
            self.reward[stall] -= self.stall_penalty
            self.stats_stall_penalty += float(np.count_nonzero(stall)) * float(self.stall_penalty)
            self.prev_stall_flag_obs[stall] = 1.0
            self.previous_fov_bitrate_mean[stall] = 0.0

        success = ~stall
        if np.any(success):
            util = self._util_table[idx[success]]
            self.reward[success] += util * self.weight_utility_reward
            self.stats_bitrate_reward += float(util.sum()) * float(self.weight_utility_reward)

            if self.weight_temporal_jitter > 0.0:
                prev_q = self.prev_quality_log_obs[success]
                prev_stalled = (self.prev_stall_flag_obs[success] > 0.5)
                pen = np.abs(util - prev_q) * self.weight_temporal_jitter
                pen[prev_stalled] = 0.0
                self.reward[success] -= pen
                self.stats_temporal_jitter_penalty += float(pen.sum())

            self.prev_quality_log_obs[success] = util
            self.prev_stall_flag_obs[success] = 0.0
            self.previous_fov_bitrate_mean[success] = br_tile[success]
            self.stats_n_sent_tiles += int(np.count_nonzero(success))

        if self.shared_reward:
            rmean = float(np.mean(self.reward))
            self.reward[:] = rmean

        reward_n = self.reward.astype(np.float32).reshape(self.n_uavs, 1)

        # --- prediction error (signed): pred - real for this slot ---
        # total_transmission_rate_obs is prediction for current slot
        # total_transmission_rate is realized for current slot
        err = (self.total_transmission_rate_obs - self.total_transmission_rate).astype(np.float64)
        self.pred_error_hist.extend(err.tolist())

        self.steps += 1
        episode_finished = bool(self.steps >= self.episode_limit)
        done_n = self._get_done()
        info_n = {
            "stats": self.get_stats(),
            "individual_reward": self.reward.copy(),
            "episode_done": episode_finished
        }

        # advance channel / mobility (same as before)
        self.p2u_distance_prev = self.p2u_distance.copy()
        self.u2u_distance_prev = self.u2u_distance.copy()
        self.sf_p2u_db_prev    = self.sf_p2u_db.copy()
        self.sf_u2u_db_prev    = self.sf_u2u_db.copy()
        self.los_state_p2u_prev = self.los_state_p2u.copy()
        self._last_uav_positions = self.uav_positions.copy()

        self._move_uavs()
        self._update_distances_angles()
        self._update_los_markov_step()
        self._update_shadowing_step()

        # scheduling for NEXT slot: produces _link_capacity_last (realized next time)
        # and _link_capacity_pred_last (prediction for next time)
        self.greedy_rb_equal_allocation_with_relay(self.n_rb)
        self.total_transmission_rate_obs = self._link_capacity_pred_last.copy()

        return reward_n, np.array(done_n), info_n


    def _select_qp_greedy_from_pred_rate(self, rate_pred: np.ndarray, eta: float) -> np.ndarray:
        """
        Choose QP greedily using ONLY predicted throughput (rate_pred).
        Assumption: we can use eta * rate_pred as the available video bitrate budget.

        Args:
            rate_pred: (U,) predicted throughput [bps] for the current slot
            eta: safety/utilization factor in (0,1]

        Returns:
            qp: (U,) chosen QP values in [qp_min, qp_max]
        """
        U = int(self.n_uavs)
        eta = float(np.clip(eta, 0.0, 1.0))

        budget = np.maximum(eta * rate_pred, 0.0)  # (U,)

        # Required full-frame bitrate for each QP: (L,)
        # L = qp_levels = qp_max-qp_min+1
        req_per_qp = self._tile_br_table * float(self.n_all_tiles)

        # Feasibility matrix: (U, L)
        feasible = req_per_qp[None, :] <= budget[:, None]

        # If feasible exists, pick the FIRST feasible QP index (smallest QP => highest quality)
        has_any = feasible.any(axis=1)
        idx = np.where(has_any, feasible.argmax(axis=1), len(req_per_qp) - 1)

        qp = (self.qp_min + idx).astype(np.int64)
        return qp

    def _bitrate_full_mbps(self, qp):
        qp = float(np.clip(qp, self.qp_min, self.qp_max))
        bitrate = float(self._qp_A) * math.exp(-float(self._qp_B) * qp) \
                    + float(self._qp_C) * math.exp(-float(self._qp_D) * qp)
        return bitrate

    def _tile_bitrate_bps(self, qp):
        # フルフレームMbps → タイルbps
        return self._bitrate_full_mbps(qp) * 1e6 * self.tile_share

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
        self.los_state_p2u = (np.random.rand(*pi0.shape) < pi0)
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

        U = np.random.rand(*pi_cur.shape)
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
        tmp = np.random.normal(muL, sigL, size=(N, N))
        self.sf_u2u_db = 0.5 * (tmp + tmp.T)
        np.fill_diagonal(self.sf_u2u_db, 0.0)

        # P2U は LoS状態で切替
        mean_mat = np.where(self.los_state_p2u, muL, muN)
        std_mat  = np.where(self.los_state_p2u, sigL, sigN)
        self.sf_p2u_db = np.random.normal(mean_mat, std_mat)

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

        Z = np.random.normal(size=(N, N))

        # MS-AR1 update: keep correlation of (eta - mu_prev), then shift to mu_cur
        self.sf_p2u_db = mean_cur \
            + rho_p * (self.sf_p2u_db - mean_prev) \
            + np.sqrt(np.maximum(1.0 - rho_p**2, 0.0)) * sig_cur * Z

        # ---- U2U (LoS assumption): dual mobility product correlation + reciprocity ----
        rho_u = np.exp(-disp / self.sf_corr_dist_los_m)      # (N,)
        rho_u2u = rho_u[:, None] * rho_u[None, :]           # (N, N)

        Zu = np.random.normal(size=(N, N))
        Zu = np.triu(Zu, 1)
        Zu = Zu + Zu.T
        np.fill_diagonal(Zu, 0.0)

        self.sf_u2u_db = muL \
            + rho_u2u * (self.sf_u2u_db - muL) \
            + np.sqrt(np.maximum(1.0 - rho_u2u**2, 0.0)) * sigL * Zu

        # Enforce exact symmetry (recommended)
        self.sf_u2u_db = 0.5 * (self.sf_u2u_db + self.sf_u2u_db.T)
        np.fill_diagonal(self.sf_u2u_db, 0.0)


    def _snr_p2u_1rb(self, i_uav: int, j_pilot: int, use_prev: bool = False) -> float:
        """
        Compute SNR for a single RB on P2U link: tx UAV i_uav -> pilot j_pilot.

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

        # Received power [W] and SNR
        rx_pow = self._p_rb * (10.0 ** (-pl_db / 10.0))
        snr = rx_pow / self._noise_a2g
        return max(float(snr), self.eps)

    def _snr_u2u_1rb(self, i_tx: int, j_rx: int, use_prev: bool = False) -> float:
        """
        Compute SNR for a single RB on U2U link: tx UAV i_tx -> rx UAV j_rx.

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

        rx_pow = self._p_rb * (10.0 ** (-pl_db / 10.0))
        snr = rx_pow / self._noise_a2a
        return max(float(snr), self.eps)


    def _move_uavs(self):
        """
        1ステップ分だけUAV群の位置を更新するユーティリティ。
        既存ロジックの完全移植（挙動は不変）:
        - shuffle: そのまま等速で移動（境界クリップなし：元コード準拠）
        - sweep  : レーンx上でy方向に等速。端で方向反転＆座標クリップ。
        変更する属性:
        - self.uav_positions
        - self.uav_velocities（sweep時にy速度を都度セット）
        - self.sweep_dir_up   （sweep時に端到達で反転）
        """
        # if self.movement_mode == "shuffle":
        #     # 1) 位置更新（等速）
        #     self.uav_positions += self.uav_velocities

        #     # 2) 壁で反射（鏡映）。はみ出した分はクリップして反転
        #     Lx = float(self.area_length)
        #     Ly = float(self.area_width)

        #     x = self.uav_positions[:, 0]
        #     y = self.uav_positions[:, 1]
        #     vx = self.uav_velocities[:, 0]
        #     vy = self.uav_velocities[:, 1]

        #     # X方向
        #     hit_left  = x < 0.0
        #     hit_right = x > Lx
        #     if np.any(hit_left):
        #         x[hit_left]  = 0.0
        #         vx[hit_left] = -vx[hit_left]    # 速度反転
        #     if np.any(hit_right):
        #         x[hit_right]  = Lx
        #         vx[hit_right] = -vx[hit_right]

        #     # Y方向
        #     hit_bottom = y < 0.0
        #     hit_top    = y > Ly
        #     if np.any(hit_bottom):
        #         y[hit_bottom]  = 0.0
        #         vy[hit_bottom] = -vy[hit_bottom]
        #     if np.any(hit_top):
        #         y[hit_top]  = Ly
        #         vy[hit_top] = -vy[hit_top]

        #     self.uav_positions[:, 0] = x
        #     self.uav_positions[:, 1] = y
        #     self.uav_velocities[:, 0] = vx
        #     self.uav_velocities[:, 1] = vy

        #     # 3) 見かけの“向き”も更新（任意：解析したいなら）
        #     vnorm = np.linalg.norm(self.uav_velocities[:, :2], axis=1, keepdims=True)
        #     safe  = np.where(vnorm > 0, vnorm, 1.0)
        #     self.uav_heading = self.uav_velocities[:, :2] / safe

        #     return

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
        vertical = (np.random.rand() < 0.5)

        if vertical:
            # fixed x, move along y
            x0 = np.random.uniform(0.0, Lx)
            if np.random.rand() < 0.5:
                start = np.array([x0, 0.0], dtype=float)
                dvec  = np.array([0.0, 1.0], dtype=float)  # up
                max_len = Ly
            else:
                start = np.array([x0, Ly], dtype=float)
                dvec  = np.array([0.0, -1.0], dtype=float) # down
                max_len = Ly
        else:
            # fixed y, move along x
            y0 = np.random.uniform(0.0, Ly)
            if np.random.rand() < 0.5:
                start = np.array([0.0, y0], dtype=float)
                dvec  = np.array([1.0, 0.0], dtype=float)  # right
                max_len = Lx
            else:
                start = np.array([Lx, y0], dtype=float)
                dvec  = np.array([-1.0, 0.0], dtype=float) # left
                max_len = Lx

        path = np.zeros((n_steps, 2), dtype=float)
        path[0] = start

        traveled = 0.0
        for k in range(1, n_steps):
            nxt = path[k-1] + dvec * speed
            traveled += speed

            # clip into bounds
            nxt[0] = np.clip(nxt[0], 0.0, Lx)
            nxt[1] = np.clip(nxt[1], 0.0, Ly)
            path[k] = nxt

            # if reached (or exceeded) opposite boundary, stay there
            if traveled >= max_len - 1e-9:
                if k < n_steps - 1:
                    path[k+1:] = path[k]
                break

        return path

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
            theta1 = np.random.uniform(0.0, 2.0 * math.pi)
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

            u2 = good_u2[np.random.randint(len(good_u2))]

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

        x = np.random.uniform(margin, self.area_length - margin)
        y = np.random.uniform(margin, self.area_width  - margin)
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
        if mode not in ("es", "ts", "mix"):
            raise NameError

        for i in range(self.n_uavs):
            # Decide ES / TS
            if mode == "es":
                ptype = "ES"
            elif mode == "ts":
                ptype = "TS"
            else:
                ptype = "ES" if (np.random.rand() < 0.5) else "TS"

            self.hotspot_types[i] = ptype

            path2d = None
            center = None

            for _ in range(max_trials):
                if ptype == "ES":
                    center = self._sample_hotspot_center("ES")
                    path2d = self._generate_es_path(center, n_steps=n_steps)
                else:
                    # TS does not need a "center"; start is on boundary
                    path2d = self._generate_ts_path(n_steps=n_steps, speed=self.uav_speed_mps)
                    center = path2d[0].copy()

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

    def greedy_rb_equal_allocation_with_relay(self, n_rb: int):
        """
        Baseline (separate method):
        - Relay selection: greedy (using delayed CSI via use_prev=True)
        - RB sharing: equal across agents (continuous split), i.e., f_j = 1/U

        Notes:
        - This is NOT max-min fairness. It equalizes RB share, not throughput.
        - Prediction uses delayed shadowing; realization uses current shadowing.
        """
        U = int(self.n_uavs)
        K = float(n_rb)

        # Equal RB share (continuous)
        f = np.full(U, 1.0 / float(U), dtype=np.float64)

        best_relay = np.arange(U, dtype=int)
        relay_mode = np.zeros(U, dtype=int)
        c_dec = np.zeros(U, dtype=np.float64)

        # ---- 1) Decision (prev) : choose best relay per flow j ----
        for j in range(U):
            # Direct: tx=j -> pilot=j
            snr_dir = self._snr_p2u_1rb(i_uav=j, j_pilot=j, use_prev=True)
            c_best = self.rb_bandwidth * math.log2(1.0 + snr_dir)
            i_best = j  # direct by default

            # Relay candidates i != j
            for i in range(U):
                if i == j:
                    continue
                snr_u2u = self._snr_u2u_1rb(i_tx=j, j_rx=i, use_prev=True)      # j -> i
                snr_p2u = self._snr_p2u_1rb(i_uav=i, j_pilot=j, use_prev=True)  # i -> pilot(j)

                r1 = self.rb_bandwidth * math.log2(1.0 + snr_u2u)
                r2 = self.rb_bandwidth * math.log2(1.0 + snr_p2u)

                # Half-duplex decode-and-forward equivalent (harmonic mean)
                c_relay = (r1 * r2) / max(r1 + r2, self.eps)

                if c_relay > c_best:
                    c_best = c_relay
                    i_best = i

            best_relay[j] = i_best
            relay_mode[j] = 0 if (i_best == j) else 1
            c_dec[j] = c_best

        # Predicted throughput (slot t+1 estimate) using delayed CSI-based decision metric
        # R_pred[j] = f[j] * K * c_dec[j]
        self._link_capacity_pred_last = (f * K * c_dec).astype(np.float64)

        # ---- 2) Realization (current) : evaluate achieved rate with fixed best_relay ----
        c_real = np.zeros(U, dtype=np.float64)
        for j in range(U):
            i_best = int(best_relay[j])
            if i_best == j:
                snr_dir = self._snr_p2u_1rb(i_uav=j, j_pilot=j, use_prev=False)
                c_real[j] = self.rb_bandwidth * math.log2(1.0 + snr_dir)
            else:
                snr_u2u = self._snr_u2u_1rb(i_tx=j, j_rx=i_best, use_prev=False)
                snr_p2u = self._snr_p2u_1rb(i_uav=i_best, j_pilot=j, use_prev=False)

                r1 = self.rb_bandwidth * math.log2(1.0 + snr_u2u)
                r2 = self.rb_bandwidth * math.log2(1.0 + snr_p2u)
                c_real[j] = (r1 * r2) / max(r1 + r2, self.eps)

        achieved_R = (f * K * c_real).astype(np.float64)

        # ---- 3) Write back states (same style as existing method) ----
        self.agent_relay_flag[:] = (relay_mode == 1)
        self.relay_uav[:] = best_relay
        self.relay_actions[:] = relay_mode
        self.relay_uav_candidate = best_relay.reshape(-1, 1)

        self._link_capacity_last = achieved_R
        self.rb_share_last = f.copy()

        feasible = True
        return f, achieved_R, feasible, best_relay, relay_mode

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
        M, N = self.m_tiles, self.n_tiles
        vh, hw = self.fov_m_tiles, self.fov_n_tiles

        du = hw / float(N)
        dv = vh / float(M)

        # FoV window start (normalized)
        u0 = u - 0.5 * du
        v0 = v - 0.5 * dv

        # --- keep vertical window inside [0,1-dv]
        # (this keeps exactly vh rows)
        v0 = max(0.0, min(1.0 - dv, v0))

        # --- horizontal wraps naturally
        u0 = u0 % 1.0

        # Start indices (tile boundaries are k/M, k/N)
        r_start = int(math.floor((v0 + self.eps) * M))
        r_start = max(0, min(M - vh, r_start))
        rows = np.arange(r_start, r_start + vh, dtype=int)

        c_start = int(math.floor((u0 + self.eps) * N)) % N
        cols = (c_start + np.arange(hw, dtype=int)) % N

        mask = np.zeros((M, N), dtype=bool)
        mask[np.ix_(rows, cols)] = True

        # sanity check (optional)
        # assert int(mask.sum()) == vh * hw
        return mask

    def generate_fov_matrix(self, uav_index: int):
        """
        Aerial pilot viewing model:
          Eq.(5): θP ~ N(θU, (θH/1.96)^2)
          Eq.(6): φP = φU w.p. pφ, else φP ~ N(φU + (φN+φS)/2, (|φN-φS|/3.92)^2)
        We additionally truncate vertical samples to [φU+φS, φU+φN] and physical [-pi/2, pi/2].
        """
        theta_u, phi_u = self._uav_heading_angles_rad(uav_index)

        # Horizontal (theta): normal around heading, then wrap to [-pi, pi)
        theta_p = np.random.normal(theta_u, self.theta_sigma)
        theta_p = self._wrap_angle_rad(float(theta_p))

        # Vertical (phi): delta + Gaussian mixture
        if np.random.rand() < self.p_phi:
            phi_p = float(phi_u)
        else:
            mean_phi = float(phi_u + self.phi_bias)
            std_phi = float(self.phi_sigma)

            # Truncate to scan limits and physical limits
            low = max(-math.pi / 2.0, float(phi_u + self.phi_S))
            high = min(math.pi / 2.0, float(phi_u + self.phi_N))
            phi_p = self._sample_trunc_normal(mean=mean_phi, std=std_phi, low=low, high=high)

        u, v = self._angles_to_uv(theta_p, phi_p)
        return self._fov_mask_from_uv(u, v)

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

        # Optional safety: keep vertical center within scan limits (no wrap).
        low  = max(-math.pi / 2.0, float(phi_u + self.phi_S))
        high = min( math.pi / 2.0, float(phi_u + self.phi_N))
        phi_c = float(np.clip(phi_u, low, high))

        u, v = self._angles_to_uv(theta_u, phi_c)
        self._in_center_u = u
        self._in_center_v = v

    def _sample_trunc_normal(self, mean, std, low, high):
        # Guard: invalid interval
        if low >= high:
            raise ValueError("low variable should be lower than high variable")

        while True:
            x = np.random.normal(mean, std)
            if low <= x <= high:
                return float(x)


    def _compute_in_mask(
        self,
        u: float,
        v: float,
        width_horizon: int,
        width_v_north: int,
        width_v_south: int,
    ) -> np.ndarray:
        """
        Build in-mask centered at heading direction in (u,v).
        - Horizontal: wrap
        - Vertical  : no wrap (clipped)
        - For wh>0: grid-line centered (even #tiles)
        - For wh=0: tile-centered (1 tile)
        """
        M, N = self.m_tiles, self.n_tiles
        wh = int(width_horizon)
        wn = int(width_v_north)
        ws = int(width_v_south)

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

        rows = np.arange(r_start, r_start + nrows, dtype=int)
        cols = (c_start + np.arange(ncols, dtype=int)) % N

        mask = np.zeros((M, N), dtype=bool)
        mask[np.ix_(rows, cols)] = True
        return mask

    def get_in_out_masks(self, width_horizon, width_v_north, width_v_south, wrap_horizontal=True):
        # center is the expected mean you already compute in _update_in_center_from_heading
        # so convert that mean angles to (u,v) once and store, or recompute here.
        u = (self._in_center_u % 1.0)
        v = min(max(self._in_center_v, 0.0), 1.0)

        in_mask = self._compute_in_mask(u, v, width_horizon, width_v_north, width_v_south)
        out_mask = ~in_mask
        return in_mask, out_mask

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

        return {
            "relay_count"               : normalize(self.n_relay_stats),
            "transmission_rate"         : normalize(self.stats_transmission_rate),
            "qp"                : normalize(self.stats_qp),
            "sent_completion_count"     : normalize(self.stats_n_sent_tiles),
            "bitrate_reward"            : normalize(self.stats_bitrate_reward),
            "spatial_jitter_penalty"    : normalize(self.stats_spatial_jitter_penalty),
            "temporal_jitter_penalty"    : normalize(self.stats_temporal_jitter_penalty),
            "stall_penalty"             : normalize(self.stats_stall_penalty),
            "QoE"                       : compute_qoe(),
            "steps"                     : self.steps,
            }

    def render(self):
        raise NotImplementedError

    def close(self):
        pass



def run_one_episode(env):
    env.reset()
    while True:
        reward, done, info = env.step()  # Greedy版: step(actions無し)を想定
        if info["episode_done"]:
            return info["stats"], list(env.pred_error_hist)


def aggregate_stats(stats_list):
    """エピソードごとの stats(dict) を、キーごとに平均と標準偏差へ"""
    if not stats_list:
        return {}, {}
    keys = stats_list[0].keys()
    means, stds = {}, {}
    for k in keys:
        vals = np.array([s[k] for s in stats_list], dtype=float)
        means[k] = float(np.mean(vals))
        stds[k]  = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return means, stds


def eval_greedy_one_seed_use_eval(EnvCls, args, seed: int, n_episodes: int = 128, rank: int = 0):
    """
    RLのuse_evalと同じ seed 付け:
      env.seed(seed * 50000 + rank * 10000)
    その後、seedは入れ直さず reset を128回。
    """
    # RLと合わせるなら args.seed も合わせておくと気分がよい（env内部で使ってなくても）
    args.seed = int(seed)

    env = EnvCls(args)
    seed_eval = int(seed * 50000 + rank * 10000)
    env.seed(seed_eval)  # ✅ ここで1回だけ

    stats_list = []
    qoes = []
    errors_all = []
    for ep in range(n_episodes):
        st, errs = run_one_episode(env)
        stats_list.append(st)
        qoes.append(float(st["QoE"]))
        errors_all.extend(errs)

    stats_mean, stats_std = aggregate_stats(stats_list)

    result = {
        "seed": seed,
        "seed_eval": seed_eval,
        "n_episodes": n_episodes,
        "QoE_mean": float(np.mean(qoes)),
        "QoE_std": float(np.std(qoes, ddof=1)) if len(qoes) > 1 else 0.0,
        "stats_mean": stats_mean,
        "stats_std": stats_std,
        "errors_all": errors_all,
    }
    return result


def eval_greedy_like_rl(make_env, seed: int, n_episodes: int = 128):
    env = make_env()
    env.seed(seed)  # ✅ ここで1回だけ
    qoes = []
    stats_list = []
    errors_all = []
    for ep in range(n_episodes):
        stats, errs = run_one_episode(env)  # resetは中で呼ばれる
        qoes.append(stats["QoE"])
        stats_list.append(stats)
        errors_all.extend(errs)
    return qoes, stats_list, errors_all


def evaluate(n_episodes, make_env, base_seed=None, per_episode_seed=True):
    qoes = []
    stats_list = []
    errors_all = []
    for ep in range(n_episodes):
        env = make_env()
        if base_seed is not None:
            seed = int(base_seed + ep) if per_episode_seed else int(base_seed)
            env.seed(seed)
        stats, errs = run_one_episode(env)
        qoes.append(stats["QoE"])
        stats_list.append(stats)
        errors_all.extend(errs)

    import numpy as np
    stats_mean, stats_std = aggregate_stats(stats_list)

    return {
        "QoE_mean": float(np.mean(qoes)),
        "QoE_std": float(np.std(qoes, ddof=1)) if len(qoes) > 1 else 0.0,
        "QoE_each": qoes,
        "stats_each": stats_list,
        "stats_mean": stats_mean,   # ★ 追加
        "stats_std": stats_std,     # ★ 追加
        "errors_all": errors_all,
    }


def print_seed_result(res):
    print(f"\n========== Greedy (use_eval-compatible) seed={res['seed']} ==========")
    print(f"seed_eval: {res['seed_eval']}  | episodes: {res['n_episodes']}")
    print(f"QoE: {res['QoE_mean']:.6f} ± {res['QoE_std']:.6f}  (std over episodes)")
    print("---- stats mean ± std (over episodes) ----")
    for k in res["stats_mean"].keys():
        mu = res["stats_mean"][k]
        sd = res["stats_std"][k]
        print(f"{k}: {mu:.6f} ± {sd:.6f}")


def summarize_over_5seeds(all_results):
    """
    all_results: list of res dict returned by eval_greedy_one_seed_use_eval()
      res = {
        "seed": ...,
        "QoE_mean": ...,
        "QoE_std": ... (episode-std),
        "stats_mean": {k: mean_over_episodes},
        "stats_std":  {k: std_over_episodes},
        # (optional) "QoE_each", "stats_each" があれば全ep集計もできる
      }
    """

    # ---- A) seed平均（各seedの 128ep平均 をさらに平均）----
    keys = list(all_results[0]["stats_mean"].keys())

    seed_means = {k: np.array([r["stats_mean"][k] for r in all_results], dtype=float) for k in keys}
    seed_mean = {k: float(np.mean(seed_means[k])) for k in keys}
    seed_std  = {k: float(np.std(seed_means[k], ddof=1)) if len(all_results) > 1 else 0.0 for k in keys}

    qoe_seed_means = np.array([r["QoE_mean"] for r in all_results], dtype=float)
    qoe_seed_mean  = float(np.mean(qoe_seed_means))
    qoe_seed_std   = float(np.std(qoe_seed_means, ddof=1)) if len(all_results) > 1 else 0.0

    # ---- B) 全エピソード平均（640epまとめ）----
    # これは all_results に各episodeのリストを持たせる必要がある。
    # もし持ってないならスキップ。
    qoe_all = []
    stats_all = {k: [] for k in keys}
    has_each = all(("QoE_each" in r and "stats_each" in r) for r in all_results)

    if has_each:
        for r in all_results:
            qoe_all.extend([float(x) for x in r["QoE_each"]])
            for st in r["stats_each"]:
                for k in keys:
                    stats_all[k].append(float(st[k]))

        qoe_all = np.array(qoe_all, dtype=float)
        qoe_all_mean = float(np.mean(qoe_all))
        qoe_all_std  = float(np.std(qoe_all, ddof=1)) if len(qoe_all) > 1 else 0.0

        stats_all_mean = {k: float(np.mean(np.array(stats_all[k], dtype=float))) for k in keys}
        stats_all_std  = {k: float(np.std(np.array(stats_all[k], dtype=float), ddof=1)) if len(stats_all[k]) > 1 else 0.0 for k in keys}
    else:
        qoe_all_mean = None
        qoe_all_std = None
        stats_all_mean = None
        stats_all_std = None

    return {
        "A_seed_mean": seed_mean,
        "A_seed_std":  seed_std,
        "A_QoE_seed_mean": qoe_seed_mean,
        "A_QoE_seed_std":  qoe_seed_std,
        "B_all_episode_mean": stats_all_mean,
        "B_all_episode_std":  stats_all_std,
        "B_QoE_all_mean": qoe_all_mean,
        "B_QoE_all_std":  qoe_all_std,
        "keys": keys,
    }


def eval_greedy_one_seed_use_eval(
    EnvCls,
    args,
    seed: int,
    n_episodes: int = 128,
    rank: int = 0,
    episode_rows_out: list = None,  # if provided, append per-episode rows here
    seed_rows_out: list = None      # if provided, append per-seed summary row here
):
    """
    Greedy evaluation compatible with RL's use_eval seeding:
      env.seed(seed * 50000 + rank * 10000)
    Then run reset() repeatedly without reseeding.

    episode_rows_out / seed_rows_out:
      If list is passed, this function appends dict rows for CSV.
    """
    args.seed = int(seed)

    env = EnvCls(args)
    seed_eval = int(seed * 50000 + rank * 10000)
    env.seed(seed_eval)  # seed only once

    stats_list = []
    qoes = []
    errors_all = []

    for ep_idx in range(int(n_episodes)):
        st, errs = run_one_episode(env)  # returns stats dict
        stats_list.append(st)
        qoes.append(float(st.get("QoE", 0.0)))
        errors_all.extend(errs)

        # ---- Per-episode row for CSV ----
        if episode_rows_out is not None:
            row = {
                "scenario_name": str(args.scenario_name),
                "movement_mode": str(args.movement_mode),
                "safety_param": float(args.safety_param),
                "num_agents": int(args.num_agents),
                "episode_length": int(args.episode_length),
                "seed": int(seed),
                "seed_eval": int(seed_eval),
                "episode_idx": int(ep_idx),
            }
            # Copy stats keys into columns
            for k, v in st.items():
                row[str(k)] = float(v) if isinstance(v, (int, float, np.number)) else v
            episode_rows_out.append(row)

    stats_mean, stats_std = aggregate_stats(stats_list)

    result = {
        "seed": seed,
        "seed_eval": seed_eval,
        "n_episodes": n_episodes,
        "QoE_mean": float(np.mean(qoes)),
        "QoE_std": float(np.std(qoes, ddof=1)) if len(qoes) > 1 else 0.0,
        "stats_mean": stats_mean,
        "stats_std": stats_std,
        "errors_all": errors_all,
    }

    # ---- Per-seed summary row for CSV ----
    if seed_rows_out is not None:
        row = {
            "scenario_name": str(args.scenario_name),
            "movement_mode": str(args.movement_mode),
            "safety_param": float(args.safety_param),
            "num_agents": int(args.num_agents),
            "episode_length": int(args.episode_length),
            "seed": int(seed),
            "seed_eval": int(seed_eval),
            "n_episodes": int(n_episodes),
            "QoE_mean": float(result["QoE_mean"]),
            "QoE_std": float(result["QoE_std"]),
        }
        # Store mean/std for each stat as separate columns
        for k in stats_mean.keys():
            row[f"{k}_mean"] = float(stats_mean[k])
            row[f"{k}_std"]  = float(stats_std.get(k, 0.0))
        seed_rows_out.append(row)

    return result



def _ensure_dir(path: str) -> None:
    """Create directory if it does not exist."""
    os.makedirs(path, exist_ok=True)


def write_dict_rows_csv(csv_path: str, rows: List[Dict[str, Any]]) -> None:
    """
    Write list of dict rows to a CSV.
    Fieldnames are computed as the union of all keys (stable ordering).
    """
    if not rows:
        raise ValueError("rows is empty; nothing to write.")

    # Stable field order: meta first (if present), then the rest alphabetically
    preferred = [
        "scenario_name", "movement_mode", "safety_param",
        "num_agents", "episode_length",
        "seed", "seed_eval", "episode_idx"
    ]
    all_keys = set()
    for r in rows:
        all_keys.update(r.keys())

    fieldnames = []
    for k in preferred:
        if k in all_keys:
            fieldnames.append(k)

    # Add remaining keys (sorted for reproducibility)
    for k in sorted(all_keys):
        if k not in fieldnames:
            fieldnames.append(k)

    _ensure_dir(os.path.dirname(csv_path) or ".")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_error_cdf_csv(csv_path: str, errors: List[float]) -> None:
    """
    Write signed error CDF to CSV with columns: error, cdf
    CDF is empirical over sorted errors.
    """
    if not errors:
        raise ValueError("errors is empty; nothing to write.")

    errs = np.array(errors, dtype=np.float64)
    errs = np.sort(errs)
    n = len(errs)
    cdf = (np.arange(1, n + 1, dtype=np.float64) / float(n))

    _ensure_dir(os.path.dirname(csv_path) or ".")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["error", "cdf"])
        for e, p in zip(errs, cdf):
            w.writerow([float(e), float(p)])


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--carrier_frequency", type=float, default=2.0e9)
    parser.add_argument("--weight_temp_jit", type=float, default=0.4)
    parser.add_argument("--weight_space_jit", type=float, default=1.0)
    parser.add_argument("--stall_penalty", type=float, default=15.0)
    parser.add_argument("--area_side", type=float, default=1000.0)
    parser.add_argument("--num_agents", type=int, default=4)
    parser.add_argument("--episode_length", type=int, default=200)
    parser.add_argument("--movement_mode", type=str, default="ts", choices=["ts","es","sweep",])
    parser.add_argument("--scenario_name", type=str, default="chicago")
    parser.add_argument("--seed", type=int, default=1)           # ★ 評価用に追加
    parser.add_argument("--eval_episodes", type=int, default=128) # ★ 回数を外から指定
    parser.add_argument("--safety_param", type=float, default=0.73)


    return parser.parse_args()


args = parse_args()
# make_env = lambda: UAVStreamGreedyEnv(args)
# result = evaluate(n_episodes=100, make_env=make_env, base_seed=12345, per_episode_seed=True)
EnvCls = UAVStreamGreedyEnv
seeds = [1, 2, 3, 4, 5]
all_results = []
episode_rows = []
seed_rows = []
all_errors = []

for s in seeds:
    res = eval_greedy_one_seed_use_eval(
        EnvCls, args, seed=s, n_episodes=128, rank=0,
        episode_rows_out=episode_rows,
        seed_rows_out=seed_rows
    )
    all_results.append(res)
    all_errors.extend(res.get("errors_all", []))
    print_seed_result(res)

# Save CSVs
out_dir = "greedy_csv"
base = f"{args.movement_mode}_{args.scenario_name}_eta{args.safety_param:.2f}"
episodes_csv = os.path.join(out_dir, f"{base}_episodes.csv")
seeds_csv    = os.path.join(out_dir, f"{base}_seeds.csv")
errors_csv   = os.path.join(out_dir, f"{base}_error_cdf.csv")

write_dict_rows_csv(episodes_csv, episode_rows)
write_dict_rows_csv(seeds_csv, seed_rows)
write_error_cdf_csv(errors_csv, all_errors)

print(f"Wrote: {episodes_csv}")
print(f"Wrote: {seeds_csv}")
print(f"Wrote: {errors_csv}")

summary = summarize_over_5seeds(all_results)

print("\n================ 5-seed summary (A: mean over seed-means) ================")
print(f"QoE (seed-mean): {summary['A_QoE_seed_mean']:.6f} ± {summary['A_QoE_seed_std']:.6f}  (std over seeds)")
print("---- stats (seed-mean ± seed-std) ----")
for k in summary["keys"]:
    mu = summary["A_seed_mean"][k]
    sd = summary["A_seed_std"][k]
    print(f"{k}: {mu:.6f} ± {sd:.6f}")

if summary["B_QoE_all_mean"] is not None:
    print("\n================ 5-seed summary (B: mean over all episodes) ================")
    print(f"QoE (all-ep): {summary['B_QoE_all_mean']:.6f} ± {summary['B_QoE_all_std']:.6f}  (std over all episodes)")
