import math
import numpy as np
import gym
from gym import spaces 



class UAVStreamEnv(gym.Env):
    def __init__(
        self,
        args,
        **kwargs
    ):
        """
        Initialize the UAV Streaming Environment.
        """
        self.debug = False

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
        self.fov_m_tiles = 10
        self.fov_n_tiles = 10
        self.all_fov_tiles = self.fov_n_tiles * self.fov_m_tiles
        self.video_quality_max = 7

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
        # self.total_bandwidth = 20.0e6
        self.noise_power = (1.38e-23)*290

        self.psd_limit_w_per_mhz = 10e-3           # 10 mW/MHz
        psd_w_per_hz = self.psd_limit_w_per_mhz / 1e6

        self.sub_bandwidth = 2.0e6  # 例: 2 MHz RU → 2e6
        self.tx_power_per_sc = psd_w_per_hz * self.sub_bandwidth
        self.n_rb = 55

        self.los_corr_dist_m = 50.0  # 相関距離 [m]（既定=50）
        self.los_state_p2u = np.zeros((self.n_uavs, self.n_uavs), dtype=bool)  # [sender i -> pilot j]
        self._last_uav_positions = None       
        self._pi_prev = None 

        self.sf_corr_dist_m = 40.0  # （任意）シャドウ相関距離[m]
        self.sf_u2u_db = np.zeros((self.n_uavs, self.n_uavs))        # UAV→UAV（LoS想定）
        self.sf_p2u_db = np.zeros((self.n_uavs, self.n_uavs))        # UAV→pilot           

        self.pilot_positions = np.zeros((self.n_uavs, 3)) 
        self.uav_positions = np.zeros((self.n_uavs, 3))
        self.uav_heading = np.zeros((self.n_uavs, 2), dtype=float) 
        self.uav_velocities = np.zeros((self.n_uavs, 3))
        self.uav_destination = np.zeros((self.n_uavs, 3))

        self.previous_fov_bitrate_mean = np.zeros(self.n_uavs) # 1ステップ前のFoV内の平均動画品質
        self.prev_util_mean = np.full(self.n_uavs, np.nan, dtype=np.float64)
        self.p_v = 0.3  # 垂直視角が固定値となる確率

        # self.bitrate_for_video_quality = [1028, 2497, 3748, 4940, 6208]  # 各品質レベルに対するタイルのビットレート，35, 40, 45, 50QP
        # [0, 0.44, 0.82, 1.17, 1.49], [4.62]
        self.scenario_name = args.scenario_name
        # self.bitrate_for_video_quality = self._select_bitrate_array(self.scenario_name)

        self.qp_min = 30
        self.qp_max = 50
        self.qp_levels = self.qp_max - self.qp_min + 1

        # 既存互換：必要なら video_quality_max を41にしておく（離散モードfallback用）
        self.video_quality_max = self.qp_levels
        self.n_video_in_actions  = self.video_quality_max
        self.n_video_out_actions = self.video_quality_max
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
        self.min_rate_margin = args.min_rate_margin
        self.R_min_bps = self.min_rate_margin * base_min_bps


        self.qp_in  = np.zeros(self.n_uavs, dtype=int)
        self.qp_out = np.zeros(self.n_uavs, dtype=int)

        # 参照ビットレート（FoV対数効用の分母）：最大QP（=最も粗い画質）に合わせておく
        self.reference_qp = self.qp_max
        self.reference_bitrate = self._tile_bitrate_bps(self.reference_qp)

        self.h_mean = 0
        self.v_mean = -np.pi/180*30
        self.h_var = np.pi/180*50 # 水平方向の分散
        self.v_var = np.pi/180*20 # 垂直方向の分散

        self._in_base_top = 11
        self._in_base_left = 13
        self._in_base_bottom = 2
        self._in_base_right = 22

        self.W_peak = 10

        self.weight_utility_reward = 1.0
        self.weight_spatial_jitter_penalty = args.weight_space_jitter
        self.weight_short_temp_jit = args.weight_short_temp_jit
        self.weight_peak_drop = args.weight_peak_drop
        self.util_hist = [[-1e9]*self.W_peak for _ in range(self.n_uavs)]
        self.stall_penalty = args.stall_penalty

        self.shared_reward = False
        self.steps = 0

        share_obs_dim = self._get_share_obs_size()
        self.share_observation_space = [
            spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(share_obs_dim,), dtype=np.float32
            )
            for _ in range(self.n_uavs)
        ]


        obs_num_agent = 8

        obs_space = spaces.Box(low=-np.inf, high=np.inf,
                            shape=(obs_num_agent,), dtype=np.float32)

        self.observation_space = [obs_space for _ in range(self.n_uavs)]

        self.n_relay_actions = 2


        row_top, row_bottom = sorted((int(self._in_base_top),  int(self._in_base_bottom)))
        col_left, col_right = sorted((int(self._in_base_left), int(self._in_base_right)))
        self._in_center_row_f = 0.5 * (row_top + row_bottom)
        self._in_center_col_f = 0.5 * (col_left + col_right)
        self.n_width_horizon = self.n_tiles // 2 + 1   # 36//2 + 1 = 19
        self.n_width_upper   = int(np.floor(self._in_center_row_f)) + 1           # 7
        self.n_width_lower   = int(np.floor((self.m_tiles - 1) - self._in_center_row_f)) + 1  # 11

        self.action_space = [
            spaces.MultiDiscrete([
                self.n_video_in_actions, self.n_video_out_actions, 
                self.n_width_horizon, self.n_width_upper, self.n_width_lower
                ])
            for _ in range(self.n_uavs)
        ]


        self.n_a2a_sbcr_relay = np.zeros((self.n_uavs, self.n_uavs), dtype=int)
        self.n_a2g_sbcr_relay = np.zeros((self.n_uavs, self.n_uavs), dtype=int)

        # n_gh = 12
        # self.x_gh, self.w_gh = hermgauss(n_gh)
        # n_lg = 12
        # self.x_lg, self.w_lg = laggauss(n_lg)

        self.reward = np.zeros(self.n_uavs)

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
        self.width_horizon      = np.zeros(self.n_uavs, dtype=int)
        self.width_upper        = np.zeros(self.n_uavs, dtype=int)
        self.width_lower        = np.zeros(self.n_uavs, dtype=int)

        self.scale_distance = args.area_side
        self.scale_degree = 90.0
        self.scale_transmission_rate = self.sub_bandwidth

        self.uav_speed_mps = 10.0  # 1ステップ=1秒想定の単位[m/step]
        self.sweep_lane_x  = np.zeros(self.n_uavs, dtype=float)  # 各UAVのレーンx
        self.sweep_dir_up  = np.ones (self.n_uavs, dtype=bool)   # True: +y（上向き）        
        self.uav_destination = np.zeros((self.n_uavs, 3))
        self._shuffle_speed = np.zeros(self.n_uavs)

        self.hotspot_types   = None        # 各UAVのパターン種別 "ES" / "Contour"
        self.hotspot_centers = None        # (n_uavs, 2)
        self.hotspot_traj    = None        # (episode_limit+1, n_uavs, 2)
        self._hotspot_t_idx  = 0           # precomputed traj の時間インデックス


    def seed(self, seed=None):
        if seed is None:
            np.random.seed(1)
        else:
            np.random.seed(seed)

    def reset(self):
        # initialize episode
        self.steps = 0
        self.previous_fov_bitrate_mean = np.zeros(self.n_uavs) # 1ステップ前のFoV内の平均動画品質
        self.prev_util_mean[:] = np.nan
        self.n_relay_stats = 0
        self.stats_transmission_rate = 0
        self.stats_in_qp  = 0
        self.stats_out_qp = 0
        self.stats_out_action = 0
        self.stats_in_out_same = 0
        self.stats_n_sent_tiles = 0
        self.stats_n_sent_in_tiles  = 0
        self.stats_n_sent_out_tiles = 0        
        self.stats_bitrate_reward = 0
        self.stats_short_temp_jitter_penalty = 0
        self.stats_peak_drop_penalty = 0
        self.stats_space_jitter_penalty = 0
        self.stats_stall_penalty = 0
        self.stats_n_stall = 0
        self.stats_horizon_action = 0
        self.stats_upper_action = 0
        self.stats_lower_action = 0
        self.util_hist = [[-1e9]*self.W_peak for _ in range(self.n_uavs)]
        self.u_peak = np.zeros(self.n_uavs)


        if self.movement_mode == "shuffle":
            # --- パイロット: ランダム静止 ---
            self.pilot_positions[:, 0] = np.random.uniform(0.0, self.area_length, size=self.n_uavs)
            self.pilot_positions[:, 1] = np.random.uniform(0.0, self.area_width, size=self.n_uavs)
            self.pilot_positions[:, 2] = 0.0

            # --- UAV: 初期位置＆目的地をランダム、等速ベクトルを決定 ---
            z_const = 0.5 * (self.z_UAV_low + self.z_UAV_upper)
            self.uav_positions[:, 0] = np.random.uniform(0.0, self.area_length, size=self.n_uavs)
            self.uav_positions[:, 1] = np.random.uniform(0.0, self.area_width, size=self.n_uavs)
            self.uav_positions[:, 2] = np.random.uniform(self.z_UAV_low, self.z_UAV_upper, size=self.n_uavs)


            psi = np.random.uniform(0.0, 2*np.pi, size=self.n_uavs)
            self.uav_heading[:, 0] = np.cos(psi)
            self.uav_heading[:, 1] = np.sin(psi)

            v = float(self.uav_speed_mps)
            self.uav_velocities[:, 0] = v * self.uav_heading[:, 0]
            self.uav_velocities[:, 1] = v * self.uav_heading[:, 1]
            self.uav_velocities[:, 2] = 0.0

            # self.uav_destination[:, 0] = np.random.uniform(0.0, self.area_length, size=self.n_uavs)
            # self.uav_destination[:, 1] = np.random.uniform(0.0, self.area_width, size=self.n_uavs)
            # self.uav_positions[:, 2] = np.random.uniform(self.z_UAV_low, self.z_UAV_upper, size=self.n_uavs)

            # # 等速（スカラ） = min(距離/T, v_max)
            # delta = self.uav_destination - self.uav_positions
            # delta[:, 2] = 0.0
            # dist = np.linalg.norm(delta, axis=1)
            # T = max(1, int(self.episode_limit))
            # v_need = dist / float(T)
            # self._shuffle_speed = np.minimum(v_need, float(self.uav_speed_mps))

            # # 方向単位ベクトル × 等速
            # dir_unit = np.divide(delta, dist[:, None],
            #                     out=np.zeros_like(delta),
            #                     where=(dist[:, None] > 0))
            # self.uav_velocities = dir_unit * self._shuffle_speed[:, None]

            # # スイープで使うフラグは未使用化（安全のため初期化）
            # self.sweep_dir_up[:] = True

        elif self.movement_mode == "sweep":
            # --- 既存: スイープモード（従来コードのまま） ---
            idx = np.arange(self.n_uavs, dtype=float)
            # self.sweep_lane_x = (idx + 1.0) / (self.n_uavs + 1.0) * float(self.area_length)

            # self.pilot_positions[:, 0] = self.sweep_lane_x
            self.pilot_positions[:, 0] = self.area_length / 2.0
            self.pilot_positions[:, 1] = 0.0
            self.pilot_positions[:, 2] = 0.0

            z_const = self.uav_altitude_sweep
            self.uav_positions[:, 0] = self.sweep_lane_x
            self.uav_positions[:, 1] = np.random.uniform(0.0, self.area_width, size=self.n_uavs)
            self.uav_positions[:, 2] = z_const

            self.sweep_dir_up[:]      = True
            self.uav_velocities[:, 0] = 0.0
            self.uav_velocities[:, 1] = float(self.uav_speed_mps)
            self.uav_velocities[:, 2] = 0.0
        elif self.movement_mode == "hotspot":
            # --- Hotspot SAR: ES + 90° Contour mix ---
            # パイロットは全員 (500, 0, 0) （= area_side/2, 0）
            self.pilot_positions[:, 0] = self.area_length / 2.0
            self.pilot_positions[:, 1] = 0.0
            self.pilot_positions[:, 2] = 0.0

            # 事前に 2D トラジェクトリを全エピソード分生成
            self._init_hotspot_paths()   # ←後で定義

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
        else:
            raise NameError


        # まず t=0 の位置でチャネルを初期化
        self._update_distances_angles()
        self._init_los_markov()
        self._init_shadowing()

        # t=0 のチャネルを「ひとつ前」として保存
        self.p2u_distance_prev = self.p2u_distance.copy()
        self.u2u_distance_prev = self.u2u_distance.copy()
        self.sf_p2u_db_prev    = self.sf_p2u_db.copy()
        self.sf_u2u_db_prev    = self.sf_u2u_db.copy()

        # 1 ステップ進めて t=1 のチャネルへ
        self._move_uavs()
        self._update_distances_angles()
        self._update_los_markov_step()
        self._update_shadowing_step()

        self.greedy_rb_allocation_with_relay(
            R_min_bps=self.R_min_bps,
            n_rb=self.n_rb,
            use_prev_channel=True,
            use_phase2=True
        )

        # メソッド内で self._link_capacity_last が書き換わる
        self.total_transmission_rate = self._link_capacity_last.copy()

        # reset 直後の観測では「現在(t=1)の容量」をそのまま見せる
        self.total_transmission_rate_obs = self.total_transmission_rate.copy()

        # 以降のロス/シャドウ更新用に「直前位置」を t=1 に合わせる
        self._last_uav_positions = self.uav_positions.copy()

        obs = self._get_obs()
        return obs

    def step(self, actions):
        # print(f"actions: {actions}")
        # Decide relay and subcarrier selections
        self.n_relay_stats += int(self.agent_relay_flag.sum())
        self.reward = np.zeros(self.n_uavs)
      
        self.total_transmission_rate = self._link_capacity_last.copy()
        self.stats_transmission_rate += float(np.sum(self.total_transmission_rate))
        self.reward[:] = 0.0

        # total_transmission_rate = self._link_capacity_last.copy()
        # stats_total_transmission_rate = total_transmission_rate.copy()

        for uav_index in range(self.n_uavs):
            self.qp_in[uav_index]  = int(actions[uav_index][0]) + self.qp_min
            self.qp_out[uav_index] = int(actions[uav_index][1]) + self.qp_min
            self.width_horizon[uav_index]     = int(actions[uav_index][2])
            self.width_upper[uav_index]       = int(actions[uav_index][3])
            self.width_lower[uav_index]       = int(actions[uav_index][4])

            self.stats_out_action       += self.qp_out[uav_index]
            
            self.stats_in_qp       += self.qp_in[uav_index]
            self.stats_out_qp      += self.qp_out[uav_index]
            self.stats_horizon_action   += self.width_horizon[uav_index]
            self.stats_upper_action     += self.width_upper[uav_index]
            self.stats_lower_action     += self.width_lower[uav_index]

            if self.qp_in[uav_index] == self.qp_out[uav_index]:
                self.stats_in_out_same += 1

            in_mask, out_mask = self.get_in_out_masks(
                self.width_horizon[uav_index],
                self.width_upper[uav_index],
                self.width_lower[uav_index],
                wrap_horizontal=True
            )
            n_tiles_in  = int(in_mask.sum())
            n_tiles_out = int(out_mask.sum())

            qp_in  = int(self.qp_in[uav_index])
            qp_out = int(self.qp_out[uav_index])

            br_tile_in_bps  = self._tile_bitrate_bps(qp_in)
            br_tile_out_bps = self._tile_bitrate_bps(qp_out)

            bitrate_in  = br_tile_in_bps  * n_tiles_in
            bitrate_out = br_tile_out_bps * n_tiles_out
            total_required_bitrate = bitrate_in + bitrate_out

            # video stall
            if self.total_transmission_rate[uav_index] < total_required_bitrate:
                self.prev_util_mean[uav_index] = np.nan
                self.previous_fov_bitrate_mean[uav_index] = 0
                self.util_hist[uav_index] = [-1e9]*self.W_peak
                self.reward[uav_index] -= self.stall_penalty
                self.stats_stall_penalty += self.stall_penalty
                continue

            self.stats_n_sent_tiles += 1
            
            # calculate total bitrate of the tiles in FoV
            fov_tiles_matrix = self.generate_fov_matrix()
            tile_bitrate = np.full((self.m_tiles, self.n_tiles), br_tile_out_bps, dtype=np.float64)
            tile_bitrate[in_mask] = br_tile_in_bps
            fov_bitrates = tile_bitrate[fov_tiles_matrix]
            current_bitrate_mean = fov_bitrates.mean()
            
            util = np.log(current_bitrate_mean / self.reference_bitrate)
            self.reward[uav_index] += util * self.weight_utility_reward
            self.stats_bitrate_reward += util * self.weight_utility_reward

            prev = self.prev_util_mean[uav_index]
            if np.isfinite(prev):
                delta = abs(util - prev)
                # temp_pen = delta * delta * self.weight_short_temp_jit
                temp_pen = delta * self.weight_short_temp_jit
                self.reward[uav_index] -= temp_pen
                self.stats_short_temp_jitter_penalty += temp_pen
            self.prev_util_mean[uav_index] = util

            uh = self.util_hist[uav_index]
            uh.append(util); 
            if len(uh) > self.W_peak: uh.pop(0)
            self.u_peak[uav_index] = max(uh)
            gap = self.u_peak[uav_index] - util
            if gap > 0:
                # peak_pen = gap * gap * self.weight_peak_drop
                peak_pen = gap * self.weight_peak_drop
                self.reward[uav_index] -= peak_pen
                self.stats_peak_drop_penalty += peak_pen

            # calculate spatial jitter penalty
            eps = 1e-8
            log_vals = np.log((fov_bitrates + eps) / (self.reference_bitrate + eps))
            # sigma_log = np.std(log_vals)
            # gcv2 = np.exp(sigma_log**2) - 1.0
            # spc_pen = gcv2 * self.weight_spatial_jitter_penalty
            spc_pen = float(np.var(log_vals)) * self.weight_spatial_jitter_penalty
            self.reward[uav_index] -= spc_pen
            self.stats_space_jitter_penalty += spc_pen
                
            self.previous_fov_bitrate_mean[uav_index] = current_bitrate_mean

        if self.shared_reward == True:
            reward_mean = np.mean(self.reward)
            self.reward = np.full_like(self.reward, reward_mean)

        reward_n = np.asarray(self.reward, dtype=np.float32).reshape(self.n_uavs, 1)
        self.steps += 1 
        episode_finished = bool(self.steps >= self.episode_limit)
        done_n = self._get_done()
        info_n = {
            "stats": self.get_stats(),
            "individual_reward": self.reward.copy(),      # shape (n_agents,)
            "episode_done": episode_finished
            }

        # ★ 次ステップの観測用に「今使った容量」を保存
        self.total_transmission_rate_obs = self.total_transmission_rate.copy()

        # チャネルを1ステップ進める
        self.p2u_distance_prev = self.p2u_distance.copy()
        self.u2u_distance_prev = self.u2u_distance.copy()
        self.sf_p2u_db_prev    = self.sf_p2u_db.copy()
        self.sf_u2u_db_prev    = self.sf_u2u_db.copy()
        self._last_uav_positions = self.uav_positions.copy()
        self._move_uavs()
        self._update_distances_angles()
        self._update_los_markov_step()
        self._update_shadowing_step()

        self.greedy_rb_allocation_with_relay(
            R_min_bps=self.R_min_bps,   # reset と同じ値/ベクトルを使う
            n_rb=self.n_rb,
            use_prev_channel=True,
            use_phase2=True
        )

        obs_n = self._get_obs()
        return obs_n, reward_n, np.array(done_n), info_n
  

    def _map01_to_qp(self, x):
        x = float(np.clip(x, 0.0, 1.0))
        n = self.qp_levels
        idx = min(int(np.floor(x * n)), n - 1)
        return self.qp_min + idx


    def _map01_to_index(self, x, n):
        x = float(np.clip(x, 0.0, 1.0))
        return min(int(np.floor(x * n)), n - 1)


    def _bitrate_full_mbps(self, qp):
        qp = float(np.clip(qp, self.qp_min, self.qp_max))
        bitrate = float(self._qp_A) * math.exp(-float(self._qp_B) * qp) \
                    + float(self._qp_C) * math.exp(-float(self._qp_D) * qp)
        return bitrate

    def _tile_bitrate_bps(self, qp):
        # フルフレームMbps → タイルbps
        return self._bitrate_full_mbps(qp) * 1e6 * self.tile_share


    def _select_bitrate_array(self, profile: str) -> np.ndarray:
        """
        ビットレートのプロファイルを名前で切替。
        将来プロファイルを増やす場合は tables にエントリを追加するだけ。
        """
        tables = {
            # 7階調想定（video_quality_max と一致）
            "chicago"   : np.array([3385, 5870, 9723, 15540, 24370, 37717, 57132], dtype=np.float32),
            "miami"     : np.array([1986, 3324, 5915, 11206, 21122, 36706, 56927], dtype=np.float32),
        }

        key = (profile or "chicago").lower()
        if key not in tables:
            key = "chicago"

        arr = tables[key]

        # 安全確認：配列長と品質段数が一致しているか
        if len(arr) != self.video_quality_max:
            raise ValueError(
                f"bitrate array length {len(arr)} != video_quality_max {self.video_quality_max}. "
            )
        return arr


    def _compute_transmission_rate_vector(self) -> np.ndarray:
        """
        TDD半二重モデルでの各UAVの総伝送レート[bit/s]を計算して返す。
        - 直通: self.n_dir[uav] 本のサブキャリアを常時送信
        - リレー: 同じサブキャリア集合を時間分割して2ホップで使用
                  → 1SCあたりの実効レートは r1, r2 の調和平均
        """
        total = np.zeros(self.n_uavs, dtype=np.float64)
        S = int(self.n_agent_subcarriers)  # 1フローあたりのSC本数

        for uav_index in range(self.n_uavs):
            if not self.agent_relay_flag[uav_index]:
                # 直通
                snr = self._snr_p2u_1sc(uav_index, uav_index)
                rate_1sc = self.sub_bandwidth * math.log2(1.0 + snr)
                total[uav_index] = rate_1sc * self.n_dir[uav_index]
            else:
                # リレー: uav_index -> relay_uav[uav_index] -> pilot(uav_index)
                rly = int(self.relay_uav[uav_index])

                snr_a2a = self._snr_u2u_1sc(uav_index, rly)
                snr_a2g = self._snr_p2u_1sc(rly, uav_index)
                r1 = self.sub_bandwidth * math.log2(1.0 + snr_a2a)  # A2A
                r2 = self.sub_bandwidth * math.log2(1.0 + snr_a2g)  # relay→pilot

                denom = r1 + r2
                if denom <= 0.0:
                    total[uav_index] = 0.0
                else:
                    # TDD半二重: 最適βでの1SCあたり容量（調和平均）
                    c_1sc = (r1 * r2) / denom
                    total[uav_index] = S * c_1sc

        return total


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

        # U2U は LoS 前提でOK
        self.sf_u2u_db = np.random.normal(muL, sigL, size=(N, N))

        # P2U は LoS状態で切替
        mean_mat = np.where(self.los_state_p2u, muL, muN)
        std_mat  = np.where(self.los_state_p2u, sigL, sigN)
        self.sf_p2u_db = np.random.normal(mean_mat, std_mat)


    def _update_shadowing_step(self):
        """
        1秒進んだときの“測定済みシャドウイング”を更新。
        簡易AR(1)： eta_new = mu + rho*(eta_old - mu) + sqrt(1-rho^2)*sigma*Z
        """
        N = self.n_uavs
        muL, sigL = self.mean_eta_los,  np.sqrt(self.variance_eta_los)
        muN, sigN = self.mean_eta_nlos, np.sqrt(self.variance_eta_nlos)

        # 送信UAVごとの移動距離
        disp = np.linalg.norm(self.uav_positions - self._last_uav_positions, axis=1)  # (N,)
        rho_p = np.exp(-disp / float(self.sf_corr_dist_m))[:, None]  # (N,1)

        # --- P2U（LoS状態で平均/分散を切替）
        mean_mat = np.where(self.los_state_p2u, muL, muN)
        sig_mat  = np.where(self.los_state_p2u, sigL, sigN)
        Z = np.random.normal(size=(N, N))
        self.sf_p2u_db = mean_mat + rho_p*(self.sf_p2u_db - mean_mat) \
                        + np.sqrt(np.maximum(1.0 - rho_p**2, 0.0)) * sig_mat * Z

        # --- U2U（LoS想定）。相関係数は送信/受信の max 近似でOK
        rho_u2u = np.maximum(rho_p, rho_p.T)
        Zu = np.random.normal(size=(N, N))
        self.sf_u2u_db = muL + rho_u2u*(self.sf_u2u_db - muL) \
                        + np.sqrt(np.maximum(1.0 - rho_u2u**2, 0.0)) * sigL * Zu


    def _snr_p2u_1sc(self, i_uav: int, j_pilot: int, use_prev: bool = False) -> float:
        if use_prev:
            d = max(self.p2u_distance_prev[j_pilot, i_uav], 1.0)
            sf_db = float(self.sf_p2u_db_prev[i_uav, j_pilot])
        else:
            d = max(self.p2u_distance[j_pilot, i_uav], 1.0)
            sf_db = float(self.sf_p2u_db[i_uav, j_pilot])
        c0 = 20*np.log10(self.f_c) + 20*np.log10(4*np.pi / self.c_0)
        pl_db = 20*np.log10(d) + c0 + sf_db
        p_sc = self.tx_power_per_sc
        noise = self.noise_power * self.sub_bandwidth
        snr = (p_sc * 10**(-pl_db/10.0)) / noise
        return max(snr, 1e-15)



    def _snr_u2u_1sc(self, i_tx: int, j_rx: int, use_prev: bool = False) -> float:
        if use_prev:
            d = max(self.u2u_distance_prev[i_tx, j_rx], 1.0)
            sf_db = float(self.sf_u2u_db_prev[i_tx, j_rx])
        else:
            d = max(self.u2u_distance[i_tx, j_rx], 1.0)
            sf_db = float(self.sf_u2u_db[i_tx, j_rx])
        c0 = 20*np.log10(self.f_c) + 20*np.log10(4*np.pi / self.c_0)
        pl_db = 20*np.log10(d) + c0 + sf_db
        p_sc = self.tx_power_per_sc
        noise = self.noise_power * self.sub_bandwidth
        snr = (p_sc * 10**(-pl_db/10.0)) / noise
        return max(snr, 1e-15)


    def plan_relay_and_allocate(self, S_flow: int, use_prev_channel: bool = False):
        """
        元のFDD用設計を保ったまま，TDD半二重の容量で
        「直通 vs 1ホップリレー」を各UAVごとに決める。

        S_flow: 1フローあたりに割り当てるサブキャリア数（元通り）
        """
        S = int(self.n_agent_subcarriers if S_flow is None else S_flow)
        S = max(1, S)
        N = self.n_uavs

        # --- 直通 1SC レートと容量 ---
        r_dir_1sc = np.zeros(N, dtype=float)
        for j in range(N):
            snr = self._snr_p2u_1sc(j, j, use_prev=use_prev_channel)
            r_dir_1sc[j] = self.sub_bandwidth * math.log2(1.0 + snr)
        C_dir = S * r_dir_1sc

        relay_actions = np.zeros(N, dtype=int)
        n_dir = np.zeros(N, dtype=int)
        n_a2a = np.zeros((N, N), dtype=int)
        n_a2g = np.zeros((N, N), dtype=int)
        best_i = np.zeros(N, dtype=int)

        # --- 各UAV j について，最良リレー先 i を探索 ---
        for j in range(N):
            cap_best = 0.0
            i_best = j

            for i in range(N):
                if i == j:
                    continue

                # 1SCあたりのレート
                snr_u2u = self._snr_u2u_1sc(j, i, use_prev=use_prev_channel)
                snr_p2u = self._snr_p2u_1sc(i, j, use_prev=use_prev_channel)
                r1 = self.sub_bandwidth * math.log2(1.0 + snr_u2u)   # j->i (U2U)
                r2 = self.sub_bandwidth * math.log2(1.0 + snr_p2u)   # i->pilot_j (P2U)

                denom = r1 + r2
                if denom <= 0.0:
                    continue

                # ★ TDD半二重：最適βでの1SCあたり容量（調和平均）
                c_1sc = (r1 * r2) / denom
                cap_tdd = S * c_1sc

                if cap_tdd > cap_best:
                    cap_best = cap_tdd
                    i_best = i

            best_i[j] = i_best
            if cap_best > C_dir[j]:
                # リレー採用
                relay_actions[j] = 1
                # TDDでは同じS個のSCを時間分割で両ホップに使うとみなし，
                # 統計用に S を入れておく（レート計算では使わない）
                n_a2a[j, i_best] = S
                n_a2g[i_best, j] = S
            else:
                # 直通
                n_dir[j] = S

        # 統計用
        S_act = n_dir.copy()
        S_act += n_a2a.sum(axis=1)
        S_act += n_a2g.sum(axis=1)

        # メンバ更新（元の構造と同じ）
        self.relay_uav_candidate = best_i.reshape(-1, 1)
        self.relay_actions = relay_actions
        self.n_dir = n_dir
        self.n_a2a_sbcr_relay = n_a2a
        self.n_a2g_sbcr_relay = n_a2g
        self.S_act = S_act

        self.agent_relay_flag[:] = False
        self.relay_uav[:] = 0
        for j, a in enumerate(self.relay_actions):
            if int(a) != 0:
                r = int(self.relay_uav_candidate[j][int(a) - 1])  # a=1 → index 0
                if r != j:
                    self.agent_relay_flag[j] = True
                    self.relay_uav[j] = r

        return relay_actions, self.relay_uav_candidate, n_dir, n_a2a, n_a2g, S_act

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
        if self.movement_mode == "shuffle":
            # 1) 位置更新（等速）
            self.uav_positions += self.uav_velocities

            # 2) 壁で反射（鏡映）。はみ出した分はクリップして反転
            Lx = float(self.area_length)
            Ly = float(self.area_width)

            x = self.uav_positions[:, 0]
            y = self.uav_positions[:, 1]
            vx = self.uav_velocities[:, 0]
            vy = self.uav_velocities[:, 1]

            # X方向
            hit_left  = x < 0.0
            hit_right = x > Lx
            if np.any(hit_left):
                x[hit_left]  = 0.0
                vx[hit_left] = -vx[hit_left]    # 速度反転
            if np.any(hit_right):
                x[hit_right]  = Lx
                vx[hit_right] = -vx[hit_right]

            # Y方向
            hit_bottom = y < 0.0
            hit_top    = y > Ly
            if np.any(hit_bottom):
                y[hit_bottom]  = 0.0
                vy[hit_bottom] = -vy[hit_bottom]
            if np.any(hit_top):
                y[hit_top]  = Ly
                vy[hit_top] = -vy[hit_top]

            self.uav_positions[:, 0] = x
            self.uav_positions[:, 1] = y
            self.uav_velocities[:, 0] = vx
            self.uav_velocities[:, 1] = vy

            # 3) 見かけの“向き”も更新（任意：解析したいなら）
            vnorm = np.linalg.norm(self.uav_velocities[:, :2], axis=1, keepdims=True)
            safe  = np.where(vnorm > 0, vnorm, 1.0)
            self.uav_heading = self.uav_velocities[:, :2] / safe

            return

        elif self.movement_mode == "sweep":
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

        elif self.movement_mode == "hotspot":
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

        # 想定外モード
        raise ValueError(f"Unknown movement_mode: {self.movement_mode}")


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
        各UAVについて
          - "ES" か "Contour" をランダムで決定
          - ホットスポット中心をサンプリング
          - 1エピソード分（episode_limit+1 点）の 2D トラジェクトリを生成
          - 枠外に出たら作り直し
        """
        n_steps = self.episode_limit + 1  # reset 内の _move_uavs() も含めて必要

        self.hotspot_traj    = np.zeros((n_steps, self.n_uavs, 2), dtype=float)
        self.hotspot_types   = np.empty(self.n_uavs, dtype=object)
        self.hotspot_centers = np.zeros((self.n_uavs, 2), dtype=float)

        for i in range(self.n_uavs):
            # ES / Contour をランダムに選ぶ
            ptype = "ES" if (np.random.rand() < 0.5) else "Contour"
            self.hotspot_types[i] = ptype

            path2d = None
            center = None

            for _ in range(max_trials):
                center = self._sample_hotspot_center(ptype)
                if ptype == "ES":
                    path2d = self._generate_es_path(center, n_steps=n_steps)
                else:
                    # ちょうど真ん中あたりで 90° ターン
                    turn_step = self.episode_limit // 2
                    path2d = self._generate_90deg_contour_path(
                        center, n_steps=n_steps,
                        turn_step=turn_step,
                        speed=self.uav_speed_mps
                    )
                if self._hotspot_in_bounds(path2d):
                    break
                path2d = None

            if path2d is None:
                # 退避: 中央で棒立ち
                center = np.array([0.5 * self.area_length,
                                   0.5 * self.area_width], dtype=float)
                path2d = np.tile(center[None, :], (n_steps, 1))

            self.hotspot_centers[i, :] = center
            self.hotspot_traj[:, i, :] = path2d

        self._hotspot_t_idx = 0

    def greedy_rb_allocation_with_relay(self,
                                        R_min_bps,
                                        n_rb: int,
                                        use_prev_channel: bool = False,
                                        use_phase2: bool = True,
                                        eps: float = 1e-9):
        """
        従来コード(plan_relay_and_allocate, _compute_transmission_rate_vector)と整合的に、
        「リレー選択 + 180 kHz RB の時間シェア割当」を行い、
        その結果を UAVStreamEnv の内部状態に反映する。

        - フロー = 各 UAV j の「UAV j -> パイロット j」ストリーム
        - 経路は「直通 or 任意の1リレーUAV i」を貪欲に選ぶ（容量最大）
        - 周波数選択性は無視し、RB ごとの容量はフロー j ごとに一定とみなす
        - RB は 180 kHz、時間方向は 1 秒内で連続値 tau[j,k] ∈ [0,1] でシェア

        Parameters
        ----------
        R_min_bps : float or array-like of shape (n_uavs,)
            各 UAV フローの最小スループット要求 [bit/s]。
            スカラーを渡すと全 UAV に同じ値を適用する。
        n_rb : int
            使用する 180 kHz RB の本数。
        use_prev_channel : bool
            True のとき、_snr_* の use_prev=True を使って
            「ひとつ前のチャネル状態」に基づいて経路選択と容量計算を行う。
        use_phase2 : bool
            True のとき、最小スループット達成後の余り時間で総スループットを貪欲に最大化。
        eps : float
            数値誤差無視用の閾値。

        Returns
        -------
        tau : np.ndarray, shape (n_uavs, n_rb)
            tau[j, k] ∈ [0,1] は、
            「1 秒のうち RB k を UAV j に割り当てる時間割合」。
        achieved_R : np.ndarray, shape (n_uavs,)
            各 UAV フロー j が実際に達成したスループット [bit/s]。
        feasible : bool
            全 UAV で R_min_bps を満たせたかどうか。
        best_relay : np.ndarray, shape (n_uavs,)
            各 UAV フロー j に対して選ばれたリレーUAVのインデックス。
            best_relay[j] == j なら直通。
        relay_mode : np.ndarray, shape (n_uavs,)
            0: 直通, 1: リレー経路採用。
        """

        # ---------- 0. 最小スループットベクトルを整形 ----------
        if np.isscalar(R_min_bps):
            R_min = np.full(self.n_uavs, float(R_min_bps), dtype=float)
        else:
            R_min = np.asarray(R_min_bps, dtype=float)
            if R_min.shape[0] != self.n_uavs:
                raise ValueError(
                    f"R_min_bps length {R_min.shape[0]} != n_uavs {self.n_uavs}"
                )

        # ---------- 1. 経路選択（直通 vs リレー） ----------
        rb_bandwidth = 180.0e3  # [Hz] RB帯域幅
        U = self.n_uavs
        K = int(n_rb)

        C_path    = np.zeros(U, dtype=float)  # 選択された経路の「1 RB を1秒使ったときの容量」[bit/s]
        best_relay = np.zeros(U, dtype=int)   # best_relay[j]: 経路に使うリレーUAV or 自分自身
        relay_mode = np.zeros(U, dtype=int)   # 0: 直通, 1: リレー経路

        for j in range(U):
            # --- 直通容量 ---
            snr_dir = self._snr_p2u_1sc(
                i_uav=j,
                j_pilot=j,
                use_prev=use_prev_channel
            )
            c_best = rb_bandwidth * math.log2(1.0 + snr_dir)
            relay_idx = j  # とりあえず直通

            # --- リレー候補 i を総当たり ---
            for i in range(U):
                if i == j:
                    continue

                snr_u2u = self._snr_u2u_1sc(
                    i_tx=j,
                    j_rx=i,
                    use_prev=use_prev_channel
                )
                snr_p2u = self._snr_p2u_1sc(
                    i_uav=i,
                    j_pilot=j,
                    use_prev=use_prev_channel
                )

                r1 = rb_bandwidth * math.log2(1.0 + snr_u2u)  # j -> i
                r2 = rb_bandwidth * math.log2(1.0 + snr_p2u)  # i -> pilot(j)

                denom = r1 + r2
                if denom <= 0.0:
                    continue

                # TDD半二重で1RBあたりの有効容量（調和平均）
                c_relay = (r1 * r2) / denom

                if c_relay > c_best:
                    c_best = c_relay
                    relay_idx = i

            C_path[j] = max(c_best, 0.0)
            best_relay[j] = relay_idx
            relay_mode[j] = 0 if relay_idx == j else 1

        # ---------- 2. RB時間シェア τ[j,k] の貪欲割当 ----------
        # C[j,k] = 「RB k を1秒フルで UAV j に使ったときの容量」(周波数フラットなので j だけで決まる)
        C = np.repeat(C_path.reshape(U, 1), K, axis=1)  # shape (U, K)

        tau   = np.zeros((U, K), dtype=float)  # 時間割当τ[j,k] ∈ [0,1]
        avail = np.ones(K, dtype=float)        # RB k の残り時間 [秒] （初期値=1）
        demand = R_min.copy()                  # UAV j の残り必要スループット [bit/s]

        # ----- Phase 1: 最小スループットを満たすまで優先的に割当 -----
        while True:
            active_users = demand > eps
            active_rbs   = avail  > eps

            if (not np.any(active_users)) or (not np.any(active_rbs)):
                break

            C_eff = C.copy()
            C_eff[~active_users, :] = 0.0
            C_eff[:, ~active_rbs]   = 0.0

            idx_flat = int(np.argmax(C_eff))
            u_star = idx_flat // K
            k_star = idx_flat % K

            if C_eff[u_star, k_star] <= eps:
                break  # これ以上意味のある割当がない

            c_uk = C[u_star, k_star]

            max_time_by_avail  = avail[k_star]
            max_time_by_demand = demand[u_star] / c_uk if c_uk > 0.0 else 0.0
            dt = min(max_time_by_avail, max_time_by_demand)

            if dt <= eps:
                avail[k_star]  = max(avail[k_star], 0.0)
                demand[u_star] = max(demand[u_star], 0.0)
                continue

            tau[u_star, k_star] += dt
            avail[k_star]       -= dt
            demand[u_star]      -= dt * c_uk

        feasible = bool(np.all(demand <= eps))

        # ----- Phase 2: 余り時間で総スループット最大化（任意） -----
        if use_phase2 and np.any(avail > eps):
            for k in range(K):
                if avail[k] <= eps:
                    continue
                u_star = int(np.argmax(C[:, k]))
                if C[u_star, k] <= eps:
                    continue
                dt = avail[k]
                tau[u_star, k] += dt
                avail[k] = 0.0

        # ----- 3. 実現スループット（1ステップ=1秒あたり） -----
        achieved_R = np.sum(tau * C, axis=1)  # [bit/s], shape (U,)

        # ---------- 3. 従来の内部状態と整合させる更新 ----------

        # (1) リレー状態: 従来の plan_relay_and_allocate と同じフィールドを更新
        self.agent_relay_flag[:] = (relay_mode == 1)
        self.relay_uav[:]        = best_relay
        self.relay_actions[:]    = relay_mode
        # relay_uav_candidate は「候補リレー一覧」だが、ここでは実際に選んだ1つだけを入れる
        self.relay_uav_candidate = best_relay.reshape(-1, 1)

        # (2) サブキャリア本数に相当する統計は，ここでは使わないので 0 にしておく
        #     （必要なら後で「RB時間から等価SC数に変換」するロジックを足せる）
        self.n_dir = np.zeros(U, dtype=int)
        self.n_a2a_sbcr_relay = np.zeros((U, U), dtype=int)
        self.n_a2g_sbcr_relay = np.zeros((U, U), dtype=int)
        self.S_act = np.zeros(U, dtype=int)

        # (3) 従来は _compute_transmission_rate_vector() が埋めていた
        #     「次ステップ用リンク容量ベクトル」を，RB割当から直接書き込む
        self._link_capacity_last = achieved_R.astype(np.float64)

        return tau, achieved_R, feasible, best_relay, relay_mode


    def _build_los_vectorizer(self):
        def calc(tx_pos, rx_pos, dist):
            delta_z = np.abs(rx_pos[None,:,2] - tx_pos[:,None,2])
            # 安定化: 0除算対策 + 入力域を[0,1]にクリップ
            ratio = np.divide(delta_z, dist, out=np.ones_like(dist), where=(dist > 0))
            ratio = np.clip(ratio, 0.0, 1.0)
            elev = np.degrees(np.arcsin(ratio))
            p_los = np.where(rx_pos[None,:,2] >= self.z_UAV_low,
                            1.0,
                            1.0 / (1 + self.a_param* np.exp(-self.b_param* (elev - self.a_param))))
            return p_los
        self._calc_los_prob_vec = calc

    def _determine_fov_tiles(self, degree_h: float, degree_v: float) -> np.ndarray:
        M0, N0 = self.m_tiles, self.n_tiles
        h_cnt, v_cnt = self.fov_n_tiles, self.fov_m_tiles

        m_c = int(degree_v * M0 + (M0 - v_cnt)//2)
        n_c = int(degree_h * N0 + (N0 - h_cnt)//2)

        m_loc, n_loc = np.indices((v_cnt, h_cnt))
        m = m_loc + m_c - M0//2
        n = n_loc + n_c - N0//2

        n = np.mod(n, N0)
        mask_wrap = (m < 0) | (m >= M0)
        m = np.where(mask_wrap, np.mod((2*M0 - m - 1), M0), m)
        n = np.where(mask_wrap, np.mod(n + N0//2, N0), n)

        fov_mask = np.zeros((M0, N0), dtype=bool)
        fov_mask[m, n] = True
        return fov_mask


    def _tdd_optimize_for_relay(self, relay_idx: int, flows, R1: np.ndarray, R2: np.ndarray):
        """
        同一TDDフェーズを共有する1つのリレーUAV relay_idx について，
        ぶら下がるストリーム集合 flows (source UAV index の集合) に対して
        受信時間割合 beta を最適化し，合計スループットを最大にする。
        R1[j, i]: j->i (U2U) の 1RU あたりレート [bit/s]
        R2[i, j]: i->pilot(j) の 1RU あたりレート [bit/s]
        """
        flows = list(flows)
        if len(flows) == 0:
            return 0.0, {}, 0.0

        # beta の候補：0, 1, 各ストリームの交点 beta_j*
        betas = [0.0, 1.0]
        for j in flows:
            r1 = R1[j, relay_idx]
            r2 = R2[relay_idx, j]
            denom = r1 + r2
            if denom > 0.0:
                b = r2 / denom
                if 0.0 <= b <= 1.0:
                    betas.append(b)

        best_beta = 0.0
        best_caps = {}
        best_sum = -1.0

        for beta in betas:
            caps = {}
            s = 0.0
            for j in flows:
                r1 = R1[j, relay_idx]
                r2 = R2[relay_idx, j]
                c = min(beta * r1, (1.0 - beta) * r2)
                if c < 0.0:
                    c = 0.0
                caps[j] = c
                s += c
            if s > best_sum:
                best_sum = s
                best_beta = beta
                best_caps = caps

        return best_beta, best_caps, best_sum

    def _compute_in_mask(self, width_horizon, width_upper, width_lower, wrap_horizontal=True):
        M, N = self.m_tiles, self.n_tiles
        wh, wu, wl = int(width_horizon), int(width_upper), int(width_lower)

        # すべて0 → ∅
        if (wh == 0) and (wu == 0) and (wl == 0):
            return np.zeros((M, N), dtype=bool)

        rc = float(self._in_center_row_f)   # 6.5
        cc = float(self._in_center_col_f)   # 17.5

        # --- 縦方向の境界（下寄せ仕様）
        if (wu == 0) and (wl == 0):
            # 横だけ拡張する場合でも1行は確保（下寄せで row=ceil(rc)）
            top = bottom = int(np.ceil(rc))            # 例: 7
        else:
            top    = int(np.ceil (rc - wu))
            bottom = int(np.floor(rc + wl))

        # クリップ
        top    = max(0, top)
        bottom = min(M - 1, bottom)
        if bottom < top:
            bottom = top  # 念のため

        rows = np.arange(top, bottom + 1, dtype=int)

        # --- 横方向の境界
        if wh == 0:
            # 縦だけ拡張する場合でも1列は確保（中心に最も近い列）
            left = right = int(np.round(cc))           # 例: 18（17.5→18）
        else:
            left  = int(np.ceil (cc - wh))
            right = int(np.floor(cc + wh))

        mask = np.zeros((M, N), dtype=bool)
        if wrap_horizontal:
            cols = (np.arange(left, right + 1, dtype=int)) % N
            if cols.size == 0:
                cols = np.array([int(np.round(cc))])  # 念のため
            mask[np.ix_(rows, cols)] = True
        else:
            left  = max(0, left)
            right = min(N - 1, right)
            if right >= left:
                cols = np.arange(left, right + 1, dtype=int)
                mask[np.ix_(rows, cols)] = True

        return mask

    def get_in_out_masks(self,
                         width_horizon: int,
                         width_upper: int,
                         width_lower: int,
                         wrap_horizontal: bool = True):
        """
        in と out のブールマスクを同時に返すヘルパ。
        """
        in_mask = self._compute_in_mask(width_horizon, width_upper, width_lower,
                                        wrap_horizontal=wrap_horizontal)
        out_mask = ~in_mask
        return in_mask, out_mask


    def generate_fov_matrix(self):
        h_std = np.sqrt(self.h_var)
        phi_p = np.random.normal(0, h_std)
        
        if np.random.rand() < self.p_v:
            theta_p = 0
        else:
            v_std = np.sqrt(self.v_var)
            theta_p = np.random.normal(-self.v_mean, v_std)

        degree_h = (np.pi + phi_p) / (2 * np.pi)
        degree_v = (np.pi / 2 - theta_p) / np.pi
        
        fov_matrix = self._determine_fov_tiles(degree_h, degree_v)
        return fov_matrix

    def _get_obs(self):
        """
        全エージェントの観測をベクトル形式でまとめて返す。
        Returns:
            np.ndarray: shape (n_uavs, obs_dim)
        """
        obs_list = [self._get_obs_agent(i) for i in range(self.n_uavs)]
        # すべての obs が同じ長さであれば stack 可能
        return np.asarray(obs_list, dtype=np.float32) 

    def _get_obs_agent(self, agent_number):
        obs = []
        # los_flag = 1.0 if self.los_state_p2u[agent_number, agent_number] else 0.0
        # 自分（agent）との距離・角度        
        obs.extend([
            self.p2u_distance[agent_number][agent_number] / self.scale_distance,
            self.angles_deg   [agent_number][agent_number] / self.scale_degree,
            float(self.relay_actions[agent_number]),
            # los_flag,
            self.total_transmission_rate_obs[agent_number] / self.scale_transmission_rate,
            self.u_peak[agent_number]
        ])
        # リレー候補 UAV との各種指標
        for relay_uav in self.relay_uav_candidate[agent_number]:
            obs.extend([
                self.p2u_distance[agent_number][relay_uav] / self.scale_distance,
                self.u2u_distance[agent_number][relay_uav] / self.scale_distance,
                self.angles_deg  [agent_number][relay_uav] / self.scale_degree
            ])
        # val = self.prev_util_mean[agent_number]
        # if val is None:
        #     val = 0.0
        # else:
        #     try:
        #         # NaN を 0 に置換、その他はそのまま float 化
        #         val = float(np.nan_to_num(val, nan=0.0))
        #     except Exception:
        #         # 想定外の型が来たときの保険
        #         val = 0.0
        # obs.append(val)          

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
        share_obs_dim = 8

        return share_obs_dim * self.n_uavs
        
    def get_stats(self):
        def normalize(val):
            return val / self.episode_limit / self.n_uavs

        def compute_qoe():            
            qoe_sum = (
                self.stats_bitrate_reward 
                - self.stats_space_jitter_penalty 
                - self.stats_short_temp_jitter_penalty
                - self.stats_peak_drop_penalty
                - self.stats_stall_penalty
                )
            qoe = qoe_sum / self.episode_limit / self.n_uavs
            return qoe                

        return {
            "relay_count"               : normalize(self.n_relay_stats),
            "transmission_rate"         : normalize(self.stats_transmission_rate),
            "quality_in"                : normalize(self.stats_in_qp),
            "quality_out"               : normalize(self.stats_out_qp),
            "in_out_same"               : normalize(self.stats_in_out_same),
            "width_horizon"             : normalize(self.stats_horizon_action),
            "width_upper"               : normalize(self.stats_upper_action),
            "width_lower"               : normalize(self.stats_lower_action),
            "sent_completion_count"     : normalize(self.stats_n_sent_tiles),
            "bitrate_reward"            : normalize(self.stats_bitrate_reward),
            "spatial_jitter_penalty"    : normalize(self.stats_space_jitter_penalty),
            "short_temporal_jitter_penalty"   : normalize(self.stats_short_temp_jitter_penalty),
            "peak_drop_penalty"   : normalize(self.stats_peak_drop_penalty),
            "stall_penalty"             : normalize(self.stats_stall_penalty),
            "QoE"                       : compute_qoe(),
            "steps"                     : self.steps,
            }

    def render(self):
        raise NotImplementedError

    def close(self):
        pass