import math
import numpy as np
from itertools import product
from scipy.spatial import distance
import gym
from gym import spaces 
import random
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.laguerre import laggauss
from scipy.special import expi
from scipy.special import exp1
from scipy.special import i0 
from scipy.special import i0e
from .fov_matrix import fov_matrix_1sigma, fov_matrix_2sigma


class CommunicationEnv(gym.Env):
    def __init__(
        self,
        args,
        **kwargs
    ):
        """
        Initialize the Communication Environment.
        """
        self.debug = False
        self.stats_last_n_subcarriers = 0

        self.n_uavs = args.num_agents
        self.episode_limit = args.episode_length
        self.movement_mode = args.movement_mode
        self.delta_t = 1.0
        self.h_area = args.area_side
        self.v_area = args.area_side
        self.z_UAV_low = 90
        self.z_UAV_upper = 110
        self.m_tiles = 18  # 動画の縦方向のタイル数
        self.n_tiles = 36  # 動画の横方向のタイル数
        self.fov_m_tiles = 10
        self.fov_n_tiles = 10
        self.all_fov_tiles = self.fov_n_tiles * self.fov_m_tiles
        self.video_quality_max = 5
        self.n_relay_uav_candidate = 1
        # self.K_factor = 15
        # A2A (UAV-UAV) LoS: N(20, 4^2) [dB]
        self.K_a2a_los_mu_db = 20.0
        self.K_a2a_los_sigma_db = 4.0
        # A2G (UAV-pilot) LoS: N(9, 3.5^2) [dB]
        self.K_a2g_los_mu_db = 9.0
        self.K_a2g_los_sigma_db = 3.5

        self.K_a2a_los_lin = np.ones(self.n_uavs)  # shape (N,)
        self.K_a2g_los_lin = np.ones(self.n_uavs)  # shape (N,)

        # サブキャリア
        self.n_subcarriers = 60  # サブキャリアの数
        self.n_agent_subcarriers = self.n_subcarriers // self.n_uavs  # サブキャリアの数

        # LOS/NLOS時のシャドウイング用パラメータ
        self.mean_eta_los = 1.6
        self.variance_eta_los = 3.0
        self.mean_eta_nlos = 23.0
        self.variance_eta_nlos = 8.0
        self.a = 12.08
        self.b = 0.11
        self.f_c = 2e9  # Hz
        self.c_0 = 3e8    # m/s
        self.power_uav = 0.1  # W
        self.total_bandwidth = 20e6
        self.sub_bandwidth = self.total_bandwidth / self.n_subcarriers
        self.noise_power = (1.38e-23)*290
        self.tx_power_per_sc = 3.0e-3
        self.power_limit_w = 0.1          # 100 mW 上限（EIRP）
        self.enforce_power_cap = False
        self.power_cap_epsilon = 0.0

        self.pilot_positions = np.zeros((self.n_uavs, 3)) 
        self.uav_positions = np.zeros((self.n_uavs, 3))
        self.uav_velocities = np.zeros((self.n_uavs, 3))
        self.uav_destination = np.zeros((self.n_uavs, 3))

        self.previous_fov_bitrate_mean = np.zeros(self.n_uavs) # 1ステップ前のFoV内の平均動画品質
        self.p_v = 0.3  # 垂直視角が固定値となる確率

        # self.bitrate_for_video_quality = [1028, 2497, 3748, 4940, 6208]  # 各品質レベルに対するタイルのビットレート，35, 40, 45, 50QP
        self.bitrate_for_video_quality = np.array(
            [1088, 2970, 7135, 16134, 33617],
              dtype=np.float32
          )   # 各品質レベルに対するタイルのビットレート，22, 27, 32, 37, 42QP
        self.h_mean = 0
        self.v_mean = -np.pi/180*30
        self.h_var = np.pi/180*50 # 水平方向の分散
        self.v_var = np.pi/180*20 # 垂直方向の分散

        # self.fov_matrix_1sigma = fov_matrix_1sigma.astype(bool)
        # self.fov_matrix_2sigma = fov_matrix_2sigma.astype(bool)

        self.n_tiles_1sigma = 226
        self.n_tiles_2sigma = 400

        self.rate_budget_ratio = 0.8
        self.cap_expected = np.zeros(self.n_uavs, dtype=float)

        self._in_base_top = 11
        self._in_base_left = 13
        self._in_base_bottom = 2
        self._in_base_right = 22

        # --- power cap / SC use stats --------------------------------
        self.power_limit_w = float(self.power_uav)  # alias
        self.enforce_power_cap = False  # 監視のみ（Trueで上限を厳密適用）
        self.power_cap_epsilon = 0.0    # 許容マージン(必要なら>0)

        # 統計用（resetで形状に合わせて初期化し直す）
        self.sc_use_hist = None
        self.sc_use_hist_per_agent = None
        self.sc_use_max_per_agent = None
        self.sc_use_max_global = 0
        self.sc_use_sum_per_agent = None

        self.sc_power_max_w_per_agent = None
        self.sc_power_max_global_w = 0.0

        self.sc_violation_steps = 0
        self.sc_violation_count = None

        self.env_change = True

        self.weight_utility_reward = 1.0
        self.weight_temporal_jitter_penalty = args.weight_temp_jitter
        self.weight_spacial_jitter_penalty = args.weight_space_jitter
        self.stall_penalty = args.stall_penalty
        self.reward_scale = 1.0e4
        self.reward_scale_log = 1.0e5
        self.shared_reward = False
        self.n_violate = 0
        self.steps = 0

        self.log_reward_flag = False
        self.reference_bitrate = self.bitrate_for_video_quality[0]

        self.part_flag = True
        share_obs_dim = self._get_share_obs_size()
        self.share_observation_space = [
            spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(share_obs_dim,), dtype=np.float32
            )
            for _ in range(self.n_uavs)
        ]

        obs_num_agent = 3 + 3 * self.n_relay_uav_candidate
        if not self.part_flag:
            obs_num_agent += 5 * self.n_uavs


        obs_space = spaces.Box(low=-np.inf, high=np.inf,
                            shape=(obs_num_agent,), dtype=np.float32)

        self.observation_space = [obs_space for _ in range(self.n_uavs)]

        self.n_relay_actions = 1 + self.n_relay_uav_candidate
        self.n_video_actions = self.video_quality_max

        row_top, row_bottom = sorted((int(self._in_base_top),  int(self._in_base_bottom)))
        col_left, col_right = sorted((int(self._in_base_left), int(self._in_base_right)))
        self._in_center_row_f = 0.5 * (row_top + row_bottom)
        self._in_center_col_f = 0.5 * (col_left + col_right)
        self.n_width_horizon = self.n_tiles // 2 + 1   # 36//2 + 1 = 19
        self.n_width_upper   = int(np.floor(self._in_center_row_f)) + 1           # 7
        self.n_width_lower   = int(np.floor((self.m_tiles - 1) - self._in_center_row_f)) + 1  # 11

        self.action_space = [
            spaces.MultiDiscrete([
                self.n_width_horizon, self.n_width_upper, self.n_width_lower
                ])
            for _ in range(self.n_uavs)
        ]

        self.n_a2a_sbcr_relay = np.zeros((self.n_uavs, self.n_uavs), dtype=int)
        self.n_a2g_sbcr_relay = np.zeros((self.n_uavs, self.n_uavs), dtype=int)

        n_gh = 12
        self.x_gh, self.w_gh = hermgauss(n_gh)
        n_lg = 12
        self.x_lg, self.w_lg = laggauss(n_lg)

        self.reward = np.zeros(self.n_uavs)

        self.agent_relay_flag = [False for _ in range(self.n_uavs)]         # リレーするか否か [[エージェント0がリレーするか],[],…]
        self.relay_actions = [0] * self.n_uavs
        self.relay_uav = [0] * self.n_uavs
        self.video_quality_in = [0] * self.n_uavs
        self.width_horizon = [0] * self.n_uavs
        self.width_upper = [0] * self.n_uavs
        self.width_lower = [0] * self.n_uavs


        self.scale_distance = 1000.0
        self.scale_degree = 90.0

        self.uav_speed_mps = 15.0  # 1ステップ=1秒想定の単位[m/step]
        self.sweep_lane_x  = np.zeros(self.n_uavs, dtype=float)  # 各UAVのレーンx
        self.sweep_dir_up  = np.ones (self.n_uavs, dtype=bool)   # True: +y（上向き）        
        self.uav_destination = np.zeros((self.n_uavs, 3))
        self._shuffle_speed = np.zeros(self.n_uavs)


    def seed(self, seed=None):
        if seed is None:
            np.random.seed(1)
        else:
            np.random.seed(seed)

    def reset(self):
        # initialize episode
        self.steps = 0
        self.previous_fov_bitrate_mean = np.zeros(self.n_uavs) # 1ステップ前のFoV内の平均動画品質
        self.n_violate = 0
        self.n_relay_stats = 0
        self.over_subcarrier_sum = 0
        self.stats_last_n_subcarriers = 0
        self.stats_transmission_rate = 0
        self.stats_1sigma_quality = 0
        self.stats_2sigma_quality = 0
        self.stats_in_quality  = 0
        self.stats_out_quality = 0
        self.stats_n_sent_tiles = 0
        self.stats_n_sent_1sigma_tiles = 0
        self.stats_n_sent_2sigma_tiles = 0
        self.stats_n_sent_in_tiles  = 0
        self.stats_n_sent_out_tiles = 0        
        self.stats_qoe = 0
        self.temp_jitter_penalty = 0
        self.space_jitter_penalty = 0
        self.stats_stall_penalty = 0
        self.stats_bitrate_reward = 0
        self.stats_horizon_action = 0
        self.stats_upper_action = 0
        self.stats_lower_action = 0

        self.sc_use_hist = np.zeros(self.n_subcarriers + 1, dtype=int)
        self.sc_use_hist_per_agent = np.zeros((self.n_uavs, self.n_subcarriers + 1), dtype=int)
        self.sc_use_max_per_agent = np.zeros(self.n_uavs, dtype=int)
        self.sc_use_max_global = 0
        self.sc_use_sum_per_agent = np.zeros(self.n_uavs, dtype=float)

        self.sc_power_max_w_per_agent = np.zeros(self.n_uavs, dtype=float)
        self.sc_power_max_global_w = 0.0
        
        self.sc_violation_steps = 0
        self.sc_violation_count = np.zeros(self.n_uavs, dtype=int)

        if self.movement_mode == "shuffle":
            # --- パイロット: ランダム静止 ---
            self.pilot_positions[:, 0] = np.random.uniform(0.0, self.h_area, size=self.n_uavs)
            self.pilot_positions[:, 1] = np.random.uniform(0.0, self.v_area, size=self.n_uavs)
            self.pilot_positions[:, 2] = 0.0

            # --- UAV: 初期位置＆目的地をランダム、等速ベクトルを決定 ---
            z_const = 0.5 * (self.z_UAV_low + self.z_UAV_upper)
            self.uav_positions[:, 0] = np.random.uniform(0.0, self.h_area, size=self.n_uavs)
            self.uav_positions[:, 1] = np.random.uniform(0.0, self.v_area, size=self.n_uavs)
            self.uav_positions[:, 2] = z_const

            self.uav_destination[:, 0] = np.random.uniform(0.0, self.h_area, size=self.n_uavs)
            self.uav_destination[:, 1] = np.random.uniform(0.0, self.v_area, size=self.n_uavs)
            self.uav_destination[:, 2] = z_const

            # 等速（スカラ） = min(距離/T, v_max)
            delta = self.uav_destination - self.uav_positions
            delta[:, 2] = 0.0
            dist = np.linalg.norm(delta, axis=1)
            T = max(1, int(self.episode_limit))
            v_need = dist / float(T)
            self._shuffle_speed = np.minimum(v_need, float(self.uav_speed_mps))

            # 方向単位ベクトル × 等速
            dir_unit = np.divide(delta, dist[:, None],
                                out=np.zeros_like(delta),
                                where=(dist[:, None] > 0))
            self.uav_velocities = dir_unit * self._shuffle_speed[:, None]

            # スイープで使うフラグは未使用化（安全のため初期化）
            self.sweep_dir_up[:] = True

        elif self.movement_mode == "sweep":
            # --- 既存: スイープモード（従来コードのまま） ---
            idx = np.arange(self.n_uavs, dtype=float)
            self.sweep_lane_x = (idx + 1.0) / (self.n_uavs + 1.0) * float(self.h_area)

            self.pilot_positions[:, 0] = self.sweep_lane_x
            self.pilot_positions[:, 1] = 0.0
            self.pilot_positions[:, 2] = 0.0

            z_const = 0.5 * (self.z_UAV_low + self.z_UAV_upper)
            self.uav_positions[:, 0] = self.sweep_lane_x
            self.uav_positions[:, 1] = np.random.uniform(0.0, self.v_area, size=self.n_uavs)
            self.uav_positions[:, 2] = z_const

            self.sweep_dir_up[:]      = True
            self.uav_velocities[:, 0] = 0.0
            self.uav_velocities[:, 1] = float(self.uav_speed_mps)
            self.uav_velocities[:, 2] = 0.0
        else:
            raise NameError

        self._resample_K_factors()
        self._update_distances_angles()

        self.relay_actions = self.decide_relay_greedy_delta_with_power_cap(
            S_eval=self.n_agent_subcarriers
        )

        obs = self._get_obs()
        return obs


    def change_env(self):
        self.env_change = True

    def _resample_K_factors(self):
        K_a2a_db = np.random.normal(self.K_a2a_los_mu_db, self.K_a2a_los_sigma_db, size=self.n_uavs)
        self.K_a2a_los_lin = 10**(K_a2a_db / 10.0)

        K_a2g_db = np.random.normal(self.K_a2g_los_mu_db, self.K_a2g_los_sigma_db, size=self.n_uavs)
        self.K_a2g_los_lin = 10**(K_a2g_db / 10.0)

    def step(self, actions):
        # print(f"actions: {actions}")
        # Decide relay and subcarrier selections
        self.violate_flag = False

        self.reward = np.zeros(self.n_uavs)
        
        # actions
        # self.relay_actions = self.decide_relay_by_kSC_no_margin(S_eval=self.n_agent_subcarriers)
        # self.relay_actions = self.decide_relay_greedy_delta_with_power_cap(
        #     S_eval=self.n_agent_subcarriers
        # )

        for agent_index in range(self.n_uavs):
            self.width_horizon[agent_index]     = int(actions[agent_index][0])
            self.width_upper[agent_index]       = int(actions[agent_index][1])
            self.width_lower[agent_index]       = int(actions[agent_index][2])
            
            self.stats_horizon_action   += self.width_horizon[agent_index]
            self.stats_upper_action     += self.width_upper[agent_index]
            self.stats_lower_action     += self.width_lower[agent_index]

        self.n_dir, self.n_a2a_sbcr_relay, self.n_a2g_sbcr_relay, self.S_act = self.allocate_global_sc_with_commits(self.relay_actions)

        # === 同時SC利用と電力上限の監視を記録 ==========================
        any_violation_this_step = False
        for i in range(self.n_uavs):
            s = int(self.S_act[i])
            s = max(0, min(self.n_subcarriers, s))  # 安全クリップ

            # ヒスト・最大・平均用累積
            self.sc_use_hist[s] += 1
            self.sc_use_hist_per_agent[i, s] += 1
            if s > self.sc_use_max_per_agent[i]:
                self.sc_use_max_per_agent[i] = s
            if s > self.sc_use_max_global:
                self.sc_use_max_global = s
            self.sc_use_sum_per_agent[i] += s

            # 瞬時送信電力
            p_inst = s * float(self.tx_power_per_sc)
            if p_inst > self.sc_power_max_w_per_agent[i]:
                self.sc_power_max_w_per_agent[i] = p_inst
            if p_inst > self.sc_power_max_global_w:
                self.sc_power_max_global_w = p_inst

            # 上限超え判定
            if p_inst > (self.power_limit_w + self.power_cap_epsilon):
                self.sc_violation_count[i] += 1
                any_violation_this_step = True

        if any_violation_this_step:
            self.sc_violation_steps += 1
        

        # リレーするかどうかのフラグ
        for uav_index, relay_uav_index in enumerate(self.relay_actions):
            if relay_uav_index != 0:
                relay_uav_agent = self.relay_uav_candidate[uav_index][relay_uav_index-1]
                self.agent_relay_flag[uav_index] = True
                self.relay_uav[uav_index] = relay_uav_agent
                self.n_relay_stats += 1
            else:
                self.agent_relay_flag[uav_index] = False

        total_transmission_rate = [0] * self.n_uavs
        stats_total_transmission_rate = [0] * self.n_uavs

        for uav_index in range(self.n_uavs):
            # calculate transmission rate 
            if not self.agent_relay_flag[uav_index]:   # directly communication
                los_probability = self._calculate_los_probability(self.uav_positions[uav_index], self.pilot_positions[uav_index])
                los_flag = (np.random.rand() < los_probability)
                snr = self.calculate_snr(self.uav_positions[uav_index], self.pilot_positions[uav_index], los_flag, self.S_act[uav_index], tx_index=uav_index)
                transmission_rate_a2g = self.sub_bandwidth * math.log2(1.0 + snr)
                # total_transmission_rate[uav_index] = transmission_rate_a2g * self.n_agent_subcarriers
                total_transmission_rate[uav_index] = transmission_rate_a2g * self.n_dir[uav_index]
            else:  # relay communication
                rly = self.relay_uav[uav_index]

                # A2A
                snr_a2a = self.calculate_snr(
                    self.uav_positions[uav_index], self.uav_positions[rly],
                    True, self.S_act[uav_index], tx_index=uav_index
                    )
                transmission_rate_a2a = (
                    self.n_a2a_sbcr_relay[uav_index][rly] * self.sub_bandwidth * math.log2(1 + snr_a2a)
                )

                # A2G
                los_probability = self._calculate_los_probability(
                    self.uav_positions[rly], self.pilot_positions[uav_index])
                los_flag = (np.random.rand() < los_probability)
                snr_a2g = self.calculate_snr(
                    self.uav_positions[rly], self.pilot_positions[uav_index],
                    los_flag, self.S_act[rly], tx_index=rly
                    )
                transmission_rate_a2g = (
                    self.n_a2g_sbcr_relay[rly][uav_index] * self.sub_bandwidth * math.log2(1 + snr_a2g)
                )
                total_transmission_rate[uav_index] = min(transmission_rate_a2a, transmission_rate_a2g)
            stats_total_transmission_rate[uav_index] = total_transmission_rate[uav_index]

            in_mask, out_mask = self.get_in_out_masks(
                self.width_horizon[uav_index],
                self.width_upper[uav_index],
                self.width_lower[uav_index],
                wrap_horizontal=True
            )

            n_tiles_in  = int(in_mask.sum())
            n_tiles_out = int(out_mask.sum())


            rate_budget = float(self.rate_budget_ratio) * float(self.cap_expected[uav_index])

            if n_tiles_in == 0:
                # inタイルが無いときは、品質は統計上の一貫性のために 1 に固定
                q_in = 1
            else:
                out_need = float(self.bitrate_for_video_quality[0]) * float(n_tiles_out)
                rem = max(0.0, rate_budget - out_need)
                per_tile = rem / float(n_tiles_in)

                idx = int(np.searchsorted(self.bitrate_for_video_quality, per_tile, side="right")) - 1
                idx = max(0, min(idx, self.video_quality_max - 1))
                q_in = idx + 1


            self.video_quality_in[uav_index] = q_in
            self.stats_in_quality += q_in

            video_in_idx = self.video_quality_in[uav_index] - 1
            bitrate_in  = self.bitrate_for_video_quality[video_in_idx] * n_tiles_in
            bitrate_out = self.bitrate_for_video_quality[0] * n_tiles_out

            total_required_bitrate = bitrate_in + bitrate_out

            if total_transmission_rate[uav_index] < total_required_bitrate:
                self.previous_fov_bitrate_mean[uav_index] = 0
                self.reward[uav_index] -= self.stall_penalty
                self.stats_stall_penalty += self.stall_penalty
                continue

            self.stats_n_sent_tiles += 1

            spacial_jitter = 0
            current_bitrate_mean = 0

            sent_tiles = np.ones((self.m_tiles, self.n_tiles), dtype=np.uint8)
            sent_tiles[in_mask] = self.video_quality_in[uav_index]

            # calculate total bitrate of the tiles in FoV
            fov_tiles_matrix = self.generate_fov_matrix(0, 0)
            fov_bitrates = self.bitrate_for_video_quality[sent_tiles[fov_tiles_matrix] - 1]
            fov_total_bitrate = fov_bitrates.sum()
            current_bitrate_mean = fov_bitrates.mean()
            spacial_jitter = fov_bitrates.std()
            
            if self.log_reward_flag:
                util = np.log(current_bitrate_mean / self.reference_bitrate + 1)
                self.reward[uav_index] += util * self.weight_utility_reward
                self.stats_bitrate_reward += util * self.weight_utility_reward
            else:
                util = current_bitrate_mean / self.reward_scale
                self.reward[uav_index] += util * self.weight_utility_reward
                self.stats_bitrate_reward += current_bitrate_mean * self.weight_utility_reward

            # calculate temporal jitter penalty
            if self.previous_fov_bitrate_mean[uav_index] != 0:
                temp_jit = abs(current_bitrate_mean - self.previous_fov_bitrate_mean[uav_index]) * self.weight_temporal_jitter_penalty
                if self.log_reward_flag:
                    self.reward[uav_index] -= temp_jit / self.reward_scale_log
                    self.temp_jitter_penalty += temp_jit / self.reward_scale_log
                else:
                    self.reward[uav_index] -= temp_jit / self.reward_scale
                    self.temp_jitter_penalty += temp_jit

            # calculate spacial jitter penalty
            space_jitter = spacial_jitter * self.weight_spacial_jitter_penalty
            if self.log_reward_flag:
                self.reward[uav_index] -= space_jitter / self.reward_scale_log
                self.space_jitter_penalty += space_jitter / self.reward_scale_log
            else:
                self.reward[uav_index] -= space_jitter / self.reward_scale
                self.space_jitter_penalty += space_jitter

            self.previous_fov_bitrate_mean[uav_index] = current_bitrate_mean

        self.stats_transmission_rate += sum(stats_total_transmission_rate)


        if self.movement_mode == "shuffle":
            self.uav_positions += self.uav_velocities
        elif self.movement_mode == "sweep": 
            # 1) レーンxに吸着＆y速度を方向に合わせて再設定
            v = float(self.uav_speed_mps)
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
                if y >= self.v_area:
                    self.uav_positions[i, 1] = float(self.v_area)
                    self.sweep_dir_up[i] = False
                elif y <= 0.0:
                    self.uav_positions[i, 1] = 0.0
                    self.sweep_dir_up[i] = True

        self._resample_K_factors()
        self._update_distances_angles()

        if self.shared_reward == True:
            reward_mean = np.mean(self.reward)
            self.reward = np.full_like(self.reward, reward_mean)

        self.relay_actions = self.decide_relay_greedy_delta_with_power_cap(
            S_eval=self.n_agent_subcarriers
        )

        self.steps += 1    
        episode_finished = bool(self.steps >= self.episode_limit)
        reward_n = np.asarray(self.reward, dtype=np.float32).reshape(self.n_uavs, 1)
        obs_n = self._get_obs()
        done_n = self._get_done()


        info_n = {
            "stats": self.get_stats(),
            "individual_reward": self.reward.copy(),      # shape (n_agents,)
            "episode_done": episode_finished
            }

        return obs_n, reward_n, np.array(done_n), info_n
    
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

    def _cap_db(self, mu_db: np.ndarray, sigma_db: np.ndarray, los_flag, K=6.0) -> np.ndarray:
        c      = np.log(10)/10
        sig_ln = c * sigma_db
        mu_ln  = np.log(10**(mu_db/10))
        muY    = mu_ln - 0.5*sig_ln**2

        # GH ノードに乗せて SNR の a=exp(…) を得る
        ln_term = muY[...,None] + np.sqrt(2)*sig_ln[...,None]*self.x_gh
        a       = np.exp(ln_term)  # shape(..., m)

        # フェージング別に期待値を計算
        g = self._g_log1p_fading(a, los_flag, K=K)

        # GH 重みで総和 → bit/s
        output = (self.sub_bandwidth/np.log(2)) \
            * np.einsum('...m,m->...', g, self.w_gh) / np.sqrt(np.pi)
        
        illegal_mask = ~np.isfinite(output)
        illegal = int(illegal_mask.sum())

        if illegal:
            raise ValueError("NaN or Infinity detected during _cap_db calculation")

        return output

    def _calculate_los_probability(self, send_position, receive_position):
        d_ij = distance.euclidean(send_position, receive_position)

        if d_ij != 0:
            elevation_angle = np.degrees(np.arcsin(abs(receive_position[2] - send_position[2])/ d_ij))
        else:
            raise ValueError("Distance is 0 when calculating LoS probability")

        if receive_position[2] >= self.z_UAV_low:
            los_probability = 1
        else:
            los_probability = 1 / (1 + self.a * np.exp(-self.b * (elevation_angle - self.a)))

        return los_probability

    def _expected_direct_capacity_vec(self, S_eval: int):
        N = self.n_uavs
        S_eval = max(1, int(S_eval))

        d_dir = np.linalg.norm(self.uav_positions - self.pilot_positions, axis=1)
        d_dir = np.maximum(d_dir, 1.0)
        c0 = 20*np.log10(self.f_c) + 20*np.log10(4*np.pi / self.c_0)

        # ★ 1SC電力でのSNR(dB)基準
        k_db_1sc = 10*np.log10(self.tx_power_per_sc / (self.noise_power * self.sub_bandwidth))
        pl = 20*np.log10(d_dir) + c0

        muL = k_db_1sc - pl - self.mean_eta_los
        muN = k_db_1sc - pl - self.mean_eta_nlos
        sigL = np.sqrt(self.variance_eta_los)
        sigN = np.sqrt(self.variance_eta_nlos)

        if not hasattr(self, "_calc_los_prob_vec"):
            self._build_los_vectorizer()
        Dmat = np.linalg.norm(self.pilot_positions[None,:,:] - self.uav_positions[:,None,:], axis=-1)
        pL = self._calc_los_prob_vec(self.uav_positions, self.pilot_positions, Dmat)
        pL = pL[np.arange(N), np.arange(N)]

        # ★ delta_db を使わず、1SC容量×S_eval
        rL_1sc = np.array([self._cap_db(muL[i], sigL, True,  self.K_a2g_los_lin[i]) for i in range(N)])
        rN_1sc = self._cap_db(muN, sigN, False)
        r_1sc  = pL * rL_1sc + (1.0 - pL) * rN_1sc
        return S_eval * r_1sc
    
    def _relay_best_capacity_vec_for_S(self, S_eval: int):
        S_eval = max(1, int(S_eval))

        (mu_a2a, sig_a2a,
        mu_a2g_L, sig_a2g_L,
        mu_a2g_N, sig_a2g_N,
        p_los) = self._prepare_link_stats()

        # 1SCあたり容量を算出
        r1  = np.zeros((self.n_uavs, self.n_uavs))
        r2L = np.zeros((self.n_uavs, self.n_uavs))
        for i in range(self.n_uavs):
            r1[i,:]  = self._cap_db(mu_a2a[i,:],  sig_a2a[i,:],  True,  self.K_a2a_los_lin[i])
            r2L[i,:] = self._cap_db(mu_a2g_L[i,:], sig_a2g_L[i,:], True,  self.K_a2g_los_lin[i])
        r2N = self._cap_db(mu_a2g_N, sig_a2g_N, False)
        r2  = p_los * r2L + (1.0 - p_los) * r2N

        np.fill_diagonal(r1, 0.0); np.fill_diagonal(r2, 0.0)

        # ★ 最適ボトルネック： S * (r1*r2)/(r1+r2)
        with np.errstate(divide='ignore', invalid='ignore'):
            harm = (r1.T * r2) / (r1.T + r2)
            harm = np.nan_to_num(harm, nan=0.0, posinf=0.0, neginf=0.0)

        cap = S_eval * harm  # (i,j)
        best_cap = cap.max(axis=0)
        best_i = cap.argmax(axis=0).astype(int)
        return best_cap, best_i
    
    def decide_relay_by_kSC_no_margin(self, S_eval=2):
        """
        Returns: actions (N,), 0=直通, 1=候補1（n_relay_uav_candidate=1 を仮定）
        """
        C_dir = self._expected_direct_capacity_vec(S_eval)      # (N,)
        C_rl, best_i = self._relay_best_capacity_vec_for_S(S_eval)  # (N,), (N,)

        # 候補との対応を合わせる（単一候補に置き換え）
        self.relay_uav_candidate = best_i.reshape(-1, 1)

        actions = np.zeros(self.n_uavs, dtype=int)
        actions[C_rl > C_dir] = 1
        return actions


    def _sc_cap_per_tx(self) -> int:
        """EIRP上限から同時SC本数の整数上限を算出。"""
        return int(np.floor((self.power_limit_w + self.power_cap_epsilon) / float(self.tx_power_per_sc)))

    def decide_relay_greedy_delta_with_power_cap(self, S_eval=None):
        """
        ΔC(=C_rl - C_dir) 大→小に検討。
        採用で送信UAVの瞬時EIRPが上限超えならスキップ。
        Returns: actions (N,), 0=直通, 1=候補1
        """
        if S_eval is None:
            S_eval = int(self.n_agent_subcarriers)

        # 最良リレー相手と能力（S_eval仮定）を取得・格納
        best_i, C_rl, C_dir = self.choose_single_relay_candidate(
            S_eval=S_eval, store=True, return_caps=True
        )
        delta = C_rl - C_dir
        order = np.argsort(-delta)  # ΔC降順

        S_flow = int(self.n_agent_subcarriers)
        # 初期状態は全直通なので各送信UAVの同時SCは S_flow
        S_act = np.full(self.n_uavs, S_flow, dtype=int)
        actions = np.zeros(self.n_uavs, dtype=int)

        pmax = float(self.power_limit_w + self.power_cap_epsilon)
        psc  = float(self.tx_power_per_sc)

        for j in order:
            if delta[j] <= 0.0:
                break  # 以降は利得なし
            i = int(best_i[j])
            if i == j:
                continue  # 自己リレーは無意味

            # 切替後のリレー送信UAV i の瞬時電力をチェック
            # 直通→リレーで S_act[i] は +S_flow, S_act[j] は -S_flow
            p_i_after = (S_act[i] + S_flow) * psc
            if p_i_after <= pmax:
                actions[j] = 1  # relay_uav_candidate[j][0] が i になる（store=True 済み）
                S_act[i] += S_flow
                S_act[j] -= S_flow
            # 超える場合は採用しない（直通のまま）

        return actions


    def _sample_rayleigh_power(self):
        # |h|^2 ~ Exp(1)
        return np.random.exponential()

    def _sample_rician_power(self, K=6.0):
        # Rician K-factor
        s = np.sqrt(K/(K+1))
        sigma = np.sqrt(1/(2*(K+1)))
        I = np.random.normal(s, sigma)
        Q = np.random.normal(0.0, sigma)
        return I*I + Q*Q

    def _g_log1p_fading(self, a, los=True, K=6.0):
        a = np.asarray(a, dtype=np.float64)

        if not los:
            tiny = np.finfo(np.float64).tiny
            a_clipped = np.maximum(a, tiny)
            x = 1.0 / a_clipped
            g = np.empty_like(a_clipped)
            mask_direct = (x <= 50.0)
            g[mask_direct] = np.exp(x[mask_direct]) * exp1(x[mask_direct])
            am = a_clipped[~mask_direct]
            g[~mask_direct] = am * (1.0 - am + 2.0*am**2 - 6.0*am**3 + 24.0*am**4)
            return g


        t_over = self.x_lg / (1.0 + K)                    # shape (m_lg,)
        arg = 2.0 * np.sqrt(K * self.x_lg)                # shape (m_lg,)
        pref = np.exp(-K + arg) * i0e(arg) * self.w_lg

        z = np.log1p(a[..., :, None] * t_over[None, ...]) # shape (..., m_gh, m_lg)
        g = np.tensordot(z, pref, axes=([-1],[0]))        # shape (..., m_gh)
        return g

    def calculate_snr(self, send_position, receive_position, los_flag, n_sc: int = 1, tx_index: int = None):
        d_ij = max(distance.euclidean(send_position, receive_position), 1.0)
        noise_power = self.noise_power * self.sub_bandwidth

        # 路損 + シャドウイング
        eta = np.random.normal(
            self.mean_eta_los  if los_flag else self.mean_eta_nlos,
            np.sqrt(self.variance_eta_los) if los_flag else np.sqrt(self.variance_eta_nlos)
        )
        path_loss_db = (20*np.log10(d_ij) + 20*np.log10(self.f_c) + 20*np.log10(4*np.pi/self.c_0) + eta)

        # ★ 1SC電力を常に一定で使用（同時SC数による割り算はしない）
        p_sc = self.tx_power_per_sc
        prx = p_sc * 10**(-path_loss_db/10)

        # フェージング
        is_a2a = (send_position[2] >= self.z_UAV_low) and (receive_position[2] >= self.z_UAV_low)
        if los_flag:
            if tx_index is not None:
                K_lin = float(self.K_a2a_los_lin[tx_index]) if is_a2a else float(self.K_a2g_los_lin[tx_index])
            else:
                K_lin = 6.0
            fading_gain = self._sample_rician_power(K_lin)
        else:
            fading_gain = self._sample_rayleigh_power()

        snr = (prx * fading_gain) / noise_power
        return snr

    def _build_los_vectorizer(self):
        """Vectorized wrapper を一度だけ生成"""
        def calc(tx_pos, rx_pos, dist):
            # elevation angle
            delta_z = np.abs(rx_pos[None,:,2] - tx_pos[:,None,2])
            elev = np.degrees(np.arcsin(np.divide(delta_z, dist,
                                                out=np.ones_like(dist), where=dist>0)))
            # 判定
            p_los = np.where(rx_pos[None,:,2] >= self.z_UAV_low,
                            1.0,
                            1.0 / (1 + self.a * np.exp(-self.b * (elev - self.a))))
            return p_los
        self._calc_los_prob_vec = calc

    def _prepare_link_stats(self):
        N = self.n_uavs
        c0 = 20*np.log10(self.f_c) + 20*np.log10(4*np.pi / self.c_0)

        # ★ 1SC電力での k_db
        k_db_1sc = 10*np.log10(self.tx_power_per_sc / (self.noise_power * self.sub_bandwidth))

        sig_L = np.sqrt(self.variance_eta_los)
        sig_N = np.sqrt(self.variance_eta_nlos)

        d_u2u = np.maximum(self.u2u_distance, 1.0)
        d_p2u = np.maximum(self.p2u_distance, 1.0)

        pl_u2u = 20*np.log10(d_u2u) + c0
        pl_p2u = 20*np.log10(d_p2u) + c0

        mu_a2a_L = k_db_1sc - pl_u2u - self.mean_eta_los
        mu_a2g_L = k_db_1sc - pl_p2u.T - self.mean_eta_los  # [relay->pilot]
        mu_a2g_N = k_db_1sc - pl_p2u.T - self.mean_eta_nlos

        sig_a2a_L = np.full_like(mu_a2a_L, sig_L)
        sig_a2g_L = np.full_like(mu_a2g_L, sig_L)
        sig_a2g_N = np.full_like(mu_a2g_L, sig_N)

        if not hasattr(self, "_calc_los_prob_vec"):
            self._build_los_vectorizer()
        p_los_mat = self._calc_los_prob_vec(self.uav_positions, self.pilot_positions, d_p2u.T)

        np.fill_diagonal(mu_a2a_L, 0.0); np.fill_diagonal(mu_a2g_L, 0.0)
        np.fill_diagonal(mu_a2g_N, 0.0); np.fill_diagonal(p_los_mat, 0.0)

        return (mu_a2a_L, sig_a2a_L,
                mu_a2g_L, sig_a2g_L,
                mu_a2g_N, sig_a2g_N,
                p_los_mat)
    

    def allocate_global_sc_with_commits(self, relay_actions):
        """
        - 総SC=60を各フロー（j）に6本ずつ固定配分（n_agent_subcarriers）
        - 直通: n_dir[j] = 6
        - リレー: jが選んだiに対し、6本を A2A(j->i) / A2G(i->pilot_j) に分けて等化
        - 戻り値: n_dir[j], n_a2a[j,i], n_a2g[i,j], S_act[sender]
        """
        N = self.n_uavs
        S_flow = int(self.n_agent_subcarriers)

        # jのコミット（>0ならリレー先i、0なら直通）
        relay_of = np.full(N, -1, dtype=int)
        for j in range(N):
            a = int(relay_actions[j])
            if a > 0:
                i = int(self.relay_uav_candidate[j][a-1])
                if i != j:
                    relay_of[j] = i

        n_dir = np.zeros(N, dtype=int)
        n_a2a = np.zeros((N,N), dtype=int)
        n_a2g = np.zeros((N,N), dtype=int)

        # 1SC容量の前計算
        (mu_a2a, sig_a2a,
        mu_a2g_L, sig_a2g_L,
        mu_a2g_N, sig_a2g_N,
        p_los) = self._prepare_link_stats()

        r1  = np.zeros((N,N)); r2L = np.zeros((N,N))
        for i in range(N):
            r1[i,:]  = self._cap_db(mu_a2a[i,:],  sig_a2a[i,:],  True,  self.K_a2a_los_lin[i])
            r2L[i,:] = self._cap_db(mu_a2g_L[i,:], sig_a2g_L[i,:], True,  self.K_a2g_los_lin[i])
        r2N = self._cap_db(mu_a2g_N, sig_a2g_N, False)
        r2  = p_los * r2L + (1.0 - p_los) * r2N
        np.fill_diagonal(r1, 0.0); np.fill_diagonal(r2, 0.0)

        # 直通の1SC容量（i==j）
        d_dir = np.linalg.norm(self.uav_positions - self.pilot_positions, axis=1)
        d_dir = np.maximum(d_dir, 1.0)
        c0 = 20*np.log10(self.f_c) + 20*np.log10(4*np.pi / self.c_0)
        k_db_1sc = 10*np.log10(self.tx_power_per_sc / (self.noise_power * self.sub_bandwidth))
        pl_det_dir = 20*np.log10(d_dir) + c0
        mu_dirL = k_db_1sc - pl_det_dir - self.mean_eta_los
        mu_dirN = k_db_1sc - pl_det_dir - self.mean_eta_nlos
        if not hasattr(self, "_calc_los_prob_vec"):
            self._build_los_vectorizer()
        Dmat = np.linalg.norm(self.pilot_positions[None,:,:] - self.uav_positions[:,None,:], axis=-1)
        pL_dir = self._calc_los_prob_vec(self.uav_positions, self.pilot_positions, Dmat)
        pL_dir = pL_dir[np.arange(N), np.arange(N)]
        rdir_1sc = np.array([
            pL_dir[i]*self._cap_db(mu_dirL[i], np.sqrt(self.variance_eta_los), True,  self.K_a2g_los_lin[i])
        + (1.0-pL_dir[i])*self._cap_db(mu_dirN[i], np.sqrt(self.variance_eta_nlos), False)
        for i in range(N)
        ])

        # 各フローの割当
        for j in range(N):
            i = relay_of[j]
            if i < 0:
                # 直通
                n_dir[j] = S_flow
            else:
                # 等化： n_a2a ≈ S * r2/(r1+r2)
                r1_ji = float(r1[j,i]); r2_ij = float(r2[i,j])
                if r1_ji <= 0 and r2_ij <= 0:
                    n_a2a[j, i] = 0;            n_a2g[i, j] = S_flow
                elif r1_ji <= 0:
                    n_a2a[j, i] = 0;            n_a2g[i, j] = S_flow
                elif r2_ij <= 0:
                    n_a2a[j, i] = S_flow;       n_a2g[i, j] = 0
                else:
                    n_a2a_star = int(round(S_flow * r2_ij / (r1_ji + r2_ij)))
                    n_a2a_star = max(0, min(S_flow, n_a2a_star))
                    n_a2a[j, i] = n_a2a_star
                    n_a2g[i, j] = S_flow - n_a2a_star

        # 送信者ごとの同時送信本数（参照用）
        S_act = n_dir.copy()            # 直通は sender=j
        S_act += n_a2a.sum(axis=1)      # A2A は sender=j（行和）
        S_act += n_a2g.sum(axis=1)      # A2G は sender=i（行和）

        self.r1_1sc = r1
        self.r2_1sc = r2
        self.rdir_1sc = rdir_1sc

        cap_expected = np.zeros(N, dtype=float)
        for j in range(N):
            if n_a2a[j,:].sum() == 0 and n_a2g[:,j].sum() == 0:
                # 直通
                cap_expected[j] = float(n_dir[j]) * float(rdir_1sc[j])
            else:
                # リレー（ボトルネック）
                i_a2a = np.argmax(n_a2a[j,:]) if n_a2a[j,:].sum() > 0 else -1
                i_a2g = np.argmax(n_a2g[:,j]) if n_a2g[:,j].sum() > 0 else -1
                i = i_a2a if i_a2a >= 0 else i_a2g
                c1 = float(n_a2a[j,i]) * float(r1[j,i])
                c2 = float(n_a2g[i,j]) * float(r2[i,j])
                cap_expected[j] = min(c1, c2)

        self.cap_expected = cap_expected

        return n_dir, n_a2a, n_a2g, S_act
    
    def choose_single_relay_candidate(self, S_eval=2, store=True, return_caps=False):
        """
        各受信者 j の最良リレー相手 i* を 1 つだけ選ぶ（S_eval 仮定）。
        store=True なら self.relay_uav_candidate を上書き（形状 (N,1)）。
        return_caps=True なら (best_i, C_rl, C_dir) を返す。
        """
        # リレー時の最良容量（列ごとに最大）と、そのときの相手インデックス
        C_rl, best_i = self._relay_best_capacity_vec_for_S(S_eval)   # (N,), (N,)
        # 直通容量（同じ S_eval 仮定で power split を反映）
        C_dir = self._expected_direct_capacity_vec(S_eval)           # (N,)

        if store:
            self.relay_uav_candidate = best_i.reshape(-1, 1)

        if return_caps:
            return best_i, C_rl, C_dir
        return best_i    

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


    def generate_fov_matrix(self, h_direction, v_direction):
        h_std = np.sqrt(self.h_var)
        phi_p = np.random.normal(h_direction, h_std)
        
        if np.random.rand() < self.p_v:
            theta_p = v_direction
        else:
            v_std = np.sqrt(self.v_var)
            theta_p = np.random.normal(v_direction - self.v_mean, v_std)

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
        return np.stack(obs_list, axis=0)

    def _get_obs_agent(self, agent_number):
        obs = []


        # 自分（agent）との距離・角度        
        obs.extend([
            self.p2u_distance[agent_number][agent_number] / self.scale_distance,
            self.angles_deg   [agent_number][agent_number] / self.scale_degree,
            float(self.relay_actions[agent_number]) 
        ])
        # リレー候補 UAV との各種指標
        for relay_uav in self.relay_uav_candidate[agent_number]:
            obs.extend([
                self.p2u_distance[agent_number][relay_uav] / self.scale_distance,
                self.u2u_distance[agent_number][relay_uav] / self.scale_distance,
                self.angles_deg  [agent_number][relay_uav] / self.scale_degree
            ])
        if not self.part_flag:
        
            # pilot(i) の (x, y)
            pilot_xy = (self.pilot_positions[:, :2] / self.scale_distance).reshape(-1)
            # UAV の (x, y, z) をフラット化
            uav_xyz = (self.uav_positions / self.scale_distance).reshape(-1)

            obs.extend(pilot_xy.tolist())
            obs.extend(uav_xyz.tolist())            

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
        share_obs_dim = 3 + 3 * self.n_relay_uav_candidate
        if not self.part_flag:
            share_obs_dim += 5 * self.n_uavs
        return share_obs_dim * self.n_uavs
        
    def get_stats(self):
        def normalize(val):
            return val / self.episode_limit / self.n_uavs

        def normalize_episode(val):
            return val / self.episode_limit

        def compute_qoe():            
            qoe_sum = (
                self.stats_bitrate_reward 
                - self.space_jitter_penalty 
                - self.temp_jitter_penalty
                - self.stats_stall_penalty
                )
            qoe = qoe_sum / self.episode_limit / self.n_uavs
            return qoe
                
        avg_sc = (self.sc_use_sum_per_agent / max(1, self.steps)).tolist()

        def pxx_from_hist(hist_row, p=0.95):
            total = hist_row.sum()
            if total <= 0:
                return 0
            cum = 0
            for s, c in enumerate(hist_row):
                cum += c
                if cum / total >= p:
                    return s
            return len(hist_row) - 1

        sc_p95 = [pxx_from_hist(self.sc_use_hist_per_agent[i], p=0.95) for i in range(self.n_uavs)]

        return {
            "relay_count"               : normalize_episode(self.n_relay_stats),
            "transmission_rate"         : normalize(self.stats_transmission_rate),
            "quality_in"                : normalize(self.stats_in_quality),
            "width_horizon"             : normalize(self.stats_horizon_action),
            "width_upper"               : normalize(self.stats_upper_action),
            "width_lower"               : normalize(self.stats_lower_action),
            "sent_completion_count"     : normalize_episode(self.stats_n_sent_tiles),
            "bitrate_reward"            : normalize(self.stats_bitrate_reward),
            "spacial_jitter_penalty"    : normalize(self.space_jitter_penalty),
            "temporal_jitter_penalty"   : normalize(self.temp_jitter_penalty),
            "stall_penalty"             : normalize(self.stall_penalty),
            "QoE"                       : compute_qoe(),
            "env"                       : self.env_change,
            "steps"                     : self.steps,
            "sc_max_per_agent"          : self.sc_use_max_per_agent.tolist(),
            "sc_max_global"             : int(self.sc_use_max_global),
            "sc_avg_per_agent"          : avg_sc,
            "sc_p95_per_agent"          : sc_p95,
            "sc_hist_global"            : self.sc_use_hist.tolist(),  # 必要なら可視化で使う
            "pwr_max_w_per_agent"       : self.sc_power_max_w_per_agent.tolist(),
            "pwr_max_global_w"          : float(self.sc_power_max_global_w),
            "power_violation_steps"     : int(self.sc_violation_steps),
            "power_violation_count_per_agent"   : self.sc_violation_count.tolist(),
            "power_limit_w"             : float(self.power_limit_w),
            "tx_power_per_sc_w"         : float(self.tx_power_per_sc),
            }

    def render(self):
        raise NotImplementedError

    def close(self):
        pass