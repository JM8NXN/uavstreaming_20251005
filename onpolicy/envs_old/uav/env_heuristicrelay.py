import math
import numpy as np
from itertools import product
from scipy.spatial import distance
import gym
from gym import spaces 
import random
from numpy.polynomial.hermite import hermgauss
from scipy.special import expi
from numpy.polynomial.laguerre import laggauss
from scipy.special import i0 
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
        self.h_area = 2_000
        self.v_area = 2_000
        self.z_UAV_low = 90
        self.z_UAV_upper = 110
        self.m_tiles = 18  # 動画の縦方向のタイル数
        self.n_tiles = 36  # 動画の横方向のタイル数
        self.fov_m_tiles = 10
        self.fov_n_tiles = 10
        self.all_fov_tiles = self.fov_n_tiles * self.fov_m_tiles
        self.video_quality_max = 5
        self.n_relay_uav_candidate = 1
        self.K_factor = 6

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
        self.P_UAV = 0.1  # W
        self.total_bandwidth = 20e6
        self.sub_bandwidth = self.total_bandwidth / self.n_subcarriers
        self.noise_power = (1.38e-23)*290

        self.pilot_positions = np.zeros((self.n_uavs, 3)) 
        self.uav_positions = np.zeros((self.n_uavs, 3))
        self.uav_velocities = np.zeros((self.n_uavs, 3))
        self.uav_destination = np.zeros((self.n_uavs, 3))

        self.previous_fov_bitrate_mean = np.zeros(self.n_uavs) # 1ステップ前のFoV内の平均動画品質
        self.p_v = 0.3  # 垂直視角が固定値となる確率

        #self.bitrate_for_video_quality = [6.66e5, 16.18e5, 24.29e5, 32.01e5, 40.23e5]  # 各品質レベルに対するタイルのビットレート
        # self.bitrate_for_video_quality = [1028, 2497, 3748, 4940, 6208]  # 各品質レベルに対するタイルのビットレート，35, 40, 45, 50QP
        self.bitrate_for_video_quality = np.array(
            [1088, 2970, 7135, 16134, 33617],
              dtype=np.float32
          )   # 各品質レベルに対するタイルのビットレート，22, 27, 32, 37, 42QP
        self.h_mean = 0
        self.v_mean = -np.pi/180*30
        self.h_var = np.pi/180*50 # 水平方向の分散
        self.v_var = np.pi/180*20 # 垂直方向の分散

        self.fov_matrix_1sigma = fov_matrix_1sigma.astype(bool)
        self.fov_matrix_2sigma = fov_matrix_2sigma.astype(bool)

        self.n_tiles_1sigma = 226
        self.n_tiles_2sigma = 400

        self.env_change = True

        self.weight_utility_reward = 1.0
        self.weight_temporal_jitter_penalty = 0.1
        self.weight_spacial_jitter_penalty = 0.1
        self.reward_scale = 1.0e4
        self.reward_scale_log = 1.0e5
        self.shared_reward = False
        self.n_violate = 0
        self.steps = 0

        self.log_reward_flag = False
        self.reference_bitrate = self.bitrate_for_video_quality[0] * self.all_fov_tiles

        share_obs_dim = self._get_share_obs_size()
        self.share_observation_space = [
            spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(share_obs_dim,), dtype=np.float32
            )
            for _ in range(self.n_uavs)
        ]

        obs_num_agent = 2 + 3 * self.n_relay_uav_candidate
        obs_space = spaces.Box(low=-np.inf, high=np.inf,
                            shape=(obs_num_agent,), dtype=np.float32)

        self.observation_space = [obs_space for _ in range(self.n_uavs)]

        self.n_relay_actions = 1 + self.n_relay_uav_candidate
        self.n_video_actions = self.video_quality_max
        self.n_a2a_sbcr_relay = np.zeros((self.n_uavs, self.n_uavs), dtype=int)
        self.n_a2g_sbcr_relay = np.zeros((self.n_uavs, self.n_uavs), dtype=int)

        n_gh = 12
        self.x_gh, self.w_gh = hermgauss(n_gh)
        n_lg = 12
        self.x_lg, self.w_lg = laggauss(n_lg)
        self._ric_pref = np.exp(-self.K_factor) * i0(2.0*np.sqrt(self.K_factor * self.x_lg)) * self.w_lg
        self._t_over_1pK = self.x_lg / (1.0 + self.K_factor)

        self.action_space = [
            spaces.MultiDiscrete([self.n_video_actions, self.n_video_actions])
            for _ in range(self.n_uavs)
        ]

        self.reward = np.zeros(self.n_uavs)

        self.agent_relay_flag = [False for _ in range(self.n_uavs)]         # リレーするか否か [[エージェント0がリレーするか],[],…]
        self.relay_actions = [0] * self.n_uavs
        self.relay_uav = [0] * self.n_uavs
        self.video_quality_2sigma = [0] * self.n_uavs
        self.video_quality_1sigma = [0] * self.n_uavs

        self.scale_distance = 1000.0
        self.scale_degree = 90.0

    def seed(self, seed=None):
        if seed is None:
            np.random.seed(1)
        else:
            np.random.seed(seed)

    def reset(self):
        # エピソードの初期化
        self.steps = 0
        self.previous_fov_bitrate_mean = np.zeros(self.n_uavs) # 1ステップ前のFoV内の平均動画品質
        self.n_violate = 0
        self.n_relay_stats = 0
        self.over_subcarrier_sum = 0
        self.stats_last_n_subcarriers = 0
        self.stats_transmission_rate = 0
        self.stats_1sigma_quality = 0
        self.stats_2sigma_quality = 0
        self.stats_n_sent_base_tiles = 0
        self.stats_n_sent_1sigma_tiles = 0
        self.stats_n_sent_2sigma_tiles = 0
        self.stats_qoe = 0
        self.stats_bitrate_reward = 0
        self.temp_jitter_penalty = 0
        self.space_jitter_penalty = 0

        x_pilots = np.random.uniform(0, self.h_area, size=self.n_uavs)
        y_pilots = np.random.uniform(0, self.v_area, size=self.n_uavs)

        # pilotはz=0固定
        self.pilot_positions[:, 0] = x_pilots
        self.pilot_positions[:, 1] = y_pilots
        self.pilot_positions[:, 2] = 0.0

        if self.env_change == False:
            # 1) パイロットの (x,y) をコピーしてシャッフル
            #    pilot_positions は (n_uavs, 3) の ndarray とする
            uav_xy = self.pilot_positions[:, :2].copy()
            perm = np.roll(np.arange(self.n_uavs), 1)  
            uav_xy = uav_xy[perm]

            # 2) ランダムな z を生成
            z_vals = np.random.uniform(
                self.z_UAV_low, self.z_UAV_upper,
                size=(self.n_uavs,)
            )

            # 3) UAV の初期位置を設定
            self.uav_positions[:, :2] = uav_xy
            self.uav_positions[:, 2]  = z_vals

            # 4) 目的地を初期位置と同じにしてホバリング
            self.uav_destination = self.uav_positions.copy()

            # 5) 移動させない（速度ゼロ）
            self.uav_velocities = np.zeros((self.n_uavs, 3), dtype=float)
        else:            
            x_uavs = np.random.uniform(0, self.h_area, size=self.n_uavs)
            y_uavs = np.random.uniform(0, self.v_area, size=self.n_uavs)
            z_uavs = np.random.uniform(self.z_UAV_low, self.z_UAV_upper, size=self.n_uavs)

            # UAVはz=self.z_UAV固定
            self.uav_positions[:, 0] = x_uavs
            self.uav_positions[:, 1] = y_uavs
            self.uav_positions[:, 2] = z_uavs

            x_dests = np.random.uniform(0, self.h_area, size=self.n_uavs)
            y_dests = np.random.uniform(0, self.v_area, size=self.n_uavs)
            z_dests = np.random.uniform(self.z_UAV_low, self.z_UAV_upper, size=self.n_uavs)

            self.uav_destination[:, 0] = x_dests
            self.uav_destination[:, 1] = y_dests
            self.uav_destination[:, 2] = z_dests

            # 速度 = (目的地 - 現在地) / episode_limit
            self.uav_velocities[:, 0] = (x_dests - self.uav_positions[:, 0]) / self.episode_limit
            self.uav_velocities[:, 1] = (y_dests - self.uav_positions[:, 1]) / self.episode_limit
            self.uav_velocities[:, 2] = (z_dests - self.uav_positions[:, 2]) / self.episode_limit

        self._update_distances_angles()
        self.score_mat = self.build_relay_score_matrix()
        self.relay_uav_candidate = np.argsort(self.score_mat, axis=0)[-self.n_relay_uav_candidate:, :].T

        obs = self._get_obs()
        return obs


    def change_env(self):
        self.env_change = True

    def step(self, actions):
        # print(f"actions: {actions}")
        # Decide relay and subcarrier selections
        self.violate_flag = False

        self.reward = np.zeros(self.n_uavs)

        # actions
        self.relay_actions = self.heuristic_relay_actions()
        for agent_index in range(self.n_uavs):
            self.video_quality_1sigma[agent_index] = int(actions[agent_index][0])
            self.video_quality_2sigma[agent_index] = int(actions[agent_index][1])
            self.stats_1sigma_quality += self.video_quality_1sigma[agent_index]
            self.stats_2sigma_quality += self.video_quality_2sigma[agent_index]

        # calculate the transmission rate for each agent
        # それぞれのエージェントがどのサブキャリアを使用するか，そして干渉についての処理

        # リレーするかどうかのフラグ
        for uav_index, relay_uav_index in enumerate(self.relay_actions):
            if relay_uav_index != 0:
                relay_uav_agent = self.relay_uav_candidate[uav_index][relay_uav_index-1]
                self.agent_relay_flag[uav_index] = True
                self.relay_uav[uav_index] = relay_uav_agent
                self.n_relay_stats += 1
            else:
                self.agent_relay_flag[uav_index] = False

        # print(f"relayactions: {self.relay_actions} relayuav: {self.relay_uav}")

        total_transmission_rate = [0] * self.n_uavs
        stats_total_transmission_rate = [0] * self.n_uavs

        for uav_index in range(self.n_uavs):
            # calculate transmission rate 
            if not self.agent_relay_flag[uav_index]:   # directly communication
                los_probability = self._calculate_los_probability(self.uav_positions[uav_index], self.pilot_positions[uav_index])
                los_flag = (np.random.rand() < los_probability)
                snr = self.calculate_snr(self.uav_positions[uav_index], self.pilot_positions[uav_index], los_flag)
                transmission_rate_a2g = self.sub_bandwidth * math.log2(1 + snr)
                total_transmission_rate[uav_index] = transmission_rate_a2g * self.n_agent_subcarriers
            elif self.agent_relay_flag[uav_index]:  # relay communication
                # decide subcarrier allocation by greedy
                snr_a2a = self.calculate_snr(self.uav_positions[self.relay_uav[uav_index]], self.uav_positions[uav_index], True)
                los_probability = self._calculate_los_probability(self.uav_positions[self.relay_uav[uav_index]], self.pilot_positions[uav_index])
                los_flag = (np.random.rand() < los_probability)
                snr_a2g = self.calculate_snr(self.uav_positions[self.relay_uav[uav_index]], self.pilot_positions[uav_index], los_flag)
                transmission_rate_a2a = self.n_a2a_sbcr_relay[self.relay_uav[uav_index]][uav_index] * self.sub_bandwidth * math.log2(1 + snr_a2a)
                transmission_rate_a2g = self.n_a2g_sbcr_relay[self.relay_uav[uav_index]][uav_index] * self.sub_bandwidth * math.log2(1 + snr_a2g)
                total_transmission_rate[uav_index] = min(transmission_rate_a2a, transmission_rate_a2g)
            stats_total_transmission_rate[uav_index] = total_transmission_rate[uav_index]

            # ベースレイヤが全て送信可能か
            if total_transmission_rate[uav_index] >= self.bitrate_for_video_quality[0] * self.n_tiles * self.m_tiles:
                total_transmission_rate[uav_index] -= self.bitrate_for_video_quality[0] * self.n_tiles * self.m_tiles
                self.stats_n_sent_base_tiles += 1
            else:
                self.reward[uav_index] -= 1.0
                continue
            sent_tiles = np.ones((self.m_tiles, self.n_tiles), dtype=np.uint8)

            # 1-sigma, 2-sigmaの領域で送信可能かの確認
            bitrate_difference_1sigma = self.bitrate_for_video_quality[self.video_quality_1sigma[uav_index]] - self.bitrate_for_video_quality[0]
            bitrate_difference_2sigma = self.bitrate_for_video_quality[self.video_quality_2sigma[uav_index]] - self.bitrate_for_video_quality[0]

            # 送信されるタイルの品質の計算
            need_1sigma = bitrate_difference_1sigma * self.n_tiles_1sigma
            if total_transmission_rate[uav_index] >= need_1sigma: # 1sigma領域のタイルの全てが変換可能か
                total_transmission_rate[uav_index] -= need_1sigma
                self.stats_n_sent_1sigma_tiles += 1
                sent_tiles[self.fov_matrix_1sigma] = self.video_quality_1sigma[uav_index] + 1
                need_2sigma =  bitrate_difference_2sigma * self.n_tiles_2sigma               
                if total_transmission_rate[uav_index] >= need_2sigma:   # 2sigma領域のタイルの全てが変換可能か
                    total_transmission_rate[uav_index] -= need_2sigma
                    self.stats_n_sent_2sigma_tiles += 1
                    sent_tiles[self.fov_matrix_2sigma] = self.video_quality_2sigma[uav_index] + 1

            # FoV行列の生成．各ステップで(0, 0)としても等価
            fov_tiles_matrix = self.generate_fov_matrix(0, 0)
            tiles_sent_completion_flag = (sent_tiles[fov_tiles_matrix] > 0).all()

            spacial_jitter = 0
            current_bitrate_mean = 0

            # When all tiles are sent            
            if tiles_sent_completion_flag == True:
                # calculate total bitrate of the tiles in FoV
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
            else :
                self.previous_fov_bitrate_mean[uav_index] = 0
                current_bitrate_mean = 0
                # self.reward[uav_index] -= 1.0 / self.n_uavs

            self.previous_fov_bitrate_mean[uav_index] = current_bitrate_mean

        self.stats_transmission_rate += sum(stats_total_transmission_rate)

        # UAVの位置の更新
        self.uav_positions += self.uav_velocities

        self._update_distances_angles()
        self.score_mat = self.build_relay_score_matrix()
        self.relay_uav_candidate = np.argsort(self.score_mat, axis=0)[-self.n_relay_uav_candidate:, :].T
        

        if self.shared_reward == True:
            reward_mean = np.mean(self.reward)
            self.reward = np.full_like(self.reward, reward_mean)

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
        if los_flag == True:
            g = self._g_log1p_fading(a, los=True, K=K)
        else:
            g = np.exp(1.0/a) * (-expi(-1.0/a))

        # GH 重みで総和 → bit/s
        return (self.sub_bandwidth/np.log(2)) \
            * np.einsum('...m,m->...', g, self.w_gh) / np.sqrt(np.pi)

    def _ergodic_capacity_gh(self,
            tx_pos: np.ndarray,           # shape = (N,3)
            rx_pos: np.ndarray,           # shape = (M,3)
            los_vec: bool = False         # True なら p_los も返す
        ):
        """
        戻り値 : capacity_mat, p_los_mat
        capacity_mat[i,j] = tx_i → rx_j の期待容量 [bit/s]（1 SC）
        """
        # --- 距離 --------------------------
        delta = tx_pos[:, None, :] - rx_pos[None, :, :]   # (N,M,3)
        dist  = np.linalg.norm(delta, axis=-1)            # (N,M)
        dist  = np.maximum(dist, 1e-6)
        # --- 決定論的パスロス定数 ----------
        pl_det = 20*np.log10(dist) + 20*np.log10(self.f_c) \
                + 20*np.log10(4*np.pi / self.c_0)        # (N,M)
        k_db   = 10*np.log10(self.P_UAV / (self.noise_power * self.sub_bandwidth))
        # --- μ, σ -------------------------
        mu_los  = k_db - pl_det - self.mean_eta_los        # (N,M)
        mu_nlos = k_db - pl_det - self.mean_eta_nlos
        sig_los = np.sqrt(self.variance_eta_los)
        sig_nlos = np.sqrt(self.variance_eta_nlos)
        # --- Cap(LoS), Cap(NLoS) ----------
        c_los  = self._cap_db(mu_los,  sig_los, los_flag=True, K=self.K_factor)
        c_nlos = self._cap_db(mu_nlos, sig_nlos, los_flag=False)
        # --- LoS確率 ----------------------
        if not hasattr(self, "_calc_los_prob_vec"):
            self._build_los_vectorizer()
        p_los = self._calc_los_prob_vec(tx_pos, rx_pos, dist)  # (N,M)
        # --- 混合 -------------------------
        cap_mat = p_los * c_los + (1.0 - p_los) * c_nlos
        if tx_pos is rx_pos:
            np.fill_diagonal(cap_mat, 0.0)
        return (cap_mat, p_los) if los_vec else cap_mat

    def _calculate_los_probability(self, send_position, receive_position):
        d_ij = distance.euclidean(send_position, receive_position)

        if d_ij != 0:
            elevation_angle = np.degrees(np.arcsin(abs(receive_position[2] - send_position[2])/ d_ij))
        else:
            elevation_angle = 90

        if receive_position[2] >= self.z_UAV_low:
            los_probability = 1
        else:
            los_probability = 1 / (1 + self.a * np.exp(-self.b * (elevation_angle - self.a)))

        return los_probability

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
        a = np.asarray(a, dtype=np.float64)  # a: shape (..., m_gh)

        if not los:  # Rayleigh: 厳密閉形式
            return np.exp(1.0/a) * (-expi(-1.0/a))   # shape (..., m_gh)

        # Rician(K): LG で t を畳み込み（m_lg を消す）
        if K == self.K_factor:
            t_over = self._t_over_1pK               # (m_lg,)
            pref   = self._ric_pref                 # (m_lg,)
        else:
            from scipy.special import i0
            t_over = self.x_lg / (1.0 + K)
            pref   = np.exp(-K) * i0(2.0*np.sqrt(K*self.x_lg)) * self.w_lg

        # z: shape (..., m_gh, m_lg)
        z = np.log1p(a[..., :, None] * t_over[None, ...])
        # m_lg を内積で畳む → shape (..., m_gh)
        g = np.tensordot(z, pref, axes=([-1],[0]))
        return g

    def calculate_snr(self, send_position, receive_position, los_flag):


        d_ij = distance.euclidean(send_position, receive_position)
        noise_power = self.noise_power * self.sub_bandwidth

        # メインリンクパスロス
        eta = np.random.normal(
            self.mean_eta_los  if los_flag else self.mean_eta_nlos,
            np.sqrt(self.variance_eta_los) if los_flag else np.sqrt(self.variance_eta_nlos)
        )

        path_loss_db = (20*np.log10(d_ij)
                        + 20*np.log10(self.f_c)
                        + 20*np.log10(4*np.pi/self.c_0)
                        + eta)
        prx = self.P_UAV * 10**(-path_loss_db/10)

        fading_gain = ( self._sample_rician_power(self.K_factor) if los_flag
                    else self._sample_rayleigh_power() )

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
        """
        LoS / NLoS の μ,σ と p_los を全部返す
        戻り値:
        (mu_a2a_L, sig_a2a_L,
        mu_a2g_L, sig_a2g_L,
        mu_a2g_N, sig_a2g_N,
        p_los_a2g)    すべて shape=(N,N)
        """
        N = self.n_uavs
        c0 = 20*np.log10(self.f_c) + 20*np.log10(4*np.pi / self.c_0)
        k_db = 10*np.log10(self.P_UAV / (self.noise_power * self.sub_bandwidth))

        sig_L = np.sqrt(self.variance_eta_los)
        sig_N = np.sqrt(self.variance_eta_nlos)

        # --- 距離 -------------------------------------------------
        d_u2u = np.maximum(self.u2u_distance, 1e-6)
        d_p2u = np.maximum(self.p2u_distance, 1e-6)   # row=pilot, col=uav

        # --- μ ----------------------------------------------------
        pl_u2u = 20*np.log10(d_u2u) + c0
        pl_p2u = 20*np.log10(d_p2u) + c0

        mu_a2a_L = k_db - pl_u2u - self.mean_eta_los
        mu_a2g_L = k_db - pl_p2u.T - self.mean_eta_los   # transposeで [relay→pilot]
        mu_a2g_N = k_db - pl_p2u.T - self.mean_eta_nlos

        # --- σ ----------------------------------------------------
        sig_a2a_L = np.full_like(mu_a2a_L, sig_L)
        sig_a2g_L = np.full_like(mu_a2g_L, sig_L)
        sig_a2g_N = np.full_like(mu_a2g_L, sig_N)

        # --- p_los (relay→pilot) ---------------------------------
        if not hasattr(self, "_calc_los_prob_vec"):
            self._build_los_vectorizer()
        p_los_mat = self._calc_los_prob_vec(self.uav_positions,   # tx = relay
                                            self.pilot_positions, # rx = pilot
                                            d_p2u.T)              # (N,N)

        # 対角は使わないので 0 埋め
        np.fill_diagonal(mu_a2a_L, 0.0); np.fill_diagonal(mu_a2g_L, 0.0)
        np.fill_diagonal(mu_a2g_N, 0.0); np.fill_diagonal(p_los_mat, 0.0)
        return (mu_a2a_L, sig_a2a_L,
                mu_a2g_L, sig_a2g_L,
                mu_a2g_N, sig_a2g_N,
                p_los_mat)
    

    def _expected_bottleneck_capacity_gh(
            self, mu1_db, sig1_db, mu2_db, sig2_db,
            n1, n2, los2=True):
        """
        リンク1 (A2A) は LoS 前提 → Rayleighではなく Rician
        los2 : 第2リンク(A2G) が LoS なら True, NLoS なら False
        他の引数は従来と同じ
        """
        x, w = self.x_gh, self.w_gh          # GH ノード
        c = np.log(10)/10                    # dB → ネイピア換算
        # ---- lognormal 変換 ----
        sig1_ln = c * sig1_db
        sig2_ln = c * sig2_db
        mu1_ln  = np.log(10**(mu1_db/10))
        mu2_ln  = np.log(10**(mu2_db/10))
        muY1 = mu1_ln - 0.5*sig1_ln**2
        muY2 = mu2_ln - 0.5*sig2_ln**2

        ln1 = muY1 + np.sqrt(2)*sig1_ln * x           # (m,)
        ln2 = muY2 + np.sqrt(2)*sig2_ln * x
        a1  = np.exp(ln1)                             # 平均 SNR
        a2  = np.exp(ln2)

        # ---- フェージング期待値 g(γ) ----
        r1 = self._g_log1p_fading(a1, los=True,  K=self.K_factor)    # A2A→LoS
        r2 = self._g_log1p_fading(a2, los=los2, K=self.K_factor)     # A2G→LoS/NLoS

        # ---- 二重 GH 積分 & 最小ボトルネック ----
        bottleneck = np.minimum(n1 * r1[:, None], n2 * r2[None, :])  # (m,m)
        integ = (w @ bottleneck @ w) / np.pi
        return (self.sub_bandwidth / np.log(2)) * integ              # [bit/s]

    def build_relay_score_matrix(self, fill_diagonal=-np.inf):
        N, S_tot = self.n_uavs, self.n_agent_subcarriers
        S = np.full((N, N), fill_diagonal, dtype=float)
        n_a2a_mat = np.zeros((N, N), dtype=int)
        n_a2g_mat = np.zeros((N, N), dtype=int)

        (mu_a2a, sig_a2a,
        mu_a2g_L, sig_a2g_L,
        mu_a2g_N, sig_a2g_N,
        p_los) = self._prepare_link_stats()

        # --- 1サブキャリア当たりの期待容量を行列一括で算出 ---
        # A2A は LoS（Rician）
        r1 = self._cap_db(mu_a2a,  sig_a2a,  los_flag=True,  K=self.K_factor)  # (N,N)
        # A2G は LoS/NLoS 混在
        r2L = self._cap_db(mu_a2g_L, sig_a2g_L, los_flag=True,  K=self.K_factor)  # (N,N)
        r2N = self._cap_db(mu_a2g_N, sig_a2g_N, los_flag=False)                   # (N,N)

        # 対角は使わない
        np.fill_diagonal(r1,  0.0)
        np.fill_diagonal(r2L, 0.0)
        np.fill_diagonal(r2N, 0.0)
        np.fill_diagonal(p_los, 0.0)

        # --- 折れ点候補の整数 n 候補を一括生成 ---
        eps = 1e-12
        denom_L = r1 + r2L + eps
        denom_N = r1 + r2N + eps
        kL = (S_tot * r2L) / denom_L
        kN = (S_tot * r2N) / denom_N

        cand_list = [
            np.zeros_like(kL, dtype=int),
            np.full_like(kL, S_tot, dtype=int),
            np.floor(kL).astype(int),
            np.ceil(kL).astype(int),
            np.floor(kN).astype(int),
            np.ceil(kN).astype(int),
        ]
        # 0..S_tot にクリップ
        cand_list = [np.clip(c, 0, S_tot) for c in cand_list]

        # --- 各候補で f(n) を評価し、最大と対応 n を記録 ---
        best_cap = np.full_like(r1, -np.inf, dtype=float)
        best_n   = np.zeros_like(n_a2a_mat)

        for n in cand_list:
            # f(n) = p*min(n*r1,(S-n)*r2L) + (1-p)*min(n*r1,(S-n)*r2N)
            a2a = n * r1
            a2gL = (S_tot - n) * r2L
            a2gN = (S_tot - n) * r2N
            cap_n = p_los * np.minimum(a2a, a2gL) + (1.0 - p_los) * np.minimum(a2a, a2gN)

            mask = cap_n > best_cap
            best_cap = np.where(mask, cap_n, best_cap)
            best_n   = np.where(mask, n, best_n)

        S[:, :] = best_cap
        n_a2a_mat[:, :] = best_n
        n_a2g_mat[:, :] = S_tot - best_n

        self.n_a2a_sbcr_relay = n_a2a_mat
        self.n_a2g_sbcr_relay = n_a2g_mat
        return S


    def _expected_direct_capacity(self, agent_j: int) -> float:
        """
        UAV j → Pilot j の 期待容量を [bit/s]（自エージェントの SC 数込み）で返す。
        _ergodic_capacity_gh は 1サブキャリア容量[bit/s]の行列を返すので、
        自エージェントのSC数を掛ける。
        """
        tx = self.uav_positions[agent_j:agent_j+1]     # shape (1,3)
        rx = self.pilot_positions[agent_j:agent_j+1]   # shape (1,3)
        cap_mat = self._ergodic_capacity_gh(tx, rx, los_vec=False)  # shape (1,1), per-SC
        cap_per_sc = float(cap_mat[0, 0])              # [bit/s] per subcarrier
        return cap_per_sc * self.n_agent_subcarriers   # [bit/s]


    def heuristic_relay_actions(self):
        """
        各UAV j について、直通信 vs 最良リレーの期待容量を比較し、
        「リレーアクション」だけを返す（0=直、1..=候補順位）。

        戻り値:
            relay_actions : np.ndarray(shape=(n_uavs,), dtype=int)
                relay_actions[j] が UAV j の action[0] に相当（MultiDiscreteの最初のスロット）。
        """
        # 最適サブキャリア分割込みの期待ボトルネック容量 S[i,j] を更新
        S = self.build_relay_score_matrix()  # shape (N,N), 対角は -inf
        N = self.n_uavs

        # 直通信（A2G）の期待容量（自エージェントのSC数込み）
        relay_actions = np.zeros(N, dtype=int)
        for j in range(N):
            # --- 直通信（1サブキャリア容量×自SC数）
            cap_direct_per_sc = self._ergodic_capacity_gh(
                self.uav_positions[j:j+1],       # tx: UAV j
                self.pilot_positions[j:j+1],     # rx: Pilot j
                los_vec=False
            )[0, 0]
            cap_direct = float(cap_direct_per_sc) * self.n_agent_subcarriers

            # --- リレー容量（j列の最大 i を採用）
            i_best = int(np.argmax(S[:, j]))
            cap_relay_best = float(S[i_best, j])

            if cap_relay_best > cap_direct:
                # action[0] は候補順位(1..)。i_best を jの候補列から探す
                cand_row = self.relay_uav_candidate[j]  # shape (n_relay_uav_candidate,)
                pos = np.where(cand_row == i_best)[0]
                relay_actions[j] = int(pos[0]) + 1 if pos.size > 0 else 1
            else:
                relay_actions[j] = 0  # 直通信

        return relay_actions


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
            self.angles_deg   [agent_number][agent_number] / self.scale_degree
        ])
        # リレー候補 UAV との各種指標
        for relay_uav in self.relay_uav_candidate[agent_number]:
            obs.extend([
                self.p2u_distance[agent_number][relay_uav] / self.scale_distance,
                self.u2u_distance[agent_number][relay_uav] / self.scale_distance,
                self.angles_deg  [agent_number][relay_uav] / self.scale_degree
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
        share_obs_dim = 2 + 3 * self.n_relay_uav_candidate
        return share_obs_dim * self.n_uavs
        
    def get_stats(self):
        return {
            "violate_count": self.n_violate,
            "relay_count": self.n_relay_stats / self.episode_limit,
            "over_subcarriers" : self.over_subcarrier_sum / self.episode_limit,
            "transmission_rate" : self.stats_transmission_rate /self.episode_limit / self.n_uavs,
            "quality_1sigma" : self.stats_1sigma_quality / self.episode_limit / self.n_uavs,
            "quality_2sigma" : self.stats_2sigma_quality / self.episode_limit / self.n_uavs,
            "base_sent_completion_count" : self.stats_n_sent_base_tiles / self.episode_limit,
            "1sigma_sent_completion_count" : self.stats_n_sent_1sigma_tiles / self.episode_limit,
            "2sigma_sent_completion_count" : self.stats_n_sent_2sigma_tiles / self.episode_limit,
            "bitrate_reward" : self.stats_bitrate_reward,
            "spacial_jitter_penalty" : self.space_jitter_penalty,
            "temporal_jitter_penalty" : self.temp_jitter_penalty,
            "QoE"   :   (self.stats_bitrate_reward - self.space_jitter_penalty - self.temp_jitter_penalty),
            "env" : self.env_change,
            "steps" : self.steps,
        }

    def render(self):
        raise NotImplementedError

    def close(self):
        pass