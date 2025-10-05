import math
import numpy as np
from itertools import product
from scipy.spatial import distance
import gym
from gym import spaces 
import random
from numpy.polynomial.hermite import hermgauss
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
        self.h_area = 1_000
        self.v_area = 1_000
        self.z_UAV_low = 90
        self.z_UAV_upper = 110
        self.m_tiles = 18  # 動画の縦方向のタイル数
        self.n_tiles = 36  # 動画の横方向のタイル数
        self.fov_m_tiles = 10
        self.fov_n_tiles = 10
        self.all_fov_tiles = self.fov_n_tiles * self.fov_m_tiles
        self.video_quality_max = 5
        self.n_relay_uav_candidate = 1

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
        self.P_UAV = 0.01  # W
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

        self.n_video_actions = self.video_quality_max
        self.n_a2a_sbcr_relay = np.zeros((self.n_uavs, self.n_uavs), dtype=int)
        self.n_a2g_sbcr_relay = np.zeros((self.n_uavs, self.n_uavs), dtype=int)

        n_gh = 20
        self.x_gh, self.w_gh = hermgauss(n_gh)

        self.action_space = [
            spaces.MultiDiscrete([self.n_video_actions, self.n_video_actions])
            for _ in range(self.n_uavs)
        ]

        self.reward = np.zeros(self.n_uavs)

        self.agent_relay_flag = [False for _ in range(self.n_uavs)]         # リレーするか否か [[エージェント0がリレーするか],[],…]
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
        self.a2a_expect_matrix = self._ergodic_capacity_gh(self.uav_positions, self.uav_positions)
        self.a2g_expect_matrix = self._ergodic_capacity_gh(self.uav_positions, self.pilot_positions)     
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

        # relay actions
        for agent_index in range(self.n_uavs):
            self.video_quality_1sigma[agent_index] = int(actions[agent_index][0])
            self.video_quality_2sigma[agent_index] = int(actions[agent_index][1])
            self.stats_1sigma_quality += self.video_quality_1sigma[agent_index]
            self.stats_2sigma_quality += self.video_quality_2sigma[agent_index]

        # calculate the transmission rate for each agent
        # それぞれのエージェントがどのサブキャリアを使用するか，そして干渉についての処理

        # リレーするかどうかのフラグ
        for uav_index in range(self.n_uavs):
            relay_uav_cand = self.relay_uav_candidate[uav_index][0]
            
            if self.score_mat[uav_index][relay_uav_cand] >= self.a2g_expect_matrix[uav_index][uav_index] * self.n_agent_subcarriers:
                self.agent_relay_flag[uav_index] = True
                self.relay_uav[uav_index] = relay_uav_cand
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
                snr_a2a = self.calculate_snr(self.uav_positions[uav_index], self.uav_positions[self.relay_uav[uav_index]], True)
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
        self.a2a_expect_matrix = self._ergodic_capacity_gh(self.uav_positions, self.uav_positions)
        self.a2g_expect_matrix = self._ergodic_capacity_gh(self.uav_positions, self.pilot_positions)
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
    
    def calculate_snr(self, send_position, receive_position, los_flag):
        d_ij = distance.euclidean(send_position, receive_position)
        noise_power = self.noise_power * self.sub_bandwidth

        # メインリンクパスロス
        if los_flag:
            eta_main = np.random.normal(self.mean_eta_los, np.sqrt(self.variance_eta_los))
        else:
            eta_main = np.random.normal(self.mean_eta_nlos, np.sqrt(self.variance_eta_nlos))

        path_loss_uav = 20 * np.log10(d_ij) + 20 * np.log10(self.f_c) + 20 * np.log10(4 * np.pi / self.c_0) + eta_main
        # path_loss_uav = 32.4 + 10 * (A_parameter * send_position[2] ** B_parameter) np.log10(d_ij) + 20 * np.log10(self.f_c) + 20 * np.log10(4 * np.pi / self.c_0) + eta_main

        signal_power = self.P_UAV * 10**(-path_loss_uav / 10)

        snr = signal_power / noise_power

        return snr

    def _cap_db(self, mu_db: np.ndarray, sigma_db: np.ndarray) -> np.ndarray:
        """
        mu_db, sigma_db : 任意形状 (...), 要素は dB 単位
        戻り値           : 同じ形状 (...)  [bit/s] （1 サブキャリア当たり）
        """
        # 既存の GH ノード・重み（shape = (m,)）
        x, w = self.x_gh, self.w_gh
        mu_db = np.asarray(mu_db, dtype=float)
        sigma_db = np.broadcast_to(sigma_db, mu_db.shape)
        # ln(γ) のパラメータ
        sigma_ln = (np.log(10) / 10) * sigma_db      # (...)
        mu_ln    = np.log(10.0**(mu_db / 10.0))      # (...)
        mu_Y     = mu_ln - 0.5 * sigma_ln**2         # (...)
        # Broadcast: (..., m)
        ln_term  = mu_Y[..., None] + np.sqrt(2.0) * sigma_ln[..., None] * x
        g        = np.log1p(np.exp(ln_term))         # ln(1+γ) を計算
        # 積分和を取って元の形状に戻す
        return (self.sub_bandwidth / np.log(2.0) *
                (g @ w) / np.sqrt(np.pi))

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
        c_los  = self._cap_db(mu_los,  sig_los)
        c_nlos = self._cap_db(mu_nlos, sig_nlos)
        # --- LoS確率 ----------------------
        if not hasattr(self, "_calc_los_prob_vec"):
            self._build_los_vectorizer()
        p_los = self._calc_los_prob_vec(tx_pos, rx_pos, dist)  # (N,M)
        # --- 混合 -------------------------
        cap_mat = p_los * c_los + (1.0 - p_los) * c_nlos
        if tx_pos is rx_pos:
            np.fill_diagonal(cap_mat, 0.0)
        return (cap_mat, p_los) if los_vec else cap_mat

    def build_relay_score_matrix(
            self,
            fill_diagonal: float = -np.inf
        ) -> np.ndarray:
        """
        リレー候補ごとのボトルネックスループット行列 S を返す。
        サブキャリア割当は連続最適解の切り上げ／切り捨てを両方評価して
        整数最適を選択する。
        """

        A2A = self.a2a_expect_matrix          # (N, N)
        A2G = self.a2g_expect_matrix          # (N, N) 行=UAV_i, 列=pilot_j
        N   = A2A.shape[0]
        S_tot = self.n_agent_subcarriers      # 各送信 UAV が使える SC 本数

        # 出力行列
        S             = np.empty_like(A2A, dtype=float)
        n_a2a_mat     = np.zeros_like(A2A, dtype=int)
        n_a2g_mat     = np.zeros_like(A2A, dtype=int)

        for j in range(N):           # 送信 UAV (列)
            for i in range(N):       # リレー候補 (行)
                if i == j:
                    S[i, j] = fill_diagonal
                    continue

                # 1 SC あたり期待容量 [bit/s]
                r_a2a = A2A[i, j]    # relay_i → sender_j
                r_a2g = A2G[i, j]    # relay_i → pilot_j

                # --- 連続解 → 整数最適 ----------------------------------
                if r_a2a == 0 or r_a2g == 0:
                    # 片方が 0 の特殊ケース
                    n_a2a = 0 if r_a2a < r_a2g else S_tot
                else:
                    n_star  = S_tot * r_a2g / (r_a2a + r_a2g)
                    n_low   = int(np.floor(n_star))
                    n_high  = int(np.ceil (n_star))
                    # 範囲クリップ
                    n_low   = max(0, min(n_low,  S_tot))
                    n_high  = max(0, min(n_high, S_tot))

                    # 評価関数
                    cap_low  = min(n_low  * r_a2a, (S_tot - n_low)  * r_a2g)
                    cap_high = min(n_high * r_a2a, (S_tot - n_high) * r_a2g)

                    # 高い方が整数最適
                    if cap_high > cap_low:
                        n_a2a = n_high
                        cap    = cap_high
                    else:
                        n_a2a = n_low
                        cap    = cap_low

                n_a2g = S_tot - n_a2a
                cap    = min(n_a2a * r_a2a, n_a2g * r_a2g)

                # --- 行列へ反映 -----------------------------------------
                S[i, j]          = cap
                n_a2a_mat[i, j]  = n_a2a
                n_a2g_mat[i, j]  = n_a2g

        # メンバに保存
        self.n_a2a_sbcr_relay = n_a2a_mat
        self.n_a2g_sbcr_relay = n_a2g_mat
        return S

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