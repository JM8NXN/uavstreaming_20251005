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

        self.part_flag = True
        share_obs_dim = self._get_share_obs_size()
        self.share_observation_space = [
            spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(share_obs_dim,), dtype=np.float32
            )
            for _ in range(self.n_uavs)
        ]

        obs_num_agent = 2 + 3 * self.n_relay_uav_candidate
        if not self.part_flag:
            obs_num_agent += 5 * self.n_uavs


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
        # self._ric_pref = np.exp(-self.K_factor) * i0(2.0*np.sqrt(self.K_factor * self.x_lg)) * self.w_lg
        # self._t_over_1pK = self.x_lg / (1.0 + self.K_factor)
        self.action_space = [
            spaces.MultiDiscrete([self.n_relay_actions, self.n_video_actions, self.n_video_actions])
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

        self._resample_K_factors()
        self._update_distances_angles()
        self.choose_single_relay_candidate(S_eval=2, store=True)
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
        for agent_index in range(self.n_uavs):
            self.relay_actions[agent_index] = int(actions[agent_index][0])
            self.video_quality_1sigma[agent_index] = int(actions[agent_index][1])
            self.video_quality_2sigma[agent_index] = int(actions[agent_index][2])
            self.stats_1sigma_quality += self.video_quality_1sigma[agent_index]
            self.stats_2sigma_quality += self.video_quality_2sigma[agent_index]

        self.n_dir, self.n_a2a_sbcr_relay, self.n_a2g_sbcr_relay, self.S_act = self.allocate_global_sc_with_commits(self.relay_actions)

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
            if not np.any(self.n_a2a_sbcr_relay[:, uav_index]):   # directly communication
                los_probability = self._calculate_los_probability(self.uav_positions[uav_index], self.pilot_positions[uav_index])
                los_flag = (np.random.rand() < los_probability)
                snr = self.calculate_snr(self.uav_positions[uav_index], self.pilot_positions[uav_index], los_flag, self.S_act[uav_index], tx_index=uav_index)
                transmission_rate_a2g = self.sub_bandwidth * math.log2(1.0 + snr)
                # total_transmission_rate[uav_index] = transmission_rate_a2g * self.n_agent_subcarriers
                total_transmission_rate[uav_index] = transmission_rate_a2g * self.n_dir[uav_index]
            else:  # relay communication
                tx = self.relay_uav[uav_index]
                snr_a2a = self.calculate_snr(self.uav_positions[tx], self.uav_positions[uav_index], True, self.S_act[tx], tx_index=tx)
                los_probability = self._calculate_los_probability(self.uav_positions[tx], self.pilot_positions[uav_index])
                los_flag = (np.random.rand() < los_probability)
                snr_a2g = self.calculate_snr(self.uav_positions[tx], self.pilot_positions[uav_index], los_flag, self.S_act[tx], tx_index=tx)
                transmission_rate_a2a = self.n_a2a_sbcr_relay[tx][uav_index] * self.sub_bandwidth * math.log2(1 + snr_a2a)
                transmission_rate_a2g = self.n_a2g_sbcr_relay[tx][uav_index] * self.sub_bandwidth * math.log2(1 + snr_a2g)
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

        self._resample_K_factors()
        self._update_distances_angles()
        self.choose_single_relay_candidate(S_eval=2, store=True)        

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

        # 幾何 → 路損
        d_dir = np.linalg.norm(self.uav_positions - self.pilot_positions, axis=1)
        d_dir = np.maximum(d_dir, 1.0)
        c0 = 20*np.log10(self.f_c) + 20*np.log10(4*np.pi / self.c_0)
        k_db_1sc = 10*np.log10(self.power_uav / (self.noise_power * self.sub_bandwidth))
        pl = 20*np.log10(d_dir) + c0

        # μ, σ（LoS/NLoS）
        muL = k_db_1sc - pl - self.mean_eta_los
        muN = k_db_1sc - pl - self.mean_eta_nlos
        sigL = np.sqrt(self.variance_eta_los)
        sigN = np.sqrt(self.variance_eta_nlos)

        # LoS確率（対角＝自分の直通）
        if not hasattr(self, "_calc_los_prob_vec"):
            self._build_los_vectorizer()
        Dmat = np.linalg.norm(self.pilot_positions[None,:,:] - self.uav_positions[:,None,:], axis=-1)
        pL = self._calc_los_prob_vec(self.uav_positions, self.pilot_positions, Dmat)
        pL = pL[np.arange(N), np.arange(N)]

        # 電力等分の dB 低下
        delta_db = -10*np.log10(S_eval)

        # 1SCあたり容量 → 合計
        rL_list = []
        for i in range(N):
            rL_list.append(self._cap_db((muL + delta_db)[i], sigL, True,  self.K_a2g_los_lin[i]))
        rL_1sc = np.asarray(rL_list)  # shape (N,)
        rN_1sc = self._cap_db(muN + delta_db, sigN, False) 
        r_1sc  = pL * rL_1sc + (1.0 - pL) * rN_1sc
        return S_eval * r_1sc
    
    def _relay_best_capacity_vec_for_S(self, S_eval: int):
        S_eval = max(1, int(S_eval))

        (mu_a2a, sig_a2a,
        mu_a2g_L, sig_a2g_L,
        mu_a2g_N, sig_a2g_N,
        p_los) = self._prepare_link_stats()

        delta_db = -10*np.log10(S_eval)

        r1  = np.zeros((self.n_uavs, self.n_uavs))
        r2L = np.zeros((self.n_uavs, self.n_uavs))

        # 1SCあたり容量（A2AはLoS/Rician, A2GはLoS/NLoS混在）
        for i in range(self.n_uavs):
            r1[i,:]  = self._cap_db((mu_a2a  + delta_db)[i,:], sig_a2a[i,:],  True, self.K_a2a_los_lin[i])
            r2L[i,:] = self._cap_db((mu_a2g_L + delta_db)[i,:], sig_a2g_L[i,:], True, self.K_a2g_los_lin[i])
        r2N = self._cap_db(mu_a2g_N + delta_db, sig_a2g_N, False)

        np.fill_diagonal(r1, 0.0); np.fill_diagonal(r2L, 0.0)
        np.fill_diagonal(r2N, 0.0); np.fill_diagonal(p_los, 0.0)

        best_cap = -np.inf * np.ones(self.n_uavs)
        best_i = np.zeros(self.n_uavs, dtype=int)

        # n=0..S_eval で A2A と A2G を分割してボトルネック最大化
        for n in range(S_eval + 1):
            a2a  = n * r1
            a2gL = (S_eval - n) * r2L
            a2gN = (S_eval - n) * r2N
            cap_n = p_los * np.minimum(a2a, a2gL) + (1.0 - p_los) * np.minimum(a2a, a2gN)  # (i,j)
            col_best = cap_n.max(axis=0)
            choose_i = cap_n.argmax(axis=0)
            mask = col_best > best_cap
            best_cap = np.where(mask, col_best, best_cap)
            best_i   = np.where(mask, choose_i, best_i)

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

        # メインリンクパスロス
        eta = np.random.normal(
            self.mean_eta_los  if los_flag else self.mean_eta_nlos,
            np.sqrt(self.variance_eta_los) if los_flag else np.sqrt(self.variance_eta_nlos)
        )

        path_loss_db = (20*np.log10(d_ij) + 20*np.log10(self.f_c)  + 20*np.log10(4*np.pi/self.c_0) + eta)
        p_sc = self.power_uav / max(1, int(n_sc))
        prx = p_sc * 10**(-path_loss_db/10)

        is_a2a = (send_position[2] >= self.z_UAV_low) and (receive_position[2] >= self.z_UAV_low)

        if los_flag:
            if tx_index is not None:
                if is_a2a:
                    K_lin = float(self.K_a2a_los_lin[tx_index])
                else:
                    K_lin = float(self.K_a2g_los_lin[tx_index])
            else:
                # フォールバック（使わない想定）：共通K
                K_lin = float(self.K_factor)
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
        k_db = 10*np.log10(self.power_uav / (self.noise_power * self.sub_bandwidth))

        sig_L = np.sqrt(self.variance_eta_los)
        sig_N = np.sqrt(self.variance_eta_nlos)

        # --- 距離 -------------------------------------------------
        d_u2u = np.maximum(self.u2u_distance, 1.0)
        d_p2u = np.maximum(self.p2u_distance, 1.0)   # row=pilot, col=uav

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
    

    def allocate_global_sc_with_commits(self, relay_actions):
        """
        RX排他（各 j は直通 or 1つの i→j リレーのみ）＋ TX非排他（同じ i が複数 j を同時支援OK）
        ウォームスタート：リレー未採択の j に直通1本を先置き
        総SC = self.n_subcarriers にぴったり到達
        入力:
        relay_actions[j]: 0=直通志向, >0= relay_uav_candidate[j][a-1] をリレー先 i としてコミット（j→i）
        出力:
        n_dir[j]                      : 直通に割り当てた本数（送信者=受信者=j）
        n_a2a[i,j], n_a2g[i,j]        : i→j のA2A/A2G本数（i はリレーUAV, j は受信UAV）
        S_act[i]                      : 送信者 i の同時送信本数（直通+全リレーの合計）
        """
        import numpy as np

        N = self.n_uavs
        S_total = int(self.n_subcarriers)

        # --- 1) j→i のコミット（受信者 j が選ぶリレー i） ----------------
        relay_of = np.full(N, -1, dtype=int)  # relay_of[j] = i (or -1 = 直通志向)
        for j in range(N):
            a = int(relay_actions[j])
            if a > 0:
                i = int(self.relay_uav_candidate[j][a-1])  # j が選んだリレー i
                if i != j:
                    relay_of[j] = i

        # --- 2) 変数 ------------------------------------------------------
        n_dir = np.zeros(N, dtype=int)
        n_a2a = np.zeros((N, N), dtype=int)
        n_a2g = np.zeros((N, N), dtype=int)
        S_act = np.zeros(N, dtype=int)                 # 送信者 i ベース（行の合計）

        used = 0
        direct_allowed = np.ones(N, dtype=bool)        # j の直通可否（RX排他で後で閉じる）
        active_pairs = []                               # 採択済み (i,j) のリスト

        # --- 3) 期待レート用のベース（1SC基準） --------------------------
        (mu_a2a_base, sig_a2a,
        mu_a2gL_base, sig_a2gL,
        mu_a2gN_base, sig_a2gN,
        p_los_mat) = self._prepare_link_stats()

        # 直通（i -> pilot_i）用 μ_base
        d_dir = np.linalg.norm(self.uav_positions - self.pilot_positions, axis=1)
        c0 = 20*np.log10(self.f_c) + 20*np.log10(4*np.pi / self.c_0)
        k_db_1sc = 10*np.log10(self.power_uav / (self.noise_power * self.sub_bandwidth))
        pl_det_dir = 20*np.log10(np.maximum(d_dir, 1.0)) + c0
        mu_dirL_base = k_db_1sc - pl_det_dir - self.mean_eta_los
        mu_dirN_base = k_db_1sc - pl_det_dir - self.mean_eta_nlos

        if not hasattr(self, "_calc_los_prob_vec"):
            self._build_los_vectorizer()
        Dmat = np.linalg.norm(self.pilot_positions[None,:,:] - self.uav_positions[:,None,:], axis=-1)
        p_los_dir_mat = self._calc_los_prob_vec(self.uav_positions, self.pilot_positions, Dmat)
        p_los_dir = p_los_dir_mat[np.arange(N), np.arange(N)]

        # --- 行 i の per-SC期待レート（S_actをdB減衰で反映） --------------
        def recompute_row_rates(i, S_new):
            delta_db = -10*np.log10(max(1, int(S_new)))
            r1_row  = self._cap_db(mu_a2a_base[i,:]  + delta_db, sig_a2a[i,:],  True, self.K_a2a_los_lin[i])
            r2L_row = self._cap_db(mu_a2gL_base[i,:] + delta_db, sig_a2gL[i,:], True, self.K_a2g_los_lin[i])
            r2N_row = self._cap_db(mu_a2gN_base[i,:] + delta_db, sig_a2gN[i,:], False)
            r2_row  = p_los_mat[i,:] * r2L_row + (1.0 - p_los_mat[i,:]) * r2N_row
            r_dir_i = (
                p_los_dir[i]     * self._cap_db(mu_dirL_base[i] + delta_db, np.sqrt(self.variance_eta_los), True,  self.K_a2g_los_lin[i])
              + (1.0 - p_los_dir[i]) * self._cap_db(mu_dirN_base[i] + delta_db, np.sqrt(self.variance_eta_nlos), False)
            )
            return r1_row, r2_row, float(r_dir_i)

        r1_now  = [None]*N; r2_now  = [None]*N; rdir_now  = [0.0]*N
        r1_next = [None]*N; r2_next = [None]*N; rdir_next = [0.0]*N
        def refresh_sender(i):
            r1_now[i],  r2_now[i],  rdir_now[i]  = recompute_row_rates(i, S_act[i])
            r1_next[i], r2_next[i], rdir_next[i] = recompute_row_rates(i, S_act[i]+1)
        for i in range(N):
            refresh_sender(i)

        # --- 4) コミット採択（TX非排他）＋ RX排他で直通を閉じる ----------
        # 可能な限り全 j のコミット (j->i) を起動（A2A=1, A2G=1）する
        for j in range(N):
            i = relay_of[j]
            if i < 0:
                continue
            if used + 2 > S_total:
                continue  # 資源不足で今回は諦め（必要なら優先度制御を追加）
            # RX排他: j は直通不可にする（以後 n_dir[j] は増やさない）
            direct_allowed[j] = False
            # 起動：i→j のA2A/A2Gを1本ずつ
            n_a2a[i, j] += 1; used += 1; S_act[i] += 1
            r1_now[i], r2_now[i], rdir_now[i] = r1_next[i], r2_next[i], rdir_next[i]
            r1_next[i], r2_next[i], rdir_next[i] = recompute_row_rates(i, S_act[i]+1)

            n_a2g[i, j] += 1; used += 1; S_act[i] += 1
            r1_now[i], r2_now[i], rdir_now[i] = r1_next[i], r2_next[i], rdir_next[i]
            r1_next[i], r2_next[i], rdir_next[i] = recompute_row_rates(i, S_act[i]+1)

            active_pairs.append((i, j))  # i は複数の j を持てる

        # --- 4.5) ウォームスタート：リレー未採択の j に直通1本 -----------
        for j in range(N):
            if used >= S_total: break
            if direct_allowed[j] and n_dir[j] == 0:
                n_dir[j] += 1; used += 1; S_act[j] += 1
                refresh_sender(j)

        # --- 5) 残りを貪欲（増分最大）で埋める ---------------------------
        def current_flow(i, j):
            if n_a2a[i,j] == 0 or n_a2g[i,j] == 0:
                return 0.0
            return min(n_a2a[i,j]*r1_now[i][j], n_a2g[i,j]*r2_now[i][j])

        while used < S_total:
            best_gain = -1e30
            best = None  # ("dir", j) or ("a2a", i, j) or ("a2g", i, j)

            # 直通候補（RX排他で許可されている j のみ）
            for j in range(N):
                if not direct_allowed[j]:
                    continue
                gain = rdir_next[j]  # 送信者=受信者=j の直通
                if gain > best_gain:
                    best_gain = gain; best = ("dir", j)

            # リレー候補（採択済みのすべての (i,j)）
            for (i, j) in active_pairs:
                f0 = current_flow(i, j)

                # A2A に1本（対脚>0で有効）
                if n_a2g[i,j] > 0:
                    f_a2a = min((n_a2a[i,j]+1)*r1_next[i][j], n_a2g[i,j]*r2_next[i][j])
                    gain = f_a2a - f0
                    if gain > best_gain:
                        best_gain = gain; best = ("a2a", i, j)

                # A2G に1本
                if n_a2a[i,j] > 0:
                    f_a2g = min(n_a2a[i,j]*r1_next[i][j], (n_a2g[i,j]+1)*r2_next[i][j])
                    gain = f_a2g - f0
                    if gain > best_gain:
                        best_gain = gain; best = ("a2g", i, j)

            # 置き先が無ければ終了（理屈上ほぼ起きない）
            if best is None:
                break

            kind = best[0]
            if kind == "dir":
                _, j = best
                n_dir[j] += 1; used += 1; S_act[j] += 1
                refresh_sender(j)
            elif kind == "a2a":
                _, i, j = best
                n_a2a[i, j] += 1; used += 1; S_act[i] += 1
                refresh_sender(i)
            elif kind == "a2g":
                _, i, j = best
                n_a2g[i, j] += 1; used += 1; S_act[i] += 1
                refresh_sender(i)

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
        share_obs_dim = 2 + 3 * self.n_relay_uav_candidate
        if not self.part_flag:
            share_obs_dim += 5 * self.n_uavs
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