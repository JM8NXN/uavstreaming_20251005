import math
import numpy as np
from itertools import product
from scipy.spatial import distance
import gym
from gym import spaces 
import random
from .fov_matrix import fov_matrix_1sigma, fov_matrix_2sigma
import matplotlib.pyplot as plt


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
        self.n_subcarriers = 64  # サブキャリアの数
        self.n_fixed_subcarriers = 0
        self.n_offset_subcarrier = 4
        self.n_flexible_subcarriers = self.n_subcarriers - self.n_fixed_subcarriers * self.n_uavs

        # LOS/NLOS時のシャドウイング用パラメータ例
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
        self.bitrate_for_video_quality = [1088, 2970, 7135, 16134, 33617]  # 各品質レベルに対するタイルのビットレート，22, 27, 32, 37, 42QP
        self.h_mean = 0
        self.v_mean = -np.pi/180*30
        self.h_var = np.pi/180*50 # 水平方向の分散
        self.v_var = np.pi/180*20 # 垂直方向の分散

        self.fov_matrix_1sigma = fov_matrix_1sigma
        self.fov_matrix_2sigma = fov_matrix_2sigma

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
        # self.n_subcarriers_actions = math.ceil(self.n_flexible_subcarriers / self.n_uavs) * 2
        self.n_subcarriers_actions = 4
        self.n_video_actions = self.video_quality_max

        self.action_space = [
            spaces.MultiDiscrete([self.n_relay_actions, self.n_subcarriers_actions, self.n_video_actions, self.n_video_actions])
            for _ in range(self.n_uavs)
        ]

        self.reward = np.zeros(self.n_uavs)

        self.agent_relay_flag = [False for _ in range(self.n_uavs)]         # リレーするか否か [[エージェント0がリレーするか],[],…]
        self.relay_actions = [0] * self.n_uavs
        self.relay_uav = [0] * self.n_uavs
        self.n_agent_subcarriers = [0] * self.n_uavs        
        self.video_quality_2sigma = [0] * self.n_uavs
        self.video_quality_1sigma = [0] * self.n_uavs

        self.scale_distance = 1000.0
        self.scale_degree = 90.0

        # render
        self.canvas = None                       # plt.Figure の置き場
        self.metadata = {"render_fps": 2}       # VecEnv が参照するお決まり
        self.render_mode = "human"               # デフォルト
        self.area_x, self.area_y = self.h_area, self.v_area
        self.max_alt = self.z_UAV_upper

    def seed(self, seed=None):
        if seed is None:
            np.random.seed(1)
        else:
            np.random.seed(seed)

    def reset(self):
        # エピソードの初期化
        self.steps = 0

        self.n_violate = 0
        self.n_relay_stats = 0
        self.over_subcarrier_sum = 0
        self.stats_last_n_subcarriers = 0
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
        self.a2a_expect_matrix = self._a2a_expected_rate_matrix()
        self.a2g_expect_matrix = self._a2g_expected_rate_matrix()        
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
            self.relay_actions[agent_index] = int(actions[agent_index][0])
            self.n_agent_subcarriers[agent_index] = (
                int(actions[agent_index][1]) + self.n_fixed_subcarriers + self.n_offset_subcarrier
            )

        # subcarriers actions
        n_rest_subcarriers = self.n_flexible_subcarriers
        for uav_index in range(self.n_uavs - 1):
            n_rest_subcarriers -= self.n_agent_subcarriers[uav_index] - self.n_fixed_subcarriers
        self.n_agent_subcarriers[self.n_uavs - 1] = n_rest_subcarriers + self.n_fixed_subcarriers
        # over the limitation of the number of subcarriers
        if self.n_agent_subcarriers[-1] < self.n_fixed_subcarriers:
            self.violate_flag = True
            self.n_violate += 1
            over_subcarrier = self.n_fixed_subcarriers - self.n_agent_subcarriers[-1]
            self.over_subcarrier_sum += over_subcarrier
            # video stop
            for uav_index in range(self.n_uavs):
                self.previous_fov_bitrate_mean[uav_index] = 0
                self.n_agent_subcarriers[uav_index] = self.n_fixed_subcarriers
                self.reward[uav_index] = -over_subcarrier                
        else:
            self.stats_last_n_subcarriers += int(self.n_agent_subcarriers[-1])

        # video actions
        for agent_index in range(self.n_uavs):
            self.video_quality_1sigma[agent_index] = int(actions[agent_index][2])
            self.video_quality_2sigma[agent_index] = int(actions[agent_index][3])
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

        transmission_rate_a2g = [0] * self.n_uavs              # UAV-pilot間通信での伝送レート
        transmission_rate_a2a = [0] * self.n_uavs              # UAV(リレー元)-UAV(リレー先)間通信での伝送レート
        total_transmission_rate = [0] * self.n_uavs

        for uav_index in range(self.n_uavs):
            # 一つのサブキャリアで得られる伝送レートを計算する。サブキャリアを区別しないものとする。
            if self.agent_relay_flag[uav_index] == False:                    
                # print(f"non_relay send, receive: {self.uav_positions[uav_index]}, {self.pilot_positions[uav_index]}")
                SNR = self.calculate_snr(self.uav_positions[uav_index], self.pilot_positions[uav_index], "uav-pilot")
                transmission_rate_a2g[uav_index] = self.sub_bandwidth * math.log2(1 + SNR)
            elif self.agent_relay_flag[uav_index] == True:
                # print(f"non_relay send, receive: {self.uav_positions[self.relay_uav[uav_index]]}, {self.pilot_positions[uav_index]}")
                SNR = self.calculate_snr(self.uav_positions[self.relay_uav[uav_index]], self.pilot_positions[uav_index], "uav-pilot")
                transmission_rate_a2g[uav_index] = self.sub_bandwidth * math.log2(1 + SNR)
                # print(f"non_relay send, receive: {self.uav_positions[uav_index]}, {self.uav_positions[self.relay_uav[uav_index]]}")
                SNR = self.calculate_snr(self.uav_positions[uav_index], self.uav_positions[self.relay_uav[uav_index]], "uav-uav")
                transmission_rate_a2a[uav_index] = self.sub_bandwidth * math.log2(1 + SNR)
            # エージェントの総伝送レートの計算．
            if self.agent_relay_flag[uav_index] == False:
                total_transmission_rate[uav_index] = transmission_rate_a2g[uav_index] * self.n_agent_subcarriers[uav_index]
            #リレーする場合のA2GとA2Aのサブキャリア配分の最適化．サブキャリアで区別をつけないのでgreedyで最適になる
            elif self.agent_relay_flag[uav_index] == True:
                total_transmission_rate_a2a = 0
                total_transmission_rate_a2g = 0
                # Greedyでサブキャリアを割り当てる
                for _ in range(self.n_agent_subcarriers[uav_index]):
                    if total_transmission_rate_a2a > total_transmission_rate_a2g:
                        total_transmission_rate_a2g += transmission_rate_a2g[uav_index]
                    else:
                        total_transmission_rate_a2a += transmission_rate_a2a[uav_index]
                total_transmission_rate[uav_index] = min(total_transmission_rate_a2a, total_transmission_rate_a2g)

            # ベースレイヤが全て送信可能か
            if total_transmission_rate[uav_index] >= self.bitrate_for_video_quality[0] * self.n_tiles * self.m_tiles:
                total_transmission_rate[uav_index] -= self.bitrate_for_video_quality[0] * self.n_tiles * self.m_tiles
                self.stats_n_sent_base_tiles += 1
            else:
                self.reward[uav_index] -= 1.0
                continue
            sent_tiles = np.ones((self.m_tiles, self.n_tiles), dtype=int)

            # 1-sigma, 2-sigmaの領域で送信可能かの確認
            bitrate_difference_1sigma = self.bitrate_for_video_quality[self.video_quality_1sigma[uav_index]] - self.bitrate_for_video_quality[0]
            bitrate_difference_2sigma = self.bitrate_for_video_quality[self.video_quality_2sigma[uav_index]] - self.bitrate_for_video_quality[0]

            send_able_2sigma_flag = False

            # 送信されるタイルの品質の計算
            if total_transmission_rate[uav_index] >= bitrate_difference_1sigma * self.n_tiles_1sigma: # 1sigma領域のタイルの全てが変換可能か
                total_transmission_rate[uav_index] -= bitrate_difference_1sigma * self.n_tiles_1sigma
                self.stats_n_sent_1sigma_tiles += 1
                if total_transmission_rate[uav_index] >= bitrate_difference_2sigma * self.n_tiles_2sigma:   # 2sigma領域のタイルの全てが変換可能か
                    send_able_2sigma_flag = True
                    total_transmission_rate[uav_index] -= bitrate_difference_2sigma * self.n_tiles_2sigma
                    self.stats_n_sent_2sigma_tiles += 1
                for m_index, n_index in product(range(self.m_tiles), range(self.n_tiles)):
                    # 1-sigma領域
                    if self.fov_matrix_1sigma[m_index][n_index] == 1:
                        sent_tiles[m_index][n_index] = self.video_quality_1sigma[uav_index] + 1
                    # 2-sigma領域
                    elif self.fov_matrix_2sigma[m_index][n_index] == 1 and send_able_2sigma_flag:
                        sent_tiles[m_index][n_index] = self.video_quality_2sigma[uav_index] + 1

            # FoV行列の生成．各ステップで(0, 0)としても等価
            fov_tiles_matrix = self.generate_fov_matrix(0, 0)
            
            # FoV内のタイルが送信されたかの確認
            tiles_sent_completion_flag = True
            for fov_tile_item in fov_tiles_matrix:
                # 送られるべきタイルが送られていない場合
                if sent_tiles[fov_tile_item[0]][fov_tile_item[1]] == 0:
                    tiles_sent_completion_flag=False
                    break

            spacial_jitter = 0

            current_bitrate_mean = 0

            # When all tiles are sent            
            if tiles_sent_completion_flag == True:
                # calculate total bitrate of the tiles in FoV
                fov_total_bitrate = 0
                for tile_index in range(self.fov_m_tiles * self.fov_n_tiles):
                    video_quality = sent_tiles[fov_tiles_matrix[tile_index][0]][fov_tiles_matrix[tile_index][1]] - 1
                    fov_total_bitrate += self.bitrate_for_video_quality[video_quality]
                current_bitrate_mean = fov_total_bitrate / (self.fov_m_tiles * self.fov_n_tiles)
                if self.log_reward_flag:
                    self.reward[uav_index] += np.log(current_bitrate_mean / self.reference_bitrate + 1) * self.weight_utility_reward
                    self.stats_bitrate_reward += np.log(current_bitrate_mean / self.reference_bitrate + 1) * self.weight_utility_reward
                else:
                    self.reward[uav_index] += current_bitrate_mean * self.weight_utility_reward / self.reward_scale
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
                squared_difference = 0
                for fov_tile_item in fov_tiles_matrix:
                    video_quality = sent_tiles[fov_tile_item[0]][fov_tile_item[1]] - 1
                    squared_difference += (self.bitrate_for_video_quality[video_quality] - current_bitrate_mean) ** 2 
                spacial_jitter = math.sqrt(squared_difference / (self.fov_m_tiles * self.fov_n_tiles) )  
                space_jit = spacial_jitter * self.weight_spacial_jitter_penalty
                if self.log_reward_flag:
                    self.reward[uav_index] -= space_jit / self.reward_scale_log
                    self.space_jitter_penalty += space_jit / self.reward_scale_log
                else:
                    self.reward[uav_index] -= space_jit / self.reward_scale
                    self.space_jitter_penalty += space_jit
            else :
                self.previous_fov_bitrate_mean[uav_index] = 0
                current_bitrate_mean = 0
                # self.reward[uav_index] -= 1.0 / self.n_uavs

            self.previous_fov_bitrate_mean[uav_index] = current_bitrate_mean

        # UAVの位置の更新
        self.uav_positions += self.uav_velocities

        self._update_distances_angles()
        self.a2a_expect_matrix = self._a2a_expected_rate_matrix()
        self.a2g_expect_matrix = self._a2g_expected_rate_matrix()        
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
    
    def calculate_snr(self, send_position, receive_position, communication_type, mode='sample'):
        d_ij = distance.euclidean(send_position, receive_position)
        # print(f"send, receive, comtype: {send_position}, {receive_position}, {communication_type}")
        if d_ij != 0:
            elevation_angle = np.degrees(np.arcsin(abs(receive_position[2] - send_position[2])/ d_ij))
        else:
            elevation_angle = 90

        if communication_type == "uav-uav":
            # UAV-UAVの場合: 常にLoS
            los_probability = 1.0
        elif communication_type == "uav-pilot":
            # UAV-pilotの場合: LoS確率を計算
            los_probability = 1 / (1 + self.a * np.exp(-self.b * (elevation_angle - self.a)))
        else:
            raise ValueError("communication_type is 'uav-uav' or 'uav-pilot' only")

        # メインリンクLoS判定
        if communication_type == "uav-uav":
            los_main = True
        else:
            los_main = (np.random.rand() < los_probability)

        # メインリンクパスロス
        if los_main:
            if mode == 'expect':
                eta_main = np.random.normal(self.mean_eta_los, 0)
            else:
                eta_main = np.random.normal(self.mean_eta_los, np.sqrt(self.variance_eta_los))
        else:
            if mode == 'expect':
                eta_main = np.random.normal(self.mean_eta_nlos, 0)
            else:
                eta_main = np.random.normal(self.mean_eta_nlos, np.sqrt(self.variance_eta_nlos))

        path_loss_uav = 20 * np.log10(d_ij) + 20 * np.log10(self.f_c) + 20 * np.log10(4 * np.pi / self.c_0) + eta_main
         # path_loss_uav = 32.4 + 10 * (A_parameter * send_position[2] ** B_parameter) np.log10(d_ij) + 20 * np.log10(self.f_c) + 20 * np.log10(4 * np.pi / self.c_0) + eta_main

        noise_power = self.noise_power * self.sub_bandwidth
        signal_power = self.P_UAV * 10**(-path_loss_uav / 10)

        snr = signal_power / noise_power

        return snr

    def _a2g_expected_rate_matrix(self, per_sc=True, num_sc=1):
        """
        UAV–Pilot（A2G）リンクの **期待伝送レート行列** を返す。

        Parameters
        ----------
        per_sc : bool, default True
            True なら「1 サブキャリア当たり」のレートを返す。
            False なら `num_sc` 本のサブキャリアを束ねた合計レートを返す。
        num_sc : int, default 1
            束ねるサブキャリア数。`per_sc=False` でのみ意味を持つ。

        Returns
        -------
        rate_mat : ndarray, shape = (N_uav, N_gnd)
            要素 [i,j] が UAV_i ↔ Pilot_j の期待スループット [bit/s]。
        """

        N_uav   = len(self.uav_positions)
        N_gnd   = len(self.pilot_positions)
        rate_mat = np.zeros((N_uav, N_gnd))

        for i, u_pos in enumerate(self.uav_positions):
            for j, p_pos in enumerate(self.pilot_positions):

                # --- LoS/NLoS 混合期待 SNR（deterministic）---
                snr_exp = self.calculate_snr(u_pos, p_pos,
                                            communication_type="uav-pilot",
                                            mode="expect")

                # --- Shannon capacity ---
                rate_sc = self.sub_bandwidth * np.log2(1.0 + snr_exp)   # 1 SC

                if per_sc:
                    rate_mat[i, j] = rate_sc
                else:
                    rate_mat[i, j] = num_sc * rate_sc

        return rate_mat

    def _a2a_expected_rate_matrix(self, per_sc=True, num_sc=1, fill_diagonal=0.0):
        """
        UAV 間（A2A）リンクの **期待伝送レート行列** を返す。

        Parameters
        ----------
        per_sc : bool, default True
            True  → 要素は「1 サブキャリア当たり」のレート [bit/s]。
            False → `num_sc` 本まとめた合計レートを返す。
        num_sc : int, default 1
            束ねるサブキャリア数 (`per_sc=False` 時のみ有効)。
        fill_diagonal : float or np.nan, default 0.0
            対角 (i==j) に入れる値。自リンク容量を評価しない場合は 0 か np.nan。

        Returns
        -------
        rate_mat : ndarray, shape = (N_uav, N_uav)
            [i,j] が UAV_i → UAV_j の期待スループット [bit/s]。
            行列は対称 (i≠j) で、対角は `fill_diagonal`。
        """
        uav_pos = np.asarray(self.uav_positions)
        N = len(uav_pos)
        rate_mat = np.empty((N, N), dtype=float)

        # 上三角だけ計算して左右対称にコピー
        for i in range(N):
            rate_mat[i, i] = fill_diagonal
            for j in range(i + 1, N):
                # --- 期待 SNR (LoS 固定) ---
                snr_exp = self.calculate_snr(uav_pos[i], uav_pos[j],
                                            communication_type="uav-uav",
                                            mode="expect")

                # --- 1 サブキャリア容量 ---
                rate_sc = self.sub_bandwidth * np.log2(1.0 + snr_exp)

                # --- per_sc / total ---
                rate_val = rate_sc if per_sc else num_sc * rate_sc

                # 対称行列へ代入
                rate_mat[i, j] = rate_mat[j, i] = rate_val

        return rate_mat

    def build_relay_score_matrix(self, w_mean: float = 0.5,
                                fill_diagonal: float = -np.inf) -> np.ndarray:
        """
        Parameters
        ----------
        w_mean : float, default 0.5
            平均成分 (0.0〜1.0)。残り (1-w_mean) がボトルネック成分の重み。
        fill_diagonal : float, default -np.inf
            自己リレー (src == relay) に入れる値。
            -np.inf にしておくと np.argmax / np.argsort から自動で除外できる。

        Returns
        -------
        S : ndarray, shape = (N_uav, N_uav)
            送信 UAV_j がリレー候補 UAV_i を選んだときのスコア行列。
        """

        A2A = self.a2a_expect_matrix          # (N, N)
        A2G = self.a2g_expect_matrix          # (N, N)   行=UAV_i, 列=pilot_j

        # --- 基本チェック -------------------------------------------------
        if A2A.shape != A2G.shape:
            raise ValueError("a2a_expect_matrix と a2g_expect_matrix の形状が一致しません")

        # --- スコア計算 ---------------------------------------------------
        mean_part = 0.5 * (A2A + A2G)                         # 算術平均
        min_part  = np.minimum(A2A, A2G)                      # ボトルネック
        S = w_mean * mean_part + (1.0 - w_mean) * min_part    # 加重合成

        # --- 自己リレーを無効化 ------------------------------------------
        np.fill_diagonal(S, fill_diagonal)

        return S

    def determine_fov_tiles(self, degree_h, degree_v):
        fov_matrix = []
        m_tile_center = int(degree_v * self.m_tiles + (self.m_tiles-self.fov_m_tiles)//2 )
        n_tile_center = int(degree_h * self.n_tiles + (self.n_tiles-self.fov_n_tiles)//2 )

        for m in range(self.fov_m_tiles):
            for n in range(self.fov_n_tiles):
                check_m = m + m_tile_center - self.m_tiles // 2
                check_n = n + n_tile_center - self.n_tiles // 2

                # 横方向のラッピング
                if check_n < 0 or check_n >= self.n_tiles:
                    check_n = (check_n + self.n_tiles) % self.n_tiles

                # 縦方向のラッピング
                if check_m < 0 or check_m >= self.m_tiles:
                    check_m = ((2 * self.m_tiles - check_m -1) % self.m_tiles + self.m_tiles) % self.m_tiles
                    check_n = ((check_n + self.n_tiles//2) % self.n_tiles + self.n_tiles) % self.n_tiles

                fov_matrix.append([int(check_m), int(check_n)])
        return fov_matrix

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
        
        fov_matrix = self.determine_fov_tiles(degree_h, degree_v)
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

    def _draw_scene(self):
        if self.canvas is None:
            self.canvas = plt.figure(figsize=(6, 6))
        self.canvas.clf()
        ax = self.canvas.add_subplot(111, projection='3d')

        # --- 点描画 ------------------------------------------------------
        xs, ys, zs = self.uav_positions.T
        px, py, pz = self.pilot_positions.T
        ax.scatter(xs, ys, zs, c='dodgerblue', s=40, label='UAV')
        ax.scatter(px, py, pz, c='crimson',   s=60, marker='^', label='Pilot')

        # --- 線描画 ------------------------------------------------------
        for u in range(self.n_uavs):
            # ① UAV_u → パイロット_u は常に黒線
            ax.plot([xs[u], px[u]], [ys[u], py[u]], [zs[u], pz[u]], lw=1.2, color='black')
            # ② リレーしていれば UAV_u → Relay → パイロット_u を破線で
            if self.agent_relay_flag[u]:
                v = self.relay_uav[u]
                ax.plot([xs[u], xs[v]], [ys[u], ys[v]], [zs[u], zs[v]],
                        lw=1.5, linestyle="--", color='darkorange')
                ax.plot([xs[v], px[u]], [ys[v], py[u]], [zs[v], pz[u]],
                        lw=1.2, linestyle="--", color='darkorange')

        # 軸ラベルと範囲
        ax.set(xlabel="X [m]", ylabel="Y [m]", zlabel="Z [m]",
               xlim=(0, self.area_x), ylim=(0, self.area_y), zlim=(0, self.max_alt))
        ax.legend(loc="upper left")
        self.canvas.tight_layout()

        
    def render(self, mode: str = "human"):
        self.render_mode = mode      # 呼び出し側の mode を覚える
        self._draw_scene()

        if mode == "human":
            plt.pause(1 / self.metadata["render_fps"])
            plt.draw()
            return                  # human は何も返さない

        elif mode == "rgb_array":
            self.canvas.canvas.draw()
            w, h = self.canvas.canvas.get_width_height()
            buf = np.frombuffer(self.canvas.canvas.tostring_rgb(), dtype=np.uint8)
            return buf.reshape((h, w, 3))

        else:
            raise NotImplementedError(f"Unknown render mode '{mode}'")
        
    def close(self):
        pass