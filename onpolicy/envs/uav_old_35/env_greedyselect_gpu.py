# pip install torch --upgrade
import math
import torch

class UAVStreamEnvTorchBatched:
    def __init__(self, args, n_envs: int = 4096, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype  = torch.float64

        # --- scalars / config ---
        self.debug = False
        self.B = int(n_envs)
        self.n_uavs = int(args.num_agents)
        self.episode_limit = int(args.episode_length)
        self.movement_mode = args.movement_mode
        self.delta_t = 1.0
        self.area_length = float(args.area_side)
        self.area_width  = float(args.area_side)
        self.z_UAV_low   = 90.0
        self.z_UAV_upper = 110.0

        self.m_tiles = 18
        self.n_tiles = 36
        self.n_all_tiles = self.m_tiles * self.n_tiles
        self.fov_m_tiles = 10
        self.fov_n_tiles = 10
        self.all_fov_tiles = self.fov_m_tiles * self.fov_n_tiles
        self.video_quality_max = 7

        self.n_agent_subcarriers = 10
        self.n_subcarriers = self.n_agent_subcarriers * self.n_uavs

        self.mean_eta_los = 1.6
        self.variance_eta_los = 3.0
        self.mean_eta_nlos = 23.0
        self.variance_eta_nlos = 8.0
        self.a_param= 12.08
        self.b_param= 0.11
        self.f_c = float(args.carrier_frequency)
        self.c_0 = 3.0e8
        self.total_bandwidth = 20.0e6
        self.sub_bandwidth = self.total_bandwidth / self.n_subcarriers
        self.noise_power = (1.38e-23)*290
        self.tx_power_per_sc = 3.0e-3

        self.los_corr_dist_m = 50.0
        self.sf_corr_dist_m = 40.0

        self.p_v = 0.3
        self.h_mean = 0.0
        self.v_mean = -math.pi/180*30
        self.h_var = math.pi/180*50
        self.v_var = math.pi/180*20

        self._in_base_top = 11
        self._in_base_left = 13
        self._in_base_bottom = 2
        self._in_base_right = 22

        self.weight_utility_reward = 1.0
        self.weight_temporal_jitter_penalty = float(args.weight_temp_jitter)
        self.weight_spatial_jitter_penalty = float(args.weight_space_jitter)
        self.stall_penalty = float(args.stall_penalty)

        self.scenario_name = args.scenario_name.lower()
        self.bitrate_for_video_quality = torch.tensor(
            self._select_bitrate_array(self.scenario_name), device=self.device, dtype=self.dtype
        )
        self.reference_bitrate = float(self.bitrate_for_video_quality[0])

        self.uav_speed_mps = 15.0

        # --- per-batch states (allocated in reset) ---
        self.steps = 0
        self.gen = torch.Generator(device=self.device)  # seed可

    def seed(self, seed: int):
        self.gen.manual_seed(int(seed))

    def _select_bitrate_array(self, profile: str):
        tables = {
            "chicago": [3385, 5870, 9723, 15540, 24370, 37717, 57132],
            "miami":   [1986, 3324, 5915, 11206, 21122, 36706, 56927],
        }
        key = profile if profile in tables else "chicago"
        arr = tables[key]
        if len(arr) != self.video_quality_max:
            raise ValueError("bitrate array length mismatch")
        return arr

    # ---------- helpers on GPU ----------
    def _rand(self, *size):
        return torch.rand(*size, device=self.device, dtype=self.dtype, generator=self.gen)

    def _randn(self, *size):
        return torch.randn(*size, device=self.device, dtype=self.dtype, generator=self.gen)

    # ---------- reset ----------
    def reset(self):
        self.steps = 0
        B, N = self.B, self.n_uavs
        z_const = 0.5*(self.z_UAV_low + self.z_UAV_upper)

        self.pilot_positions = torch.empty(B, N, 3, device=self.device, dtype=self.dtype)
        self.uav_positions   = torch.empty(B, N, 3, device=self.device, dtype=self.dtype)
        self.uav_velocities  = torch.zeros(B, N, 3, device=self.device, dtype=self.dtype)
        self.uav_destination = torch.empty(B, N, 3, device=self.device, dtype=self.dtype)

        self.previous_fov_bitrate_mean = torch.zeros(B, N, device=self.device, dtype=self.dtype)
        self.prev_util_mean = torch.full((B, N), float("nan"), device=self.device, dtype=self.dtype)

        # stats accumulators (sum over steps & agents per env)
        self.stats_transmission_rate = torch.zeros(B, device=self.device, dtype=self.dtype)
        self.stats_video_quality     = torch.zeros(B, device=self.device, dtype=self.dtype)
        self.stats_n_sent_completion = torch.zeros(B, device=self.device, dtype=self.dtype)
        self.stats_bitrate_reward    = torch.zeros(B, device=self.device, dtype=self.dtype)
        self.stats_temp_jitter_pen   = torch.zeros(B, device=self.device, dtype=self.dtype)
        self.stats_space_jitter_pen  = torch.zeros(B, device=self.device, dtype=self.dtype)
        self.stats_stall_penalty     = torch.zeros(B, device=self.device, dtype=self.dtype)
        self.n_relay_stats           = torch.zeros(B, device=self.device, dtype=self.dtype)

        # init positions/vels
        if self.movement_mode == "shuffle":
            self.pilot_positions[..., 0] = self._rand(B, N) * self.area_length
            self.pilot_positions[..., 1] = self._rand(B, N) * self.area_width
            self.pilot_positions[..., 2] = 0.0

            self.uav_positions[..., 0] = self._rand(B, N) * self.area_length
            self.uav_positions[..., 1] = self._rand(B, N) * self.area_width
            self.uav_positions[..., 2] = z_const

            self.uav_destination[..., 0] = self._rand(B, N) * self.area_length
            self.uav_destination[..., 1] = self._rand(B, N) * self.area_width
            self.uav_destination[..., 2] = z_const

            delta = self.uav_destination - self.uav_positions
            delta[..., 2] = 0.0
            dist = torch.linalg.norm(delta, dim=-1)  # (B,N)
            T = max(1, int(self.episode_limit))
            v_need = dist / float(T)
            shuffle_speed = torch.minimum(v_need, torch.full_like(v_need, self.uav_speed_mps))
            dir_unit = torch.where(
                (dist > 0.0)[..., None],
                delta / dist[..., None],
                torch.zeros_like(delta)
            )
            self.uav_velocities = dir_unit * shuffle_speed[..., None]
            self.sweep_dir_up = torch.ones(B, N, device=self.device, dtype=torch.bool)  # not used
        elif self.movement_mode == "sweep":
            idx = torch.arange(1, N+1, device=self.device, dtype=self.dtype)[None, :]  # (1,N)
            sweep_lane_x = idx / (N + 1.0) * self.area_length  # (1,N)
            self.pilot_positions[..., 0] = sweep_lane_x
            self.pilot_positions[..., 1] = 0.0
            self.pilot_positions[..., 2] = 0.0

            self.uav_positions[..., 0] = sweep_lane_x
            self.uav_positions[..., 1] = self._rand(B, N) * self.area_width
            self.uav_positions[..., 2] = z_const

            self.sweep_dir_up = torch.ones(B, N, device=self.device, dtype=torch.bool)
            self.uav_velocities[..., 0] = 0.0
            self.uav_velocities[..., 1] = self.uav_speed_mps
            self.uav_velocities[..., 2] = 0.0
        else:
            raise NameError("movement_mode must be shuffle or sweep")

        # channel inits
        self._update_distances_angles()
        self._init_los_markov()
        self._init_shadowing()

        # relay & SC allocation (initial)
        self.relay_actions = self.decide_relay_by_measured_no_margin(self.n_agent_subcarriers)
        self.n_dir, self.n_a2a, self.n_a2g, self.S_act = self.allocate_global_sc_with_commits(self.relay_actions)
        self._apply_relay_actions_flags()
        self.total_transmission_rate = self._compute_transmission_rate_vector()

    # ---------- geometry ----------
    def _update_distances_angles(self):
        # u2u: (B,N,N)
        diff_u2u = self.uav_positions[:, :, None, :] - self.uav_positions[:, None, :, :]
        self.u2u_distance = torch.linalg.norm(diff_u2u, dim=-1)
        # p2u: (B,N,N)  [pilot j, uav i]
        diff_p2u = self.pilot_positions[:, :, None, :] - self.uav_positions[:, None, :, :]
        self.p2u_distance = torch.linalg.norm(diff_p2u, dim=-1)
        # angles (pilot->uav)
        delta = self.uav_positions[:, None, :, :] - self.pilot_positions[:, :, None, :]
        delta_z = delta[..., 2]
        horiz = torch.linalg.norm(delta[..., :2], dim=-1)
        angles_rad = torch.atan2(delta_z, horiz)
        self.angles_deg = torch.rad2deg(angles_rad)

    # ---------- LoS Markov ----------
    def _build_los_prob(self, tx_pos, rx_pos, dist):
        delta_z = (rx_pos[:, None, :, 2] - tx_pos[:, :, None, 2]).abs()
        ratio = torch.where(dist > 0, delta_z / dist, torch.ones_like(dist))
        ratio = ratio.clamp(0.0, 1.0)
        elev = torch.rad2deg(torch.asin(ratio))
        cond = (rx_pos[:, None, :, 2] >= self.z_UAV_low)
        p_los = torch.where(
            cond,
            torch.ones_like(dist, dtype=self.dtype, device=self.device),
            1.0 / (1.0 + self.a_param * torch.exp(-self.b_param * (elev - self.a_param)))
        )
        return p_los

    def _init_los_markov(self):
        D = torch.linalg.norm(self.pilot_positions[:, None, :, :] - self.uav_positions[:, :, None, :], dim=-1)
        pi0 = self._build_los_prob(self.uav_positions, self.pilot_positions, D)  # (B,N,N)
        self.los_state_p2u = (self._rand(*pi0.shape) < pi0)
        self._pi_prev = pi0.clone()
        self._last_uav_positions = self.uav_positions.clone()

    def _update_los_markov_step(self):
        disp = torch.linalg.norm(self.uav_positions - self._last_uav_positions, dim=-1)  # (B,N)
        rho = torch.exp(-disp / self.los_corr_dist_m)[..., None]  # (B,N,1) -> broadcast to (B,N,N)
        D = torch.linalg.norm(self.pilot_positions[:, None, :, :] - self.uav_positions[:, :, None, :], dim=-1)
        pi_cur = self._build_los_prob(self.uav_positions, self.pilot_positions, D)
        pi_bar = 0.5 * (self._pi_prev + pi_cur)
        p01 = (1.0 - rho) * pi_bar
        p11 = rho + (1.0 - rho) * pi_bar
        U = self._rand(*pi_cur.shape)
        curr = self.los_state_p2u
        next_state = torch.where(curr, U < p11, U < p01)
        self.los_state_p2u = next_state
        self._pi_prev = pi_cur

    # ---------- Shadowing ----------
    def _init_shadowing(self):
        B, N = self.B, self.n_uavs
        muL, sigL = self.mean_eta_los,  math.sqrt(self.variance_eta_los)
        muN, sigN = self.mean_eta_nlos, math.sqrt(self.variance_eta_nlos)
        self.sf_u2u_db = muL + sigL * self._randn(B, N, N)
        mean_mat = torch.where(self.los_state_p2u, muL, muN)
        std_mat  = torch.where(self.los_state_p2u, sigL, sigN)
        self.sf_p2u_db = mean_mat + std_mat * self._randn(B, N, N)

    def _update_shadowing_step(self):
        muL, sigL = self.mean_eta_los,  math.sqrt(self.variance_eta_los)
        muN, sigN = self.mean_eta_nlos, math.sqrt(self.variance_eta_nlos)
        disp = torch.linalg.norm(self.uav_positions - self._last_uav_positions, dim=-1)  # (B,N)
        rho_p = torch.exp(-disp / self.sf_corr_dist_m)[..., None]  # (B,N,1)

        mean_mat = torch.where(self.los_state_p2u, muL, muN)
        sig_mat  = torch.where(self.los_state_p2u, sigL, sigN)
        Z = self._randn(*self.sf_p2u_db.shape)
        self.sf_p2u_db = mean_mat + rho_p*(self.sf_p2u_db - mean_mat) \
                       + torch.sqrt(torch.clamp(1.0 - rho_p**2, min=0.0)) * sig_mat * Z

        rho_u2u = torch.maximum(rho_p, rho_p.transpose(1,2))
        Zu = self._randn(*self.sf_u2u_db.shape)
        self.sf_u2u_db = muL + rho_u2u*(self.sf_u2u_db - muL) \
                       + torch.sqrt(torch.clamp(1.0 - rho_u2u**2, min=0.0)) * sigL * Zu

    # ---------- SNR / rates ----------
    def _snr_p2u_1sc_all(self):  # (B,N,N)
        d = torch.clamp(self.p2u_distance, min=1.0)
        c0 = 20*math.log10(self.f_c) + 20*math.log10(4*math.pi / self.c_0)
        pl_db = 20*torch.log10(d) + c0 + self.sf_p2u_db
        p_sc = self.tx_power_per_sc
        noise = self.noise_power * self.sub_bandwidth
        snr = (p_sc * 10**(-pl_db/10.0)) / noise
        return torch.clamp(snr, min=1e-15)

    def _snr_u2u_1sc_all(self):  # (B,N,N)
        d = torch.clamp(self.u2u_distance, min=1.0)
        c0 = 20*math.log10(self.f_c) + 20*math.log10(4*math.pi / self.c_0)
        pl_db = 20*torch.log10(d) + c0 + self.sf_u2u_db
        p_sc = self.tx_power_per_sc
        noise = self.noise_power * self.sub_bandwidth
        snr = (p_sc * 10**(-pl_db/10.0)) / noise
        return torch.clamp(snr, min=1e-15)

    # ---------- relay decision (vectorized) ----------
    @staticmethod
    def _split_twohop_integer_vec(S, r1, r2):
        denom = r1 + r2
        x = torch.where(denom > 0, S * r2 / denom, torch.zeros_like(r1))
        kf = torch.clamp(torch.floor(x), min=0, max=S)
        kc = torch.clamp(torch.ceil(x),  min=0, max=S)
        vf = torch.minimum(kf * r1, (S - kf) * r2)
        vc = torch.minimum(kc * r1, (S - kc) * r2)
        k  = torch.where(vf >= vc, kf, kc)
        return k, (S - k)

    def _direct_rate_measured_vec(self, S_eval):
        snr = self._snr_p2u_1sc_all()  # (B,N,N)
        r1sc = self.sub_bandwidth * torch.log2(1.0 + snr)
        # diag j->j
        r_diag = torch.diagonal(r1sc, dim1=1, dim2=2)  # (B,N)
        return S_eval * r_diag

    def _relay_best_rate_measured_vec_for_S(self, S_eval):
        S = float(S_eval)
        snr_u2u = self._snr_u2u_1sc_all()
        snr_p2u = self._snr_p2u_1sc_all()
        r1 = self.sub_bandwidth * torch.log2(1.0 + snr_u2u)  # (B,N,N) j->i
        r2 = self.sub_bandwidth * torch.log2(1.0 + snr_p2u)  # (B,N,N) i->pilot_j

        # 自己リレーを無効化
        mask_offdiag = ~torch.eye(self.n_uavs, dtype=torch.bool, device=self.device)[None, :, :]
        r1 = r1 * mask_offdiag
        r2 = r2 * mask_offdiag

        k_a2a, k_a2g = self._split_twohop_integer_vec(S, r1, r2)
        cap_int = torch.minimum(k_a2a * r1, k_a2g * r2)  # (B,N,N)
        best_cap, best_i = cap_int.max(dim=2)            # (B,N), (B,N)  argmax over i
        return best_cap, best_i

    def decide_relay_by_measured_no_margin(self, S_eval=2):
        C_dir = self._direct_rate_measured_vec(S_eval)           # (B,N)
        C_rl, best_i = self._relay_best_rate_measured_vec_for_S(S_eval)
        actions = torch.zeros(self.B, self.n_uavs, device=self.device, dtype=torch.int64)
        actions[C_rl > C_dir] = 1  # action 1 means use best_i relay
        self.relay_uav_candidate = best_i  # (B,N)
        return actions

    def allocate_global_sc_with_commits(self, relay_actions):
        B, N = self.B, self.n_uavs
        S_flow = float(self.n_agent_subcarriers)

        snr_u2u = self._snr_u2u_1sc_all()
        snr_p2u = self._snr_p2u_1sc_all()
        r1 = self.sub_bandwidth * torch.log2(1.0 + snr_u2u)
        r2 = self.sub_bandwidth * torch.log2(1.0 + snr_p2u)

        n_dir = torch.zeros(B, N, device=self.device, dtype=torch.int64)
        n_a2a = torch.zeros(B, N, N, device=self.device, dtype=torch.int64)
        n_a2g = torch.zeros(B, N, N, device=self.device, dtype=torch.int64)

        use_relay = (relay_actions > 0)
        # 直通
        n_dir[~use_relay] = int(self.n_agent_subcarriers)

        # リレー
        if use_relay.any():
            # (B,N) -> gather relay target i*(B,N)
            idx_i = self.relay_uav_candidate
            # r1/r2から (B,N) の r1_sel,r2_sel を抽出（j固定でi=idx_i）
            b_idx = torch.arange(B, device=self.device)[:, None].expand(B, N)
            j_idx = torch.arange(N, device=self.device)[None, :].expand(B, N)
            r1_sel = r1[b_idx, j_idx, idx_i]
            r2_sel = r2[b_idx, j_idx, idx_i]
            k_a2a, k_a2g = self._split_twohop_integer_vec(S_flow, r1_sel, r2_sel)
            # 書き込み
            n_a2a[b_idx[use_relay], j_idx[use_relay], idx_i[use_relay]] = k_a2a[use_relay].to(torch.int64)
            n_a2g[b_idx[use_relay], idx_i[use_relay], j_idx[use_relay]] = k_a2g[use_relay].to(torch.int64)

        S_act = n_dir + n_a2a.sum(dim=2) + n_a2g.sum(dim=1)
        return n_dir, n_a2a, n_a2g, S_act

    def _apply_relay_actions_flags(self):
        self.agent_relay_flag = (self.relay_actions > 0)  # (B,N)
        self.relay_uav = torch.where(
            self.agent_relay_flag, self.relay_uav_candidate, torch.zeros_like(self.relay_uav_candidate)
        )

    def _compute_transmission_rate_vector(self):
        B, N = self.B, self.n_uavs
        snr_u2u = self._snr_u2u_1sc_all()
        snr_p2u = self._snr_p2u_1sc_all()
        r1 = self.sub_bandwidth * torch.log2(1.0 + snr_u2u)  # (B,N,N)
        r2 = self.sub_bandwidth * torch.log2(1.0 + snr_p2u)  # (B,N,N)

        # 直通
        rate_dir_1sc = torch.diagonal(r2, dim1=1, dim2=2)  # (B,N) using p2u (i=j)
        total = rate_dir_1sc * self.n_dir.to(self.dtype)

        # リレー (min(tx_a2a, tx_a2g))
        if self.agent_relay_flag.any():
            b = torch.arange(B, device=self.device)[:, None].expand(B, N)
            j = torch.arange(N, device=self.device)[None, :].expand(B, N)
            i = self.relay_uav
            r1_sel = r1[b, j, i]
            r2_sel = r2[b, j, i]
            tx_a2a = r1_sel * self.n_a2a[b, j, i].to(self.dtype)
            tx_a2g = r2_sel * self.n_a2g[b, i, j].to(self.dtype)
            total = torch.where(self.agent_relay_flag, torch.minimum(tx_a2a, tx_a2g), total)
        return total  # (B,N)

    # ---------- step ----------
    def step(self):
        # stats before actions
        self.stats_transmission_rate += self.total_transmission_rate.sum(dim=1)
        self.n_relay_stats += self.agent_relay_flag.sum(dim=1).to(self.dtype)

        # video quality (vectorized with bucketize)
        tile_possible_rate = self.total_transmission_rate / float(self.n_all_tiles)  # (B,N)
        levels = torch.bucketize(tile_possible_rate, self.bitrate_for_video_quality, right=True)
        video_quality = levels 
        video_quality = levels  # (B,N), 0 means stall

        self.stats_video_quality += video_quality.sum(dim=1).to(self.dtype)

        stalled = (video_quality == 0)
        self.prev_util_mean = torch.where(stalled, torch.full_like(self.prev_util_mean, float("nan")), self.prev_util_mean)
        self.previous_fov_bitrate_mean = torch.where(stalled, torch.zeros_like(self.previous_fov_bitrate_mean), self.previous_fov_bitrate_mean)
        self.stats_stall_penalty += stalled.sum(dim=1).to(self.dtype) * self.stall_penalty
        not_stalled = ~stalled
        self.stats_n_sent_completion += not_stalled.sum(dim=1).to(self.dtype)

        # util / temporal jitter penalty
        v_idx = torch.clamp(video_quality - 1, min=0)  # map 1..7 -> 0..6
        current_bitrate = self.bitrate_for_video_quality[v_idx]  # (B,N)
        util = torch.where(
            not_stalled,
            torch.log(current_bitrate / self.reference_bitrate),
            torch.zeros_like(current_bitrate)
        )
        self.stats_bitrate_reward += (util * not_stalled).sum(dim=1) * self.weight_utility_reward

        prev = self.prev_util_mean
        temp_mask = not_stalled & torch.isfinite(prev)
        temp_jit = torch.abs(util - torch.where(torch.isfinite(prev), prev, util)) * self.weight_temporal_jitter_penalty
        self.stats_temp_jitter_pen += temp_jit.where(temp_mask, torch.zeros_like(temp_jit)).sum(dim=1)
        self.prev_util_mean = torch.where(not_stalled, util, self.prev_util_mean)
        self.previous_fov_bitrate_mean = torch.where(not_stalled, current_bitrate, self.previous_fov_bitrate_mean)

        # motion
        if self.movement_mode == "shuffle":
            self.uav_positions = self.uav_positions + self.uav_velocities
        elif self.movement_mode == "sweep":
            v = self.uav_speed_mps
            # x lock to lane
            self.uav_positions[..., 0] = self.pilot_positions[..., 0]
            self.uav_velocities[..., 0] = 0.0
            self.uav_velocities[..., 1] = torch.where(self.sweep_dir_up, v, -v)
            self.uav_velocities[..., 2] = 0.0
            self.uav_positions = self.uav_positions + self.uav_velocities
            y = self.uav_positions[..., 1]
            hit_top = y >= self.area_width
            hit_bot = y <= 0.0
            self.uav_positions[..., 1] = torch.where(hit_top, self.area_width, torch.where(hit_bot, 0.0, y))
            self.sweep_dir_up = torch.where(hit_top, False, torch.where(hit_bot, True, self.sweep_dir_up))
        else:
            raise NameError

        self.steps += 1
        episode_finished = (self.steps >= self.episode_limit)

        # channel evolution
        self._update_distances_angles()
        self._update_los_markov_step()
        self._update_shadowing_step()
        self._last_uav_positions = self.uav_positions.clone()

        # next relay & allocation
        self.relay_actions = self.decide_relay_by_measured_no_margin(self.n_agent_subcarriers)
        self.n_dir, self.n_a2a, self.n_a2g, self.S_act = self.allocate_global_sc_with_commits(self.relay_actions)
        self._apply_relay_actions_flags()
        self.total_transmission_rate = self._compute_transmission_rate_vector()

        done_n = torch.full((self.B, self.n_uavs), episode_finished, dtype=torch.bool, device=self.device)
        info_n = {
            "stats": self.get_stats(),
            "episode_done": bool(episode_finished),
        }
        return done_n, info_n

    # ---------- stats ----------
    def get_stats(self):
        B = self.B
        denom = float(self.episode_limit * self.n_uavs)
        qoe_sum = (self.stats_bitrate_reward
                   - self.stats_space_jitter_pen
                   - self.stats_temp_jitter_pen
                   - self.stats_stall_penalty)
        return {
            "relay_count":           (self.n_relay_stats / denom).detach().cpu().numpy().tolist(),
            "transmission_rate":     (self.stats_transmission_rate / denom).detach().cpu().numpy().tolist(),
            "video_quality":         (self.stats_video_quality / denom).detach().cpu().numpy().tolist(),
            "sent_completion_count": (self.stats_n_sent_completion / denom).detach().cpu().numpy().tolist(),
            "bitrate_reward":        (self.stats_bitrate_reward / denom).detach().cpu().numpy().tolist(),
            "spatial_jitter_penalty":(self.stats_space_jitter_pen / denom).detach().cpu().numpy().tolist(),
            "temporal_jitter_penalty":(self.stats_temp_jitter_pen / denom).detach().cpu().numpy().tolist(),
            "stall_penalty":         (self.stats_stall_penalty / denom).detach().cpu().numpy().tolist(),
            "QoE":                   (qoe_sum / denom).detach().cpu().numpy().tolist(),
            "steps":                 self.steps,
        }

import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--carrier_frequency", type=float, default=2.4e9)
    parser.add_argument("--bitrate_profile", type=str, default="chicago")
    parser.add_argument("--weight_temp_jitter", type=float, default=0.1)
    parser.add_argument("--weight_space_jitter", type=float, default=0.1)
    parser.add_argument("--stall_penalty", type=float, default=10.0)
    parser.add_argument("--area_side", type=float, default=1000.0)
    parser.add_argument("--num_agents", type=int, default=3)
    parser.add_argument("--episode_length", type=int, default=100)
    parser.add_argument("--movement_mode", type=str, default="shuffle", choices=["shuffle","sweep"])
    parser.add_argument("--scenario_name", type=str, default="chicago")
    parser.add_argument("--seed", type=int, default=1)           # ★ 評価用に追加
    parser.add_argument("--eval_episodes", type=int, default=20) # ★ 回数を外から指定

    return parser.parse_args()

args = parse_args()  # あなたの既存関数
env = UAVStreamEnvTorchBatched(args, n_envs=100, device="cuda")
env.seed(12345)
env.reset()

while True:
    done, info = env.step()
    if info["episode_done"]:
        stats = info["stats"]  # 各バッチenv分 (長さB) の統計
        # QoEのバッチ平均など
        import numpy as np
        qoe_mean = float(np.mean(stats["QoE"]))
        qoe_std  = float(np.std(stats["QoE"], ddof=1))
        print("QoE mean:", qoe_mean, "±", qoe_std)
        break