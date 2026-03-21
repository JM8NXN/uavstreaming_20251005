import numpy as np
from gym import spaces

from onpolicy.envs.uav.core import UAVStreamCoreEnv, VariantSpec
from onpolicy.envs.uav.core.base_env import _require_namespace_attrs
from onpolicy.envs.uav.core.scheduler import (
    compute_share_equal,
    compute_share_alpha_fair,
)

_GH_NODES, _GH_WEIGHTS = np.polynomial.hermite.hermgauss(5)
_GH_SQRT_TWO = np.sqrt(2.0)
_GH_INV_SQRT_PI = 1.0 / np.sqrt(np.pi)
_GH_INV_PI = 1.0 / np.pi
_HIER_LINK_SELECTION_MODES = frozenset(("rl_topk", "rl_top2"))


class _UAVStreamLinkHierBaseEnv(UAVStreamCoreEnv):
    """Three-stage env: link selection -> optional allocator -> QP."""

    _ALLOCATOR_STAGE_MODES = frozenset(
        (
            "alpha_fairness",
            "residual_discrete",
            "residual_continuous",
            "target_rate_discrete",
            "target_rate_continuous",
        )
    )
    _RESIDUAL_MODES = frozenset(("residual_discrete", "residual_continuous"))
    _TARGET_RATE_MODES = frozenset(("target_rate_discrete", "target_rate_continuous"))
    _ALLOCATOR_MODE_CODE = {
        None: 0.0,
        "alpha_fairness": 1.0,
        "residual_discrete": 2.0,
        "residual_continuous": 3.0,
        "target_rate_discrete": 4.0,
        "target_rate_continuous": 5.0,
    }
    _ALLOCATOR_ACTION_DIST_CODE = {
        "gaussian_softmax": 0.0,
        "dirichlet": 1.0,
    }
    _ALLOCATOR_TOP1_EQUAL_MULTIPLIER_THRESHOLDS = (1.25, 1.50, 2.00, 2.50)
    _ALLOCATOR_L1_THRESHOLDS = (0.10, 0.20, 0.30)

    def __init__(self, args, variant_spec: VariantSpec, **kwargs):
        super().__init__(args, variant_spec=variant_spec, **kwargs)
        _require_namespace_attrs(
            args,
            (
                "alpha_min",
                "alpha_max",
                "alpha_bins",
                "residual_bins",
                "residual_mix",
                "allocator_softmax_temp",
                "target_rate_bins",
            ),
            owner=self.__class__.__name__,
        )

        self.use_link_stage = getattr(args, "link_selection_mode", "greedy_best") in _HIER_LINK_SELECTION_MODES
        self.n_link_agents = self.n_uavs if self.use_link_stage else 0
        self.time_allocation_mode = args.time_allocation_mode
        self.use_allocator_stage = self.time_allocation_mode in self._ALLOCATOR_STAGE_MODES
        self.use_residual_allocator = self.time_allocation_mode in self._RESIDUAL_MODES
        self.use_target_rate_allocator = self.time_allocation_mode in self._TARGET_RATE_MODES
        self.use_continuous_residual_allocator = self.time_allocation_mode == "residual_continuous"
        self.use_continuous_target_rate_allocator = self.time_allocation_mode == "target_rate_continuous"
        self.allocator_action_dist = str(getattr(args, "allocator_action_dist", "gaussian_softmax"))
        self.use_dirichlet_residual_allocator = (
            self.use_continuous_residual_allocator and self.allocator_action_dist == "dirichlet"
        )
        self.use_residual_obs_extension = self.use_residual_allocator
        self.n_allocator_agents = 1 if self.use_allocator_stage else 0
        self.n_qp_agents = self.n_uavs
        self.alloc_agent_idx = self.n_link_agents if self.use_allocator_stage else None
        self.qp_agent_offset = self.n_link_agents + self.n_allocator_agents
        self.n_agents = self.n_link_agents + self.n_allocator_agents + self.n_qp_agents

        self.link_agent_ids = list(range(self.n_link_agents))
        self.qp_agent_ids = list(range(self.qp_agent_offset, self.qp_agent_offset + self.n_qp_agents))

        self._qp_observation_space = list(self.observation_space)
        self._qp_share_observation_space = list(self.share_observation_space)
        self._qp_action_space = list(self.action_space)
        self._qp_obs_dim = int(self._qp_observation_space[0].shape[0])
        if self.use_residual_obs_extension:
            self._qp_obs_dim += 3 if self.obs_mode == "full" else 4
            self._qp_observation_space = [self._make_box_obs_space(self._qp_obs_dim) for _ in range(self.n_qp_agents)]
            self._qp_share_observation_space = [self._make_box_obs_space(self._qp_obs_dim) for _ in range(self.n_qp_agents)]

        self.link_obs_dim = (6 + 7 * self.n_link_candidates) if self.use_residual_obs_extension else (3 + 4 * self.n_link_candidates)
        link_obs_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.link_obs_dim,),
            dtype=np.float32,
        )
        link_share_obs_space = self._make_box_obs_space(self.n_uavs * self.link_obs_dim)
        link_action_space = spaces.Discrete(self.n_link_candidates + 1)

        self.alpha_min = float(args.alpha_min)
        self.alpha_max = float(args.alpha_max)
        if self.alpha_max < self.alpha_min:
            self.alpha_max = self.alpha_min
        self.alpha_bins = max(2, int(args.alpha_bins))
        self.alpha_fairness_current = self.alpha_min
        self.residual_bins = max(2, int(args.residual_bins))
        self.residual_mix = float(np.clip(args.residual_mix, 0.0, 1.0))
        self.allocator_softmax_temp = max(float(args.allocator_softmax_temp), self.eps)
        self.target_rate_bins = max(2, int(args.target_rate_bins))
        self._equal_share = compute_share_equal(self.n_uavs)
        self.stats_alpha_sum = 0.0
        self.stats_alpha_count = 0
        self.stats_allocator_reward = 0.0
        self.stats_allocator_share_entropy_sum = 0.0
        self.stats_allocator_share_l1_sum = 0.0
        self.stats_allocator_top1_share_sum = 0.0
        self.stats_allocator_top1_multiplier_sum = 0.0
        self.stats_allocator_share_count = 0
        self.stats_allocator_top1_multiplier_hits = np.zeros(
            len(self._ALLOCATOR_TOP1_EQUAL_MULTIPLIER_THRESHOLDS), dtype=np.int64
        )
        self.stats_allocator_l1_hits = np.zeros(len(self._ALLOCATOR_L1_THRESHOLDS), dtype=np.int64)
        self.stats_allocator_target_rate_sum = 0.0
        self.stats_allocator_target_utilization_sum = 0.0
        self.stats_allocator_target_gap_sum = 0.0
        self.stats_allocator_target_count = 0

        if self.use_residual_obs_extension:
            alloc_obs_dim = 12 * self.n_uavs
        elif self.use_target_rate_allocator:
            alloc_obs_dim = 5 * self.n_uavs
        else:
            alloc_obs_dim = 3 * self.n_uavs

        alloc_obs_space = self._make_box_obs_space(alloc_obs_dim)
        if self.use_residual_allocator:
            if self.use_continuous_residual_allocator:
                alloc_action_space = spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(self.n_uavs,),
                    dtype=np.float32,
                )
            else:
                alloc_action_space = spaces.MultiDiscrete([self.residual_bins] * self.n_uavs)
        elif self.use_target_rate_allocator:
            if self.use_continuous_target_rate_allocator:
                alloc_action_space = spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(self.n_uavs,),
                    dtype=np.float32,
                )
            else:
                alloc_action_space = spaces.MultiDiscrete([self.target_rate_bins] * self.n_uavs)
        else:
            alloc_action_space = spaces.MultiDiscrete([self.alpha_bins])

        self.observation_space = []
        self.share_observation_space = []
        self.action_space = []

        if self.use_link_stage:
            self.observation_space.extend([link_obs_space for _ in range(self.n_uavs)])
            self.share_observation_space.extend([link_share_obs_space for _ in range(self.n_uavs)])
            self.action_space.extend([link_action_space for _ in range(self.n_uavs)])

        if self.use_allocator_stage:
            self.observation_space.append(alloc_obs_space)
            self.share_observation_space.append(alloc_obs_space)
            self.action_space.append(alloc_action_space)

        self.observation_space.extend(self._qp_observation_space)
        self.share_observation_space.extend(self._qp_share_observation_space)
        self.action_space.extend(self._qp_action_space)

        self.selected_link_partner = np.arange(self.n_uavs, dtype=int)
        self.selected_link_pred = np.zeros(self.n_uavs, dtype=np.float64)
        self.selected_link_real = np.zeros(self.n_uavs, dtype=np.float64)
        self.stats_link_action_counts = np.zeros(self.n_link_candidates + 1, dtype=np.int64)
        self.stats_link_greedy_match = 0
        self._allocator_r_safe = np.zeros(self.n_uavs, dtype=np.float64)
        self._allocator_r_next = np.zeros(self.n_uavs, dtype=np.float64)
        self.link_option_is_relay = np.zeros((self.n_uavs, self.n_link_candidates + 1), dtype=np.float64)
        self.link_option_current_los_flag = np.zeros((self.n_uavs, self.n_link_candidates + 1), dtype=np.float64)
        self.link_option_next_nlos_prob = np.zeros((self.n_uavs, self.n_link_candidates + 1), dtype=np.float64)
        self.link_option_pred_std = np.zeros((self.n_uavs, self.n_link_candidates + 1), dtype=np.float64)
        self.selected_link_current_los_flag = np.zeros(self.n_uavs, dtype=np.float64)
        self.selected_link_next_nlos_prob = np.zeros(self.n_uavs, dtype=np.float64)
        self.selected_link_pred_std = np.zeros(self.n_uavs, dtype=np.float64)

        self._await_link_stage = False
        self._await_alloc_stage = False
        self._await_qp_stage = False

    @staticmethod
    def _make_box_obs_space(dim):
        return spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(int(dim),),
            dtype=np.float32,
        )

    @staticmethod
    def _map_unit_to_index(values, n_bins):
        v = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
        n = int(max(1, n_bins))
        return np.minimum((v * n).astype(np.int64), n - 1)

    def _alpha_from_allocator_action(self, allocator_action) -> float:
        a = np.asarray(allocator_action).reshape(-1)
        idx = int(np.clip(a[0], 0, self.alpha_bins - 1))
        ratio = idx / float(self.alpha_bins - 1)
        return float(self.alpha_min + ratio * (self.alpha_max - self.alpha_min))

    def _residual_logits_from_allocator_action(self, allocator_action):
        action = np.asarray(allocator_action)
        if self.use_continuous_residual_allocator:
            flat = np.asarray(action, dtype=np.float32).reshape(-1)
            if flat.size == 0:
                flat = np.zeros(self.n_uavs, dtype=np.float32)
            if flat.size != self.n_uavs:
                raise RuntimeError(
                    f"Expected {self.n_uavs} residual action values, got shape {action.shape}."
                )
            return (2.0 * np.clip(flat, 0.0, 1.0) - 1.0).astype(np.float64)

        flat = np.asarray(action, dtype=np.int64).reshape(-1)
        if flat.size == 0:
            flat = np.zeros(self.n_uavs, dtype=np.int64)
        if flat.size != self.n_uavs:
            raise RuntimeError(
                f"Expected {self.n_uavs} residual action bins, got shape {action.shape}."
            )
        if self.residual_bins <= 1:
            return np.zeros(self.n_uavs, dtype=np.float64)
        ratio = np.clip(flat, 0, self.residual_bins - 1).astype(np.float64) / float(self.residual_bins - 1)
        return 2.0 * ratio - 1.0

    def _compute_residual_share(self, allocator_action):
        logits = self._residual_logits_from_allocator_action(allocator_action)
        shifted = logits / self.allocator_softmax_temp
        shifted = shifted - float(np.max(shifted))
        exp_logits = np.exp(shifted)
        denom = float(np.sum(exp_logits))
        if (not np.isfinite(denom)) or denom <= float(self.eps):
            tau_policy = self._equal_share.copy()
        else:
            tau_policy = (exp_logits / denom).astype(np.float64)
        return ((1.0 - self.residual_mix) * self._equal_share + self.residual_mix * tau_policy).astype(np.float64)

    def _share_from_allocator_action(self, allocator_action):
        flat = np.asarray(allocator_action, dtype=np.float32).reshape(-1)
        if flat.size != self.n_uavs:
            return self._equal_share.copy()
        if not np.all(np.isfinite(flat)):
            return self._equal_share.copy()
        share = np.clip(flat.astype(np.float64), 0.0, None)
        share_sum = float(np.sum(share))
        if (not np.isfinite(share_sum)) or share_sum <= float(self.eps):
            return self._equal_share.copy()
        return (share / share_sum).astype(np.float64)

    def _target_rate_unit_from_allocator_action(self, allocator_action):
        action = np.asarray(allocator_action)
        if self.use_continuous_target_rate_allocator:
            flat = np.asarray(action, dtype=np.float32).reshape(-1)
            if flat.size == 0:
                flat = np.zeros(self.n_uavs, dtype=np.float32)
            if flat.size != self.n_uavs:
                raise RuntimeError(
                    f"Expected {self.n_uavs} target-rate action values, got shape {action.shape}."
                )
            return np.clip(flat, 0.0, 1.0).astype(np.float64)

        flat = np.asarray(action, dtype=np.int64).reshape(-1)
        if flat.size == 0:
            flat = np.zeros(self.n_uavs, dtype=np.int64)
        if flat.size != self.n_uavs:
            raise RuntimeError(
                f"Expected {self.n_uavs} target-rate action bins, got shape {action.shape}."
            )
        if self.target_rate_bins <= 1:
            return np.zeros(self.n_uavs, dtype=np.float64)
        return np.clip(flat, 0, self.target_rate_bins - 1).astype(np.float64) / float(self.target_rate_bins - 1)

    def _required_bitrate_single_qp(self, qp):
        qp_clipped = int(np.clip(qp, self.qp_min, self.qp_max))
        return float(self._tile_br_table[qp_clipped - self.qp_min]) * float(self.n_all_tiles)

    def _required_bitrate_tile_split(self, uav_index, qp_in, qp_out, width_horizon, width_v_north, width_v_south):
        qp_in = int(np.clip(qp_in, self.qp_min, self.qp_max))
        qp_out = int(np.clip(qp_out, self.qp_min, self.qp_max))
        self._update_in_center_from_heading(int(uav_index))
        in_rect = self._current_in_rect(
            int(width_horizon),
            int(width_v_north),
            int(width_v_south),
        )
        n_tiles_in = int(in_rect[1] * in_rect[3])
        n_tiles_out = self.n_all_tiles - n_tiles_in
        br_tile_in_bps = float(self._tile_br_table[qp_in - self.qp_min])
        br_tile_out_bps = float(self._tile_br_table[qp_out - self.qp_min])
        return br_tile_in_bps * float(n_tiles_in) + br_tile_out_bps * float(n_tiles_out)

    def _compute_target_rate_demand_features(self):
        r_safe = np.zeros(self.n_uavs, dtype=np.float64)
        r_next = np.zeros(self.n_uavs, dtype=np.float64)
        use_reference = (self.steps <= 0)

        if self.encoding_mode == "single_qp":
            for uav_idx in range(self.n_uavs):
                stalled_prev = bool(self.prev_stall_flag_obs[uav_idx] > 0.5)
                qp_anchor = self.reference_qp if (use_reference or stalled_prev) else int(self.qp[uav_idx])
                qp_anchor = int(np.clip(qp_anchor, self.qp_min, self.qp_max))
                qp_next = max(self.qp_min, qp_anchor - 1)
                r_safe[uav_idx] = self._required_bitrate_single_qp(qp_anchor)
                r_next[uav_idx] = self._required_bitrate_single_qp(qp_next)
        else:
            for uav_idx in range(self.n_uavs):
                stalled_prev = bool(self.prev_stall_flag_obs[uav_idx] > 0.5)
                if use_reference or stalled_prev:
                    qp_in_anchor = self.reference_qp
                    qp_out_anchor = self.reference_qp
                else:
                    qp_in_anchor = int(self.qp_in[uav_idx])
                    qp_out_anchor = int(self.qp_out[uav_idx])

                qp_in_next = max(self.qp_min, int(qp_in_anchor) - 1)
                qp_out_next = max(self.qp_min, int(qp_out_anchor) - 1)
                width_horizon = int(self.width_horizon[uav_idx])
                width_v_north = int(self.width_vertical_north[uav_idx])
                width_v_south = int(self.width_vertical_south[uav_idx])

                r_safe[uav_idx] = self._required_bitrate_tile_split(
                    uav_idx,
                    qp_in_anchor,
                    qp_out_anchor,
                    width_horizon,
                    width_v_north,
                    width_v_south,
                )
                r_next[uav_idx] = self._required_bitrate_tile_split(
                    uav_idx,
                    qp_in_next,
                    qp_out_next,
                    width_horizon,
                    width_v_north,
                    width_v_south,
                )

        self._allocator_r_safe[:] = r_safe
        self._allocator_r_next[:] = r_next
        return r_safe, r_next

    def _solve_target_rate_share(self, target_rate):
        target_rate = np.maximum(np.asarray(target_rate, dtype=np.float64), 0.0)
        safe_link_pred = np.maximum(self.selected_link_pred.astype(np.float64), float(self.eps))
        tau_req = target_rate / safe_link_pred
        tau_req = np.maximum(tau_req, 0.0)
        tau_req_sum = float(np.sum(tau_req))

        if (not np.isfinite(tau_req_sum)) or tau_req_sum <= float(self.eps):
            return self._equal_share.copy(), tau_req, 0.0
        if tau_req_sum >= 1.0:
            tau = tau_req / tau_req_sum
        else:
            tau = tau_req + (1.0 - tau_req_sum) * self._equal_share
        tau = np.maximum(np.asarray(tau, dtype=np.float64), 0.0)
        tau_sum = float(np.sum(tau))
        if (not np.isfinite(tau_sum)) or tau_sum <= float(self.eps):
            return self._equal_share.copy(), tau_req, tau_req_sum
        return tau / tau_sum, tau_req, tau_req_sum

    def _compute_target_rate_share(self, allocator_action):
        r_safe, r_next = self._compute_target_rate_demand_features()
        unit_action = self._target_rate_unit_from_allocator_action(allocator_action)
        gap = np.maximum(r_next - r_safe, 0.0)
        target_rate = r_safe + unit_action * gap
        share, tau_req, tau_req_sum = self._solve_target_rate_share(target_rate)
        return share, target_rate, tau_req, tau_req_sum, gap

    def _record_allocator_share_stats(self, share):
        share = np.asarray(share, dtype=np.float64)
        if share.size != self.n_uavs:
            return
        share_entropy = float(-np.sum(share * np.log(np.maximum(share, self.eps))))
        share_l1 = float(np.sum(np.abs(share - self._equal_share)))
        top1_share = float(np.max(share))
        equal_top1 = float(self._equal_share[0]) if self._equal_share.size > 0 else 0.0
        top1_multiplier = top1_share / max(equal_top1, float(self.eps))

        self.stats_allocator_share_entropy_sum += share_entropy
        self.stats_allocator_share_l1_sum += share_l1
        self.stats_allocator_top1_share_sum += top1_share
        self.stats_allocator_top1_multiplier_sum += top1_multiplier
        for idx, threshold in enumerate(self._ALLOCATOR_TOP1_EQUAL_MULTIPLIER_THRESHOLDS):
            if top1_multiplier >= float(threshold):
                self.stats_allocator_top1_multiplier_hits[idx] += 1
        for idx, threshold in enumerate(self._ALLOCATOR_L1_THRESHOLDS):
            if share_l1 >= float(threshold):
                self.stats_allocator_l1_hits[idx] += 1
        self.stats_allocator_share_count += 1

    def _record_target_rate_stats(self, target_rate, tau_req_sum, gap):
        self.stats_allocator_target_rate_sum += float(np.mean(np.asarray(target_rate, dtype=np.float64)))
        self.stats_allocator_target_utilization_sum += float(tau_req_sum)
        self.stats_allocator_target_gap_sum += float(np.mean(np.maximum(np.asarray(gap, dtype=np.float64), 0.0)))
        self.stats_allocator_target_count += 1

    def _predict_next_uav_positions(self):
        next_positions = self.uav_positions.copy()
        if self.movement_mode == "sweep":
            next_positions[:, 0] = self.sweep_lane_x
            for uav_idx in range(self.n_uavs):
                step = float(self.uav_speed_mps) if self.sweep_dir_up[uav_idx] else -float(self.uav_speed_mps)
                next_y = float(self.uav_positions[uav_idx, 1]) + step
                if next_y >= self.area_width:
                    next_y = float(self.area_width)
                elif next_y <= 0.0:
                    next_y = 0.0
                next_positions[uav_idx, 1] = next_y
            return next_positions

        next_idx = min(self._hotspot_t_idx + 1, self.hotspot_traj.shape[0] - 1)
        next_positions[:, 0] = self.hotspot_traj[next_idx, :, 0]
        next_positions[:, 1] = self.hotspot_traj[next_idx, :, 1]
        return next_positions

    def _compute_los_probability_matrix(self, uav_positions):
        if not hasattr(self, "_calc_los_prob_vec"):
            self._build_los_vectorizer()
        distance = np.linalg.norm(self.pilot_positions[None, :, :] - uav_positions[:, None, :], axis=-1)
        return np.asarray(
            self._calc_los_prob_vec(uav_positions, self.pilot_positions, distance),
            dtype=np.float64,
        )

    def _compute_link_rate_matrices(self, use_prev: bool):
        p2u_distance = np.maximum(np.asarray(self.p2u_distance.T, dtype=np.float64), float(self.d_min))
        sf_p2u = np.asarray(self.sf_p2u_db_prev if use_prev else self.sf_p2u_db, dtype=np.float64)
        direct_leg_rate = self._capacity_p2u_from_shadowing(p2u_distance, sf_p2u)
        direct_rate = np.diag(direct_leg_rate).astype(np.float64, copy=False)

        relay_rate = np.full((self.n_uavs, self.n_uavs), -np.inf, dtype=np.float64)
        if self.relay_enabled:
            u2u_distance = np.maximum(np.asarray(self.u2u_distance, dtype=np.float64), float(self.d_min))
            sf_u2u = np.asarray(self.sf_u2u_db_prev if use_prev else self.sf_u2u_db, dtype=np.float64)
            relay_leg_rate = self._capacity_u2u_from_shadowing(u2u_distance, sf_u2u)
            relay_rate = (relay_leg_rate * direct_leg_rate.T) / np.maximum(
                relay_leg_rate + direct_leg_rate.T,
                float(self.eps),
            )
            np.fill_diagonal(relay_rate, -np.inf)

        return direct_rate, relay_rate

    def _compute_rate_moments(self, distance, mean_db, std_db, *, p2u: bool):
        sf_samples = float(mean_db) + _GH_SQRT_TWO * float(std_db) * _GH_NODES
        safe_distance = np.asarray(distance, dtype=np.float64)[..., None]
        if p2u:
            rate_samples = self._capacity_p2u_from_shadowing(safe_distance, sf_samples)
        else:
            rate_samples = self._capacity_u2u_from_shadowing(safe_distance, sf_samples)
        mean_rate = _GH_INV_SQRT_PI * np.tensordot(rate_samples, _GH_WEIGHTS, axes=([-1], [0]))
        second_rate = _GH_INV_SQRT_PI * np.tensordot(
            np.square(rate_samples),
            _GH_WEIGHTS,
            axes=([-1], [0]),
        )
        return np.asarray(mean_rate, dtype=np.float64), np.asarray(second_rate, dtype=np.float64)

    def _compute_direct_capacity_std_vector(self, current_nlos_prob):
        p_nlos = np.clip(np.asarray(current_nlos_prob, dtype=np.float64), 0.0, 1.0)
        p_los = 1.0 - p_nlos
        diag_distance = np.asarray(np.diag(self.p2u_distance), dtype=np.float64)

        mean_los, second_los = self._compute_rate_moments(
            diag_distance,
            self.mean_eta_los,
            np.sqrt(self.variance_eta_los),
            p2u=True,
        )
        mean_nlos, second_nlos = self._compute_rate_moments(
            diag_distance,
            self.mean_eta_nlos,
            np.sqrt(self.variance_eta_nlos),
            p2u=True,
        )
        mean_rate = p_los * mean_los + p_nlos * mean_nlos
        second_rate = p_los * second_los + p_nlos * second_nlos
        return np.sqrt(np.maximum(second_rate - np.square(mean_rate), 0.0))

    def _compute_relay_capacity_std_matrix(self, current_nlos_prob):
        relay_std = np.zeros((self.n_uavs, self.n_uavs), dtype=np.float64)
        if not self.relay_enabled:
            return relay_std

        p_nlos = np.clip(np.asarray(current_nlos_prob, dtype=np.float64).T, 0.0, 1.0)
        p_los = 1.0 - p_nlos
        sigma_los = np.sqrt(self.variance_eta_los)
        sigma_nlos = np.sqrt(self.variance_eta_nlos)
        weight_grid = _GH_WEIGHTS[:, None] * _GH_WEIGHTS[None, :]

        rate_u2u = self._capacity_u2u_from_shadowing(
            np.asarray(self.u2u_distance, dtype=np.float64)[..., None],
            float(self.mean_eta_los) + _GH_SQRT_TWO * float(sigma_los) * _GH_NODES,
        )

        def relay_state_stats(mean_db, std_db):
            rate_p2u = self._capacity_p2u_from_shadowing(
                np.asarray(self.p2u_distance, dtype=np.float64)[..., None],
                float(mean_db) + _GH_SQRT_TWO * float(std_db) * _GH_NODES,
            )
            relay_rate = (rate_u2u[..., :, None] * rate_p2u[..., None, :]) / np.maximum(
                rate_u2u[..., :, None] + rate_p2u[..., None, :],
                float(self.eps),
            )
            mean_rate = _GH_INV_PI * np.tensordot(relay_rate, weight_grid, axes=([2, 3], [0, 1]))
            second_rate = _GH_INV_PI * np.tensordot(
                np.square(relay_rate),
                weight_grid,
                axes=([2, 3], [0, 1]),
            )
            return np.asarray(mean_rate, dtype=np.float64), np.asarray(second_rate, dtype=np.float64)

        mean_los, second_los = relay_state_stats(self.mean_eta_los, sigma_los)
        mean_nlos, second_nlos = relay_state_stats(self.mean_eta_nlos, sigma_nlos)
        mean_rate = p_los * mean_los + p_nlos * mean_nlos
        second_rate = p_los * second_los + p_nlos * second_nlos
        relay_std = np.sqrt(np.maximum(second_rate - np.square(mean_rate), 0.0))
        np.fill_diagonal(relay_std, 0.0)
        return relay_std

    def _compute_current_nlos_probability_matrix(self):
        prev_positions = getattr(self, "_last_uav_positions", None)
        if prev_positions is None:
            prev_positions = self.uav_positions
        disp = np.linalg.norm(self.uav_positions - prev_positions, axis=1)
        rho = np.exp(-disp / float(self.los_corr_dist_m))[:, None]
        pi_prev = self._compute_los_probability_matrix(prev_positions)
        pi_cur = self._compute_los_probability_matrix(self.uav_positions)
        pi_bar = 0.5 * (pi_prev + pi_cur)
        p01 = (1.0 - rho) * pi_bar
        p11 = rho + (1.0 - rho) * pi_bar
        prev_los = getattr(self, "los_state_p2u_prev", self.los_state_p2u)
        return np.where(prev_los, 1.0 - p11, 1.0 - p01).astype(np.float64)

    def _capacity_p2u_from_shadowing(self, distance, sf_db):
        safe_distance = np.maximum(np.asarray(distance, dtype=np.float64), float(self.d_min))
        path_loss_db = 20.0 * np.log10(safe_distance) + float(self._c0_db) + np.asarray(sf_db, dtype=np.float64)
        path_gain = np.power(10.0, -path_loss_db / 10.0)
        snr = (float(self.tx_psd_w_per_hz) * path_gain) / float(self.noise_psd_a2g_w_per_hz)
        return float(self.total_bandwidth) * np.log2(1.0 + np.maximum(snr, float(self.eps)))

    def _capacity_u2u_from_shadowing(self, distance, sf_db):
        safe_distance = np.maximum(np.asarray(distance, dtype=np.float64), float(self.d_min))
        path_loss_db = 20.0 * np.log10(safe_distance) + float(self._c0_db) + np.asarray(sf_db, dtype=np.float64)
        path_gain = np.power(10.0, -path_loss_db / 10.0)
        snr = (float(self.tx_psd_w_per_hz) * path_gain) / float(self.noise_psd_a2a_w_per_hz)
        return float(self.total_bandwidth) * np.log2(1.0 + np.maximum(snr, float(self.eps)))

    def _refresh_residual_link_option_features(self):
        self.link_option_is_relay.fill(0.0)
        self.link_option_current_los_flag.fill(0.0)
        self.link_option_next_nlos_prob.fill(0.0)
        self.link_option_pred_std.fill(0.0)
        if not self.use_residual_obs_extension:
            return

        current_nlos_prob = self._compute_current_nlos_probability_matrix()
        # Observable LoS feature uses the previous-step measured state, not the current hidden state.
        prev_los_flag = getattr(self, "los_state_p2u_prev", self.los_state_p2u).astype(np.float64)
        direct_std = self._compute_direct_capacity_std_vector(np.diag(current_nlos_prob))
        relay_std = self._compute_relay_capacity_std_matrix(current_nlos_prob)

        for flow_idx in range(self.n_uavs):
            self.link_option_current_los_flag[flow_idx, 0] = prev_los_flag[flow_idx, flow_idx]
            self.link_option_next_nlos_prob[flow_idx, 0] = current_nlos_prob[flow_idx, flow_idx]
            self.link_option_pred_std[flow_idx, 0] = direct_std[flow_idx]
            for cand_slot, relay_idx in enumerate(self.relay_candidates[flow_idx], start=1):
                if relay_idx == flow_idx or not self.relay_enabled:
                    self.link_option_current_los_flag[flow_idx, cand_slot] = prev_los_flag[flow_idx, flow_idx]
                    self.link_option_next_nlos_prob[flow_idx, cand_slot] = current_nlos_prob[flow_idx, flow_idx]
                    self.link_option_pred_std[flow_idx, cand_slot] = direct_std[flow_idx]
                    continue
                self.link_option_is_relay[flow_idx, cand_slot] = 1.0
                self.link_option_current_los_flag[flow_idx, cand_slot] = prev_los_flag[relay_idx, flow_idx]
                self.link_option_next_nlos_prob[flow_idx, cand_slot] = current_nlos_prob[relay_idx, flow_idx]
                self.link_option_pred_std[flow_idx, cand_slot] = relay_std[flow_idx, relay_idx]

    def _update_selected_reliability_features(self):
        selected_slots = np.clip(self.selected_link_idx, 0, self.n_link_candidates).astype(np.int64)
        uav_idx = np.arange(self.n_uavs, dtype=np.int64)
        self.selected_link_current_los_flag[:] = self.link_option_current_los_flag[uav_idx, selected_slots]
        self.selected_link_next_nlos_prob[:] = self.link_option_next_nlos_prob[uav_idx, selected_slots]
        self.selected_link_pred_std[:] = self.link_option_pred_std[uav_idx, selected_slots]

    def _get_selected_throughput_std(self):
        return np.asarray(self.allocation_share_last, dtype=np.float64) * np.asarray(self.selected_link_pred_std, dtype=np.float64)

    def _get_selected_geometry_features(self):
        direct_p2u = np.zeros(self.n_uavs, dtype=np.float64)
        direct_angle = np.zeros(self.n_uavs, dtype=np.float64)
        relay_flag = self.relay_actions.astype(np.float64).copy()
        relay_p2u = np.zeros(self.n_uavs, dtype=np.float64)
        relay_u2u = np.zeros(self.n_uavs, dtype=np.float64)
        relay_angle = np.zeros(self.n_uavs, dtype=np.float64)

        for uav_idx in range(self.n_uavs):
            if relay_flag[uav_idx] > 0.5:
                relay_uav = int(self.selected_link_partner[uav_idx])
                relay_p2u[uav_idx] = self.p2u_distance[uav_idx, relay_uav] / self.scale_distance
                relay_u2u[uav_idx] = self.u2u_distance[uav_idx, relay_uav] / self.scale_distance
                relay_angle[uav_idx] = self.angles_deg[uav_idx, relay_uav] / self.scale_degree
            else:
                direct_p2u[uav_idx] = self.p2u_distance[uav_idx, uav_idx] / self.scale_distance
                direct_angle[uav_idx] = self.angles_deg[uav_idx, uav_idx] / self.scale_degree

        return (
            direct_p2u,
            direct_angle,
            relay_flag,
            relay_p2u,
            relay_u2u,
            relay_angle,
        )

    def _normalize_link_actions(self, link_actions):
        arr = np.asarray(link_actions)
        if arr.dtype == object and arr.ndim == 1:
            rows = []
            for item in arr.tolist():
                row = np.asarray(item)
                if row.ndim == 0:
                    row = row.reshape(1)
                rows.append(row.reshape(-1))
            arr = np.asarray(rows, dtype=np.int64)
        if arr.ndim == 0:
            arr = arr.reshape(1, 1)
        elif arr.ndim == 1:
            if arr.shape[0] == self.n_agents:
                arr = arr[:self.n_uavs]
            if arr.shape[0] == self.n_uavs:
                arr = arr.reshape(self.n_uavs, 1)
            elif self.n_uavs == 1:
                arr = arr.reshape(1, -1)
            else:
                raise RuntimeError(f"Expected {self.n_uavs} link actions, got shape {arr.shape}.")

        if arr.shape[0] == self.n_agents:
            arr = arr[:self.n_uavs]
        if arr.shape[0] != self.n_uavs:
            raise RuntimeError(f"Expected {self.n_uavs} link actions, got shape {arr.shape}.")

        return np.asarray(arr[:, 0], dtype=np.int64)

    def _normalize_qp_actions(self, qp_actions):
        arr = np.asarray(qp_actions)
        if arr.dtype == object and arr.ndim == 1:
            rows = []
            for item in arr.tolist():
                row = np.asarray(item)
                if row.ndim == 0:
                    row = row.reshape(1)
                rows.append(row.reshape(-1))
            arr = np.asarray(rows, dtype=np.int64)
        if arr.ndim == 1:
            if self.encoding_mode == "single_qp":
                if arr.shape[0] == self.n_qp_agents:
                    arr = arr.reshape(self.n_qp_agents, 1)
                elif self.n_qp_agents == 1:
                    arr = arr.reshape(1, -1)
                else:
                    raise RuntimeError(f"Expected {self.n_qp_agents} QP actions, got shape {arr.shape}.")
            else:
                if self.n_qp_agents == 1:
                    arr = arr.reshape(1, -1)
                else:
                    raise RuntimeError(f"Expected {self.n_qp_agents} QP actions, got shape {arr.shape}.")

        if arr.shape[0] == self.n_agents:
            arr = arr[self.qp_agent_offset:self.qp_agent_offset + self.n_qp_agents]
        if arr.shape[0] != self.n_qp_agents:
            raise RuntimeError(f"Expected {self.n_qp_agents} QP actions, got shape {arr.shape}.")

        return np.asarray(arr, dtype=np.int64)

    def _reset_hierarchical_stage_stats(self):
        self.selected_link_idx.fill(0)
        self.selected_link_partner[:] = np.arange(self.n_uavs, dtype=int)
        self.selected_link_pred.fill(0.0)
        self.selected_link_real.fill(0.0)
        self.stats_link_action_counts.fill(0)
        self.stats_link_greedy_match = 0
        self.alpha_fairness_current = self.alpha_min
        self.stats_alpha_sum = 0.0
        self.stats_alpha_count = 0
        self.stats_allocator_reward = 0.0
        self.stats_allocator_share_entropy_sum = 0.0
        self.stats_allocator_share_l1_sum = 0.0
        self.stats_allocator_top1_share_sum = 0.0
        self.stats_allocator_top1_multiplier_sum = 0.0
        self.stats_allocator_share_count = 0
        self.stats_allocator_top1_multiplier_hits.fill(0)
        self.stats_allocator_l1_hits.fill(0)
        self.stats_allocator_target_rate_sum = 0.0
        self.stats_allocator_target_utilization_sum = 0.0
        self.stats_allocator_target_gap_sum = 0.0
        self.stats_allocator_target_count = 0
        self._set_allocation_share(self._equal_share.copy())
        self.total_transmission_rate_obs.fill(0.0)
        self.total_transmission_rate.fill(0.0)
        self._allocator_r_safe.fill(0.0)
        self._allocator_r_next.fill(0.0)
        self.link_option_is_relay.fill(0.0)
        self.link_option_current_los_flag.fill(0.0)
        self.link_option_next_nlos_prob.fill(0.0)
        self.link_option_pred_std.fill(0.0)
        self.selected_link_current_los_flag.fill(0.0)
        self.selected_link_next_nlos_prob.fill(0.0)
        self.selected_link_pred_std.fill(0.0)
        self._await_link_stage = True
        self._await_alloc_stage = False
        self._await_qp_stage = False

    def _refresh_link_options(self):
        n_uavs = int(self.n_uavs)
        n_candidates = int(self.n_link_candidates)
        self_idx = np.arange(n_uavs, dtype=np.int64)

        direct_pred_rate, relay_pred_rate = self._compute_link_rate_matrices(use_prev=True)
        direct_real_rate, relay_real_rate = self._compute_link_rate_matrices(use_prev=False)

        relay_candidates = np.broadcast_to(self_idx[:, None], (n_uavs, n_candidates)).copy()
        relay_option_pred = np.broadcast_to(direct_pred_rate[:, None], (n_uavs, n_candidates)).astype(np.float64, copy=True)
        relay_option_real = np.broadcast_to(direct_real_rate[:, None], (n_uavs, n_candidates)).astype(np.float64, copy=True)
        best_relay = self_idx.copy()
        relay_mode = np.zeros(n_uavs, dtype=np.int64)
        greedy_link_idx = np.zeros(n_uavs, dtype=np.int64)

        if self.relay_enabled:
            ranked_relays = np.argsort(relay_pred_rate, axis=1)[:, ::-1]
            n_ranked = min(n_candidates, ranked_relays.shape[1])
            if n_ranked > 0:
                top_relays = ranked_relays[:, :n_ranked]
                top_pred = np.take_along_axis(relay_pred_rate, top_relays, axis=1)
                top_real = np.take_along_axis(relay_real_rate, top_relays, axis=1)
                valid_top = np.isfinite(top_pred)
                relay_candidates[:, :n_ranked] = np.where(valid_top, top_relays, self_idx[:, None])
                relay_option_pred[:, :n_ranked] = np.where(valid_top, top_pred, direct_pred_rate[:, None])
                relay_option_real[:, :n_ranked] = np.where(valid_top, top_real, direct_real_rate[:, None])

            best_relay_idx = np.argmax(relay_pred_rate, axis=1)
            best_relay_rate = relay_pred_rate[self_idx, best_relay_idx]
            use_relay = np.isfinite(best_relay_rate) & (best_relay_rate > direct_pred_rate)
            best_relay = np.where(use_relay, best_relay_idx, self_idx)
            relay_mode = use_relay.astype(np.int64)
            greedy_link_idx = relay_mode.copy()

        link_option_pred = np.concatenate([direct_pred_rate[:, None], relay_option_pred], axis=1)
        link_option_real = np.concatenate([direct_real_rate[:, None], relay_option_real], axis=1)

        self.relay_candidates[:] = relay_candidates
        self.link_option_pred[:] = link_option_pred
        self.link_option_real[:] = link_option_real
        self.greedy_link_idx[:] = greedy_link_idx
        self.relay_uav[:] = best_relay
        self.relay_actions[:] = relay_mode
        self.agent_relay_flag[:] = relay_mode == 1
        self.relay_uav_candidate = best_relay.reshape(-1, 1)
        self._refresh_residual_link_option_features()

    def _apply_selected_link_state(self):
        effective_partner = np.arange(self.n_uavs, dtype=int)
        relay_mode = np.zeros(self.n_uavs, dtype=int)
        selected_pred = np.zeros(self.n_uavs, dtype=np.float64)
        selected_real = np.zeros(self.n_uavs, dtype=np.float64)

        for uav_idx in range(self.n_uavs):
            raw_choice = int(np.clip(self.selected_link_idx[uav_idx], 0, self.n_link_candidates))
            selected_pred[uav_idx] = float(self.link_option_pred[uav_idx, raw_choice])
            selected_real[uav_idx] = float(self.link_option_real[uav_idx, raw_choice])
            if raw_choice == 0:
                effective_partner[uav_idx] = uav_idx
                continue

            partner = int(self.relay_candidates[uav_idx, raw_choice - 1])
            if partner != uav_idx:
                effective_partner[uav_idx] = partner
                relay_mode[uav_idx] = 1
            else:
                effective_partner[uav_idx] = uav_idx

        self.selected_link_partner[:] = effective_partner
        self.selected_link_pred[:] = selected_pred
        self.selected_link_real[:] = selected_real
        self.relay_uav[:] = effective_partner
        self.relay_actions[:] = relay_mode
        self.agent_relay_flag[:] = relay_mode == 1
        self.relay_uav_candidate = effective_partner.reshape(-1, 1)
        self._update_selected_reliability_features()

    def _apply_share_to_selected_links(self, share):
        share = np.asarray(share, dtype=np.float64).copy()
        self._set_allocation_share(share)
        self._link_capacity_pred_last = (share * self.selected_link_pred).astype(np.float64)
        self._link_capacity_last = (share * self.selected_link_real).astype(np.float64)
        self.total_transmission_rate_obs = self._link_capacity_pred_last.copy()
        self.total_transmission_rate = self._link_capacity_last.copy()

    def _deterministic_share_from_mode(self):
        if self.share_mode == "alpha_fixed":
            return compute_share_alpha_fair(self.selected_link_pred, self.eps, self.fixed_alpha)
        raise ValueError(f"Unsupported deterministic share_mode for hierarchical env: {self.share_mode}")

    def _get_link_obs_agent(self, agent_number):
        obs = [
            self.p2u_distance[agent_number, agent_number] / self.scale_distance,
            self.angles_deg[agent_number, agent_number] / self.scale_degree,
        ]
        for cand_idx in range(self.n_link_candidates):
            relay_uav = int(self.relay_candidates[agent_number, cand_idx])
            obs.extend([
                self.u2u_distance[agent_number, relay_uav] / self.scale_distance,
                self.p2u_distance[agent_number, relay_uav] / self.scale_distance,
                self.angles_deg[agent_number, relay_uav] / self.scale_degree,
            ])
        obs.extend(
            (self.link_option_pred[agent_number] / self.scale_transmission_rate).astype(np.float32).tolist()
        )
        if self.use_residual_obs_extension:
            obs.extend(self.link_option_current_los_flag[agent_number].astype(np.float32).tolist())
            obs.extend(self.link_option_next_nlos_prob[agent_number].astype(np.float32).tolist())
            obs.extend(
                (self.link_option_pred_std[agent_number] / self.scale_transmission_rate).astype(np.float32).tolist()
            )
        return obs

    def _get_link_obs(self):
        obs_list = [self._get_link_obs_agent(i) for i in range(self.n_uavs)]
        return np.asarray(obs_list, dtype=np.float32)

    def _get_allocator_obs(self):
        components = [
            self.selected_link_pred / self.scale_transmission_rate,
            self.prev_quality_log_obs,
            self.prev_stall_flag_obs,
        ]
        if self.use_residual_obs_extension:
            (
                direct_p2u,
                direct_angle,
                relay_flag,
                relay_p2u,
                relay_u2u,
                relay_angle,
            ) = self._get_selected_geometry_features()
            components.extend(
                [
                    direct_p2u,
                    direct_angle,
                    relay_flag,
                    relay_p2u,
                    relay_u2u,
                    relay_angle,
                    self.selected_link_current_los_flag,
                    self.selected_link_next_nlos_prob,
                    self.selected_link_pred_std / self.scale_transmission_rate,
                ]
            )
        if self.use_target_rate_allocator:
            r_safe, r_next = self._compute_target_rate_demand_features()
            components.extend(
                [
                    r_safe / self.scale_transmission_rate,
                    r_next / self.scale_transmission_rate,
                ]
            )
        return np.concatenate([np.asarray(x, dtype=np.float32).reshape(-1) for x in components], axis=0)

    def _reset_link_stage(self, seed=None):
        self._reset_episode_state(seed=seed)
        self._reset_hierarchical_stage_stats()
        self._refresh_link_options()
        return self._get_link_obs()

    def _apply_greedy_link_stage(self):
        self.selected_link_idx[:] = self.greedy_link_idx
        self._apply_selected_link_state()
        self.stats_link_action_counts += np.bincount(
            self.selected_link_idx,
            minlength=self.n_link_candidates + 1,
        )
        self.stats_link_greedy_match += self.n_uavs

    def reset_link(self, seed=None):
        if not self.use_link_stage:
            if self.use_allocator_stage:
                return self.reset_allocator(seed=seed)
            self._reset_link_stage(seed=seed)
            self._apply_greedy_link_stage()
            share = self._deterministic_share_from_mode()
            self._apply_share_to_selected_links(share)
            self._await_link_stage = False
            self._await_alloc_stage = False
            self._await_qp_stage = True
            return self._get_qp_obs()
        return self._reset_link_stage(seed=seed)

    def step_link(self, link_actions):
        if not self.use_link_stage:
            raise RuntimeError("Link stage is disabled for the current link_selection_mode.")
        if not self._await_link_stage:
            raise RuntimeError("Invalid stage order: call step_qp() before the next step_link().")

        actions = self._normalize_link_actions(link_actions)
        self.selected_link_idx[:] = np.clip(actions, 0, self.n_link_candidates)
        self._apply_selected_link_state()
        self.stats_link_action_counts += np.bincount(
            self.selected_link_idx,
            minlength=self.n_link_candidates + 1,
        )
        self.stats_link_greedy_match += int(np.sum(self.selected_link_idx == self.greedy_link_idx))

        self._await_link_stage = False
        if self.use_allocator_stage:
            self._await_alloc_stage = True
            self._await_qp_stage = False
            return self._get_allocator_obs()

        share = self._deterministic_share_from_mode()
        self._apply_share_to_selected_links(share)
        self._await_alloc_stage = False
        self._await_qp_stage = True
        return super()._get_obs().astype(np.float32)

    def reset_allocator(self, seed=None):
        if not self.use_allocator_stage:
            raise RuntimeError("Allocator stage is disabled for the current time_allocation_mode.")
        link_obs = self._reset_link_stage(seed=seed)
        self._apply_greedy_link_stage()
        self._await_link_stage = False
        self._await_alloc_stage = True
        self._await_qp_stage = False
        _ = link_obs
        return self._get_allocator_obs()

    def step_allocator(self, allocator_action):
        if not self.use_allocator_stage:
            raise RuntimeError("Allocator stage is disabled for the current time_allocation_mode.")
        if not self._await_alloc_stage:
            raise RuntimeError("Invalid stage order: call step_link() before step_allocator().")

        if self.use_residual_allocator:
            if self.use_dirichlet_residual_allocator:
                share = self._share_from_allocator_action(allocator_action)
            else:
                share = self._compute_residual_share(allocator_action)
        elif self.use_target_rate_allocator:
            share, target_rate, _tau_req, tau_req_sum, gap = self._compute_target_rate_share(allocator_action)
            self._record_target_rate_stats(target_rate, tau_req_sum, gap)
        else:
            self.alpha_fairness_current = self._alpha_from_allocator_action(allocator_action)
            self.stats_alpha_sum += float(self.alpha_fairness_current)
            self.stats_alpha_count += 1
            share = compute_share_alpha_fair(self.selected_link_pred, self.eps, self.alpha_fairness_current)

        self._record_allocator_share_stats(share)
        self._apply_share_to_selected_links(share)

        self._await_alloc_stage = False
        self._await_qp_stage = True
        if self.use_residual_obs_extension:
            return self._get_qp_obs()
        return super()._get_obs().astype(np.float32)

    def step_qp(self, qp_actions):
        if not self._await_qp_stage:
            raise RuntimeError("Invalid stage order: complete link/allocator stages before step_qp().")

        qp_actions = self._normalize_qp_actions(qp_actions)
        self._begin_qp_step(transmission_rate=self._link_capacity_last.copy())
        stall_flags_qp = self._apply_qp_actions(qp_actions)
        reward_qp, done_qp, info = self._finalize_qp_step(stall_flags_qp)

        reward_all = np.zeros((self.n_agents, 1), dtype=np.float32)
        if self.use_link_stage:
            reward_all[self.link_agent_ids] = reward_qp
        reward_all[self.qp_agent_ids] = reward_qp

        if self.use_allocator_stage:
            alloc_reward = float(np.mean(reward_qp[:, 0]))
            reward_all[self.alloc_agent_idx, 0] = alloc_reward
            self.stats_allocator_reward += alloc_reward

        self._advance_channel_state()
        self._refresh_link_options()
        if self.use_link_stage:
            next_stage_obs = self._get_link_obs()
            self._await_link_stage = True
            self._await_alloc_stage = False
            self._await_qp_stage = False
        else:
            self._apply_greedy_link_stage()
            self._await_link_stage = False
            if self.use_allocator_stage:
                next_stage_obs = self._get_allocator_obs()
                self._await_alloc_stage = True
                self._await_qp_stage = False
            else:
                share = self._deterministic_share_from_mode()
                self._apply_share_to_selected_links(share)
                next_stage_obs = self._get_qp_obs()
                self._await_alloc_stage = False
                self._await_qp_stage = True

        done_flag = bool(np.all(np.asarray(done_qp, dtype=bool)))
        done_all = np.full((self.n_agents,), done_flag, dtype=bool)
        info["individual_reward"] = reward_all[:, 0].copy()

        return next_stage_obs, reward_all, done_all, info

    def _get_qp_obs_agent(self, agent_number):
        obs = list(super()._get_obs_agent(agent_number))
        if not self.use_residual_obs_extension:
            return obs
        if self.obs_mode != "full":
            obs.append(float(self.relay_actions[agent_number]))
        obs.extend(
            [
                float(self._get_selected_throughput_std()[agent_number] / self.scale_transmission_rate),
                float(self.selected_link_current_los_flag[agent_number]),
                float(self.selected_link_next_nlos_prob[agent_number]),
            ]
        )
        return obs

    def _get_qp_obs(self):
        obs_list = [self._get_qp_obs_agent(i) for i in range(self.n_uavs)]
        return np.asarray(obs_list, dtype=np.float32)

    def _placeholder_full_obs(self, stage_obs):
        full_obs = []
        if self.use_link_stage:
            full_obs.extend(np.asarray(stage_obs[i], dtype=np.float32) for i in range(self.n_uavs))
        if self.use_allocator_stage:
            if self.use_link_stage:
                full_obs.append(np.zeros(self.observation_space[self.alloc_agent_idx].shape, dtype=np.float32))
            else:
                full_obs.append(np.asarray(stage_obs, dtype=np.float32))
        for space in self._qp_observation_space:
            full_obs.append(np.zeros(space.shape, dtype=np.float32))
        return np.array(full_obs, dtype=object)

    def reset(self, seed=None):
        stage_obs = self.reset_link(seed=seed)
        return self._placeholder_full_obs(stage_obs)

    def step(self, actions):
        acts = np.asarray(actions, dtype=object)
        if self.use_link_stage:
            if acts.shape[0] < self.n_uavs:
                raise RuntimeError("Hierarchical step() expects link actions first, and QP actions at the tail.")
            link_actions = acts[:self.n_uavs]
            stage_obs = self.step_link(link_actions)
        else:
            stage_obs = None

        if self.use_allocator_stage:
            alloc_action = acts[self.alloc_agent_idx]
            qp_obs = self.step_allocator(alloc_action)
        else:
            qp_obs = stage_obs

        qp_actions = acts[self.qp_agent_offset:self.qp_agent_offset + self.n_qp_agents]
        next_stage_obs, rewards, dones, info = self.step_qp(qp_actions)
        full_obs = self._placeholder_full_obs(next_stage_obs)
        for offset, obs in enumerate(qp_obs):
            full_obs[self.qp_agent_offset + offset] = np.asarray(obs, dtype=np.float32)
        return full_obs, rewards, dones, info

    def get_stats(self):
        stats = dict(super().get_stats())
        denom = float(max(self.episode_limit * self.n_uavs, 1))
        stats["link_direct_ratio"] = float(self.stats_link_action_counts[0]) / denom
        for cand_idx in range(1, self.n_link_candidates + 1):
            stats[f"link_cand{cand_idx}_ratio"] = float(self.stats_link_action_counts[cand_idx]) / denom
        stats["link_greedy_match_ratio"] = float(self.stats_link_greedy_match) / denom
        if self.use_allocator_stage:
            if not self.use_residual_allocator:
                stats["alpha_current"] = float(self.alpha_fairness_current)
                stats["alpha_mean"] = self.stats_alpha_sum / float(max(self.stats_alpha_count, 1))
            stats["allocator_reward"] = self.stats_allocator_reward / float(max(self.steps, 1))
            stats["allocator_mode"] = float(self._ALLOCATOR_MODE_CODE.get(self.time_allocation_mode, 0.0))
            stats["allocator_action_dist"] = float(
                self._ALLOCATOR_ACTION_DIST_CODE.get(self.allocator_action_dist, 0.0)
            )
            stats["allocator_share_entropy"] = (
                self.stats_allocator_share_entropy_sum / float(max(self.stats_allocator_share_count, 1))
            )
            stats["allocator_l1_from_equal"] = (
                self.stats_allocator_share_l1_sum / float(max(self.stats_allocator_share_count, 1))
            )
            stats["allocator_top1_share"] = (
                self.stats_allocator_top1_share_sum / float(max(self.stats_allocator_share_count, 1))
            )
            stats["allocator_top1_over_equal_mean"] = (
                self.stats_allocator_top1_multiplier_sum / float(max(self.stats_allocator_share_count, 1))
            )
            for idx, threshold in enumerate(self._ALLOCATOR_TOP1_EQUAL_MULTIPLIER_THRESHOLDS):
                label = f"{threshold:.2f}".replace(".", "p")
                stats[f"allocator_top1_ge_{label}x_equal_ratio"] = (
                    float(self.stats_allocator_top1_multiplier_hits[idx]) / float(max(self.stats_allocator_share_count, 1))
                )
            for idx, threshold in enumerate(self._ALLOCATOR_L1_THRESHOLDS):
                label = f"{threshold:.2f}".replace(".", "p")
                stats[f"allocator_l1_ge_{label}_ratio"] = (
                    float(self.stats_allocator_l1_hits[idx]) / float(max(self.stats_allocator_share_count, 1))
                )
            if self.use_target_rate_allocator:
                stats["allocator_target_rate_mean"] = (
                    self.stats_allocator_target_rate_sum / float(max(self.stats_allocator_target_count, 1))
                )
                stats["allocator_target_utilization"] = (
                    self.stats_allocator_target_utilization_sum / float(max(self.stats_allocator_target_count, 1))
                )
                stats["allocator_target_gap_mean"] = (
                    self.stats_allocator_target_gap_sum / float(max(self.stats_allocator_target_count, 1))
                )
        return stats


class UAVStreamLinkHierEnv(_UAVStreamLinkHierBaseEnv):
    def __init__(self, args, **kwargs):
        super().__init__(
            args,
            variant_spec=VariantSpec(
                share_mode="equal",
                relay_enabled=True,
                encoding_mode="tile_split",
                obs_mode="full",
                share_attr="allocation_share_last",
            ),
            **kwargs,
        )


class UAVStreamLinkHierSingleQPEnv(_UAVStreamLinkHierBaseEnv):
    def __init__(self, args, **kwargs):
        super().__init__(
            args,
            variant_spec=VariantSpec(
                share_mode="equal",
                relay_enabled=True,
                encoding_mode="single_qp",
                obs_mode="full",
                share_attr="allocation_share_last",
            ),
            **kwargs,
        )
