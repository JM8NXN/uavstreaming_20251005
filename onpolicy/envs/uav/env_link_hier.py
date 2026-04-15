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
_HIER_LINK_SELECTION_MODES = frozenset(("rl_topk", "rl_top2", "rl_all", "rl_all_crossattn", "rl_all_temporal", "rl_all_featureattn", "rl_all_global"))
_ALL_LINK_SCORING_MODES = frozenset(("rl_all", "rl_all_crossattn", "rl_all_temporal", "rl_all_featureattn", "rl_all_global"))


class _UAVStreamLinkHierBaseEnv(UAVStreamCoreEnv):
    """Three-stage env: link selection -> optional allocator -> QP."""

    _ALLOCATOR_STAGE_MODES = frozenset(
        (
            "alpha_fairness",
            "residual_continuous",
            "dirichlet",
        )
    )
    _RESIDUAL_MODES = frozenset(("residual_continuous",))
    _DIRICHLET_MODES = frozenset(("dirichlet",))
    _ALLOCATOR_MODE_CODE = {
        None: 0.0,
        "alpha_fairness": 1.0,
        "residual_continuous": 2.0,
        "dirichlet": 3.0,
    }
    _ALLOCATOR_TOP1_EQUAL_MULTIPLIER_THRESHOLDS = (1.25, 1.50, 2.00, 2.50)
    _ALLOCATOR_L1_THRESHOLDS = (0.10, 0.20, 0.30)

    @staticmethod
    def _build_dirichlet_lattice_codebook(n_uavs, lattice_order, prior):
        n_uavs = int(n_uavs)
        lattice_order = max(1, int(lattice_order))
        prior = max(0.0, float(prior))
        compositions = []
        current = np.zeros(n_uavs, dtype=np.int64)

        def recurse(index, remaining):
            if index == n_uavs - 1:
                current[index] = remaining
                compositions.append(current.copy())
                return
            for value in range(remaining + 1):
                current[index] = value
                recurse(index + 1, remaining - value)

        recurse(0, lattice_order)
        alpha = np.asarray(compositions, dtype=np.float64) + prior
        alpha_sum = np.sum(alpha, axis=1, keepdims=True)
        share = alpha / np.maximum(alpha_sum, np.finfo(np.float64).eps)

        equal_share = np.full((1, n_uavs), 1.0 / float(max(n_uavs, 1)), dtype=np.float64)
        if share.shape[0] == 0:
            return equal_share

        distance = np.sum(np.abs(share - equal_share), axis=1)
        equal_idx = int(np.argmin(distance))
        if equal_idx != 0:
            share[[0, equal_idx]] = share[[equal_idx, 0]]
        return share.astype(np.float32)

    def __init__(self, args, variant_spec: VariantSpec, **kwargs):
        super().__init__(args, variant_spec=variant_spec, **kwargs)
        _require_namespace_attrs(
            args,
            (
                "alpha_min",
                "alpha_max",
                "alpha_bins",
                "residual_mix",
                "allocator_softmax_temp",
            ),
            owner=self.__class__.__name__,
        )

        link_selection_mode = getattr(args, "link_selection_mode", "greedy_best")
        self.use_link_stage = link_selection_mode in _HIER_LINK_SELECTION_MODES
        self.use_all_link_scoring = link_selection_mode in _ALL_LINK_SCORING_MODES
        self.use_temporal_link_history = link_selection_mode == "rl_all_temporal"
        self.use_global_link_context = link_selection_mode == "rl_all_global"
        self.link_temporal_history_len = max(1, int(getattr(args, "link_temporal_history_len", 4)))
        self.n_link_agents = self.n_uavs if self.use_link_stage else 0
        self.time_allocation_mode = args.time_allocation_mode
        self.use_allocator_stage = self.time_allocation_mode in self._ALLOCATOR_STAGE_MODES
        self.use_residual_allocator = self.time_allocation_mode in self._RESIDUAL_MODES
        self.use_dirichlet_allocator = self.time_allocation_mode in self._DIRICHLET_MODES
        self.use_rainbow_dirichlet_codebook = bool(
            self.use_dirichlet_allocator and getattr(args, "algorithm_name", "") == "rainbow"
        )
        requested_statistical_reliability_obs = bool(
            getattr(args, "use_statistical_reliability_obs", False)
        )
        self.use_statistical_reliability_obs = (
            self.use_residual_allocator or requested_statistical_reliability_obs
        )
        self.use_reliability_std_obs = False
        self.use_selected_geometry_obs = self.use_residual_allocator or self.use_dirichlet_allocator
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
        if self.use_statistical_reliability_obs:
            reliability_qp_dim = 2 if not self.use_reliability_std_obs else 3
            self._qp_obs_dim += reliability_qp_dim if self.obs_mode == "full" else (reliability_qp_dim + 1)
            self._qp_observation_space = [self._make_box_obs_space(self._qp_obs_dim) for _ in range(self.n_qp_agents)]
            self._qp_share_observation_space = [self._make_box_obs_space(self._qp_obs_dim) for _ in range(self.n_qp_agents)]

        self.link_feature_dim = 5
        if self.use_statistical_reliability_obs:
            self.link_feature_dim += 2
            if self.use_reliability_std_obs:
                self.link_feature_dim += 1
        self.n_link_options = self.n_uavs if self.use_all_link_scoring else (self.n_link_candidates + 1)
        if self.use_all_link_scoring:
            self.link_obs_dim = self.n_link_options * self.link_feature_dim
            if self.use_global_link_context:
                self.link_obs_dim = self.n_uavs * self.link_obs_dim + self.n_uavs
        else:
            if self.use_statistical_reliability_obs:
                extra_per_option = 2 + (1 if self.use_reliability_std_obs else 0)
                self.link_obs_dim = (3 + extra_per_option) + (4 + extra_per_option) * self.n_link_candidates
            else:
                self.link_obs_dim = 3 + 4 * self.n_link_candidates
        self.link_obs_single_step_dim = int(self.link_obs_dim)
        if self.use_temporal_link_history:
            self.link_obs_dim = self.link_obs_single_step_dim * self.link_temporal_history_len
        link_obs_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.link_obs_dim,),
            dtype=np.float32,
        )
        link_share_obs_space = self._make_box_obs_space(self.n_uavs * self.link_obs_dim)
        link_action_space = spaces.Discrete(self.n_link_options)

        self.alpha_min = float(args.alpha_min)
        self.alpha_max = float(args.alpha_max)
        if self.alpha_max < self.alpha_min:
            self.alpha_max = self.alpha_min
        self.alpha_bins = max(2, int(args.alpha_bins))
        self.alpha_fairness_current = self.alpha_min
        self.residual_mix = float(np.clip(args.residual_mix, 0.0, 1.0))
        self.allocator_softmax_temp = max(float(args.allocator_softmax_temp), self.eps)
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

        if self.use_statistical_reliability_obs:
            alloc_obs_dim = (11 if not self.use_reliability_std_obs else 12) * self.n_uavs
        elif self.use_selected_geometry_obs:
            alloc_obs_dim = 9 * self.n_uavs
        else:
            alloc_obs_dim = 3 * self.n_uavs

        alloc_obs_space = self._make_box_obs_space(alloc_obs_dim)
        if self.use_residual_allocator or self.use_dirichlet_allocator:
            if self.use_rainbow_dirichlet_codebook:
                self.dirichlet_action_codebook = self._build_dirichlet_lattice_codebook(
                    self.n_uavs,
                    getattr(args, "rainbow_dirichlet_lattice_order", 3),
                    getattr(args, "rainbow_dirichlet_prior", 0.05),
                )
                alloc_action_space = spaces.Discrete(int(self.dirichlet_action_codebook.shape[0]))
            else:
                self.dirichlet_action_codebook = None
                alloc_action_space = spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(self.n_uavs,),
                    dtype=np.float32,
                )
        else:
            self.dirichlet_action_codebook = None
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
        self.link_option_pred = np.zeros((self.n_uavs, self.n_link_options), dtype=np.float64)
        self.link_option_real = np.zeros((self.n_uavs, self.n_link_options), dtype=np.float64)
        self.stats_link_action_counts = np.zeros(self.n_link_options, dtype=np.int64)
        self.stats_link_greedy_match = 0
        self.stats_link_direct_count = 0
        self.link_option_is_relay = np.zeros((self.n_uavs, self.n_link_options), dtype=np.float64)
        self.link_option_current_los_flag = np.zeros((self.n_uavs, self.n_link_options), dtype=np.float64)
        self.link_option_pred_nlos_prob = np.zeros((self.n_uavs, self.n_link_options), dtype=np.float64)
        self.link_option_pred_std = np.zeros((self.n_uavs, self.n_link_options), dtype=np.float64)
        self.selected_link_current_los_flag = np.zeros(self.n_uavs, dtype=np.float64)
        self.selected_link_pred_nlos_prob = np.zeros(self.n_uavs, dtype=np.float64)
        self.selected_link_pred_std = np.zeros(self.n_uavs, dtype=np.float64)
        self._uav_indices = np.arange(self.n_uavs, dtype=np.int64)
        self._all_link_direct_indicator = (
            np.eye(self.n_link_options, dtype=np.float64) if self.use_all_link_scoring else None
        )
        self._global_link_query_identity = (
            np.eye(self.n_uavs, dtype=np.float32) if self.use_global_link_context else None
        )
        self.link_obs_history = None
        if self.use_temporal_link_history:
            self.link_obs_history = np.zeros(
                (self.n_uavs, self.link_temporal_history_len, self.link_obs_single_step_dim),
                dtype=np.float32,
            )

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

    def _alpha_from_allocator_action(self, allocator_action) -> float:
        a = np.asarray(allocator_action).reshape(-1)
        idx = int(np.clip(a[0], 0, self.alpha_bins - 1))
        ratio = idx / float(self.alpha_bins - 1)
        return float(self.alpha_min + ratio * (self.alpha_max - self.alpha_min))

    def _residual_logits_from_allocator_action(self, allocator_action):
        action = np.asarray(allocator_action)
        flat = np.asarray(action, dtype=np.float32).reshape(-1)
        if flat.size == 0:
            flat = np.zeros(self.n_uavs, dtype=np.float32)
        if flat.size != self.n_uavs:
            raise RuntimeError(
                f"Expected {self.n_uavs} residual action values, got shape {action.shape}."
            )
        return (2.0 * np.clip(flat, 0.0, 1.0) - 1.0).astype(np.float64)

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
        if self.dirichlet_action_codebook is not None:
            idx_arr = np.asarray(allocator_action, dtype=np.int64).reshape(-1)
            if idx_arr.size == 0:
                return self._equal_share.copy()
            idx = int(np.clip(idx_arr[0], 0, self.dirichlet_action_codebook.shape[0] - 1))
            return np.asarray(self.dirichlet_action_codebook[idx], dtype=np.float64).copy()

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
        self.link_option_pred_nlos_prob.fill(0.0)
        self.link_option_pred_std.fill(0.0)
        if not self.use_statistical_reliability_obs:
            return

        current_nlos_prob = self._compute_current_nlos_probability_matrix()
        # Observable LoS feature uses the previous-step measured state, not the current hidden state.
        prev_los_flag = getattr(self, "los_state_p2u_prev", self.los_state_p2u).astype(np.float64)
        if self.use_all_link_scoring:
            if self.relay_enabled:
                np.copyto(self.link_option_current_los_flag, prev_los_flag.T)
                np.copyto(self.link_option_pred_nlos_prob, current_nlos_prob.T)
                self.link_option_is_relay.fill(1.0)
                self.link_option_is_relay[self._uav_indices, self._uav_indices] = 0.0
            else:
                self.link_option_current_los_flag[:] = np.diag(prev_los_flag)[:, None]
                self.link_option_pred_nlos_prob[:] = np.diag(current_nlos_prob)[:, None]

            if self.use_reliability_std_obs:
                direct_std = self._compute_direct_capacity_std_vector(np.diag(current_nlos_prob))
                relay_std = self._compute_relay_capacity_std_matrix(current_nlos_prob)
                np.copyto(self.link_option_pred_std, relay_std)
                self.link_option_pred_std[self._uav_indices, self._uav_indices] = direct_std
            return

        direct_std = (
            self._compute_direct_capacity_std_vector(np.diag(current_nlos_prob))
            if self.use_reliability_std_obs
            else None
        )
        relay_std = (
            self._compute_relay_capacity_std_matrix(current_nlos_prob)
            if self.use_reliability_std_obs
            else None
        )

        for flow_idx in range(self.n_uavs):
            self.link_option_current_los_flag[flow_idx, 0] = prev_los_flag[flow_idx, flow_idx]
            self.link_option_pred_nlos_prob[flow_idx, 0] = current_nlos_prob[flow_idx, flow_idx]
            if self.use_reliability_std_obs:
                self.link_option_pred_std[flow_idx, 0] = direct_std[flow_idx]
            for cand_slot, relay_idx in enumerate(self.relay_candidates[flow_idx], start=1):
                if relay_idx == flow_idx or not self.relay_enabled:
                    self.link_option_current_los_flag[flow_idx, cand_slot] = prev_los_flag[flow_idx, flow_idx]
                    self.link_option_pred_nlos_prob[flow_idx, cand_slot] = current_nlos_prob[flow_idx, flow_idx]
                    if self.use_reliability_std_obs:
                        self.link_option_pred_std[flow_idx, cand_slot] = direct_std[flow_idx]
                    continue
                self.link_option_is_relay[flow_idx, cand_slot] = 1.0
                self.link_option_current_los_flag[flow_idx, cand_slot] = prev_los_flag[relay_idx, flow_idx]
                self.link_option_pred_nlos_prob[flow_idx, cand_slot] = current_nlos_prob[relay_idx, flow_idx]
                if self.use_reliability_std_obs:
                    self.link_option_pred_std[flow_idx, cand_slot] = relay_std[flow_idx, relay_idx]

    def _update_selected_reliability_features(self):
        selected_slots = np.clip(self.selected_link_idx, 0, self.n_link_options - 1).astype(np.int64)
        uav_idx = self._uav_indices
        self.selected_link_current_los_flag[:] = self.link_option_current_los_flag[uav_idx, selected_slots]
        self.selected_link_pred_nlos_prob[:] = self.link_option_pred_nlos_prob[uav_idx, selected_slots]
        self.selected_link_pred_std[:] = self.link_option_pred_std[uav_idx, selected_slots]

    def _get_selected_throughput_std(self):
        return np.asarray(self.allocation_share_last, dtype=np.float64) * np.asarray(self.selected_link_pred_std, dtype=np.float64)

    def _get_selected_geometry_features(self):
        uav_idx = self._uav_indices
        relay_partner = np.asarray(self.selected_link_partner, dtype=np.int64)
        relay_flag = np.asarray(self.relay_actions, dtype=np.float64)
        relay_active = relay_flag > 0.5

        direct_p2u = np.zeros(self.n_uavs, dtype=np.float64)
        direct_angle = np.zeros(self.n_uavs, dtype=np.float64)
        direct_p2u[~relay_active] = (
            np.asarray(self.p2u_distance[uav_idx, uav_idx], dtype=np.float64)[~relay_active] / self.scale_distance
        )
        direct_angle[~relay_active] = (
            np.asarray(self.angles_deg[uav_idx, uav_idx], dtype=np.float64)[~relay_active] / self.scale_degree
        )

        relay_p2u = np.zeros(self.n_uavs, dtype=np.float64)
        relay_u2u = np.zeros(self.n_uavs, dtype=np.float64)
        relay_angle = np.zeros(self.n_uavs, dtype=np.float64)
        relay_p2u[relay_active] = (
            np.asarray(self.p2u_distance[uav_idx, relay_partner], dtype=np.float64)[relay_active] / self.scale_distance
        )
        relay_u2u[relay_active] = (
            np.asarray(self.u2u_distance[uav_idx, relay_partner], dtype=np.float64)[relay_active] / self.scale_distance
        )
        relay_angle[relay_active] = (
            np.asarray(self.angles_deg[uav_idx, relay_partner], dtype=np.float64)[relay_active] / self.scale_degree
        )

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
        self.selected_link_partner[:] = self._uav_indices
        self.selected_link_pred.fill(0.0)
        self.selected_link_real.fill(0.0)
        self.stats_link_action_counts.fill(0)
        self.stats_link_greedy_match = 0
        self.stats_link_direct_count = 0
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
        self._set_allocation_share(self._equal_share.copy())
        self.total_transmission_rate_obs.fill(0.0)
        self.total_transmission_rate.fill(0.0)
        self.link_option_is_relay.fill(0.0)
        self.link_option_current_los_flag.fill(0.0)
        self.link_option_pred_nlos_prob.fill(0.0)
        self.link_option_pred_std.fill(0.0)
        self.selected_link_current_los_flag.fill(0.0)
        self.selected_link_pred_nlos_prob.fill(0.0)
        self.selected_link_pred_std.fill(0.0)
        self._await_link_stage = True
        self._await_alloc_stage = False
        self._await_qp_stage = False

    def _refresh_link_options(self):
        if self.use_all_link_scoring:
            return self._refresh_all_link_options()

        n_uavs = int(self.n_uavs)
        n_candidates = int(self.n_link_candidates)
        self_idx = self._uav_indices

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

    def _refresh_all_link_options(self):
        self_idx = self._uav_indices

        direct_pred_rate, relay_pred_rate = self._compute_link_rate_matrices(use_prev=True)
        direct_real_rate, relay_real_rate = self._compute_link_rate_matrices(use_prev=False)

        np.copyto(self.link_option_pred, relay_pred_rate)
        np.copyto(self.link_option_real, relay_real_rate)
        self.link_option_pred[self_idx, self_idx] = direct_pred_rate
        self.link_option_real[self_idx, self_idx] = direct_real_rate

        self.greedy_link_idx[:] = self_idx
        self.relay_actions.fill(0)
        self.relay_uav[:] = self_idx

        if self.relay_enabled:
            best_relay_idx = np.argmax(relay_pred_rate, axis=1)
            best_relay_rate = relay_pred_rate[self_idx, best_relay_idx]
            use_relay = np.isfinite(best_relay_rate) & (best_relay_rate > direct_pred_rate)
            self.relay_uav[:] = np.where(use_relay, best_relay_idx, self_idx)
            self.relay_actions[:] = use_relay.astype(np.int64)
            self.greedy_link_idx[:] = self.relay_uav

        self.agent_relay_flag[:] = self.relay_actions == 1
        self.relay_uav_candidate = self.relay_uav.reshape(-1, 1)
        self._refresh_residual_link_option_features()

    def _apply_selected_link_state(self):
        uav_idx = self._uav_indices
        selected_slots = np.clip(self.selected_link_idx, 0, self.n_link_options - 1).astype(np.int64, copy=False)
        selected_pred = self.link_option_pred[uav_idx, selected_slots]
        selected_real = self.link_option_real[uav_idx, selected_slots]

        if self.use_all_link_scoring:
            if self.relay_enabled:
                relay_mode = (selected_slots != uav_idx).astype(np.int64)
                effective_partner = np.where(relay_mode == 1, selected_slots, uav_idx)
            else:
                relay_mode = np.zeros(self.n_uavs, dtype=np.int64)
                effective_partner = uav_idx.copy()
        else:
            candidate_slots = np.clip(selected_slots - 1, 0, self.n_link_candidates - 1)
            candidate_partner = self.relay_candidates[uav_idx, candidate_slots]
            use_relay = (selected_slots > 0) & (candidate_partner != uav_idx)
            relay_mode = use_relay.astype(np.int64)
            effective_partner = np.where(use_relay, candidate_partner, uav_idx)

        self.selected_link_partner[:] = effective_partner
        self.selected_link_pred[:] = selected_pred
        self.selected_link_real[:] = selected_real
        self.relay_uav[:] = effective_partner
        self.relay_actions[:] = relay_mode
        self.agent_relay_flag[:] = relay_mode == 1
        self.relay_uav_candidate = effective_partner.reshape(-1, 1)
        self._update_selected_reliability_features()

    def _apply_share_to_selected_links(self, share):
        share = np.asarray(share, dtype=np.float64)
        self._set_allocation_share(share)
        np.multiply(share, self.selected_link_pred, out=self._link_capacity_pred_last)
        np.multiply(share, self.selected_link_real, out=self._link_capacity_last)
        self.total_transmission_rate_obs[:] = self._link_capacity_pred_last
        self.total_transmission_rate[:] = self._link_capacity_last

    def _deterministic_share_from_mode(self):
        if self.share_mode == "alpha_fixed":
            return compute_share_alpha_fair(self.selected_link_pred, self.eps, self.fixed_alpha)
        raise ValueError(f"Unsupported deterministic share_mode for hierarchical env: {self.share_mode}")

    def _get_link_obs_agent(self, agent_number):
        return self._get_link_obs()[agent_number]

    def _initialize_link_obs_history(self, current_link_obs):
        if not self.use_temporal_link_history:
            return
        current_link_obs = np.asarray(current_link_obs, dtype=np.float32)
        if current_link_obs.shape != (self.n_uavs, self.link_obs_single_step_dim):
            raise RuntimeError(
                f"Expected current link obs shape {(self.n_uavs, self.link_obs_single_step_dim)}, "
                f"got {current_link_obs.shape}."
            )
        self.link_obs_history[:] = current_link_obs[:, None, :]

    def _push_link_obs_history(self, current_link_obs):
        if not self.use_temporal_link_history:
            return
        current_link_obs = np.asarray(current_link_obs, dtype=np.float32)
        if current_link_obs.shape != (self.n_uavs, self.link_obs_single_step_dim):
            raise RuntimeError(
                f"Expected current link obs shape {(self.n_uavs, self.link_obs_single_step_dim)}, "
                f"got {current_link_obs.shape}."
            )
        self.link_obs_history[:, :-1, :] = self.link_obs_history[:, 1:, :]
        self.link_obs_history[:, -1, :] = current_link_obs

    def _format_link_obs_for_policy(self, current_link_obs):
        current_link_obs = np.asarray(current_link_obs, dtype=np.float32)
        if not self.use_temporal_link_history:
            return current_link_obs
        if self.link_obs_history is None:
            raise RuntimeError("Temporal link history is not initialized.")
        return self.link_obs_history.reshape(self.n_uavs, -1).astype(np.float32, copy=False)

    def _get_link_obs_current(self):
        p2u = np.asarray(self.p2u_distance, dtype=np.float64) / self.scale_distance
        angles = np.asarray(self.angles_deg, dtype=np.float64) / self.scale_degree
        link_option_pred = np.asarray(self.link_option_pred, dtype=np.float64) / self.scale_transmission_rate

        if self.use_all_link_scoring:
            feature_tensor = self._get_all_link_feature_tensor(
                p2u=p2u,
                angles=angles,
                link_option_pred=link_option_pred,
            )
            if self.use_global_link_context:
                global_tokens = feature_tensor.reshape(1, -1).astype(np.float32, copy=False)
                global_tokens = np.broadcast_to(global_tokens, (self.n_uavs, global_tokens.shape[1]))
                return np.concatenate(
                    [global_tokens, self._global_link_query_identity],
                    axis=1,
                ).astype(np.float32, copy=False)
            return feature_tensor.reshape(self.n_uavs, -1).astype(np.float32, copy=False)

        relay_idx = np.asarray(self.relay_candidates, dtype=np.int64)
        rows = self._uav_indices[:, None]
        direct_obs = np.stack([np.diag(p2u), np.diag(angles)], axis=1)
        relay_geometry = np.stack(
            [
                np.asarray(self.u2u_distance, dtype=np.float64)[rows, relay_idx] / self.scale_distance,
                p2u[rows, relay_idx],
                angles[rows, relay_idx],
            ],
            axis=-1,
        ).reshape(self.n_uavs, -1)

        components = [direct_obs, relay_geometry, link_option_pred]
        if self.use_statistical_reliability_obs:
            components.extend(
                [
                    self.link_option_current_los_flag,
                    self.link_option_pred_nlos_prob,
                ]
            )
            if self.use_reliability_std_obs:
                components.append(
                    self.link_option_pred_std / self.scale_transmission_rate
                )
        return np.concatenate(components, axis=1).astype(np.float32, copy=False)

    def _get_all_link_feature_tensor(self, p2u, angles, link_option_pred):
        if self.relay_enabled:
            u2u = np.asarray(self.u2u_distance, dtype=np.float64) / self.scale_distance
            p2u_features = p2u
            angle_features = angles
        else:
            u2u = np.zeros_like(p2u, dtype=np.float64)
            direct_p2u = np.diag(p2u)
            direct_angle = np.diag(angles)
            p2u_features = np.broadcast_to(direct_p2u[:, None], (self.n_uavs, self.n_link_options))
            angle_features = np.broadcast_to(direct_angle[:, None], (self.n_uavs, self.n_link_options))

        u2u = np.asarray(u2u, dtype=np.float64).copy()
        u2u[self._uav_indices, self._uav_indices] = 0.0
        feature_planes = [
            self._all_link_direct_indicator,
            u2u,
            p2u_features,
            angle_features,
            link_option_pred,
        ]
        if self.use_statistical_reliability_obs:
            feature_planes.extend(
                [
                    self.link_option_current_los_flag,
                    self.link_option_pred_nlos_prob,
                ]
            )
            if self.use_reliability_std_obs:
                feature_planes.append(
                    self.link_option_pred_std / self.scale_transmission_rate
                )
        return np.stack(feature_planes, axis=-1)

    def _get_link_obs(self):
        return self._format_link_obs_for_policy(self._get_link_obs_current())

    def _get_allocator_obs(self):
        components = [
            np.stack(
                [
                    self.selected_link_pred / self.scale_transmission_rate,
                    self.prev_quality_log_obs,
                    self.prev_stall_flag_obs,
                ],
                axis=1,
            )
        ]
        if self.use_selected_geometry_obs:
            components.append(
                np.stack(
                    self._get_selected_geometry_features(),
                    axis=1,
                )
            )
        if self.use_statistical_reliability_obs:
            reliability_components = [
                self.selected_link_current_los_flag,
                self.selected_link_pred_nlos_prob,
            ]
            if self.use_reliability_std_obs:
                reliability_components.insert(
                    0,
                    self.selected_link_pred_std / self.scale_transmission_rate,
                )
            components.append(
                np.stack(
                    reliability_components,
                    axis=1,
                )
            )
        return np.concatenate(components, axis=1).astype(np.float32, copy=False).reshape(-1)

    def _reset_link_stage(self, seed=None):
        self._reset_episode_state(seed=seed)
        self._reset_hierarchical_stage_stats()
        self._refresh_link_options()
        current_link_obs = self._get_link_obs_current()
        if self.use_temporal_link_history:
            self._initialize_link_obs_history(current_link_obs)
            return self._format_link_obs_for_policy(current_link_obs)
        return current_link_obs

    def _apply_greedy_link_stage(self):
        self.selected_link_idx[:] = self.greedy_link_idx
        self._apply_selected_link_state()
        self.stats_link_action_counts += np.bincount(
            self.selected_link_idx,
            minlength=self.n_link_options,
        )
        self.stats_link_direct_count += int(np.sum(self.selected_link_partner == self._uav_indices))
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
        self.selected_link_idx[:] = np.clip(actions, 0, self.n_link_options - 1)
        self._apply_selected_link_state()
        self.stats_link_action_counts += np.bincount(
            self.selected_link_idx,
            minlength=self.n_link_options,
        )
        self.stats_link_direct_count += int(np.sum(self.selected_link_partner == self._uav_indices))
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
            share = self._compute_residual_share(allocator_action)
        elif self.use_dirichlet_allocator:
            share = self._share_from_allocator_action(allocator_action)
        else:
            self.alpha_fairness_current = self._alpha_from_allocator_action(allocator_action)
            self.stats_alpha_sum += float(self.alpha_fairness_current)
            self.stats_alpha_count += 1
            share = compute_share_alpha_fair(self.selected_link_pred, self.eps, self.alpha_fairness_current)

        self._record_allocator_share_stats(share)
        self._apply_share_to_selected_links(share)

        self._await_alloc_stage = False
        self._await_qp_stage = True
        if self.use_statistical_reliability_obs:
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
            if self.use_temporal_link_history:
                next_link_obs = self._get_link_obs_current()
                self._push_link_obs_history(next_link_obs)
                next_stage_obs = self._format_link_obs_for_policy(next_link_obs)
            else:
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
        if not self.use_statistical_reliability_obs:
            return obs
        if self.obs_mode != "full":
            obs.append(float(self.relay_actions[agent_number]))
        obs.extend(
            [
                float(self.selected_link_current_los_flag[agent_number]),
                float(self.selected_link_pred_nlos_prob[agent_number]),
            ]
        )
        if self.use_reliability_std_obs:
            obs.insert(
                len(obs) - 2,
                float(self._get_selected_throughput_std()[agent_number] / self.scale_transmission_rate),
            )
        return obs

    def _get_qp_obs(self):
        base_obs = super()._get_obs()
        if not self.use_statistical_reliability_obs:
            return base_obs

        components = [base_obs]
        if self.obs_mode != "full":
            components.append(
                np.asarray(self.relay_actions, dtype=np.float32).reshape(self.n_uavs, 1)
            )

        reliability_components = []
        if self.use_reliability_std_obs:
            reliability_components.append(
                np.asarray(
                    self._get_selected_throughput_std() / self.scale_transmission_rate,
                    dtype=np.float32,
                )
            )
        reliability_components.extend(
            [
                np.asarray(self.selected_link_current_los_flag, dtype=np.float32),
                np.asarray(self.selected_link_pred_nlos_prob, dtype=np.float32),
            ]
        )
        components.append(np.stack(reliability_components, axis=1))
        return np.concatenate(components, axis=1).astype(np.float32, copy=False)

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
        if self.use_all_link_scoring:
            stats["link_direct_ratio"] = float(self.stats_link_direct_count) / denom
            for partner_idx in range(self.n_link_options):
                stats[f"link_partner{partner_idx}_ratio"] = float(self.stats_link_action_counts[partner_idx]) / denom
        else:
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
