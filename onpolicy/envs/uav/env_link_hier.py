import numpy as np
from gym import spaces

from onpolicy.envs.uav.core import UAVStreamCoreEnv, VariantSpec
from onpolicy.envs.uav.core.scheduler import (
    compute_link_option_summary,
    compute_share_equal,
    compute_share_maxmin,
)


class _UAVStreamLinkHierBaseEnv(UAVStreamCoreEnv):
    """Three-stage env: link selection -> optional allocator -> QP."""

    def __init__(self, args, variant_spec: VariantSpec, **kwargs):
        super().__init__(args, variant_spec=variant_spec, **kwargs)

        self.n_link_agents = self.n_uavs
        self.use_allocator_stage = getattr(args, "time_allocation_mode", None) == "alpha_fairness"
        self.n_allocator_agents = 1 if self.use_allocator_stage else 0
        self.n_qp_agents = self.n_uavs
        self.alloc_agent_idx = self.n_uavs if self.use_allocator_stage else None
        self.qp_agent_offset = self.n_uavs + self.n_allocator_agents
        self.n_agents = self.n_uavs + self.n_allocator_agents + self.n_qp_agents

        self.link_agent_ids = list(range(self.n_uavs))
        self.qp_agent_ids = list(range(self.qp_agent_offset, self.qp_agent_offset + self.n_uavs))

        self._qp_observation_space = list(self.observation_space)
        self._qp_share_observation_space = list(self.share_observation_space)
        self._qp_action_space = list(self.action_space)
        self._qp_obs_dim = int(self._qp_observation_space[0].shape[0])

        self.link_obs_dim = 8
        link_obs_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.link_obs_dim,),
            dtype=np.float32,
        )
        link_action_space = spaces.Discrete(3)

        self.alpha_min = float(getattr(args, "alpha_min", 1.0))
        self.alpha_max = float(getattr(args, "alpha_max", 10.0))
        if self.alpha_max < self.alpha_min:
            self.alpha_max = self.alpha_min
        self.alpha_bins = max(2, int(getattr(args, "alpha_bins", 21)))
        self.alpha_fairness_current = self.alpha_min
        self.stats_alpha_sum = 0.0
        self.stats_alpha_count = 0
        self.stats_allocator_reward = 0.0

        alloc_obs_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.n_uavs,),
            dtype=np.float32,
        )
        alloc_action_space = spaces.MultiDiscrete([self.alpha_bins])

        self.observation_space = [link_obs_space for _ in range(self.n_uavs)]
        self.share_observation_space = [link_obs_space for _ in range(self.n_uavs)]
        self.action_space = [link_action_space for _ in range(self.n_uavs)]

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
        self.stats_link_action_counts = np.zeros(3, dtype=np.int64)
        self.stats_link_greedy_match = 0

        self._await_link_stage = False
        self._await_alloc_stage = False
        self._await_qp_stage = False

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

    def _alpha_fair_share(self, per_link_capacity: np.ndarray, alpha: float) -> np.ndarray:
        u = int(self.n_uavs)
        if u <= 0:
            return np.zeros(0, dtype=np.float64)

        a = max(float(alpha), self.alpha_min)
        if abs(a - 1.0) < 1e-8:
            return np.full(u, 1.0 / float(u), dtype=np.float64)

        c = np.maximum(np.asarray(per_link_capacity, dtype=np.float64), self.eps)
        exponent = (1.0 - a) / a
        w = np.power(c, exponent)
        s = float(np.sum(w))
        if (not np.isfinite(s)) or s <= self.eps:
            return np.full(u, 1.0 / float(u), dtype=np.float64)
        return (w / s).astype(np.float64)

    def _normalize_link_actions(self, link_actions):
        arr = np.asarray(link_actions)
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
        self._await_link_stage = True
        self._await_alloc_stage = False
        self._await_qp_stage = False

    def _refresh_link_options(self):
        (
            relay_candidates,
            link_option_pred,
            link_option_real,
            best_relay,
            relay_mode,
            _best_pred,
            _best_real,
            greedy_link_idx,
        ) = compute_link_option_summary(
            n_uavs=int(self.n_uavs),
            total_bandwidth=float(self.total_bandwidth),
            eps=float(self.eps),
            snr_p2u=self._snr_p2u,
            snr_u2u=self._snr_u2u,
            relay_enabled=self.relay_enabled,
            topk=self.n_link_candidates,
        )

        self.relay_candidates[:] = relay_candidates
        self.link_option_pred[:] = link_option_pred
        self.link_option_real[:] = link_option_real
        self.greedy_link_idx[:] = greedy_link_idx
        self.relay_uav[:] = best_relay
        self.relay_actions[:] = relay_mode
        self.agent_relay_flag[:] = relay_mode == 1
        self.relay_uav_candidate = best_relay.reshape(-1, 1)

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

    def _apply_share_to_selected_links(self, share):
        share = np.asarray(share, dtype=np.float64).copy()
        self._set_allocation_share(share)
        self._link_capacity_pred_last = (share * self.selected_link_pred).astype(np.float64)
        self._link_capacity_last = (share * self.selected_link_real).astype(np.float64)
        self.total_transmission_rate_obs = self._link_capacity_pred_last.copy()
        self.total_transmission_rate = self._link_capacity_last.copy()

    def _deterministic_share_from_mode(self):
        if self.share_mode == "equal":
            return compute_share_equal(self.n_uavs)
        if self.share_mode == "maxmin":
            return compute_share_maxmin(self.selected_link_pred, self.eps)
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
        return obs

    def _get_link_obs(self):
        obs_list = [self._get_link_obs_agent(i) for i in range(self.n_uavs)]
        return np.asarray(obs_list, dtype=np.float32)

    def _get_allocator_obs(self):
        return (self.selected_link_pred / self.scale_transmission_rate).astype(np.float32)

    def reset_link(self):
        self._reset_episode_state()
        self._reset_hierarchical_stage_stats()
        self._refresh_link_options()
        return self._get_link_obs()

    def step_link(self, link_actions):
        if not self._await_link_stage:
            raise RuntimeError("Invalid stage order: call step_qp() before the next step_link().")

        actions = self._normalize_link_actions(link_actions)
        self.selected_link_idx[:] = np.clip(actions, 0, self.n_link_candidates)
        self._apply_selected_link_state()
        self.stats_link_action_counts += np.bincount(self.selected_link_idx, minlength=3)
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

    def reset_allocator(self):
        if not self.use_allocator_stage:
            raise RuntimeError("Allocator stage is disabled when time_allocation_mode is not alpha_fairness.")
        link_obs = self.reset_link()
        self.selected_link_idx[:] = self.greedy_link_idx
        self._apply_selected_link_state()
        self._await_link_stage = False
        self._await_alloc_stage = True
        self._await_qp_stage = False
        _ = link_obs
        return self._get_allocator_obs()

    def step_allocator(self, allocator_action):
        if not self.use_allocator_stage:
            raise RuntimeError("Allocator stage is disabled when time_allocation_mode is not alpha_fairness.")
        if not self._await_alloc_stage:
            raise RuntimeError("Invalid stage order: call step_link() before step_allocator().")

        self.alpha_fairness_current = self._alpha_from_allocator_action(allocator_action)
        self.stats_alpha_sum += float(self.alpha_fairness_current)
        self.stats_alpha_count += 1

        share = self._alpha_fair_share(self.selected_link_pred, alpha=self.alpha_fairness_current)
        self._apply_share_to_selected_links(share)

        self._await_alloc_stage = False
        self._await_qp_stage = True
        return super()._get_obs().astype(np.float32)

    def step_qp(self, qp_actions):
        if not self._await_qp_stage:
            raise RuntimeError("Invalid stage order: complete link/allocator stages before step_qp().")

        qp_actions = self._normalize_qp_actions(qp_actions)
        self._begin_qp_step(transmission_rate=self._link_capacity_last.copy())
        stall_flags_qp = self._apply_qp_actions(qp_actions)
        reward_qp, done_qp, info = self._finalize_qp_step(stall_flags_qp)

        reward_all = np.zeros((self.n_agents, 1), dtype=np.float32)
        reward_all[self.link_agent_ids] = reward_qp
        reward_all[self.qp_agent_ids] = reward_qp

        if self.use_allocator_stage:
            alloc_reward = float(np.mean(reward_qp[:, 0]))
            reward_all[self.alloc_agent_idx, 0] = alloc_reward
            self.stats_allocator_reward += alloc_reward

        self._advance_channel_state()
        self._refresh_link_options()
        next_link_obs = self._get_link_obs()

        done_flag = bool(np.all(np.asarray(done_qp, dtype=bool)))
        done_all = np.full((self.n_agents,), done_flag, dtype=bool)
        info["individual_reward"] = reward_all[:, 0].copy()

        self._await_link_stage = True
        self._await_alloc_stage = False
        self._await_qp_stage = False

        return next_link_obs, reward_all, done_all, info

    def _placeholder_full_obs(self, link_obs):
        full_obs = [np.asarray(link_obs[i], dtype=np.float32) for i in range(self.n_uavs)]
        if self.use_allocator_stage:
            full_obs.append(np.zeros((self.n_uavs,), dtype=np.float32))
        for space in self._qp_observation_space:
            full_obs.append(np.zeros(space.shape, dtype=np.float32))
        return np.array(full_obs, dtype=object)

    def reset(self):
        link_obs = self.reset_link()
        return self._placeholder_full_obs(link_obs)

    def step(self, actions):
        acts = np.asarray(actions, dtype=object)
        if acts.shape[0] < self.n_uavs:
            raise RuntimeError("Hierarchical step() expects link actions first, and QP actions at the tail.")

        link_actions = acts[:self.n_uavs]
        stage_obs = self.step_link(link_actions)
        if self.use_allocator_stage:
            alloc_action = acts[self.alloc_agent_idx]
            _ = stage_obs
            qp_obs = self.step_allocator(alloc_action)
        else:
            qp_obs = stage_obs

        qp_actions = acts[self.qp_agent_offset:self.qp_agent_offset + self.n_qp_agents]
        next_link_obs, rewards, dones, info = self.step_qp(qp_actions)
        full_obs = self._placeholder_full_obs(next_link_obs)
        for offset, obs in enumerate(qp_obs):
            full_obs[self.qp_agent_offset + offset] = np.asarray(obs, dtype=np.float32)
        return full_obs, rewards, dones, info

    def get_stats(self):
        stats = dict(super().get_stats())
        denom = float(max(self.episode_limit * self.n_uavs, 1))
        stats["link_direct_ratio"] = float(self.stats_link_action_counts[0]) / denom
        stats["link_cand1_ratio"] = float(self.stats_link_action_counts[1]) / denom
        stats["link_cand2_ratio"] = float(self.stats_link_action_counts[2]) / denom
        stats["link_greedy_match_ratio"] = float(self.stats_link_greedy_match) / denom
        if self.use_allocator_stage:
            stats["alpha_current"] = float(self.alpha_fairness_current)
            stats["alpha_mean"] = self.stats_alpha_sum / float(max(self.stats_alpha_count, 1))
            stats["allocator_reward"] = self.stats_allocator_reward / float(max(self.steps, 1))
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
