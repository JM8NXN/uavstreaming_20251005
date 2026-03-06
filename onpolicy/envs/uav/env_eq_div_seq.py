import math
import numpy as np
from gym import spaces

from onpolicy.envs.uav.env_eq_div import UAVStreamEqualDivisionEnv


class UAVStreamEqualDivisionSeqEnv(UAVStreamEqualDivisionEnv):
    """
    Two-stage environment for strict per-slot ordering:
      1) allocator picks alpha
      2) QP agents pick actions using throughput after stage-1 allocation
    """

    def __init__(self, args, **kwargs):
        super().__init__(args, **kwargs)

        self.n_allocator_agents = 1
        self.n_agents = self.n_uavs + self.n_allocator_agents
        self.alloc_agent_idx = self.n_uavs

        self.alpha_min = float(getattr(args, "alpha_min", 1.0))
        self.alpha_max = float(getattr(args, "alpha_max", 10.0))
        if self.alpha_max < self.alpha_min:
            self.alpha_max = self.alpha_min
        self.alpha_bins = int(getattr(args, "alpha_bins", 10))
        self.alpha_bins = max(self.alpha_bins, 2)

        self.alpha_fairness_current = self.alpha_min
        self.stats_alpha_sum = 0.0
        self.stats_alpha_count = 0
        self.stats_allocator_reward = 0.0

        self._await_qp_stage = False
        self._qp_obs_after_step = None

        # Heterogeneous spaces: QP agents keep existing obs/action; allocator has dedicated ones.
        qp_obs_dim = int(self.observation_space[0].shape[0])
        self.alloc_obs_dim = qp_obs_dim * self.n_uavs
        alloc_obs_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.alloc_obs_dim,),
            dtype=np.float32,
        )
        alloc_action_space = spaces.MultiDiscrete([self.alpha_bins])

        self.observation_space = list(self.observation_space) + [alloc_obs_space]
        self.share_observation_space = list(self.share_observation_space) + [alloc_obs_space]
        self.action_space = list(self.action_space) + [alloc_action_space]

    def _alpha_from_allocator_action(self, allocator_action) -> float:
        a = np.asarray(allocator_action).reshape(-1)
        idx = int(np.clip(a[0], 0, self.alpha_bins - 1))
        ratio = idx / float(self.alpha_bins - 1)
        return float(self.alpha_min + ratio * (self.alpha_max - self.alpha_min))

    def _alpha_fair_tdma_share(self, per_link_capacity: np.ndarray, alpha: float) -> np.ndarray:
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

    def allocate_tdma_alpha_with_relay(self, alpha: float):
        u = int(self.n_uavs)
        b_eff = float(self.total_bandwidth)

        best_relay = np.arange(u, dtype=int)
        relay_mode = np.zeros(u, dtype=int)
        c_dec = np.zeros(u, dtype=np.float64)

        for j in range(u):
            snr_dir = self._snr_p2u(i_uav=j, j_pilot=j, use_prev=True)
            c_best = b_eff * math.log2(1.0 + snr_dir)
            i_best = j

            if self.relay_enabled:
                for i in range(u):
                    if i == j:
                        continue
                    snr_u2u = self._snr_u2u(i_tx=j, j_rx=i, use_prev=True)
                    snr_p2u = self._snr_p2u(i_uav=i, j_pilot=j, use_prev=True)

                    r1 = b_eff * math.log2(1.0 + snr_u2u)
                    r2 = b_eff * math.log2(1.0 + snr_p2u)
                    c_relay = (r1 * r2) / max(r1 + r2, self.eps)

                    if c_relay > c_best:
                        c_best = c_relay
                        i_best = i

            best_relay[j] = i_best
            relay_mode[j] = 0 if (i_best == j) else 1
            c_dec[j] = c_best

        if not self.relay_enabled:
            relay_mode[:] = 0
            best_relay[:] = np.arange(u, dtype=int)

        tau = self._alpha_fair_tdma_share(c_dec, alpha=float(alpha))
        self._link_capacity_pred_last = (tau * c_dec).astype(np.float64)

        c_real = np.zeros(u, dtype=np.float64)
        for j in range(u):
            i_best = int(best_relay[j])
            if i_best == j:
                snr_dir = self._snr_p2u(i_uav=j, j_pilot=j, use_prev=False)
                c_real[j] = b_eff * math.log2(1.0 + snr_dir)
            else:
                snr_u2u = self._snr_u2u(i_tx=j, j_rx=i_best, use_prev=False)
                snr_p2u = self._snr_p2u(i_uav=i_best, j_pilot=j, use_prev=False)
                r1 = b_eff * math.log2(1.0 + snr_u2u)
                r2 = b_eff * math.log2(1.0 + snr_p2u)
                c_real[j] = (r1 * r2) / max(r1 + r2, self.eps)

        achieved_r = (tau * c_real).astype(np.float64)

        self.agent_relay_flag[:] = relay_mode == 1
        self.relay_uav[:] = best_relay
        self.relay_actions[:] = relay_mode
        self.relay_uav_candidate = best_relay.reshape(-1, 1)

        self._link_capacity_last = achieved_r
        self._set_allocation_share(tau)
        return tau, achieved_r, True, best_relay, relay_mode

    def _get_allocator_obs(self):
        # Allocator observes the complete set of QP-agent observations.
        # Shape: (n_uavs, qp_obs_dim) -> flatten to (n_uavs * qp_obs_dim,)
        qp_obs = super()._get_obs().astype(np.float32)
        return qp_obs.reshape(-1)

    def _compose_full_obs(self, qp_obs, alloc_obs):
        obs = [np.asarray(qp_obs[i], dtype=np.float32) for i in range(self.n_uavs)]
        obs.append(np.asarray(alloc_obs, dtype=np.float32))
        return np.array(obs, dtype=object)

    def _normalize_qp_actions(self, qp_actions):
        arr = np.asarray(qp_actions)

        if arr.ndim == 1 and arr.shape[0] == self.n_uavs and isinstance(arr[0], (list, np.ndarray)):
            arr = np.asarray([np.asarray(x).reshape(-1) for x in arr], dtype=np.int64)

        if arr.ndim == 1:
            if self.n_uavs != 1:
                raise RuntimeError("QP actions must provide one action vector per UAV.")
            arr = arr.reshape(1, -1)

        if arr.shape[0] == self.n_agents:
            arr = arr[:self.n_uavs]

        if arr.shape[0] != self.n_uavs:
            raise RuntimeError(f"Expected {self.n_uavs} QP actions, got shape {arr.shape}.")

        return arr

    def reset_allocator(self):
        super().reset()
        self.alpha_fairness_current = self.alpha_min
        self.stats_alpha_sum = 0.0
        self.stats_alpha_count = 0
        self.stats_allocator_reward = 0.0
        self._await_qp_stage = False
        self._qp_obs_after_step = None
        return self._get_allocator_obs()

    def step_allocator(self, allocator_action):
        if self._await_qp_stage:
            raise RuntimeError("Invalid stage order: call step_qp() before next step_allocator().")

        self.alpha_fairness_current = self._alpha_from_allocator_action(allocator_action)
        self.stats_alpha_sum += float(self.alpha_fairness_current)
        self.stats_alpha_count += 1

        self.allocate_tdma_alpha_with_relay(alpha=self.alpha_fairness_current)
        self.total_transmission_rate = self._link_capacity_last.copy()
        self.total_transmission_rate_obs = self._link_capacity_pred_last.copy()

        self._await_qp_stage = True
        return super()._get_obs().astype(np.float32)

    def step_qp(self, qp_actions):
        if not self._await_qp_stage:
            raise RuntimeError("Invalid stage order: call step_allocator() before step_qp().")

        qp_actions = self._normalize_qp_actions(qp_actions)
        qp_obs_next, reward_qp, done_qp, info = super().step(qp_actions)
        self._qp_obs_after_step = np.asarray(qp_obs_next, dtype=np.float32)

        reward_qp = np.asarray(reward_qp, dtype=np.float32).reshape(self.n_uavs, 1)
        alloc_reward = float(np.mean(reward_qp[:, 0]))
        self.stats_allocator_reward += alloc_reward

        reward_all = np.zeros((self.n_agents, 1), dtype=np.float32)
        reward_all[:self.n_uavs] = reward_qp
        reward_all[self.alloc_agent_idx, 0] = alloc_reward

        done_flag = bool(np.all(np.asarray(done_qp, dtype=bool)))
        done_all = np.full((self.n_agents,), done_flag, dtype=bool)

        stats = dict(info.get("stats", {}))
        stats["alpha_current"] = float(self.alpha_fairness_current)
        stats["alpha_mean"] = self.stats_alpha_sum / float(max(self.stats_alpha_count, 1))
        stats["allocator_reward"] = self.stats_allocator_reward / float(max(self.steps, 1))
        info["stats"] = stats
        if "stall_flags_qp" in info:
            info["stall_flags_qp"] = np.asarray(info["stall_flags_qp"], dtype=np.float32)
        if "stall_rate_qp" in info:
            info["stall_rate_qp"] = float(info["stall_rate_qp"])
        info["individual_reward"] = reward_all[:, 0].copy()

        self._await_qp_stage = False
        next_alloc_obs = self._get_allocator_obs()
        return next_alloc_obs, reward_all, done_all, info

    # Compatibility API: allows old single-step callers to execute allocator->QP in one call.
    def reset(self):
        super().reset()
        self.alpha_fairness_current = self.alpha_min
        self._await_qp_stage = False
        self._qp_obs_after_step = super()._get_obs().astype(np.float32)
        return self._compose_full_obs(self._qp_obs_after_step, self._get_allocator_obs())

    def step(self, actions):
        acts = np.asarray(actions, dtype=object)
        if acts.shape[0] < self.n_uavs:
            raise RuntimeError("step() expects QP actions (and optionally allocator action at last index).")

        if acts.shape[0] > self.n_uavs:
            alloc_action = acts[self.alloc_agent_idx]
            qp_actions = acts[:self.n_uavs]
        else:
            alloc_action = np.array([0], dtype=np.int64)
            qp_actions = acts

        self.step_allocator(alloc_action)
        alloc_obs_next, reward_all, done_all, info = self.step_qp(qp_actions)
        qp_obs_next = self._qp_obs_after_step if self._qp_obs_after_step is not None else super()._get_obs()
        return self._compose_full_obs(qp_obs_next, alloc_obs_next), reward_all, done_all, info


# Backward-compatible alias
UAVStreamEqualDivisionRBSeqEnv = UAVStreamEqualDivisionSeqEnv
