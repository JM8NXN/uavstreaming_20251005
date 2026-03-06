import numpy as np
from gym import spaces

from onpolicy.envs.uav.env_eq_div_seq import UAVStreamEqualDivisionSeqEnv


class UAVStreamEqualDivisionSeqContEnv(UAVStreamEqualDivisionSeqEnv):
    """Continuous-action variant for the two-stage sequential env."""

    def __init__(self, args, **kwargs):
        super().__init__(args, **kwargs)

        self.alpha_min = float(getattr(args, "alpha_min", 1.0))
        self.alpha_max = float(getattr(args, "alpha_max", 10.0))
        if self.alpha_max < self.alpha_min:
            self.alpha_max = self.alpha_min

        if getattr(self, "encoding_mode", None) == "single_qp":
            self._qp_action_bins = (int(self.n_qp_actions),)
        else:
            self._qp_action_bins = (
                int(self.n_qp_in_actions),
                int(self.n_qp_out_actions),
                int(self.n_width_horizon),
                int(self.n_width_vertical_north),
                int(self.n_width_vertical_south),
            )
        self._qp_action_dim = len(self._qp_action_bins)

        qp_action_space = spaces.Box(low=0.0, high=1.0, shape=(self._qp_action_dim,), dtype=np.float32)
        alloc_action_space = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
        self.action_space = [qp_action_space for _ in range(self.n_uavs)] + [alloc_action_space]

    @staticmethod
    def _map_unit_to_index(values, n_bins):
        v = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
        n = int(max(1, n_bins))
        return np.minimum((v * n).astype(np.int64), n - 1)

    def _alpha_from_allocator_action(self, allocator_action) -> float:
        a = np.asarray(allocator_action, dtype=np.float32).reshape(-1)
        u = float(np.clip(a[0], 0.0, 1.0)) if a.size > 0 else 0.0
        return float(self.alpha_min + u * (self.alpha_max - self.alpha_min))

    def _normalize_qp_actions(self, qp_actions):
        arr = np.asarray(qp_actions, dtype=np.float32)

        if arr.ndim == 1:
            if self.n_uavs == 1:
                arr = arr.reshape(1, -1)
            elif arr.size == self.n_uavs * self._qp_action_dim:
                arr = arr.reshape(self.n_uavs, self._qp_action_dim)
            else:
                raise RuntimeError(
                    f"QP actions must be shaped (n_uavs, {self._qp_action_dim}), got {arr.shape}."
                )

        if arr.shape[0] == self.n_agents:
            arr = arr[:self.n_uavs]

        if arr.shape != (self.n_uavs, self._qp_action_dim):
            raise RuntimeError(
                f"QP actions must be shaped (n_uavs, {self._qp_action_dim}), got {arr.shape}."
            )

        mapped = np.zeros((self.n_uavs, self._qp_action_dim), dtype=np.int64)
        for i, bins in enumerate(self._qp_action_bins):
            mapped[:, i] = self._map_unit_to_index(arr[:, i], bins)
        return mapped


UAVStreamEqualDivisionRBSeqContEnv = UAVStreamEqualDivisionSeqContEnv
