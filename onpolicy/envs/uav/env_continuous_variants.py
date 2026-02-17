import numpy as np
from gym import spaces

from onpolicy.envs.uav.env_eq_div import UAVStreamEqualDivisionEnv
from onpolicy.envs.uav.env_eq_div_qp import UAVStreamEqualDivisionQPEnv
from onpolicy.envs.uav.env_maxmin import UAVStreamEnv
from onpolicy.envs.uav.env_maxmin_qp import UAVStreamMaxminQPEnv
from onpolicy.envs.uav.env_nonrelay import UAVStreamNonRelayEnv
from onpolicy.envs.uav.env_nonrelay_qp import UAVStreamNonRelayQPEnv
from onpolicy.envs.uav.env_nontilesplit import UAVStreamNonTileSplitEnv


class _ContinuousActionMixin:
    """Map unit-range continuous actions to existing discrete bins."""

    @staticmethod
    def _map_unit_to_index(values, n_bins):
        v = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
        n = int(max(1, n_bins))
        return np.minimum((v * n).astype(np.int64), n - 1)

    def _get_action_bins(self):
        if getattr(self, "encoding_mode", None) == "single_qp":
            return [int(self.n_qp_actions)]
        return [
            int(self.n_qp_in_actions),
            int(self.n_qp_out_actions),
            int(self.n_width_horizon),
            int(self.n_width_vertical_north),
            int(self.n_width_vertical_south),
        ]

    def _set_continuous_action_space(self):
        self._cont_action_bins = self._get_action_bins()
        self._cont_action_dim = len(self._cont_action_bins)
        cont_action_space = spaces.Box(low=0.0, high=1.0, shape=(self._cont_action_dim,), dtype=np.float32)
        self.action_space = [cont_action_space for _ in range(self.n_uavs)]

    def _to_discrete_actions(self, actions):
        arr = np.asarray(actions, dtype=np.float32)

        if arr.ndim == 1:
            if self.n_uavs == 1:
                arr = arr.reshape(1, -1)
            elif arr.size == self.n_uavs * self._cont_action_dim:
                arr = arr.reshape(self.n_uavs, self._cont_action_dim)
            else:
                raise RuntimeError(
                    f"Continuous actions must be shaped (n_uavs, {self._cont_action_dim}), "
                    f"got {arr.shape}, n_uavs={self.n_uavs}."
                )

        if arr.shape != (self.n_uavs, self._cont_action_dim):
            raise RuntimeError(
                f"Continuous actions must be shaped (n_uavs, {self._cont_action_dim}), "
                f"got {arr.shape}, n_uavs={self.n_uavs}."
            )

        mapped = np.zeros((self.n_uavs, self._cont_action_dim), dtype=np.int64)
        for i, bins in enumerate(self._cont_action_bins):
            mapped[:, i] = self._map_unit_to_index(arr[:, i], bins)
        return mapped

    def step(self, actions):
        return super().step(self._to_discrete_actions(actions))


class UAVStreamMaxminContEnv(_ContinuousActionMixin, UAVStreamEnv):
    def __init__(self, args, **kwargs):
        super().__init__(args, **kwargs)
        self._set_continuous_action_space()


class UAVStreamMaxminQPContEnv(_ContinuousActionMixin, UAVStreamMaxminQPEnv):
    def __init__(self, args, **kwargs):
        super().__init__(args, **kwargs)
        self._set_continuous_action_space()


class UAVStreamEqualDivisionContEnv(_ContinuousActionMixin, UAVStreamEqualDivisionEnv):
    def __init__(self, args, **kwargs):
        super().__init__(args, **kwargs)
        self._set_continuous_action_space()


class UAVStreamEqualDivisionQPContEnv(_ContinuousActionMixin, UAVStreamEqualDivisionQPEnv):
    def __init__(self, args, **kwargs):
        super().__init__(args, **kwargs)
        self._set_continuous_action_space()


class UAVStreamNonRelayContEnv(_ContinuousActionMixin, UAVStreamNonRelayEnv):
    def __init__(self, args, **kwargs):
        super().__init__(args, **kwargs)
        self._set_continuous_action_space()


class UAVStreamNonRelayQPContEnv(_ContinuousActionMixin, UAVStreamNonRelayQPEnv):
    def __init__(self, args, **kwargs):
        super().__init__(args, **kwargs)
        self._set_continuous_action_space()


class UAVStreamNonTileSplitContEnv(_ContinuousActionMixin, UAVStreamNonTileSplitEnv):
    def __init__(self, args, **kwargs):
        super().__init__(args, **kwargs)
        self._set_continuous_action_space()
