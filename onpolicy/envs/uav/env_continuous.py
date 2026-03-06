import numpy as np
from gym import spaces

from onpolicy.envs.uav.core import UAVStreamCoreEnv, VariantSpec


class UAVStreamContEnv(UAVStreamCoreEnv):
    """Continuous-action wrapper over the core UAV tile-split environment."""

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

        cont_action_space = spaces.Box(low=0.0, high=1.0, shape=(5,), dtype=np.float32)
        self.action_space = [cont_action_space for _ in range(self.n_uavs)]

    @staticmethod
    def _map_unit_to_index(values, n_bins):
        v = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
        n = int(max(1, n_bins))
        return np.minimum((v * n).astype(np.int64), n - 1)

    def _to_discrete_actions(self, actions):
        arr = np.asarray(actions, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(self.n_uavs, -1)
        if arr.shape != (self.n_uavs, 5):
            raise RuntimeError(
                f"Continuous actions must be shaped (n_uavs, 5), got {arr.shape}, n_uavs={self.n_uavs}."
            )

        mapped = np.zeros((self.n_uavs, 5), dtype=np.int64)
        mapped[:, 0] = self._map_unit_to_index(arr[:, 0], self.n_qp_in_actions)
        mapped[:, 1] = self._map_unit_to_index(arr[:, 1], self.n_qp_out_actions)
        mapped[:, 2] = self._map_unit_to_index(arr[:, 2], self.n_width_horizon)
        mapped[:, 3] = self._map_unit_to_index(arr[:, 3], self.n_width_vertical_north)
        mapped[:, 4] = self._map_unit_to_index(arr[:, 4], self.n_width_vertical_south)
        return mapped

    def step(self, actions):
        return super().step(self._to_discrete_actions(actions))
