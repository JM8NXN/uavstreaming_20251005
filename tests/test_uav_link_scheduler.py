import sys
import types

import numpy as np


class _Flags:
    def __call__(self, argv):
        return argv


if "absl" not in sys.modules:
    flags_module = types.ModuleType("absl.flags")
    flags_module.FLAGS = _Flags()
    absl_module = types.ModuleType("absl")
    absl_module.flags = flags_module
    sys.modules["absl"] = absl_module
    sys.modules["absl.flags"] = flags_module

from onpolicy.envs.uav.core.scheduler import compute_link_option_summary


def test_compute_link_option_summary_orders_top2_candidates():
    direct_snr = np.array([3.0, 3.0, 3.0, 3.0], dtype=np.float64)
    relay_u2u = np.array(
        [
            [0.0, 100.0, 50.0, 10.0],
            [80.0, 0.0, 40.0, 20.0],
            [60.0, 30.0, 0.0, 10.0],
            [70.0, 20.0, 15.0, 0.0],
        ],
        dtype=np.float64,
    )
    relay_p2u = np.array(
        [
            [0.0, 100.0, 50.0, 10.0],
            [80.0, 0.0, 40.0, 20.0],
            [60.0, 30.0, 0.0, 10.0],
            [70.0, 20.0, 15.0, 0.0],
        ],
        dtype=np.float64,
    )

    def snr_p2u(i_uav, j_pilot, use_prev):
        if i_uav == j_pilot:
            return float(direct_snr[j_pilot])
        return float(relay_p2u[j_pilot, i_uav])

    def snr_u2u(i_tx, j_rx, use_prev):
        return float(relay_u2u[i_tx, j_rx])

    relay_candidates, link_option_pred, link_option_real, best_relay, relay_mode, best_pred, best_real, greedy_idx = (
        compute_link_option_summary(
            n_uavs=4,
            total_bandwidth=1.0,
            eps=1e-12,
            snr_p2u=snr_p2u,
            snr_u2u=snr_u2u,
            relay_enabled=True,
            topk=2,
        )
    )

    assert relay_candidates.shape == (4, 2)
    assert link_option_pred.shape == (4, 3)
    assert link_option_real.shape == (4, 3)
    assert relay_candidates[0].tolist() == [1, 2]
    assert np.isclose(link_option_pred[0, 0], np.log2(1.0 + direct_snr[0]))
    assert link_option_pred[0, 1] > link_option_pred[0, 2] > link_option_pred[0, 0]
    assert best_relay[0] == 1
    assert relay_mode[0] == 1
    assert greedy_idx[0] == 1
    assert np.allclose(best_pred, best_real)


def test_compute_link_option_summary_pads_when_not_enough_relays():
    def snr_p2u(i_uav, j_pilot, use_prev):
        return 5.0

    def snr_u2u(i_tx, j_rx, use_prev):
        return 10.0

    relay_candidates, link_option_pred, link_option_real, best_relay, relay_mode, best_pred, best_real, greedy_idx = (
        compute_link_option_summary(
            n_uavs=1,
            total_bandwidth=1.0,
            eps=1e-12,
            snr_p2u=snr_p2u,
            snr_u2u=snr_u2u,
            relay_enabled=True,
            topk=2,
        )
    )

    assert relay_candidates.tolist() == [[0, 0]]
    assert np.allclose(link_option_pred[0], link_option_pred[0, 0])
    assert np.allclose(link_option_real[0], link_option_real[0, 0])
    assert best_relay.tolist() == [0]
    assert relay_mode.tolist() == [0]
    assert greedy_idx.tolist() == [0]
    assert np.allclose(best_pred, best_real)
