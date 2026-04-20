import sys
import types

import numpy as np
import pytest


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

from onpolicy.envs.uav.core.scheduler import (
    apply_schedule,
    compute_link_option_summary,
    compute_share_alpha_fair,
)


def test_compute_link_option_summary_orders_relay_candidates():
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
        )
    )

    assert relay_candidates.shape == (4, 3)
    assert link_option_pred.shape == (4, 4)
    assert link_option_real.shape == (4, 4)
    assert relay_candidates[0].tolist() == [1, 2, 3]
    assert np.isclose(link_option_pred[0, 0], np.log2(1.0 + direct_snr[0]))
    assert link_option_pred[0, 1] > link_option_pred[0, 2] > link_option_pred[0, 3]
    assert link_option_pred[0, 1] > link_option_pred[0, 0]
    assert best_relay[0] == 1
    assert relay_mode[0] == 1
    assert greedy_idx[0] == 1
    assert np.allclose(best_pred, best_real)


def test_compute_link_option_summary_returns_rates_from_spectral_efficiency():
    total_bandwidth = 7.5

    def snr_p2u(i_uav, j_pilot, use_prev):
        return 3.0 if i_uav == j_pilot else 5.0

    def snr_u2u(i_tx, j_rx, use_prev):
        return 9.0

    _, link_option_pred, link_option_real, _, _, best_pred, best_real, _ = compute_link_option_summary(
        n_uavs=2,
        total_bandwidth=total_bandwidth,
        eps=1e-12,
        snr_p2u=snr_p2u,
        snr_u2u=snr_u2u,
        relay_enabled=True,
    )

    direct_rate = total_bandwidth * np.log2(1.0 + 3.0)
    relay_rate = total_bandwidth * (
        np.log2(1.0 + 9.0) * np.log2(1.0 + 5.0)
    ) / (
        np.log2(1.0 + 9.0) + np.log2(1.0 + 5.0)
    )

    assert np.allclose(np.diag(link_option_pred), direct_rate)
    assert np.allclose(np.diag(link_option_real), direct_rate)
    assert np.allclose(link_option_pred[0, 1], relay_rate)
    assert np.allclose(link_option_pred[1, 0], relay_rate)
    assert np.allclose(link_option_real[0, 1], relay_rate)
    assert np.allclose(link_option_real[1, 0], relay_rate)
    assert np.allclose(best_pred, np.maximum(direct_rate, relay_rate))
    assert np.allclose(best_real, np.maximum(direct_rate, relay_rate))


def test_compute_link_option_summary_handles_single_uav():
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
        )
    )

    assert relay_candidates.tolist() == [[0]]
    assert np.allclose(link_option_pred[0], link_option_pred[0, 0])
    assert np.allclose(link_option_real[0], link_option_real[0, 0])
    assert best_relay.tolist() == [0]
    assert relay_mode.tolist() == [0]
    assert greedy_idx.tolist() == [0]
    assert np.allclose(best_pred, best_real)


def test_compute_link_option_summary_exposes_all_relays():
    direct_snr = np.array([3.0, 3.0, 3.0, 3.0], dtype=np.float64)
    relay_u2u = np.array(
        [
            [0.0, 100.0, 70.0, 40.0],
            [90.0, 0.0, 50.0, 30.0],
            [80.0, 60.0, 0.0, 20.0],
            [75.0, 55.0, 35.0, 0.0],
        ],
        dtype=np.float64,
    )
    relay_p2u = relay_u2u.copy()

    def snr_p2u(i_uav, j_pilot, use_prev):
        if i_uav == j_pilot:
            return float(direct_snr[j_pilot])
        return float(relay_p2u[j_pilot, i_uav])

    def snr_u2u(i_tx, j_rx, use_prev):
        return float(relay_u2u[i_tx, j_rx])

    relay_candidates, link_option_pred, link_option_real, *_ = compute_link_option_summary(
        n_uavs=4,
        total_bandwidth=1.0,
        eps=1e-12,
        snr_p2u=snr_p2u,
        snr_u2u=snr_u2u,
        relay_enabled=True,
    )

    assert relay_candidates.shape == (4, 3)
    assert link_option_pred.shape == (4, 4)
    assert link_option_real.shape == (4, 4)
    assert relay_candidates[0].tolist() == [1, 2, 3]
    assert np.all(link_option_pred[0, 1:] <= link_option_pred[0, 1])


def test_compute_share_alpha_fair_matches_equal_at_alpha_one():
    capacity = np.array([3.0, 6.0, 12.0], dtype=np.float64)
    share = compute_share_alpha_fair(capacity, eps=1e-12, alpha=1.0)
    assert np.allclose(share, np.full(3, 1.0 / 3.0))


def test_compute_share_alpha_fair_matches_maxmin_at_alpha_minus_one():
    capacity = np.array([2.0, 4.0, 8.0], dtype=np.float64)
    share = compute_share_alpha_fair(capacity, eps=1e-12, alpha=-1.0)
    expected = np.array([4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0], dtype=np.float64)
    assert np.allclose(share, expected)


def test_compute_share_alpha_fair_returns_valid_distribution_for_positive_alpha():
    capacity = np.array([2.0, 4.0, 8.0], dtype=np.float64)
    share = compute_share_alpha_fair(capacity, eps=1e-12, alpha=2.0)
    assert np.all(share >= 0.0)
    assert np.isclose(np.sum(share), 1.0)


def test_apply_schedule_uses_share_times_bandwidth_times_spectral_efficiency():
    total_bandwidth = 10.0
    direct_snrs = np.array([3.0, 15.0], dtype=np.float64)

    def snr_p2u(i_uav, j_pilot, use_prev):
        return float(direct_snrs[j_pilot])

    def snr_u2u(i_tx, j_rx, use_prev):
        return 1.0

    share, achieved_r, feasible, best_relay, relay_mode, pred = apply_schedule(
        n_uavs=2,
        eps=1e-12,
        share_mode="equal",
        relay_enabled=False,
        total_bandwidth=total_bandwidth,
        snr_p2u=snr_p2u,
        snr_u2u=snr_u2u,
    )

    expected_efficiency = np.log2(1.0 + direct_snrs)
    expected_rate = 0.5 * total_bandwidth * expected_efficiency

    assert feasible is True
    assert np.allclose(share, np.array([0.5, 0.5], dtype=np.float64))
    assert np.allclose(pred, expected_rate)
    assert np.allclose(achieved_r, expected_rate)
    assert np.allclose(best_relay, np.array([0, 1], dtype=int))
    assert np.allclose(relay_mode, np.array([0, 0], dtype=int))


@pytest.mark.parametrize("alpha", [0.0, -2.0])
def test_compute_share_alpha_fair_rejects_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        compute_share_alpha_fair(np.array([1.0, 2.0], dtype=np.float64), eps=1e-12, alpha=alpha)
