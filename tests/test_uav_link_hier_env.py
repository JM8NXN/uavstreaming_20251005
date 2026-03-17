import sys
import types
from argparse import Namespace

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

from onpolicy.envs.uav.env_link_hier import (  # noqa: E402
    UAVStreamLinkHierEnv,
    UAVStreamLinkHierSingleQPEnv,
)


def _make_args(
    tile_split_mode="split",
    time_allocation_mode="equal",
    num_agents=4,
    link_candidate_count=2,
    fixed_alpha=1.0,
    residual_bins=7,
    residual_mix=0.35,
    allocator_softmax_temp=1.0,
    target_rate_bins=5,
):
    return Namespace(
        time_allocation_mode=time_allocation_mode,
        fixed_alpha=fixed_alpha,
        relay_mode="on",
        tile_split_mode=tile_split_mode,
        link_selection_mode="rl_top2",
        link_candidate_count=link_candidate_count,
        num_agents=num_agents,
        episode_length=4,
        movement_mode="ts",
        area_side=1000.0,
        carrier_frequency=2.0e9,
        total_bandwidth=20.0e6,
        uav_tx_psd_mw_per_mhz=5.0,
        scenario_name="chicago",
        bitrate_profile="scene3",
        min_rate_margin=5.0,
        weight_temp_jit=0.4,
        weight_space_jit=1.0,
        stall_penalty=15.0,
        qp_penalty=0.1,
        uav_speed_mps=5.0,
        theta_H_deg=100.0,
        phi_S_deg=70.0,
        phi_N_deg=10.0,
        alpha_min=1.0,
        alpha_bins=5,
        alpha_max=10.0,
        residual_bins=residual_bins,
        residual_mix=residual_mix,
        allocator_softmax_temp=allocator_softmax_temp,
        target_rate_bins=target_rate_bins,
    )


def test_link_snr_is_bandwidth_invariant_under_psd():
    env_20 = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split"))
    env_40 = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split"))

    try:
        distance = 150.0
        shadowing_db = np.asarray([3.0], dtype=np.float64)

        env_20.reset_link()
        env_40.reset_link()
        env_40.total_bandwidth = 40.0e6

        env_20.p2u_distance.fill(distance)
        env_40.p2u_distance.fill(distance)
        env_20.sf_p2u_db.fill(float(shadowing_db[0]))
        env_40.sf_p2u_db.fill(float(shadowing_db[0]))

        snr_20 = env_20._snr_p2u(i_uav=0, j_pilot=0)
        snr_40 = env_40._snr_p2u(i_uav=0, j_pilot=0)
        rate_20 = env_20._capacity_p2u_from_shadowing(distance, shadowing_db)[0]
        rate_40 = env_40._capacity_p2u_from_shadowing(distance, shadowing_db)[0]

        assert np.isclose(snr_20, snr_40)
        assert np.isclose(rate_40 / rate_20, 2.0)
    finally:
        env_20.close()
        env_40.close()


def test_default_psd_matches_legacy_100mw_at_20mhz():
    env = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split"))

    try:
        distance = 200.0
        shadowing_db = np.asarray([2.5], dtype=np.float64)
        path_loss_db = 20.0 * np.log10(distance) + env._c0_db + shadowing_db
        path_gain = np.power(10.0, -path_loss_db / 10.0)

        expected_snr = (
            0.1 * path_gain / (env.noise_psd_w_per_hz * env.total_bandwidth * env.nf_a2g_lin)
        )[0]
        expected_rate = env.total_bandwidth * np.log2(1.0 + expected_snr)

        actual_snr = (
            env.tx_psd_w_per_hz * path_gain / env.noise_psd_a2g_w_per_hz
        )[0]
        actual_rate = env._capacity_p2u_from_shadowing(distance, shadowing_db)[0]

        assert np.isclose(actual_snr, expected_snr)
        assert np.isclose(actual_rate, expected_rate)
    finally:
        env.close()


def test_link_obs_matches_geometry():
    env = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split"))
    obs = env.reset_link()

    assert obs.shape == (env.n_uavs, 11)
    assert env.share_observation_space[0].shape == (env.n_uavs * env.link_obs_dim,)
    cand0 = int(env.relay_candidates[0, 0])
    cand1 = int(env.relay_candidates[0, 1])
    expected = np.array(
        [
            env.p2u_distance[0, 0] / env.scale_distance,
            env.angles_deg[0, 0] / env.scale_degree,
            env.u2u_distance[0, cand0] / env.scale_distance,
            env.p2u_distance[0, cand0] / env.scale_distance,
            env.angles_deg[0, cand0] / env.scale_degree,
            env.u2u_distance[0, cand1] / env.scale_distance,
            env.p2u_distance[0, cand1] / env.scale_distance,
            env.angles_deg[0, cand1] / env.scale_degree,
            env.link_option_pred[0, 0] / env.scale_transmission_rate,
            env.link_option_pred[0, 1] / env.scale_transmission_rate,
            env.link_option_pred[0, 2] / env.scale_transmission_rate,
        ],
        dtype=np.float32,
    )
    assert np.allclose(obs[0], expected)


def test_stage_order_is_enforced():
    env = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split"))
    env.reset_link()
    with pytest.raises(RuntimeError):
        env.step_qp([[0, 0, 0, 0, 0] for _ in range(env.n_uavs)])


def test_link_candidate_count_controls_obs_actions_and_stats():
    env = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", link_candidate_count=3))
    obs = env.reset_link()

    assert env.n_link_candidates == 3
    assert env.link_obs_dim == 15
    assert obs.shape == (env.n_uavs, env.link_obs_dim)
    assert env.action_space[0].n == 4
    assert np.allclose(
        obs[0, -4:],
        env.link_option_pred[0] / env.scale_transmission_rate,
    )

    _ = env.step_link([[3] for _ in range(env.n_uavs)])
    stats = env.get_stats()
    assert "link_cand3_ratio" in stats


def test_allocator_stage_is_optional():
    env_no_alloc = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", time_allocation_mode="equal"))
    env_alpha_fixed = UAVStreamLinkHierEnv(
        _make_args(tile_split_mode="split", time_allocation_mode="alpha_fixed", fixed_alpha=1.0)
    )
    env_alloc = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", time_allocation_mode="alpha_fairness"))

    assert env_no_alloc.use_allocator_stage is False
    assert len(env_no_alloc.action_space) == env_no_alloc.n_uavs * 2
    assert env_alpha_fixed.use_allocator_stage is False
    assert len(env_alpha_fixed.action_space) == env_alpha_fixed.n_uavs * 2
    assert env_alloc.use_allocator_stage is True
    assert len(env_alloc.action_space) == env_alloc.n_uavs * 2 + 1


def test_alpha_fixed_minus_one_matches_legacy_maxmin_share():
    env_legacy = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", time_allocation_mode="maxmin"))
    env_fixed = UAVStreamLinkHierEnv(
        _make_args(tile_split_mode="split", time_allocation_mode="alpha_fixed", fixed_alpha=-1.0)
    )

    env_legacy.seed(7)
    env_legacy.reset_link()
    env_fixed.seed(7)
    env_fixed.reset_link()
    link_actions = [[0] for _ in range(env_legacy.n_uavs)]

    env_legacy.step_link(link_actions)
    env_fixed.step_link(link_actions)

    assert np.allclose(env_legacy.allocation_share_last, env_fixed.allocation_share_last)


def test_alpha_fixed_one_matches_legacy_equal_share():
    env_legacy = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", time_allocation_mode="equal"))
    env_fixed = UAVStreamLinkHierEnv(
        _make_args(tile_split_mode="split", time_allocation_mode="alpha_fixed", fixed_alpha=1.0)
    )

    env_legacy.seed(11)
    env_legacy.reset_link()
    env_fixed.seed(11)
    env_fixed.reset_link()
    link_actions = [[0] for _ in range(env_legacy.n_uavs)]

    env_legacy.step_link(link_actions)
    env_fixed.step_link(link_actions)

    assert np.allclose(env_legacy.allocation_share_last, env_fixed.allocation_share_last)


def test_alpha_fixed_rejects_invalid_alpha():
    with pytest.raises(ValueError):
        UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", time_allocation_mode="alpha_fixed", fixed_alpha=0.0))


@pytest.mark.parametrize(
    "env_cls,tile_split_mode,qp_actions",
    [
        (UAVStreamLinkHierEnv, "split", lambda n: [[0, 0, 0, 0, 0] for _ in range(n)]),
        (UAVStreamLinkHierSingleQPEnv, "no_split", lambda n: [[0] for _ in range(n)]),
    ],
)
def test_stage_rewards_match_final_qoe(env_cls, tile_split_mode, qp_actions):
    env = env_cls(_make_args(tile_split_mode=tile_split_mode, time_allocation_mode="alpha_fairness"))
    _ = env.reset_link()
    alloc_obs = env.step_link([[0] for _ in range(env.n_uavs)])
    assert alloc_obs.shape == env.observation_space[env.alloc_agent_idx].shape
    qp_obs = env.step_allocator([0])
    assert qp_obs.shape == (env.n_uavs, env._qp_obs_dim)

    next_link_obs, rewards, dones, info = env.step_qp(qp_actions(env.n_uavs))
    assert next_link_obs.shape == (env.n_uavs, 11)
    assert rewards.shape == (env.n_agents, 1)
    assert dones.shape == (env.n_agents,)
    assert np.allclose(rewards[env.link_agent_ids, 0], rewards[env.qp_agent_ids, 0])
    assert np.isclose(rewards[env.alloc_agent_idx, 0], np.mean(rewards[env.qp_agent_ids, 0]))
    assert np.allclose(info["individual_reward"], rewards[:, 0])


def test_alpha_fairness_allocator_stage_reports_alpha_stats():
    env = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", time_allocation_mode="alpha_fairness"))
    _ = env.reset_link()
    _ = env.step_link([[0] for _ in range(env.n_uavs)])
    _ = env.step_allocator([0])
    _, _, _, info = env.step_qp([[0, 0, 0, 0, 0] for _ in range(env.n_uavs)])

    assert "alpha_current" in info["stats"]
    assert "alpha_mean" in info["stats"]


@pytest.mark.parametrize(
    "time_allocation_mode,allocator_action",
    [
        ("residual_discrete", lambda env: np.full(env.n_uavs, env.residual_bins // 2, dtype=np.int64)),
        ("residual_continuous", lambda env: np.full(env.n_uavs, 0.5, dtype=np.float32)),
    ],
)
def test_residual_allocator_stage_reports_share_stats(time_allocation_mode, allocator_action):
    env = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", time_allocation_mode=time_allocation_mode))
    _ = env.reset_link()
    alloc_obs = env.step_link([[0] for _ in range(env.n_uavs)])

    assert alloc_obs.shape == env.observation_space[env.alloc_agent_idx].shape

    _ = env.step_allocator(allocator_action(env))
    stats = env.get_stats()

    for key in (
        "allocator_mode",
        "allocator_share_entropy",
        "allocator_l1_from_equal",
        "allocator_top1_share",
        "allocator_top1_over_equal_mean",
        "allocator_top1_ge_1p25x_equal_ratio",
        "allocator_top1_ge_1p50x_equal_ratio",
        "allocator_top1_ge_2p00x_equal_ratio",
        "allocator_top1_ge_2p50x_equal_ratio",
        "allocator_l1_ge_0p10_ratio",
        "allocator_l1_ge_0p20_ratio",
        "allocator_l1_ge_0p30_ratio",
    ):
        assert key in stats


def test_residual_allocator_neutral_action_recovers_equal_share():
    env_discrete = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", time_allocation_mode="residual_discrete"))
    tau_discrete = env_discrete._compute_residual_share(
        np.full(env_discrete.n_uavs, env_discrete.residual_bins // 2, dtype=np.int64)
    )
    assert np.allclose(tau_discrete, np.full(env_discrete.n_uavs, 1.0 / env_discrete.n_uavs))

    env_cont = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", time_allocation_mode="residual_continuous"))
    tau_cont = env_cont._compute_residual_share(np.full(env_cont.n_uavs, 0.5, dtype=np.float32))
    assert np.allclose(tau_cont, np.full(env_cont.n_uavs, 1.0 / env_cont.n_uavs))


def test_residual_allocator_share_bucket_stats_capture_skew_frequency():
    env = UAVStreamLinkHierEnv(
        _make_args(tile_split_mode="split", time_allocation_mode="residual_continuous", num_agents=4)
    )
    _ = env.reset_link()

    share = np.asarray([0.5, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0], dtype=np.float64)
    env._record_allocator_share_stats(share)
    stats = env.get_stats()

    assert np.isclose(stats["allocator_top1_share"], 0.5)
    assert np.isclose(stats["allocator_top1_over_equal_mean"], 2.0)
    assert np.isclose(stats["allocator_l1_from_equal"], 0.5)
    assert np.isclose(stats["allocator_top1_ge_1p25x_equal_ratio"], 1.0)
    assert np.isclose(stats["allocator_top1_ge_1p50x_equal_ratio"], 1.0)
    assert np.isclose(stats["allocator_top1_ge_2p00x_equal_ratio"], 1.0)
    assert np.isclose(stats["allocator_top1_ge_2p50x_equal_ratio"], 0.0)
    assert np.isclose(stats["allocator_l1_ge_0p10_ratio"], 1.0)
    assert np.isclose(stats["allocator_l1_ge_0p20_ratio"], 1.0)
    assert np.isclose(stats["allocator_l1_ge_0p30_ratio"], 1.0)


@pytest.mark.parametrize(
    "time_allocation_mode,allocator_action",
    [
        ("target_rate_discrete", lambda env: np.zeros(env.n_uavs, dtype=np.int64)),
        ("target_rate_continuous", lambda env: np.zeros(env.n_uavs, dtype=np.float32)),
    ],
)
@pytest.mark.parametrize(
    "env_cls,tile_split_mode,qp_actions",
    [
        (UAVStreamLinkHierEnv, "split", lambda n: [[0, 0, 0, 0, 0] for _ in range(n)]),
        (UAVStreamLinkHierSingleQPEnv, "no_split", lambda n: [[0] for _ in range(n)]),
    ],
)
def test_target_rate_allocator_stage_shapes_and_stats(time_allocation_mode, allocator_action, env_cls, tile_split_mode, qp_actions):
    env = env_cls(_make_args(tile_split_mode=tile_split_mode, time_allocation_mode=time_allocation_mode))
    _ = env.reset_link()
    alloc_obs = env.step_link([[0] for _ in range(env.n_uavs)])

    assert alloc_obs.shape == env.observation_space[env.alloc_agent_idx].shape

    qp_obs = env.step_allocator(allocator_action(env))
    assert qp_obs.shape == (env.n_uavs, env._qp_obs_dim)
    assert np.all(env.allocation_share_last >= 0.0)
    assert np.isclose(np.sum(env.allocation_share_last), 1.0)

    _, rewards, _, info = env.step_qp(qp_actions(env.n_uavs))
    assert rewards.shape == (env.n_agents, 1)

    for key in (
        "allocator_mode",
        "allocator_share_entropy",
        "allocator_l1_from_equal",
        "allocator_top1_share",
        "allocator_top1_over_equal_mean",
        "allocator_top1_ge_1p25x_equal_ratio",
        "allocator_top1_ge_1p50x_equal_ratio",
        "allocator_top1_ge_2p00x_equal_ratio",
        "allocator_top1_ge_2p50x_equal_ratio",
        "allocator_l1_ge_0p10_ratio",
        "allocator_l1_ge_0p20_ratio",
        "allocator_l1_ge_0p30_ratio",
        "allocator_target_rate_mean",
        "allocator_target_utilization",
        "allocator_target_gap_mean",
    ):
        assert key in info["stats"]


def test_target_rate_single_qp_first_step_uses_reference_qp_anchor():
    env = UAVStreamLinkHierSingleQPEnv(_make_args(tile_split_mode="no_split", time_allocation_mode="target_rate_continuous"))
    _ = env.reset_link()
    _ = env.step_link([[0] for _ in range(env.n_uavs)])

    r_safe, r_next = env._compute_target_rate_demand_features()

    expected_safe = env._required_bitrate_single_qp(env.reference_qp)
    expected_next = env._required_bitrate_single_qp(max(env.qp_min, env.reference_qp - 1))
    assert np.allclose(r_safe, expected_safe)
    assert np.allclose(r_next, expected_next)
    assert np.all(r_next >= r_safe)


def test_target_rate_successful_previous_single_qp_uses_previous_qp_anchor():
    env = UAVStreamLinkHierSingleQPEnv(_make_args(tile_split_mode="no_split", time_allocation_mode="target_rate_discrete"))
    _ = env.reset_link()
    _ = env.step_link([[0] for _ in range(env.n_uavs)])
    env.steps = 1
    env.prev_stall_flag_obs[:] = 0.0
    env.qp[:] = env.qp_min + 3

    r_safe, r_next = env._compute_target_rate_demand_features()

    expected_safe = env._required_bitrate_single_qp(env.qp_min + 3)
    expected_next = env._required_bitrate_single_qp(env.qp_min + 2)
    assert np.allclose(r_safe, expected_safe)
    assert np.allclose(r_next, expected_next)
    assert np.all(r_next >= r_safe)


def test_target_rate_successful_previous_tile_split_uses_previous_action_anchor():
    env = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", time_allocation_mode="target_rate_continuous"))
    _ = env.reset_link()
    _ = env.step_link([[0] for _ in range(env.n_uavs)])
    env.steps = 1
    env.prev_stall_flag_obs[:] = 0.0
    env.qp_in[:] = env.qp_min + 4
    env.qp_out[:] = env.qp_min + 6
    env.width_horizon[:] = 2
    env.width_vertical_north[:] = 1
    env.width_vertical_south[:] = 2

    r_safe, r_next = env._compute_target_rate_demand_features()

    expected_safe = env._required_bitrate_tile_split(0, env.qp_min + 4, env.qp_min + 6, 2, 1, 2)
    expected_next = env._required_bitrate_tile_split(0, env.qp_min + 3, env.qp_min + 5, 2, 1, 2)
    assert np.isclose(r_safe[0], expected_safe)
    assert np.isclose(r_next[0], expected_next)
    assert np.all(r_next >= r_safe)


def test_target_rate_solver_fills_leftover_equally():
    env = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", time_allocation_mode="target_rate_continuous"))
    env.selected_link_pred[:] = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)

    share, tau_req, tau_req_sum = env._solve_target_rate_share(np.array([10.0, 20.0, 0.0, 0.0], dtype=np.float64))

    assert tau_req_sum < 1.0
    assert np.all(share >= 0.0)
    assert np.isclose(np.sum(share), 1.0)
    expected = np.array([0.275, 0.375, 0.175, 0.175], dtype=np.float64)
    assert np.allclose(share, expected)


def test_target_rate_solver_normalizes_over_demand():
    env = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", time_allocation_mode="target_rate_discrete"))
    env.selected_link_pred[:] = np.array([100.0, 50.0, 25.0, 25.0], dtype=np.float64)
    target = np.array([100.0, 100.0, 25.0, 25.0], dtype=np.float64)

    share, tau_req, tau_req_sum = env._solve_target_rate_share(target)

    assert tau_req_sum > 1.0
    assert np.allclose(share, tau_req / tau_req_sum)
    assert np.isclose(np.sum(share), 1.0)


def test_target_rate_lowest_discrete_bin_matches_continuous_zero():
    env_disc = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", time_allocation_mode="target_rate_discrete"))
    env_cont = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", time_allocation_mode="target_rate_continuous"))

    env_disc.seed(19)
    _ = env_disc.reset_link()
    _ = env_disc.step_link([[0] for _ in range(env_disc.n_uavs)])
    env_cont.seed(19)
    _ = env_cont.reset_link()
    _ = env_cont.step_link([[0] for _ in range(env_cont.n_uavs)])

    share_disc, target_disc, _, tau_req_sum_disc, gap_disc = env_disc._compute_target_rate_share(
        np.zeros(env_disc.n_uavs, dtype=np.int64)
    )
    share_cont, target_cont, _, tau_req_sum_cont, gap_cont = env_cont._compute_target_rate_share(
        np.zeros(env_cont.n_uavs, dtype=np.float32)
    )

    assert np.allclose(target_disc, target_cont)
    assert np.allclose(gap_disc, gap_cont)
    assert np.isclose(tau_req_sum_disc, tau_req_sum_cont)
    assert np.allclose(share_disc, share_cont)
