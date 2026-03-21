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
    allocator_action_dist="gaussian_softmax",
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
        allocator_action_dist=allocator_action_dist,
    )


def _legacy_fov_mask_from_uv(env, u: float, v: float) -> np.ndarray:
    M, N = env.m_tiles, env.n_tiles
    vh, hw = env.fov_m_tiles, env.fov_n_tiles
    du = hw / float(N)
    dv = vh / float(M)
    u0 = (u - 0.5 * du) % 1.0
    v0 = max(0.0, min(1.0 - dv, v - 0.5 * dv))
    r_start = int(np.floor((v0 + env.eps) * M))
    r_start = max(0, min(M - vh, r_start))
    c_start = int(np.floor((u0 + env.eps) * N)) % N
    rows = np.arange(r_start, r_start + vh, dtype=int)
    cols = (c_start + np.arange(hw, dtype=int)) % N
    mask = np.zeros((M, N), dtype=bool)
    mask[np.ix_(rows, cols)] = True
    return mask


def _legacy_generate_fov_matrix(env, uav_index: int) -> np.ndarray:
    theta_u, phi_u = env._uav_heading_angles_rad(uav_index)
    step_idx = min(max(int(env.steps), 0), max(env.episode_limit - 1, 0))
    theta_noise = float(env._gaze_theta_noise[step_idx, uav_index])
    theta_p = env._wrap_angle_rad(float(theta_u + env.theta_sigma * theta_noise))

    if float(env._gaze_phi_mix[step_idx, uav_index]) < env.p_phi:
        phi_p = float(phi_u)
    else:
        mean_phi = float(phi_u + env.phi_bias)
        std_phi = float(env.phi_sigma)
        low = max(-np.pi / 2.0, float(phi_u + env.phi_S))
        high = min(np.pi / 2.0, float(phi_u + env.phi_N))
        phi_p = env._sample_trunc_normal_from_unit(
            mean=mean_phi,
            std=std_phi,
            low=low,
            high=high,
            unit=float(env._gaze_phi_unit[step_idx, uav_index]),
        )

    u, v = env._angles_to_uv(theta_p, phi_p)
    return _legacy_fov_mask_from_uv(env, u, v)


def _legacy_in_mask_from_uv(env, u: float, v: float, width_horizon: int, width_v_north: int, width_v_south: int):
    M, N = env.m_tiles, env.n_tiles
    wh = int(width_horizon)
    wn = int(width_v_north)
    ws = int(width_v_south)

    if wh <= 0:
        ncols = 1
        left_tiles = 0
        tile_centered_h = True
    else:
        ncols = min(2 * wh, N)
        left_tiles = ncols // 2
        tile_centered_h = False

    if (wn + ws) <= 0:
        nrows = 1
        up_tiles = 0
        tile_centered_v = True
    else:
        nrows = min(wn + ws, M)
        up_tiles = min(wn, nrows)
        tile_centered_v = False

    if tile_centered_h:
        u0 = (u - 0.5 * (1.0 / N)) % 1.0
    else:
        u0 = (u - (left_tiles / float(N))) % 1.0

    if tile_centered_v:
        v0 = v - 0.5 * (1.0 / M)
    else:
        v0 = v - (up_tiles / float(M))
    dv = nrows / float(M)
    v0 = max(0.0, min(1.0 - dv, v0))

    c_start = int(np.floor((u0 + env.eps) * N)) % N
    r_start = int(np.floor((v0 + env.eps) * M))
    r_start = max(0, min(M - nrows, r_start))
    rows = np.arange(r_start, r_start + nrows, dtype=int)
    cols = (c_start + np.arange(ncols, dtype=int)) % N
    mask = np.zeros((M, N), dtype=bool)
    mask[np.ix_(rows, cols)] = True
    return mask


def _legacy_in_mask_for_uav(env, uav_index: int, width_horizon: int, width_v_north: int, width_v_south: int):
    theta_u, phi_u = env._uav_heading_angles_rad(uav_index)
    low = max(-np.pi / 2.0, float(phi_u + env.phi_S))
    high = min(np.pi / 2.0, float(phi_u + env.phi_N))
    phi_c = float(np.clip(phi_u, low, high))
    u, v = env._angles_to_uv(theta_u, phi_c)
    return _legacy_in_mask_from_uv(env, u, v, width_horizon, width_v_north, width_v_south)


def _legacy_tile_split_reference(env, actions):
    acts = np.asarray(actions, dtype=np.int64)
    reward = np.zeros(env.n_uavs, dtype=np.float64)
    next_prev_quality = env.prev_quality_log_obs.copy()
    next_prev_stall = env.prev_stall_flag_obs.copy()
    next_prev_fov_mean = env.previous_fov_bitrate_mean.copy()

    delta_bitrate = 0.0
    delta_spatial = 0.0
    delta_temporal = 0.0
    delta_stall = 0.0
    delta_fov_ratio_sum = 0.0
    delta_fov_ratio_cnt = 0
    fov_tile_count = int(env.all_fov_tiles)

    for uav_index in range(env.n_uavs):
        qp_in = int(acts[uav_index, 0]) + env.qp_min
        qp_out = int(acts[uav_index, 1]) + env.qp_min
        width_horizon = int(acts[uav_index, 2])
        width_v_north = int(acts[uav_index, 3])
        width_v_south = int(acts[uav_index, 4])

        diff = qp_in - qp_out
        if diff > 0:
            reward[uav_index] -= diff * env.qp_penalty

        in_mask = _legacy_in_mask_for_uav(env, uav_index, width_horizon, width_v_north, width_v_south)
        n_tiles_in = int(in_mask.sum())
        n_tiles_out = env.n_all_tiles - n_tiles_in

        br_tile_in_bps = env._tile_br_table[qp_in - env.qp_min]
        br_tile_out_bps = env._tile_br_table[qp_out - env.qp_min]
        total_required_bitrate = br_tile_in_bps * n_tiles_in + br_tile_out_bps * n_tiles_out

        if env.total_transmission_rate[uav_index] < total_required_bitrate:
            reward[uav_index] -= env.stall_penalty
            delta_stall += float(env.stall_penalty)
            next_prev_stall[uav_index] = 1.0
            next_prev_quality[uav_index] = 0.0
            next_prev_fov_mean[uav_index] = 0.0
            continue

        fov_mask = _legacy_generate_fov_matrix(env, uav_index)
        den = float(max(int(fov_mask.sum()), 1))
        n_fov_in = int(in_mask[fov_mask].sum())
        p = n_fov_in / den
        current_bitrate_mean = (
            n_fov_in * br_tile_in_bps + (fov_tile_count - n_fov_in) * br_tile_out_bps
        ) / den

        delta_fov_ratio_sum += p
        delta_fov_ratio_cnt += 1

        util = float(np.log(current_bitrate_mean / env.reference_bitrate))
        reward[uav_index] += util * env.weight_utility_reward
        delta_bitrate += util * env.weight_utility_reward

        prev_q = float(env.prev_quality_log_obs[uav_index])
        prev_stalled = bool(env.prev_stall_flag_obs[uav_index] > 0.5)
        if (not prev_stalled) and (env.weight_temporal_jitter > 0.0):
            temp_pen = abs(util - prev_q) * env.weight_temporal_jitter
            reward[uav_index] -= temp_pen
            delta_temporal += temp_pen

        next_prev_quality[uav_index] = util
        next_prev_stall[uav_index] = 0.0
        next_prev_fov_mean[uav_index] = current_bitrate_mean

        a = float(env._log_tile_over_ref[qp_in - env.qp_min])
        b = float(env._log_tile_over_ref[qp_out - env.qp_min])
        mean_log = p * a + (1.0 - p) * b
        var_log = max(0.0, float(p * (a * a) + (1.0 - p) * (b * b) - mean_log * mean_log))
        spc_pen = var_log * env.weight_spatial_jitter_penalty
        reward[uav_index] -= spc_pen
        delta_spatial += spc_pen

    qoe = (
        (env.stats_bitrate_reward + delta_bitrate)
        - (env.stats_spatial_jitter_penalty + delta_spatial)
        - (env.stats_temporal_jitter_penalty + delta_temporal)
        - (env.stats_stall_penalty + delta_stall)
    ) / env.episode_limit / env.n_uavs

    fov_in_ratio_success = (
        (env.stats_fov_in_ratio_sum + delta_fov_ratio_sum)
        / float(max(env.stats_fov_in_ratio_cnt + delta_fov_ratio_cnt, 1))
    )

    return {
        "reward": reward,
        "prev_quality_log_obs": next_prev_quality,
        "prev_stall_flag_obs": next_prev_stall,
        "previous_fov_bitrate_mean": next_prev_fov_mean,
        "bitrate_reward": (env.stats_bitrate_reward + delta_bitrate) / env.episode_limit / env.n_uavs,
        "spatial_jitter_penalty": (env.stats_spatial_jitter_penalty + delta_spatial) / env.episode_limit / env.n_uavs,
        "temporal_jitter_penalty": (env.stats_temporal_jitter_penalty + delta_temporal) / env.episode_limit / env.n_uavs,
        "stall_penalty": (env.stats_stall_penalty + delta_stall) / env.episode_limit / env.n_uavs,
        "QoE": qoe,
        "fov_in_ratio_success": fov_in_ratio_success,
    }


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


def test_rect_specs_match_legacy_masks_and_overlap_counts():
    env = UAVStreamLinkHierEnv(
        _make_args(tile_split_mode="split", time_allocation_mode="residual_continuous", num_agents=4)
    )
    env.reset_link(seed=23)

    qp_action_seq = [
        np.array([[2, 8, 0, 0, 0], [5, 3, 1, 2, 0], [4, 9, 7, 9, 1], [1, 6, 18, 4, 5]], dtype=np.int64),
        np.array([[6, 2, 3, 1, 2], [8, 4, 6, 4, 4], [2, 7, 10, 0, 9], [4, 5, 17, 3, 2]], dtype=np.int64),
    ]
    link_actions = [[0] for _ in range(env.n_uavs)]
    alloc_action = np.linspace(0.2, 0.8, env.n_uavs, dtype=np.float32)

    for qp_actions in qp_action_seq:
        env.step_link(link_actions)
        env.step_allocator(alloc_action)

        for uav_index in range(env.n_uavs):
            env._update_in_center_from_heading(uav_index)
            in_rect = env._current_in_rect(
                qp_actions[uav_index, 2],
                qp_actions[uav_index, 3],
                qp_actions[uav_index, 4],
            )
            fov_rect = env._fov_rect_for_uav(uav_index)

            legacy_in = _legacy_in_mask_for_uav(
                env,
                uav_index,
                qp_actions[uav_index, 2],
                qp_actions[uav_index, 3],
                qp_actions[uav_index, 4],
            )
            legacy_fov = _legacy_generate_fov_matrix(env, uav_index)

            assert np.array_equal(env._rect_mask_from_spec(*in_rect), legacy_in)
            assert np.array_equal(env._rect_mask_from_spec(*fov_rect), legacy_fov)
            assert env._count_rect_overlap(in_rect, fov_rect) == int(legacy_in[legacy_fov].sum())

        env.step_qp(qp_actions)


def test_tile_split_qoe_matches_legacy_reference_under_residual_continuous():
    env = UAVStreamLinkHierEnv(
        _make_args(tile_split_mode="split", time_allocation_mode="residual_continuous", num_agents=4)
    )
    env.reset_link(seed=41)

    action_schedule = [
        {
            "link": [[0], [1], [0], [2]],
            "alloc": np.array([0.15, 0.65, 0.35, 0.85], dtype=np.float32),
            "qp": np.array([[2, 8, 0, 0, 0], [6, 3, 2, 2, 1], [4, 10, 9, 0, 9], [1, 6, 18, 4, 4]], dtype=np.int64),
        },
        {
            "link": [[1], [0], [2], [0]],
            "alloc": np.array([0.55, 0.25, 0.75, 0.45], dtype=np.float32),
            "qp": np.array([[7, 4, 3, 1, 2], [3, 8, 6, 4, 0], [5, 5, 12, 8, 1], [9, 2, 17, 3, 2]], dtype=np.int64),
        },
        {
            "link": [[0], [2], [1], [0]],
            "alloc": np.array([0.30, 0.50, 0.20, 0.90], dtype=np.float32),
            "qp": np.array([[1, 9, 5, 0, 3], [8, 4, 10, 2, 2], [6, 6, 15, 1, 7], [2, 7, 18, 9, 9]], dtype=np.int64),
        },
    ]

    for step_actions in action_schedule:
        env.step_link(step_actions["link"])
        env.step_allocator(step_actions["alloc"])

        expected = _legacy_tile_split_reference(env, step_actions["qp"])
        _, rewards, _, info = env.step_qp(step_actions["qp"])

        assert np.allclose(rewards[env.qp_agent_ids, 0], expected["reward"])
        assert np.allclose(env.prev_quality_log_obs, expected["prev_quality_log_obs"])
        assert np.allclose(env.prev_stall_flag_obs, expected["prev_stall_flag_obs"])
        assert np.allclose(env.previous_fov_bitrate_mean, expected["previous_fov_bitrate_mean"])
        assert info["stats"]["bitrate_reward"] == pytest.approx(expected["bitrate_reward"])
        assert info["stats"]["spatial_jitter_penalty"] == pytest.approx(expected["spatial_jitter_penalty"])
        assert info["stats"]["temporal_jitter_penalty"] == pytest.approx(expected["temporal_jitter_penalty"])
        assert info["stats"]["stall_penalty"] == pytest.approx(expected["stall_penalty"])
        assert info["stats"]["QoE"] == pytest.approx(expected["QoE"])
        assert info["stats"]["fov_in_ratio_success"] == pytest.approx(expected["fov_in_ratio_success"])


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


def test_dirichlet_allocator_normalizes_share_directly():
    env = UAVStreamLinkHierEnv(
        _make_args(
            tile_split_mode="split",
            time_allocation_mode="residual_continuous",
            allocator_action_dist="dirichlet",
        )
    )
    _ = env.reset_allocator()

    env.step_allocator(np.array([0.2, 0.3, 0.5, 1.0], dtype=np.float32))

    expected = np.array([0.1, 0.15, 0.25, 0.5], dtype=np.float64)
    assert np.allclose(env.allocation_share_last, expected)


@pytest.mark.parametrize(
    "action",
    [
        np.zeros(4, dtype=np.float32),
        np.array([0.2, np.nan, 0.3, 0.5], dtype=np.float32),
        np.array([0.2, 0.3], dtype=np.float32),
    ],
)
def test_dirichlet_allocator_falls_back_to_equal_share(action):
    env = UAVStreamLinkHierEnv(
        _make_args(
            tile_split_mode="split",
            time_allocation_mode="residual_continuous",
            allocator_action_dist="dirichlet",
        )
    )
    _ = env.reset_allocator()

    env.step_allocator(action)

    assert np.allclose(env.allocation_share_last, np.full(env.n_uavs, 1.0 / env.n_uavs))


def test_gaussian_softmax_residual_share_path_is_unchanged():
    env = UAVStreamLinkHierEnv(
        _make_args(
            tile_split_mode="split",
            time_allocation_mode="residual_continuous",
            allocator_action_dist="gaussian_softmax",
            residual_mix=0.5,
            allocator_softmax_temp=1.0,
        )
    )

    action = np.array([0.0, 0.25, 0.75, 1.0], dtype=np.float32)
    share = env._compute_residual_share(action)

    logits = 2.0 * action.astype(np.float64) - 1.0
    shifted = logits - np.max(logits)
    tau_policy = np.exp(shifted) / np.sum(np.exp(shifted))
    expected = 0.5 * np.full(env.n_uavs, 1.0 / env.n_uavs) + 0.5 * tau_policy

    assert np.allclose(share, expected)
