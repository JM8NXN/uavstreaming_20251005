import copy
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
    fixed_alpha=1.0,
    residual_mix=0.35,
    allocator_softmax_temp=1.0,
):
    return Namespace(
        time_allocation_mode=time_allocation_mode,
        fixed_alpha=fixed_alpha,
        relay_mode="on",
        tile_split_mode=tile_split_mode,
        link_selection_mode="rl_score",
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
        uav_speed_mps=5.0,
        theta_H_deg=100.0,
        phi_S_deg=70.0,
        phi_N_deg=10.0,
        alpha_min=1.0,
        alpha_bins=5,
        alpha_max=10.0,
        residual_mix=residual_mix,
        allocator_softmax_temp=allocator_softmax_temp,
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


def _legacy_in_mask_from_uv(env, u: float, v: float, width_horizon: int, width_v_upper: int, width_v_lower: int):
    M, N = env.m_tiles, env.n_tiles
    wh = int(width_horizon)
    wn = int(width_v_upper)
    ws = int(width_v_lower)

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


def _legacy_in_mask_for_uav(env, uav_index: int, width_horizon: int, width_v_upper: int, width_v_lower: int):
    theta_u, phi_u = env._uav_heading_angles_rad(uav_index)
    low = max(-np.pi / 2.0, float(phi_u + env.phi_S))
    high = min(np.pi / 2.0, float(phi_u + env.phi_N))
    phi_c = float(np.clip(phi_u, low, high))
    u, v = env._angles_to_uv(theta_u, phi_c)
    return _legacy_in_mask_from_uv(env, u, v, width_horizon, width_v_upper, width_v_lower)


def _legacy_generate_ts_path(env, n_steps: int, speed: float = None) -> np.ndarray:
    if speed is None:
        speed = float(env.uav_speed_mps)

    Lx = float(env.area_length)
    Ly = float(env.area_width)

    vertical = env._world_rng.random() < 0.5

    if vertical:
        x0 = env._world_rng.uniform(0.0, Lx)
        if env._world_rng.random() < 0.5:
            start = np.array([x0, 0.0], dtype=float)
            dvec = np.array([0.0, 1.0], dtype=float)
            max_len = Ly
        else:
            start = np.array([x0, Ly], dtype=float)
            dvec = np.array([0.0, -1.0], dtype=float)
            max_len = Ly
    else:
        y0 = env._world_rng.uniform(0.0, Ly)
        if env._world_rng.random() < 0.5:
            start = np.array([0.0, y0], dtype=float)
            dvec = np.array([1.0, 0.0], dtype=float)
            max_len = Lx
        else:
            start = np.array([Lx, y0], dtype=float)
            dvec = np.array([-1.0, 0.0], dtype=float)
            max_len = Lx

    path = np.zeros((n_steps, 2), dtype=float)
    if n_steps <= 0:
        return path
    path[0] = start

    traveled = 0.0
    for k in range(1, n_steps):
        nxt = path[k - 1] + dvec * speed
        traveled += speed
        nxt[0] = np.clip(nxt[0], 0.0, Lx)
        nxt[1] = np.clip(nxt[1], 0.0, Ly)
        path[k] = nxt
        if traveled >= max_len - 1e-9:
            if k < n_steps - 1:
                path[k + 1 :] = path[k]
            break

    return path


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
        width_v_upper = int(acts[uav_index, 3])
        width_v_lower = int(acts[uav_index, 4])

        in_mask = _legacy_in_mask_for_uav(env, uav_index, width_horizon, width_v_upper, width_v_lower)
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

    assert obs.shape == (env.n_uavs, env.n_uavs * env.link_feature_dim)
    assert env.share_observation_space[0].shape == (env.n_uavs * env.link_obs_dim,)
    first_link = obs[0, :env.link_feature_dim]
    assert first_link[0] == pytest.approx(1.0)
    assert first_link[1] == pytest.approx(0.0)
    assert first_link[2] == pytest.approx(env.p2u_distance[0, 0] / env.scale_distance)
    assert first_link[3] == pytest.approx(env.angles_deg[0, 0] / env.scale_degree)
    assert first_link[4] == pytest.approx(env.link_option_pred[0, 0] / env.scale_transmission_rate)
    assert first_link[5] == pytest.approx(env.link_option_current_los_flag[0, 0])
    assert first_link[6] == pytest.approx(env.link_option_pred_nlos_prob[0, 0])


def test_stage_order_is_enforced():
    env = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split"))
    env.reset_link()
    with pytest.raises(RuntimeError):
        env.step_qp([[0, 0, 0, 0, 0] for _ in range(env.n_uavs)])


def test_link_stats_track_selected_partners():
    env = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", num_agents=4))
    obs = env.reset_link()

    assert env.link_obs_dim == env.n_uavs * env.link_feature_dim
    assert obs.shape == (env.n_uavs, env.link_obs_dim)
    assert env.action_space[0].n == env.n_uavs

    _ = env.step_link([[3] for _ in range(env.n_uavs)])
    stats = env.get_stats()
    assert "link_partner_top1_ratio" in stats
    assert stats["link_partner_top1_ratio"] == pytest.approx(1.0 / env.episode_limit)
    assert stats["link_partner_used_ratio"] == pytest.approx(1.0 / env.n_uavs)


def test_statistical_reliability_obs_is_enabled_by_default_for_dirichlet_rl_score():
    env = UAVStreamLinkHierEnv(
        _make_args(
            tile_split_mode="split",
            time_allocation_mode="dirichlet",
            num_agents=4,
        )
    )
    link_obs = env.reset_link()

    assert env.use_statistical_reliability_obs is True
    assert env.link_feature_dim == 7
    assert env.link_obs_dim == env.n_uavs * env.link_feature_dim
    assert link_obs.shape == (env.n_uavs, env.link_obs_dim)

    alloc_obs = env.step_link(np.arange(env.n_uavs, dtype=np.int64).reshape(env.n_uavs, 1))
    assert alloc_obs.shape == (11 * env.n_uavs,)

def test_rl_score_uses_all_links_with_direct_flag_features():
    env = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", num_agents=4))
    link_obs = env.reset_link()

    assert env.n_link_options == env.n_uavs
    assert env.link_feature_dim == 7
    assert env.link_obs_dim == env.n_uavs * env.link_feature_dim
    assert link_obs.shape == (env.n_uavs, env.link_obs_dim)
    assert env.action_space[0].n == env.n_uavs

    first_link = link_obs[0, :env.link_feature_dim]
    assert first_link[0] == pytest.approx(1.0)
    assert first_link[1] == pytest.approx(0.0)
    assert first_link[2] == pytest.approx(env.p2u_distance[0, 0] / env.scale_distance)
    assert first_link[3] == pytest.approx(env.angles_deg[0, 0] / env.scale_degree)
    assert first_link[4] == pytest.approx(env.link_option_pred[0, 0] / env.scale_transmission_rate)
    assert first_link[5] == pytest.approx(env.link_option_current_los_flag[0, 0])
    assert first_link[6] == pytest.approx(env.link_option_pred_nlos_prob[0, 0])

    second_link = link_obs[0, env.link_feature_dim:2 * env.link_feature_dim]
    assert second_link[0] == pytest.approx(0.0)
    assert second_link[1] == pytest.approx(env.u2u_distance[0, 1] / env.scale_distance)
    assert second_link[5] == pytest.approx(env.link_option_current_los_flag[0, 1])
    assert second_link[6] == pytest.approx(env.link_option_pred_nlos_prob[0, 1])

    _ = env.step_link(np.arange(env.n_uavs, dtype=np.int64).reshape(env.n_uavs, 1))
    stats = env.get_stats()
    assert "link_partner_entropy" in stats
    assert stats["link_direct_ratio"] == pytest.approx(1.0 / env.episode_limit)
    assert stats["link_relay_ratio"] == pytest.approx(1.0 - (1.0 / env.episode_limit))
    assert stats["link_partner_used_ratio"] == pytest.approx(1.0)


def test_allocator_stage_is_optional():
    env_no_alloc = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", time_allocation_mode="equal"))
    env_alloc = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", time_allocation_mode="dirichlet"))

    assert env_no_alloc.use_allocator_stage is False
    assert len(env_no_alloc.action_space) == env_no_alloc.n_uavs * 2
    assert env_alloc.use_allocator_stage is True
    assert len(env_alloc.action_space) == env_alloc.n_uavs * 2 + 1


@pytest.mark.parametrize(
    "env_cls,tile_split_mode,qp_actions",
    [
        (UAVStreamLinkHierEnv, "split", lambda n: [[0, 0, 0, 0, 0] for _ in range(n)]),
        (UAVStreamLinkHierSingleQPEnv, "no_split", lambda n: [[0] for _ in range(n)]),
    ],
)
def test_stage_rewards_match_final_qoe(env_cls, tile_split_mode, qp_actions):
    env = env_cls(_make_args(tile_split_mode=tile_split_mode, time_allocation_mode="dirichlet"))
    _ = env.reset_link()
    alloc_obs = env.step_link([[0] for _ in range(env.n_uavs)])
    assert alloc_obs.shape == env.observation_space[env.alloc_agent_idx].shape
    qp_obs = env.step_allocator(np.full(env.n_uavs, 1.0 / env.n_uavs, dtype=np.float32))
    assert qp_obs.shape == (env.n_uavs, env._qp_obs_dim)

    next_link_obs, rewards, dones, info = env.step_qp(qp_actions(env.n_uavs))
    assert next_link_obs.shape == (env.n_uavs, env.link_obs_dim)
    assert rewards.shape == (env.n_agents, 1)
    assert dones.shape == (env.n_agents,)
    assert np.allclose(rewards[env.link_agent_ids, 0], rewards[env.qp_agent_ids, 0])
    assert np.isclose(rewards[env.alloc_agent_idx, 0], np.mean(rewards[env.qp_agent_ids, 0]))
    assert np.allclose(info["individual_reward"], rewards[:, 0])


def test_rect_specs_match_legacy_masks_and_overlap_counts():
    env = UAVStreamLinkHierEnv(
        _make_args(tile_split_mode="split", time_allocation_mode="dirichlet", num_agents=4)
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


def test_tile_split_geometry_cache_matches_runtime_geometry():
    env = UAVStreamLinkHierEnv(
        _make_args(tile_split_mode="split", time_allocation_mode="dirichlet", num_agents=4)
    )
    env.reset_link(seed=31)

    qp_action_seq = [
        np.array([[2, 8, 0, 0, 0], [5, 3, 1, 2, 0], [4, 9, 7, 9, 1], [1, 6, 18, 4, 5]], dtype=np.int64),
        np.array([[6, 2, 3, 1, 2], [8, 4, 6, 4, 4], [2, 7, 10, 0, 9], [4, 5, 17, 3, 2]], dtype=np.int64),
    ]
    link_actions = [[0] for _ in range(env.n_uavs)]
    alloc_action = np.linspace(0.2, 0.8, env.n_uavs, dtype=np.float32)

    for qp_actions in qp_action_seq:
        env.step_link(link_actions)
        env.step_allocator(alloc_action)

        step_idx = env.steps
        cached_centers = env._tile_split_in_center_uv_cache[step_idx]
        cached_fov_rects = env._tile_split_fov_rect_cache[step_idx]
        cached_overlap = env._tile_split_fov_overlap_counts(
            step_idx,
            qp_actions[:, 2],
            qp_actions[:, 3],
            qp_actions[:, 4],
        )

        for uav_index in range(env.n_uavs):
            env._update_in_center_from_heading(uav_index)
            assert np.allclose(
                cached_centers[uav_index],
                np.array([env._in_center_u, env._in_center_v], dtype=np.float64),
            )
            assert tuple(cached_fov_rects[uav_index]) == env._fov_rect_for_uav(uav_index)

            legacy_in = _legacy_in_mask_for_uav(
                env,
                uav_index,
                qp_actions[uav_index, 2],
                qp_actions[uav_index, 3],
                qp_actions[uav_index, 4],
            )
            legacy_fov = _legacy_generate_fov_matrix(env, uav_index)
            assert int(cached_overlap[uav_index]) == int(legacy_in[legacy_fov].sum())

        env.step_qp(qp_actions)


def test_tile_split_geometry_cache_build_is_rng_pure():
    env = UAVStreamLinkHierEnv(
        _make_args(tile_split_mode="split", time_allocation_mode="dirichlet", num_agents=4)
    )
    env.reset_link(seed=53)

    world_state = copy.deepcopy(env._world_rng.bit_generator.state)
    channel_state = copy.deepcopy(env._channel_rng.bit_generator.state)
    gaze_state = copy.deepcopy(env._gaze_rng.bit_generator.state)

    env._build_tile_split_geometry_cache()

    np.testing.assert_equal(env._world_rng.bit_generator.state, world_state)
    np.testing.assert_equal(env._channel_rng.bit_generator.state, channel_state)
    np.testing.assert_equal(env._gaze_rng.bit_generator.state, gaze_state)


def test_generate_ts_path_matches_legacy_and_preserves_rng_progression():
    args = _make_args(tile_split_mode="split", time_allocation_mode="dirichlet", num_agents=4)
    env_new = UAVStreamLinkHierEnv(args)
    env_old = UAVStreamLinkHierEnv(args)

    env_new.seed(211)
    env_old.seed(211)

    path_new = env_new._generate_ts_path(n_steps=37, speed=env_new.uav_speed_mps)
    path_old = _legacy_generate_ts_path(env_old, n_steps=37, speed=env_old.uav_speed_mps)

    assert np.allclose(path_new, path_old)
    np.testing.assert_equal(env_new._world_rng.bit_generator.state, env_old._world_rng.bit_generator.state)


def test_tile_split_qoe_matches_legacy_reference_under_dirichlet():
    env = UAVStreamLinkHierEnv(
        _make_args(tile_split_mode="split", time_allocation_mode="dirichlet", num_agents=4)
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
        stats = info.get("stats", env.get_stats())

        assert np.allclose(rewards[env.qp_agent_ids, 0], expected["reward"])
        assert np.allclose(env.prev_quality_log_obs, expected["prev_quality_log_obs"])
        assert np.allclose(env.prev_stall_flag_obs, expected["prev_stall_flag_obs"])
        assert np.allclose(env.previous_fov_bitrate_mean, expected["previous_fov_bitrate_mean"])
        assert stats["bitrate_reward"] == pytest.approx(expected["bitrate_reward"])
        assert stats["spatial_jitter_penalty"] == pytest.approx(expected["spatial_jitter_penalty"])
        assert stats["temporal_jitter_penalty"] == pytest.approx(expected["temporal_jitter_penalty"])
        assert stats["stall_penalty"] == pytest.approx(expected["stall_penalty"])
        assert stats["QoE"] == pytest.approx(expected["QoE"])
        assert stats["fov_in_ratio_success"] == pytest.approx(expected["fov_in_ratio_success"])


def test_dirichlet_allocator_stage_reports_share_stats():
    env = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", time_allocation_mode="dirichlet"))
    _ = env.reset_link()
    alloc_obs = env.step_link([[0] for _ in range(env.n_uavs)])

    assert alloc_obs.shape == env.observation_space[env.alloc_agent_idx].shape

    _ = env.step_allocator(np.full(env.n_uavs, 0.5, dtype=np.float32))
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
def test_allocator_share_bucket_stats_capture_skew_frequency():
    env = UAVStreamLinkHierEnv(
        _make_args(tile_split_mode="split", time_allocation_mode="dirichlet", num_agents=4)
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

def test_dirichlet_allocator_normalizes_share_directly():
    env = UAVStreamLinkHierEnv(
        _make_args(
            tile_split_mode="split",
            time_allocation_mode="dirichlet",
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
            time_allocation_mode="dirichlet",
        )
    )
    _ = env.reset_allocator()

    env.step_allocator(action)

    assert np.allclose(env.allocation_share_last, np.full(env.n_uavs, 1.0 / env.n_uavs))
