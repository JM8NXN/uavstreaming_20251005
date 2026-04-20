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

from onpolicy.config import get_config  # noqa: E402
from onpolicy.envs.uav.bitrate_tables import (  # noqa: E402
    BITRATE_TABLES,
    get_tile_bitrate_table,
)
from onpolicy.envs.uav.env_eq_div import UAVStreamEqualDivisionEnv  # noqa: E402
from onpolicy.envs.uav.greedy import UAVStreamGreedyEnv  # noqa: E402


def _make_env_args(bitrate_profile="scene3"):
    return Namespace(
        time_allocation_mode="equal",
        fixed_alpha=1.0,
        relay_mode="on",
        tile_split_mode="split",
        link_selection_mode="greedy_best",
        link_candidate_count=2,
        num_agents=4,
        episode_length=4,
        movement_mode="sweep",
        area_side=1000.0,
        carrier_frequency=2.0e9,
        total_bandwidth=20.0e6,
        uav_tx_psd_mw_per_mhz=5.0,
        scenario_name="uav",
        bitrate_profile=bitrate_profile,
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
        residual_mix=0.35,
        allocator_softmax_temp=1.0,
        seed=1,
        eval_episodes=2,
        safety_param=0.75,
    )


@pytest.mark.parametrize(
    "profile,scene_id",
    [("scene3", 3), ("scene4", 4), ("scene5", 5)],
)
def test_tile_bitrate_table_divides_full_frame_rate(profile, scene_id):
    table = get_tile_bitrate_table(profile, 18 * 36)

    assert table.shape == (21,)
    assert np.isclose(table[0], BITRATE_TABLES[scene_id][30] / float(18 * 36))
    assert np.isclose(table[-1], BITRATE_TABLES[scene_id][50] / float(18 * 36))


def test_invalid_bitrate_profile_is_rejected_by_parser():
    parser = get_config()
    with pytest.raises(SystemExit):
        parser.parse_args(["--bitrate_profile", "miami"])


def test_uav_tx_psd_parser_replaces_legacy_power_arg():
    parser = get_config()

    args = parser.parse_args(["--movement_mode", "ts"])
    assert args.uav_tx_psd_mw_per_mhz == 5.0

    with pytest.raises(SystemExit):
        parser.parse_args(["--movement_mode", "ts", "--uav_tx_power_mw", "100.0"])


@pytest.mark.parametrize(
    "mode",
    [
        "alpha_fixed",
        "alpha_fairness",
        "residual_continuous",
        "residual_discrete",
        "target_rate_discrete",
        "target_rate_continuous",
    ],
)
def test_removed_time_allocation_modes_are_rejected_by_parser(mode):
    parser = get_config()
    with pytest.raises(SystemExit):
        parser.parse_args(["--time_allocation_mode", mode])


def test_dirichlet_time_allocation_mode_is_accepted_by_parser():
    parser = get_config()
    args = parser.parse_args(["--movement_mode", "ts", "--time_allocation_mode", "dirichlet"])
    assert args.time_allocation_mode == "dirichlet"


def test_allocator_action_dist_argument_is_removed():
    parser = get_config()
    with pytest.raises(SystemExit):
        parser.parse_args(["--movement_mode", "ts", "--allocator_action_dist", "dirichlet"])


def test_qp_penalty_argument_is_removed():
    parser = get_config()
    with pytest.raises(SystemExit):
        parser.parse_args(["--movement_mode", "ts", "--qp_penalty", "0.1"])


def test_invalid_bitrate_profile_is_rejected_at_runtime():
    with pytest.raises(ValueError):
        get_tile_bitrate_table("miami", 18 * 36)


@pytest.mark.parametrize("profile", ["scene3", "scene4", "scene5"])
def test_main_env_and_greedy_share_same_bitrate_table(profile):
    args = _make_env_args(bitrate_profile=profile)
    env = UAVStreamEqualDivisionEnv(args)
    greedy_env = UAVStreamGreedyEnv(args)

    assert np.allclose(env._tile_br_table, greedy_env._tile_br_table)
    assert np.isclose(env.reference_bitrate, greedy_env.reference_bitrate)
    assert np.isclose(
        env.R_min_bps,
        args.min_rate_margin * BITRATE_TABLES[int(profile[-1])][50],
    )


@pytest.mark.parametrize("profile", ["scene3", "scene4", "scene5"])
def test_supported_profiles_smoke_instantiate_main_and_greedy_envs(profile):
    args = _make_env_args(bitrate_profile=profile)
    env = UAVStreamEqualDivisionEnv(args)
    greedy_env = UAVStreamGreedyEnv(args)

    obs = env.reset()
    greedy_env.reset()

    assert obs.shape == (args.num_agents, env.obs_num_agent)
    assert np.isclose(env.reference_bitrate, env._tile_br_table[env.qp_max - env.qp_min])
    assert np.isclose(
        greedy_env.reference_bitrate,
        greedy_env._tile_br_table[greedy_env.qp_max - greedy_env.qp_min],
    )
