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


def _make_args(tile_split_mode="split", time_allocation_mode="equal", num_agents=4):
    return Namespace(
        time_allocation_mode=time_allocation_mode,
        relay_mode="on",
        tile_split_mode=tile_split_mode,
        link_selection_mode="rl_top2",
        num_agents=num_agents,
        episode_length=4,
        movement_mode="ts",
        area_side=1000.0,
        carrier_frequency=2.0e9,
        total_bandwidth=20.0e6,
        uav_tx_power_mw=100.0,
        scenario_name="chicago",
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
    )


def test_link_obs_matches_geometry():
    env = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split"))
    obs = env.reset_link()

    assert obs.shape == (env.n_uavs, 8)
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
        ],
        dtype=np.float32,
    )
    assert np.allclose(obs[0], expected)


def test_stage_order_is_enforced():
    env = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split"))
    env.reset_link()
    with pytest.raises(RuntimeError):
        env.step_qp([[0, 0, 0, 0, 0] for _ in range(env.n_uavs)])


def test_allocator_stage_is_optional():
    env_no_alloc = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", time_allocation_mode="equal"))
    env_alloc = UAVStreamLinkHierEnv(_make_args(tile_split_mode="split", time_allocation_mode="alpha_fairness"))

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
    env = env_cls(_make_args(tile_split_mode=tile_split_mode, time_allocation_mode="alpha_fairness"))
    _ = env.reset_link()
    alloc_obs = env.step_link([[0] for _ in range(env.n_uavs)])
    assert alloc_obs.shape == (env.n_uavs,)
    qp_obs = env.step_allocator([0])
    assert qp_obs.shape == (env.n_uavs, env._qp_obs_dim)

    next_link_obs, rewards, dones, info = env.step_qp(qp_actions(env.n_uavs))
    assert next_link_obs.shape == (env.n_uavs, 8)
    assert rewards.shape == (env.n_agents, 1)
    assert dones.shape == (env.n_agents,)
    assert np.allclose(rewards[env.link_agent_ids, 0], rewards[env.qp_agent_ids, 0])
    assert np.isclose(rewards[env.alloc_agent_idx, 0], np.mean(rewards[env.qp_agent_ids, 0]))
    assert np.allclose(info["individual_reward"], rewards[:, 0])
