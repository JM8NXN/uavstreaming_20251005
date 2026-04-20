import sys
import types
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")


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

if "wandb" not in sys.modules:
    wandb_module = types.ModuleType("wandb")
    wandb_module.run = None
    wandb_module.log = lambda *args, **kwargs: None
    sys.modules["wandb"] = wandb_module

from onpolicy.envs.env_wrappers import DummyVecEnv  # noqa: E402
from onpolicy.envs.uav.env_link_hier import UAVStreamLinkHierEnv  # noqa: E402
from onpolicy.algorithms.utils.distributions import Dirichlet  # noqa: E402
from onpolicy.runner.separated.uav_runner_hier_seq import UAVRunnerHierSeq  # noqa: E402


def _make_args(
    tmp_path,
    use_mappo_for_link_selection=False,
    time_allocation_mode="dirichlet",
    link_selection_mode="rl_topk",
):
    return Namespace(
        env_name="uavstreaming",
        scenario_name="chicago",
        movement_mode="ts",
        num_agents=3,
        episode_length=1,
        algorithm_name="rmappo",
        experiment_name="runner-test",
        seed=1,
        cuda=False,
        cuda_deterministic=False,
        n_training_threads=1,
        n_rollout_threads=1,
        n_eval_rollout_threads=1,
        n_render_rollout_threads=1,
        num_env_steps=1,
        user_name="test",
        wandb_name=None,
        use_wandb=False,
        use_obs_instead_of_state=False,
        share_policy=True,
        use_centralized_V=False,
        stacked_frames=1,
        use_stacked_frames=False,
        hidden_size=16,
        layer_N=1,
        actor_layer_N=1,
        critic_layer_N=1,
        use_ReLU=True,
        use_popart=False,
        use_valuenorm=True,
        use_feature_normalization=True,
        use_orthogonal=True,
        gain=0.01,
        use_naive_recurrent_policy=False,
        use_recurrent_policy=True,
        recurrent_N=1,
        data_chunk_length=1,
        lr=1.0e-4,
        lr_end=1.0e-4,
        critic_lr=1.0e-4,
        critic_lr_end=1.0e-4,
        opti_eps=1.0e-5,
        weight_decay=0.0,
        kl_threshold=0.01,
        ls_step=10,
        accept_ratio=0.5,
        ppo_epoch=1,
        use_clipped_value_loss=True,
        clip_param=0.2,
        num_mini_batch=1,
        entropy_coef=0.01,
        entropy_coef_start=0.01,
        entropy_coef_end=0.01,
        entropy_steps_end=1,
        use_linear_entropy_decay=False,
        value_loss_coef=0.5,
        use_max_grad_norm=True,
        max_grad_norm=0.5,
        use_gae=True,
        gamma=0.99,
        gae_lambda=0.95,
        use_proper_time_limits=False,
        use_huber_loss=True,
        use_value_active_masks=True,
        use_policy_active_masks=True,
        huber_delta=10.0,
        dqn_lr=1.0e-4,
        dqn_buffer_size=16,
        dqn_batch_size=4,
        dqn_learning_starts=1,
        dqn_train_interval=1,
        dqn_gradient_steps=1,
        train_interval=1,
        update_per_train=1,
        batch_size=4,
        tau=0.005,
        alpha=0.2,
        alpha_lr=3.0e-4,
        automatic_entropy_tuning=False,
        target_update_interval=1,
        actor_train_interval=1,
        use_linear_lr_decay=False,
        use_cosine_lr_decay=False,
        save_interval=100,
        log_interval=100,
        use_eval=False,
        eval_interval=100,
        eval_episodes=1,
        save_gifs=False,
        use_render=False,
        render_episodes=1,
        ifi=0.1,
        model_dir=None,
        eval_only=False,
        bitrate_profile="scene3",
        min_rate_margin=5.0,
        time_allocation_mode=time_allocation_mode,
        fixed_alpha=1.0,
        relay_mode="on",
        tile_split_mode="split",
        link_selection_mode=link_selection_mode,
        link_candidate_count=2,
        use_mappo_for_link_selection=use_mappo_for_link_selection,
        alpha_min=1.0,
        alpha_bins=5,
        alpha_max=10.0,
        residual_mix=0.35,
        allocator_softmax_temp=1.0,
        weight_temp_jit=0.4,
        weight_space_jit=1.0,
        stall_penalty=15.0,
        area_side=1000.0,
        uav_speed_mps=5.0,
        theta_H_deg=100.0,
        phi_S_deg=70.0,
        phi_N_deg=10.0,
        carrier_frequency=2.0e9,
        total_bandwidth=20.0e6,
        uav_tx_psd_mw_per_mhz=5.0,
        cost_gae_lambda=-1.0,
    )


def _make_runner(
    tmp_path,
    use_mappo_for_link_selection=False,
    time_allocation_mode="dirichlet",
    link_selection_mode="rl_topk",
):
    args = _make_args(
        tmp_path,
        use_mappo_for_link_selection=use_mappo_for_link_selection,
        time_allocation_mode=time_allocation_mode,
        link_selection_mode=link_selection_mode,
    )
    envs = DummyVecEnv([lambda: UAVStreamLinkHierEnv(args)])
    config = {
        "all_args": args,
        "envs": envs,
        "eval_envs": None,
        "num_agents": len(envs.action_space),
        "device": torch.device("cpu"),
        "run_dir": Path(tmp_path),
    }
    runner = UAVRunnerHierSeq(config)
    return runner, envs


@pytest.mark.parametrize("use_link_mappo", [False, True])
def test_link_stage_share_obs_switches_between_local_and_global(tmp_path, use_link_mappo):
    runner, envs = _make_runner(tmp_path, use_mappo_for_link_selection=use_link_mappo)
    try:
        link_obs = runner.warmup()
        expected_global = link_obs.reshape(runner.n_rollout_threads, -1)

        for local_idx, agent_id in enumerate(runner.link_agent_ids):
            if use_link_mappo:
                assert np.allclose(runner.buffer[agent_id].share_obs[0], expected_global)
            else:
                assert np.allclose(runner.buffer[agent_id].share_obs[0], link_obs[:, local_idx])

        alloc_obs = envs.step_link(np.zeros((runner.n_rollout_threads, runner.n_uavs, 1), dtype=np.int64))
        runner._collect_group(0, alloc_obs, [runner.alloc_agent_id])
        assert np.allclose(runner.buffer[runner.alloc_agent_id].share_obs[0], alloc_obs)

        qp_obs = envs.step_allocator(
            np.full(
                (runner.n_rollout_threads, runner.n_uavs),
                1.0 / runner.n_uavs,
                dtype=np.float32,
            )
        )
        runner._collect_group(0, qp_obs, runner.qp_agent_ids)
        for local_idx, agent_id in enumerate(runner.qp_agent_ids):
            assert np.allclose(runner.buffer[agent_id].share_obs[0], qp_obs[:, local_idx])
    finally:
        envs.close()


@pytest.mark.parametrize("use_link_mappo", [False, True])
def test_one_step_hier_runner_smoke(tmp_path, use_link_mappo):
    runner, envs = _make_runner(tmp_path, use_mappo_for_link_selection=use_link_mappo)
    try:
        link_obs = runner.warmup()
        link_data = runner._collect_group(0, link_obs, runner.link_agent_ids)
        stage_obs = np.asarray(envs.step_link(link_data["actions_env"]), dtype=np.float32)

        runner._insert_pending_allocator(stage_obs)
        alloc_data = runner._collect_group(0, stage_obs, [runner.alloc_agent_id])
        qp_obs = np.asarray(envs.step_allocator(alloc_data["actions_env"]), dtype=np.float32)

        runner._insert_pending_qp(qp_obs)
        qp_data = runner._collect_group(0, qp_obs, runner.qp_agent_ids)
        next_link_obs, rewards, dones, _infos = envs.step_qp(qp_data["actions_env"])
        next_link_obs = np.asarray(next_link_obs, dtype=np.float32)
        rewards = np.asarray(rewards, dtype=np.float32)
        dones = np.asarray(dones, dtype=bool)

        runner._insert_link_transitions(link_data, next_link_obs, rewards, dones)
        runner._record_pending_allocator(alloc_data, rewards, dones)
        runner._record_pending_qp(qp_data, rewards, dones)
        runner._flush_pending_terminal()

        runner.compute()
        train_infos = runner.train()

        assert len(train_infos) == runner.num_agents
        for info in train_infos:
            assert info is not None
    finally:
        envs.close()


def test_rl_score_assigns_link_role_and_all_link_action_space(tmp_path):
    runner, envs = _make_runner(tmp_path, link_selection_mode="rl_score")
    try:
        assert runner.policy[runner.link_agent_ids[0]].actor._use_all_link_scorer is True
        assert envs.action_space[0].n == runner.n_uavs
        link_obs = runner.warmup()
        assert link_obs.shape[-1] == runner.n_uavs * 5
    finally:
        envs.close()


def test_dirichlet_allocator_uses_specialized_policy_head(tmp_path):
    runner, envs = _make_runner(
        tmp_path,
        time_allocation_mode="dirichlet",
    )
    try:
        alloc_head = runner.policy[runner.alloc_agent_id].actor.act
        assert alloc_head.dirichlet_box
        assert isinstance(alloc_head.action_out, Dirichlet)

        for agent_id in runner.link_agent_ids + runner.qp_agent_ids:
            assert not runner.policy[agent_id].actor.act.dirichlet_box
    finally:
        envs.close()


def test_one_step_hier_runner_smoke_with_dirichlet_allocator(tmp_path):
    runner, envs = _make_runner(
        tmp_path,
        time_allocation_mode="dirichlet",
    )
    try:
        link_obs = runner.warmup()
        link_data = runner._collect_group(0, link_obs, runner.link_agent_ids)
        stage_obs = np.asarray(envs.step_link(link_data["actions_env"]), dtype=np.float32)

        runner._insert_pending_allocator(stage_obs)
        alloc_data = runner._collect_group(0, stage_obs, [runner.alloc_agent_id])
        qp_obs = np.asarray(envs.step_allocator(alloc_data["actions_env"]), dtype=np.float32)

        runner._insert_pending_qp(qp_obs)
        qp_data = runner._collect_group(0, qp_obs, runner.qp_agent_ids)
        next_link_obs, rewards, dones, _infos = envs.step_qp(qp_data["actions_env"])
        next_link_obs = np.asarray(next_link_obs, dtype=np.float32)
        rewards = np.asarray(rewards, dtype=np.float32)
        dones = np.asarray(dones, dtype=bool)

        runner._insert_link_transitions(link_data, next_link_obs, rewards, dones)
        runner._record_pending_allocator(alloc_data, rewards, dones)
        runner._record_pending_qp(qp_data, rewards, dones)
        runner._flush_pending_terminal()

        runner.compute()
        train_infos = runner.train()

        assert len(train_infos) == runner.num_agents
        for info in train_infos:
            assert info is not None
    finally:
        envs.close()


def test_greedy_link_residual_dirichlet_uses_allocator_and_qp_only(tmp_path):
    runner, envs = _make_runner(
        tmp_path,
        time_allocation_mode="dirichlet",
        link_selection_mode="greedy_best",
    )
    try:
        assert runner.link_agent_ids == []
        assert runner.alloc_agent_id == 0
        assert runner.qp_agent_ids == [1, 2, 3]
        assert runner.num_agents == 4

        alloc_head = runner.policy[runner.alloc_agent_id].actor.act
        assert alloc_head.dirichlet_box
        assert isinstance(alloc_head.action_out, Dirichlet)

        alloc_obs = runner.warmup()
        assert alloc_obs.shape[1] == envs.observation_space[runner.alloc_agent_id].shape[0]
    finally:
        envs.close()


def test_one_step_greedy_link_dirichlet_allocator_runner_smoke(tmp_path):
    runner, envs = _make_runner(
        tmp_path,
        time_allocation_mode="dirichlet",
        link_selection_mode="greedy_best",
    )
    try:
        alloc_obs = runner.warmup()

        runner._insert_pending_allocator(alloc_obs)
        alloc_data = runner._collect_group(0, alloc_obs, [runner.alloc_agent_id])
        qp_obs = np.asarray(envs.step_allocator(alloc_data["actions_env"]), dtype=np.float32)

        runner._insert_pending_qp(qp_obs)
        qp_data = runner._collect_group(0, qp_obs, runner.qp_agent_ids)
        next_alloc_obs, rewards, dones, _infos = envs.step_qp(qp_data["actions_env"])
        next_alloc_obs = np.asarray(next_alloc_obs, dtype=np.float32)
        rewards = np.asarray(rewards, dtype=np.float32)
        dones = np.asarray(dones, dtype=bool)

        runner._record_pending_allocator(alloc_data, rewards, dones)
        runner._record_pending_qp(qp_data, rewards, dones)
        runner._flush_pending_terminal()

        runner.compute()
        train_infos = runner.train()

        assert len(train_infos) == runner.num_agents
        assert next_alloc_obs.shape[1] == envs.observation_space[runner.alloc_agent_id].shape[0]
        for info in train_infos:
            assert info is not None
    finally:
        envs.close()
