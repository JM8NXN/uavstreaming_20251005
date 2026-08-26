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
from onpolicy.runner.sac.uav_rmappo_sac_hier_runner import UAVRMAPPOSACHierRunner  # noqa: E402


def _make_args(tmp_path, model_dir=None, algorithm_name="rmappo_sac_alloc"):
    return Namespace(
        env_name="uavstreaming",
        scenario_name="chicago",
        movement_mode="ts",
        num_agents=3,
        episode_length=1,
        algorithm_name=algorithm_name,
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
        save_interval=100,
        log_interval=100,
        use_eval=False,
        eval_interval=100,
        eval_episodes=1,
        eval_seed_base=None,
        save_gifs=False,
        use_render=False,
        render_episodes=1,
        ifi=0.1,
        model_dir=model_dir,
        eval_only=False,
        bitrate_profile="scene3",
        min_rate_margin=5.0,
        time_allocation_mode="dirichlet",
        fixed_alpha=1.0,
        relay_mode="on",
        tile_split_mode="split",
        link_selection_mode="rl_score",
        use_mappo_for_link_selection=False,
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
        sac_actor_lr=3.0e-4,
        sac_critic_lr=3.0e-4,
        sac_alpha_lr=3.0e-4,
        sac_buffer_size=16,
        sac_batch_size=1,
        sac_learning_starts=1,
        sac_train_interval=1,
        sac_gradient_steps=1,
        sac_tau=0.005,
        sac_init_alpha=0.2,
        sac_auto_alpha=True,
        sac_target_entropy_scale=1.0,
        sac_log_std_min=-20.0,
        sac_log_std_max=2.0,
        sac_policy_update_interval=1,
        ddpg_actor_lr=3.0e-4,
        ddpg_critic_lr=3.0e-4,
        ddpg_buffer_size=16,
        ddpg_batch_size=1,
        ddpg_learning_starts=1,
        ddpg_train_interval=1,
        ddpg_gradient_steps=1,
        ddpg_tau=0.005,
        ddpg_exploration_noise=0.1,
    )


def _make_runner(tmp_path, model_dir=None, algorithm_name="rmappo_sac_alloc"):
    args = _make_args(tmp_path, model_dir=model_dir, algorithm_name=algorithm_name)
    envs = DummyVecEnv([lambda: UAVStreamLinkHierEnv(args)])
    config = {
        "all_args": args,
        "envs": envs,
        "eval_envs": None,
        "num_agents": len(envs.action_space),
        "device": torch.device("cpu"),
        "run_dir": Path(tmp_path),
    }
    runner = UAVRMAPPOSACHierRunner(config)
    return runner, envs


def _roll_one_step(runner, envs):
    link_obs = runner.warmup()
    link_data = runner._collect_group(0, link_obs, runner.link_agent_ids)
    alloc_obs = np.asarray(envs.step_link(link_data["actions_env"]), dtype=np.float32)

    runner._finalize_pending_allocator(alloc_obs)
    alloc_actions = runner.alloc_agent.select_actions(
        alloc_obs,
        deterministic=False,
        random_actions=True,
    )
    qp_obs = np.asarray(envs.step_allocator(alloc_actions), dtype=np.float32)

    runner._insert_pending_qp(qp_obs)
    qp_data = runner._collect_group(0, qp_obs, runner.qp_agent_ids)
    next_link_obs, rewards, dones, _infos = envs.step_qp(qp_data["actions_env"])
    next_link_obs = np.asarray(next_link_obs, dtype=np.float32)
    rewards = np.asarray(rewards, dtype=np.float32)
    dones = np.asarray(dones, dtype=bool)

    runner._insert_link_transitions(link_data, next_link_obs, rewards, dones)
    runner._record_pending_allocator(alloc_obs, alloc_actions, rewards[:, :, 0], dones)
    runner._record_pending_qp(qp_data, rewards, dones)

    return next_link_obs, rewards, dones


def test_rmappo_sac_alloc_one_step_smoke_and_train(tmp_path):
    runner, envs = _make_runner(tmp_path)
    try:
        _next_link_obs, _rewards, _dones = _roll_one_step(runner, envs)
        runner._flush_pending_terminal()

        allocator_info = runner._maybe_train_allocator()
        runner.compute()
        train_infos = runner.train()

        assert len(runner.alloc_buffer) == runner.n_rollout_threads
        assert "loss_actor/allocator" in allocator_info
        assert len(train_infos) == runner.num_agents
        for info in train_infos:
            assert info is not None
    finally:
        envs.close()


def test_rmappo_sac_alloc_flushes_terminal_allocator_transition(tmp_path):
    runner, envs = _make_runner(tmp_path)
    try:
        _roll_one_step(runner, envs)
        assert len(runner.alloc_buffer) == 0

        runner._flush_pending_terminal()

        assert len(runner.alloc_buffer) == runner.n_rollout_threads
        np.testing.assert_allclose(runner.alloc_buffer.dones[: len(runner.alloc_buffer)], 1.0)
    finally:
        envs.close()


def test_rmappo_sac_alloc_save_and_restore(tmp_path):
    runner, envs = _make_runner(tmp_path)
    try:
        _roll_one_step(runner, envs)
        runner._flush_pending_terminal()
        _ = runner._maybe_train_allocator()
        runner.save()

        restored_runner, restored_envs = _make_runner(tmp_path, model_dir=runner.save_dir)
        try:
            assert Path(runner.save_dir, "allocator_sac.pt").exists()
            original_state = runner.alloc_agent.actor.state_dict()
            restored_state = restored_runner.alloc_agent.actor.state_dict()
            assert original_state.keys() == restored_state.keys()
            for key in original_state:
                assert torch.allclose(original_state[key], restored_state[key])
        finally:
            restored_envs.close()
    finally:
        envs.close()


def test_rmappo_ddpg_alloc_reuses_hybrid_runner_and_single_critic(tmp_path):
    runner, envs = _make_runner(tmp_path, algorithm_name="rmappo_ddpg_alloc")
    try:
        _roll_one_step(runner, envs)
        runner._flush_pending_terminal()
        allocator_info = runner._maybe_train_allocator()
        assert runner.allocator_algorithm == "ddpg"
        assert hasattr(runner.alloc_agent, "critic")
        assert not hasattr(runner.alloc_agent, "critic1")
        assert "loss_critic/allocator" in allocator_info
        runner.save()
        assert Path(runner.save_dir, "allocator_ddpg.pt").exists()
        restored_runner, restored_envs = _make_runner(
            tmp_path, model_dir=runner.save_dir, algorithm_name="rmappo_ddpg_alloc"
        )
        try:
            for key, value in runner.alloc_agent.actor.state_dict().items():
                assert torch.allclose(value, restored_runner.alloc_agent.actor.state_dict()[key])
        finally:
            restored_envs.close()
    finally:
        envs.close()
