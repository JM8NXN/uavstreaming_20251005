from argparse import Namespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from onpolicy.algorithms.iddpg.ddpg_continuous_agent import DDPGContinuousAgent  # noqa: E402
from onpolicy.utils.offpolicy_replay_buffer import OffPolicyReplayBuffer  # noqa: E402


class _ObsSpace:
    shape = (5,)


class Box:
    shape = (3,)
    low = np.zeros(3, dtype=np.float32)
    high = np.ones(3, dtype=np.float32)


def _args():
    return Namespace(
        hidden_size=16, layer_N=1, use_orthogonal=True, use_ReLU=True,
        use_feature_normalization=True, ddpg_actor_lr=3.0e-4,
        ddpg_critic_lr=3.0e-4, ddpg_batch_size=4, ddpg_tau=0.005,
        ddpg_exploration_noise=0.1, gamma=0.99, max_grad_norm=5.0,
        use_max_grad_norm=True, opti_eps=1.0e-5, weight_decay=0.0,
    )


def test_ddpg_actions_single_critic_update_and_round_trip(tmp_path):
    agent = DDPGContinuousAgent(_args(), _ObsSpace(), Box(), torch.device("cpu"))
    obs = np.zeros((8, 5), dtype=np.float32)
    deterministic = agent.select_actions(obs, deterministic=True)
    exploratory = agent.select_actions(obs, deterministic=False)
    assert np.all((0.0 <= deterministic) & (deterministic <= 1.0))
    assert np.all((0.0 <= exploratory) & (exploratory <= 1.0))
    assert not np.allclose(deterministic, exploratory)
    assert hasattr(agent, "critic") and not hasattr(agent, "critic1")

    replay = OffPolicyReplayBuffer(16, 5, 3, "float32")
    replay.add_batch(
        obs=obs, actions=np.full((8, 3), 1.0 / 3.0, dtype=np.float32),
        rewards=np.linspace(0.0, 1.0, 8, dtype=np.float32),
        next_obs=np.ones((8, 5), dtype=np.float32), dones=np.zeros(8, dtype=np.float32),
    )
    metrics = agent.train_step(replay)
    assert agent.update_count == 1
    assert all(np.isfinite(value) for value in metrics.values())
    checkpoint = tmp_path / "allocator_ddpg.pt"
    agent.save(str(checkpoint))
    restored = DDPGContinuousAgent(_args(), _ObsSpace(), Box(), torch.device("cpu"))
    restored.load(str(checkpoint))
    np.testing.assert_allclose(
        restored.select_actions(obs, deterministic=True),
        agent.select_actions(obs, deterministic=True),
    )
