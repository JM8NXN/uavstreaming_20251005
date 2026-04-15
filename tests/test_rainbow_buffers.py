import numpy as np
import pytest

from onpolicy.utils.n_step_buffer import NStepTransitionAccumulator


def test_prioritized_replay_buffer_sampling_weights_match_priorities():
    torch = pytest.importorskip("torch")
    from onpolicy.utils.prioritized_replay_buffer import PrioritizedReplayBuffer

    buffer = PrioritizedReplayBuffer(
        capacity=8,
        obs_dim=2,
        action_dim=1,
        alpha=0.6,
    )

    obs = np.arange(8, dtype=np.float32).reshape(4, 2)
    actions = np.arange(4, dtype=np.int64).reshape(4, 1)
    rewards = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    next_obs = obs + 10.0
    dones = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    discounts = np.array([0.9, 0.9, 0.0, 0.9], dtype=np.float32)
    priorities = np.array([1.0, 2.0, 4.0, 8.0], dtype=np.float32)

    buffer.add_batch(obs, actions, rewards, next_obs, dones, discounts)
    buffer.update_priorities(np.arange(4), priorities)

    np.random.seed(7)
    batch = buffer.sample(batch_size=6, device=torch.device("cpu"), beta=0.4)

    scaled = priorities ** 0.6
    probs = scaled / np.sum(scaled)
    sampled_probs = probs[batch["indices"]]
    expected_weights = np.power(len(priorities) * sampled_probs, -0.4)
    expected_weights = expected_weights / np.max(expected_weights)

    np.testing.assert_array_equal(batch["indices"] < 4, np.ones(6, dtype=bool))
    np.testing.assert_allclose(batch["obs"].cpu().numpy(), obs[batch["indices"]])
    np.testing.assert_allclose(batch["actions"].cpu().numpy(), actions[batch["indices"]])
    np.testing.assert_allclose(batch["weights"].cpu().numpy(), expected_weights, rtol=1e-6, atol=1e-6)


def test_n_step_accumulator_terminal_flush_matches_expected_returns():
    acc = NStepTransitionAccumulator(n_step=3, gamma=0.9)

    obs = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    actions = np.array([[10], [11], [12], [13]], dtype=np.int64)
    rewards = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    next_obs = np.array([[1.0], [2.0], [3.0], [4.0]], dtype=np.float32)
    dones = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    stream_ids = np.zeros((4,), dtype=np.int64)

    out = acc.add_batch(obs, actions, rewards, next_obs, dones, stream_ids)

    assert out is not None
    np.testing.assert_allclose(out["obs"], np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32))
    np.testing.assert_allclose(out["actions"], np.array([[10], [11], [12], [13]], dtype=np.int64))
    np.testing.assert_allclose(
        out["rewards"],
        np.array(
            [
                1.0 + 0.9 * 2.0 + 0.9**2 * 3.0,
                2.0 + 0.9 * 3.0 + 0.9**2 * 4.0,
                3.0 + 0.9 * 4.0,
                4.0,
            ],
            dtype=np.float32,
        ),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        out["next_obs"],
        np.array([[3.0], [0.0], [0.0], [0.0]], dtype=np.float32),
    )
    np.testing.assert_allclose(out["dones"], np.array([0.0, 1.0, 1.0, 1.0], dtype=np.float32))
    np.testing.assert_allclose(out["discounts"], np.array([0.9**3, 0.0, 0.0, 0.0], dtype=np.float32))


def test_n_step_accumulator_keeps_streams_independent():
    acc = NStepTransitionAccumulator(n_step=2, gamma=0.5)

    obs = np.array([[0.0], [10.0], [1.0], [11.0]], dtype=np.float32)
    actions = np.array([[0], [10], [1], [11]], dtype=np.int64)
    rewards = np.array([1.0, 5.0, 2.0, 6.0], dtype=np.float32)
    next_obs = np.array([[1.0], [11.0], [2.0], [12.0]], dtype=np.float32)
    dones = np.zeros((4,), dtype=np.float32)
    stream_ids = np.array([0, 1, 0, 1], dtype=np.int64)

    out = acc.add_batch(obs, actions, rewards, next_obs, dones, stream_ids)

    assert out is not None
    np.testing.assert_allclose(out["obs"], np.array([[0.0], [10.0]], dtype=np.float32))
    np.testing.assert_allclose(out["actions"], np.array([[0], [10]], dtype=np.int64))
    np.testing.assert_allclose(
        out["rewards"],
        np.array([1.0 + 0.5 * 2.0, 5.0 + 0.5 * 6.0], dtype=np.float32),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(out["next_obs"], np.array([[2.0], [12.0]], dtype=np.float32))
    np.testing.assert_allclose(out["dones"], np.array([0.0, 0.0], dtype=np.float32))
    np.testing.assert_allclose(out["discounts"], np.array([0.25, 0.25], dtype=np.float32))
