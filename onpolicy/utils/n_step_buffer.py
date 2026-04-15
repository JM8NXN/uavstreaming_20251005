import numpy as np


class _StreamRingBuffer:
    __slots__ = (
        "capacity",
        "gamma",
        "gamma_powers",
        "obs",
        "actions",
        "next_obs",
        "rewards",
        "dones",
        "head",
        "length",
    )

    def __init__(self, capacity, gamma, obs_shape, action_shape, action_dtype):
        self.capacity = int(capacity)
        self.gamma = float(gamma)
        self.gamma_powers = np.power(self.gamma, np.arange(self.capacity + 1), dtype=np.float64)
        self.obs = np.zeros((self.capacity,) + tuple(obs_shape), dtype=np.float32)
        self.actions = np.zeros((self.capacity,) + tuple(action_shape), dtype=action_dtype)
        self.next_obs = np.zeros((self.capacity,) + tuple(obs_shape), dtype=np.float32)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.bool_)
        self.head = 0
        self.length = 0

    def append(self, obs, action, reward, next_obs, done):
        if self.length >= self.capacity:
            raise RuntimeError("n-step ring buffer overflow")

        tail = (self.head + self.length) % self.capacity
        self.obs[tail] = obs
        self.actions[tail] = action
        self.next_obs[tail] = next_obs
        self.rewards[tail] = reward
        self.dones[tail] = done
        self.length += 1

    def emit(self):
        if self.length <= 0:
            raise RuntimeError("cannot emit from an empty n-step buffer")

        first_obs = self.obs[self.head].copy()
        first_action = self.actions[self.head].copy()

        reward_sum = 0.0
        done = False
        steps = 0
        tail_idx = self.head

        for offset in range(self.length):
            idx = (self.head + offset) % self.capacity
            reward_sum += float(self.gamma_powers[offset]) * float(self.rewards[idx])
            steps += 1
            tail_idx = idx
            done = bool(self.dones[idx])
            if done or steps >= self.capacity:
                break

        bootstrap_discount = 0.0 if done else float(self.gamma_powers[steps])
        emitted_next_obs = (
            np.zeros_like(first_obs, dtype=np.float32)
            if done
            else self.next_obs[tail_idx].copy()
        )

        self.head = (self.head + 1) % self.capacity
        self.length -= 1

        return (
            first_obs,
            first_action,
            float(reward_sum),
            emitted_next_obs,
            float(done),
            float(bootstrap_discount),
        )


class NStepTransitionAccumulator:
    """Convert 1-step transitions into n-step returns per independent stream."""

    def __init__(self, n_step, gamma):
        self.n_step = max(1, int(n_step))
        self.gamma = float(gamma)
        self._buffers = {}

    def _get_buffer(self, stream_id, obs_row, action_row):
        if stream_id not in self._buffers:
            self._buffers[stream_id] = _StreamRingBuffer(
                capacity=self.n_step,
                gamma=self.gamma,
                obs_shape=obs_row.shape,
                action_shape=action_row.shape,
                action_dtype=action_row.dtype,
            )
        return self._buffers[stream_id]

    def add_batch(self, obs, actions, rewards, next_obs, dones, stream_ids):
        obs = np.asarray(obs, dtype=np.float32)
        actions = np.asarray(actions)
        rewards = np.asarray(rewards, dtype=np.float32).reshape(-1)
        next_obs = np.asarray(next_obs, dtype=np.float32)
        dones = np.asarray(dones, dtype=np.float32).reshape(-1)
        stream_ids = np.asarray(stream_ids, dtype=np.int64).reshape(-1)

        batch_size = obs.shape[0]
        if batch_size == 0:
            return None
        if not (
            actions.shape[0]
            == rewards.shape[0]
            == next_obs.shape[0]
            == dones.shape[0]
            == stream_ids.shape[0]
            == batch_size
        ):
            raise ValueError("batch dimensions are inconsistent")

        emitted = []
        for idx in range(batch_size):
            sid = int(stream_ids[idx])
            buf = self._get_buffer(sid, obs[idx], actions[idx])
            buf.append(
                obs[idx],
                actions[idx],
                float(rewards[idx]),
                next_obs[idx],
                bool(dones[idx]),
            )

            if buf.length >= self.n_step:
                emitted.append(buf.emit())

            if bool(dones[idx]):
                while buf.length > 0:
                    emitted.append(buf.emit())

        if not emitted:
            return None

        out_obs, out_actions, out_rewards, out_next_obs, out_dones, out_discounts = zip(*emitted)
        return {
            "obs": np.asarray(out_obs, dtype=np.float32),
            "actions": np.asarray(out_actions),
            "rewards": np.asarray(out_rewards, dtype=np.float32),
            "next_obs": np.asarray(out_next_obs, dtype=np.float32),
            "dones": np.asarray(out_dones, dtype=np.float32),
            "discounts": np.asarray(out_discounts, dtype=np.float32),
        }
