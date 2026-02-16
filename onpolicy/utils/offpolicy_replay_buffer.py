import numpy as np
import torch


class OffPolicyReplayBuffer:
    """Simple uniform replay buffer for off-policy value-based learning."""

    def __init__(self, capacity, obs_dim, action_dim, action_dtype="int64"):
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self._set_action_dtype(action_dtype)

        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, self.action_dim), dtype=self.np_action_dtype)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)

        self.ptr = 0
        self.size = 0

    def __len__(self):
        return self.size

    def can_sample(self, batch_size):
        return self.size >= int(batch_size)

    def _set_action_dtype(self, action_dtype):
        key = str(action_dtype).lower()
        if key in ("int64", "long", "discrete"):
            self.np_action_dtype = np.int64
            self.torch_action_dtype = torch.long
        elif key in ("float32", "float", "continuous"):
            self.np_action_dtype = np.float32
            self.torch_action_dtype = torch.float32
        else:
            raise ValueError(f"Unsupported action_dtype: {action_dtype}")

    def add(self, obs, action, reward, next_obs, done):
        self.obs[self.ptr] = np.asarray(obs, dtype=np.float32)
        self.actions[self.ptr] = np.asarray(action, dtype=self.np_action_dtype)
        self.rewards[self.ptr] = float(reward)
        self.next_obs[self.ptr] = np.asarray(next_obs, dtype=np.float32)
        self.dones[self.ptr] = float(done)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add_batch(self, obs, actions, rewards, next_obs, dones):
        obs = np.asarray(obs, dtype=np.float32)
        actions = np.asarray(actions, dtype=self.np_action_dtype)
        rewards = np.asarray(rewards, dtype=np.float32).reshape(-1)
        next_obs = np.asarray(next_obs, dtype=np.float32)
        dones = np.asarray(dones, dtype=np.float32).reshape(-1)

        if obs.ndim != 2:
            raise ValueError(f"obs must be 2-D, got shape {obs.shape}")
        if next_obs.ndim != 2:
            raise ValueError(f"next_obs must be 2-D, got shape {next_obs.shape}")
        if actions.ndim != 2:
            raise ValueError(f"actions must be 2-D, got shape {actions.shape}")

        n = obs.shape[0]
        if n == 0:
            return

        if n >= self.capacity:
            obs = obs[-self.capacity :]
            actions = actions[-self.capacity :]
            rewards = rewards[-self.capacity :]
            next_obs = next_obs[-self.capacity :]
            dones = dones[-self.capacity :]
            n = self.capacity

        if not (actions.shape[0] == rewards.shape[0] == next_obs.shape[0] == dones.shape[0] == n):
            raise ValueError("batch dimensions are inconsistent")
        if obs.shape[1] != self.obs_dim or next_obs.shape[1] != self.obs_dim:
            raise ValueError("obs dimension mismatch")
        if actions.shape[1] != self.action_dim:
            raise ValueError("action dimension mismatch")

        idxs = (np.arange(n) + self.ptr) % self.capacity
        self.obs[idxs] = obs
        self.actions[idxs] = actions
        self.rewards[idxs] = rewards
        self.next_obs[idxs] = next_obs
        self.dones[idxs] = dones

        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size, device):
        if not self.can_sample(batch_size):
            raise ValueError(
                f"not enough samples in replay buffer: have {self.size}, need {batch_size}"
            )

        idx = np.random.randint(0, self.size, size=int(batch_size))
        batch = {
            "obs": torch.as_tensor(self.obs[idx], dtype=torch.float32, device=device),
            "actions": torch.as_tensor(self.actions[idx], dtype=self.torch_action_dtype, device=device),
            "rewards": torch.as_tensor(self.rewards[idx], dtype=torch.float32, device=device),
            "next_obs": torch.as_tensor(self.next_obs[idx], dtype=torch.float32, device=device),
            "dones": torch.as_tensor(self.dones[idx], dtype=torch.float32, device=device),
        }
        return batch
