import numpy as np
import torch


class PrioritizedReplayBuffer:
    """Proportional prioritized replay buffer backed by a sum tree."""

    def __init__(
        self,
        capacity,
        obs_dim,
        action_dim,
        action_dtype="int64",
        alpha=0.6,
        eps=1e-6,
    ):
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.alpha = float(alpha)
        self.eps = float(eps)
        self._set_action_dtype(action_dtype)

        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, self.action_dim), dtype=self.np_action_dtype)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)
        self.discounts = np.zeros((self.capacity,), dtype=np.float32)
        self.priorities = np.zeros((self.capacity,), dtype=np.float32)

        self._tree_capacity = 1
        while self._tree_capacity < self.capacity:
            self._tree_capacity <<= 1
        self._tree_offset = self._tree_capacity
        self._priority_tree = np.zeros((2 * self._tree_capacity,), dtype=np.float32)

        self.ptr = 0
        self.size = 0
        self.max_priority = 1.0

    def __len__(self):
        return self.size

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

    def _scaled_priority(self, priorities):
        clipped = np.maximum(np.asarray(priorities, dtype=np.float32), self.eps)
        return np.power(clipped, self.alpha, dtype=np.float32)

    def _set_scaled_priorities(self, indices, scaled_priorities):
        if indices.size == 0:
            return

        tree_indices = np.asarray(indices, dtype=np.int64).reshape(-1) + self._tree_offset
        self._priority_tree[tree_indices] = np.asarray(scaled_priorities, dtype=np.float32).reshape(-1)

        parent_indices = tree_indices // 2
        while parent_indices.size > 0:
            parent_indices = np.unique(parent_indices[parent_indices > 0])
            if parent_indices.size == 0:
                break
            left = parent_indices * 2
            self._priority_tree[parent_indices] = (
                self._priority_tree[left] + self._priority_tree[left + 1]
            )
            parent_indices = parent_indices // 2

    def _total_priority(self):
        return float(self._priority_tree[1])

    def _sample_indices(self, batch_size):
        masses = np.random.random(size=int(batch_size)).astype(np.float64) * self._total_priority()
        tree_indices = np.ones(int(batch_size), dtype=np.int64)

        while np.any(tree_indices < self._tree_offset):
            left = tree_indices * 2
            left_sum = self._priority_tree[left]
            go_right = masses >= left_sum
            tree_indices = np.where(go_right, left + 1, left)
            masses = np.where(go_right, masses - left_sum, masses)

        return tree_indices - self._tree_offset

    def can_sample(self, batch_size):
        return self.size >= int(batch_size)

    def add_batch(self, obs, actions, rewards, next_obs, dones, discounts):
        obs = np.asarray(obs, dtype=np.float32)
        actions = np.asarray(actions, dtype=self.np_action_dtype)
        rewards = np.asarray(rewards, dtype=np.float32).reshape(-1)
        next_obs = np.asarray(next_obs, dtype=np.float32)
        dones = np.asarray(dones, dtype=np.float32).reshape(-1)
        discounts = np.asarray(discounts, dtype=np.float32).reshape(-1)

        if obs.ndim != 2 or next_obs.ndim != 2 or actions.ndim != 2:
            raise ValueError("obs, next_obs, and actions must be 2-D arrays.")

        n = obs.shape[0]
        if n == 0:
            return

        if n >= self.capacity:
            obs = obs[-self.capacity :]
            actions = actions[-self.capacity :]
            rewards = rewards[-self.capacity :]
            next_obs = next_obs[-self.capacity :]
            dones = dones[-self.capacity :]
            discounts = discounts[-self.capacity :]
            n = self.capacity

        if not (
            actions.shape[0]
            == rewards.shape[0]
            == next_obs.shape[0]
            == dones.shape[0]
            == discounts.shape[0]
            == n
        ):
            raise ValueError("batch dimensions are inconsistent")
        if obs.shape[1] != self.obs_dim or next_obs.shape[1] != self.obs_dim:
            raise ValueError("obs dimension mismatch")
        if actions.shape[1] != self.action_dim:
            raise ValueError("action dimension mismatch")

        idxs = (np.arange(n, dtype=np.int64) + self.ptr) % self.capacity
        self.obs[idxs] = obs
        self.actions[idxs] = actions
        self.rewards[idxs] = rewards
        self.next_obs[idxs] = next_obs
        self.dones[idxs] = dones
        self.discounts[idxs] = discounts
        self.priorities[idxs] = self.max_priority
        self._set_scaled_priorities(
            idxs,
            np.full((n,), self._scaled_priority(self.max_priority), dtype=np.float32),
        )

        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size, device, beta=0.4):
        if not self.can_sample(batch_size):
            raise ValueError(
                f"not enough samples in replay buffer: have {self.size}, need {batch_size}"
            )

        valid_priorities = np.asarray(self.priorities[: self.size], dtype=np.float64)
        scaled = np.power(np.maximum(valid_priorities, self.eps), self.alpha)
        total_priority = float(np.sum(scaled))

        if (not np.isfinite(total_priority)) or total_priority <= 0.0:
            probs = np.full((self.size,), 1.0 / float(self.size), dtype=np.float64)
        else:
            probs = scaled / total_priority
            probs = np.where(np.isfinite(probs), probs, 0.0)
            prob_sum = float(np.sum(probs))
            if prob_sum <= 0.0:
                probs = np.full((self.size,), 1.0 / float(self.size), dtype=np.float64)
            else:
                probs = probs / prob_sum

        indices = np.random.choice(self.size, size=int(batch_size), replace=True, p=probs)
        sampled_probs = np.maximum(probs[indices], self.eps)
        weights = np.power(self.size * sampled_probs, -float(beta))
        max_weight = float(np.max(weights))
        if (not np.isfinite(max_weight)) or max_weight <= 0.0:
            weights = np.ones_like(weights, dtype=np.float64)
        else:
            weights = weights / max_weight

        batch = {
            "obs": torch.as_tensor(self.obs[indices], dtype=torch.float32, device=device),
            "actions": torch.as_tensor(
                self.actions[indices], dtype=self.torch_action_dtype, device=device
            ),
            "rewards": torch.as_tensor(self.rewards[indices], dtype=torch.float32, device=device),
            "next_obs": torch.as_tensor(self.next_obs[indices], dtype=torch.float32, device=device),
            "dones": torch.as_tensor(self.dones[indices], dtype=torch.float32, device=device),
            "discounts": torch.as_tensor(self.discounts[indices], dtype=torch.float32, device=device),
            "weights": torch.as_tensor(weights, dtype=torch.float32, device=device),
            "indices": indices,
        }
        return batch

    def update_priorities(self, indices, priorities):
        indices = np.asarray(indices, dtype=np.int64).reshape(-1)
        priorities = np.asarray(priorities, dtype=np.float32).reshape(-1)
        if indices.shape[0] != priorities.shape[0]:
            raise ValueError("indices and priorities must have the same length")

        clipped = np.maximum(priorities, self.eps)
        self.priorities[indices] = clipped
        self._set_scaled_priorities(indices, self._scaled_priority(clipped))
        self.max_priority = max(self.max_priority, float(np.max(clipped)))
