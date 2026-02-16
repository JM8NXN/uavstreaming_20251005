import numpy as np
import torch
import torch.nn as nn


class BranchingQNetwork(nn.Module):
    """Dueling branching Q-network for MultiDiscrete actions."""

    def __init__(
        self,
        obs_dim,
        action_dims,
        hidden_size=128,
        layer_N=1,
        use_orthogonal=True,
        use_relu=True,
        use_feature_normalization=True,
    ):
        super().__init__()

        self.obs_dim = int(obs_dim)
        self.action_dims = [int(a) for a in action_dims]
        self.hidden_size = int(hidden_size)
        self.layer_N = int(layer_N)
        self.use_relu = bool(use_relu)
        self.use_feature_normalization = bool(use_feature_normalization)

        self.weight_init = nn.init.orthogonal_ if use_orthogonal else nn.init.xavier_uniform_
        self.gain = nn.init.calculate_gain("relu" if self.use_relu else "tanh")

        if self.use_feature_normalization:
            self.input_norm = nn.LayerNorm(self.obs_dim)

        self.input_layer = self._make_block(self.obs_dim, self.hidden_size)
        self.hidden_layers = nn.ModuleList(
            [self._make_block(self.hidden_size, self.hidden_size) for _ in range(self.layer_N)]
        )

        self.value_head = self._make_linear(self.hidden_size, 1)
        self.adv_heads = nn.ModuleList(
            [self._make_linear(self.hidden_size, act_dim) for act_dim in self.action_dims]
        )

    def _make_linear(self, in_dim, out_dim):
        layer = nn.Linear(in_dim, out_dim)
        self.weight_init(layer.weight.data, gain=self.gain)
        nn.init.constant_(layer.bias.data, 0)
        return layer

    def _make_block(self, in_dim, out_dim):
        activation = nn.ReLU() if self.use_relu else nn.Tanh()
        return nn.Sequential(
            self._make_linear(in_dim, out_dim),
            activation,
            nn.LayerNorm(out_dim),
        )

    def encode(self, obs):
        x = obs
        if self.use_feature_normalization:
            x = self.input_norm(x)
        x = self.input_layer(x)
        for block in self.hidden_layers:
            x = block(x)
        return x

    def forward(self, obs):
        features = self.encode(obs)
        value = self.value_head(features)

        q_branches = []
        for adv_head in self.adv_heads:
            advantage = adv_head(features)
            q_branch = value + advantage - advantage.mean(dim=-1, keepdim=True)
            q_branches.append(q_branch)
        return q_branches

    def select_action(self, obs, epsilon=0.0):
        """Return action array of shape [batch, num_branches]."""
        if obs.ndim != 2:
            raise ValueError(f"obs must be 2-D [batch, obs_dim], got shape={tuple(obs.shape)}")

        with torch.no_grad():
            q_branches = self.forward(obs)
            greedy_actions = [torch.argmax(q, dim=1).cpu().numpy() for q in q_branches]

        greedy_actions = np.stack(greedy_actions, axis=1).astype(np.int64)
        if epsilon <= 0.0:
            return greedy_actions

        batch_size = greedy_actions.shape[0]
        random_actions = np.stack(
            [
                np.random.randint(0, self.action_dims[i], size=batch_size, dtype=np.int64)
                for i in range(len(self.action_dims))
            ],
            axis=1,
        )
        explore_mask = (np.random.rand(batch_size, 1) < float(epsilon))
        return np.where(explore_mask, random_actions, greedy_actions)

    def q_total(self, obs, actions):
        """Compute summed Q(s,a) across branches for given actions."""
        q_branches = self.forward(obs)
        q_total = torch.zeros((obs.shape[0],), dtype=obs.dtype, device=obs.device)

        for branch_idx, q_branch in enumerate(q_branches):
            a = actions[:, branch_idx].long().unsqueeze(1)
            q_total = q_total + q_branch.gather(1, a).squeeze(1)

        return q_total, q_branches
