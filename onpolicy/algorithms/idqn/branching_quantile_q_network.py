import numpy as np
import torch
import torch.nn as nn


class BranchingQuantileQNetwork(nn.Module):
    """Branching quantile Q-network for Discrete/MultiDiscrete actions."""

    def __init__(
        self,
        obs_dim,
        action_dims,
        num_quantiles=32,
        hidden_size=128,
        layer_N=1,
        use_orthogonal=True,
        use_relu=True,
        use_feature_normalization=True,
    ):
        super().__init__()

        self.obs_dim = int(obs_dim)
        self.action_dims = [int(a) for a in action_dims]
        self.num_quantiles = int(num_quantiles)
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

        self.quantile_heads = nn.ModuleList(
            [
                self._make_linear(self.hidden_size, self.num_quantiles * act_dim)
                for act_dim in self.action_dims
            ]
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
        out = []
        for head, act_dim in zip(self.quantile_heads, self.action_dims):
            q = head(features).view(-1, self.num_quantiles, act_dim)
            out.append(q)
        return out

    @staticmethod
    def _tail_count(num_quantiles: int, cvar_alpha: float) -> int:
        alpha = float(np.clip(cvar_alpha, 1e-6, 1.0))
        return max(1, int(np.ceil(num_quantiles * alpha)))

    def risk_q(self, q_quantiles, cvar_alpha=1.0):
        """Convert quantile outputs to risk-adjusted action values."""
        k = self._tail_count(self.num_quantiles, cvar_alpha)
        return q_quantiles[:, :k, :].mean(dim=1)

    def select_action(self, obs, epsilon=0.0, cvar_alpha=1.0):
        """Return action array of shape [batch, num_branches]."""
        if obs.ndim != 2:
            raise ValueError(f"obs must be 2-D [batch, obs_dim], got shape={tuple(obs.shape)}")

        with torch.no_grad():
            q_branches = self.forward(obs)
            greedy_actions = [
                torch.argmax(self.risk_q(q, cvar_alpha=cvar_alpha), dim=1).cpu().numpy()
                for q in q_branches
            ]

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

    def q_total_quantiles(self, obs, actions):
        """Compute summed quantile distribution Z(s,a) across branches."""
        q_branches = self.forward(obs)
        z_total = torch.zeros((obs.shape[0], self.num_quantiles), dtype=obs.dtype, device=obs.device)

        for branch_idx, q_branch in enumerate(q_branches):
            # q_branch: [B, Nq, A], actions: [B]
            a = actions[:, branch_idx].long().view(-1, 1, 1).expand(-1, self.num_quantiles, 1)
            z = q_branch.gather(2, a).squeeze(2)  # [B, Nq]
            z_total = z_total + z

        return z_total, q_branches
