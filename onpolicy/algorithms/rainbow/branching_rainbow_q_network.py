import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class NoisyLinear(nn.Module):
    """Factorized NoisyNet layer used by Rainbow-style exploration."""

    def __init__(self, in_features, out_features, std_init=0.5):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.std_init = float(std_init)

        self.weight_mu = nn.Parameter(torch.empty(self.out_features, self.in_features))
        self.weight_sigma = nn.Parameter(torch.empty(self.out_features, self.in_features))
        self.register_buffer("weight_epsilon", torch.empty(self.out_features, self.in_features))

        self.bias_mu = nn.Parameter(torch.empty(self.out_features))
        self.bias_sigma = nn.Parameter(torch.empty(self.out_features))
        self.register_buffer("bias_epsilon", torch.empty(self.out_features))

        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self):
        mu_range = 1.0 / math.sqrt(float(self.in_features))
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / math.sqrt(float(self.in_features)))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / math.sqrt(float(self.out_features)))

    @staticmethod
    def _scale_noise(size):
        x = torch.randn(int(size))
        return x.sign().mul_(x.abs().sqrt_())

    def reset_noise(self):
        eps_in = self._scale_noise(self.in_features).to(self.weight_mu.device)
        eps_out = self._scale_noise(self.out_features).to(self.weight_mu.device)
        self.weight_epsilon.copy_(eps_out.outer(eps_in))
        self.bias_epsilon.copy_(eps_out)

    def forward(self, x):
        if self.training:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        return F.linear(x, weight, bias)


class _NoisyBlock(nn.Module):
    def __init__(self, in_dim, out_dim, use_relu, use_noisy, noisy_std_init):
        super().__init__()
        linear_cls = NoisyLinear if use_noisy else nn.Linear
        if use_noisy:
            self.linear = linear_cls(in_dim, out_dim, std_init=noisy_std_init)
        else:
            self.linear = linear_cls(in_dim, out_dim)
            gain = nn.init.calculate_gain("relu" if use_relu else "tanh")
            nn.init.orthogonal_(self.linear.weight, gain=gain)
            nn.init.constant_(self.linear.bias, 0.0)
        self.activation = nn.ReLU() if use_relu else nn.Tanh()
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        return self.norm(self.activation(self.linear(x)))

    def reset_noise(self):
        if hasattr(self.linear, "reset_noise"):
            self.linear.reset_noise()


class BranchingRainbowQuantileQNetwork(nn.Module):
    """Branching quantile network with dueling heads and optional NoisyNet layers."""

    def __init__(
        self,
        obs_dim,
        action_dims,
        num_quantiles=32,
        hidden_size=128,
        layer_N=1,
        use_relu=True,
        use_feature_normalization=True,
        use_noisy=True,
        noisy_std_init=0.5,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dims = [int(a) for a in action_dims]
        self.num_quantiles = int(num_quantiles)
        self.hidden_size = int(hidden_size)
        self.layer_N = int(layer_N)
        self.use_relu = bool(use_relu)
        self.use_feature_normalization = bool(use_feature_normalization)
        self.use_noisy = bool(use_noisy)
        self.noisy_std_init = float(noisy_std_init)

        if self.use_feature_normalization:
            self.input_norm = nn.LayerNorm(self.obs_dim)

        self.input_layer = _NoisyBlock(
            self.obs_dim,
            self.hidden_size,
            use_relu=self.use_relu,
            use_noisy=self.use_noisy,
            noisy_std_init=self.noisy_std_init,
        )
        self.hidden_layers = nn.ModuleList(
            [
                _NoisyBlock(
                    self.hidden_size,
                    self.hidden_size,
                    use_relu=self.use_relu,
                    use_noisy=self.use_noisy,
                    noisy_std_init=self.noisy_std_init,
                )
                for _ in range(self.layer_N)
            ]
        )

        self.value_head = self._make_linear(self.hidden_size, self.num_quantiles)
        self.adv_heads = nn.ModuleList(
            [
                self._make_linear(self.hidden_size, self.num_quantiles * act_dim)
                for act_dim in self.action_dims
            ]
        )

    def _make_linear(self, in_dim, out_dim):
        if self.use_noisy:
            return NoisyLinear(in_dim, out_dim, std_init=self.noisy_std_init)
        layer = nn.Linear(in_dim, out_dim)
        gain = nn.init.calculate_gain("relu" if self.use_relu else "tanh")
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.constant_(layer.bias, 0.0)
        return layer

    def reset_noise(self):
        for module in self.modules():
            if isinstance(module, NoisyLinear):
                module.reset_noise()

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
        value = self.value_head(features).view(-1, self.num_quantiles, 1)

        q_branches = []
        for act_dim, adv_head in zip(self.action_dims, self.adv_heads):
            advantage = adv_head(features).view(-1, self.num_quantiles, act_dim)
            q_branch = value + advantage - advantage.mean(dim=-1, keepdim=True)
            q_branches.append(q_branch)
        return q_branches

    @staticmethod
    def _tail_count(num_quantiles, cvar_alpha):
        alpha = float(np.clip(cvar_alpha, 1e-6, 1.0))
        return max(1, int(np.ceil(num_quantiles * alpha)))

    def risk_q(self, q_quantiles, cvar_alpha=1.0):
        k = self._tail_count(self.num_quantiles, cvar_alpha)
        return q_quantiles[:, :k, :].mean(dim=1)

    def select_action(self, obs, epsilon=0.0, cvar_alpha=1.0):
        if obs.ndim != 2:
            raise ValueError(f"obs must be 2-D [batch, obs_dim], got shape={tuple(obs.shape)}")
        if self.use_noisy and self.training:
            self.reset_noise()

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
        explore_mask = np.random.rand(batch_size, 1) < float(epsilon)
        return np.where(explore_mask, random_actions, greedy_actions)

    def q_total_quantiles(self, obs, actions):
        q_branches = self.forward(obs)
        z_total = torch.zeros((obs.shape[0], self.num_quantiles), dtype=obs.dtype, device=obs.device)

        for branch_idx, q_branch in enumerate(q_branches):
            a = actions[:, branch_idx].long().view(-1, 1, 1).expand(-1, self.num_quantiles, 1)
            z_branch = q_branch.gather(2, a).squeeze(2)
            z_total = z_total + z_branch

        return z_total, q_branches
