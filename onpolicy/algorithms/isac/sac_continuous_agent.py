import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


LOG_EPS = 1e-6


class _MLPEncoder(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_size=128,
        layer_N=1,
        use_orthogonal=True,
        use_relu=True,
        use_feature_normalization=True,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_size = int(hidden_size)
        self.layer_N = int(layer_N)
        self.use_feature_normalization = bool(use_feature_normalization)

        self.weight_init = nn.init.orthogonal_ if use_orthogonal else nn.init.xavier_uniform_
        self.gain = nn.init.calculate_gain("relu" if use_relu else "tanh")

        if self.use_feature_normalization:
            self.input_norm = nn.LayerNorm(self.input_dim)

        self.input_layer = self._make_block(self.input_dim, self.hidden_size, use_relu)
        self.hidden_layers = nn.ModuleList(
            [self._make_block(self.hidden_size, self.hidden_size, use_relu) for _ in range(self.layer_N)]
        )

    def _make_linear(self, in_dim, out_dim):
        layer = nn.Linear(in_dim, out_dim)
        self.weight_init(layer.weight.data, gain=self.gain)
        nn.init.constant_(layer.bias.data, 0)
        return layer

    def _make_block(self, in_dim, out_dim, use_relu):
        activation = nn.ReLU() if use_relu else nn.Tanh()
        return nn.Sequential(
            self._make_linear(in_dim, out_dim),
            activation,
            nn.LayerNorm(out_dim),
        )

    def forward(self, x):
        if self.use_feature_normalization:
            x = self.input_norm(x)
        x = self.input_layer(x)
        for layer in self.hidden_layers:
            x = layer(x)
        return x


class SquashedGaussianActor(nn.Module):
    def __init__(
        self,
        obs_dim,
        action_dim,
        hidden_size=128,
        layer_N=1,
        use_orthogonal=True,
        use_relu=True,
        use_feature_normalization=True,
        log_std_min=-20.0,
        log_std_max=2.0,
    ):
        super().__init__()
        self.action_dim = int(action_dim)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        self.encoder = _MLPEncoder(
            input_dim=obs_dim,
            hidden_size=hidden_size,
            layer_N=layer_N,
            use_orthogonal=use_orthogonal,
            use_relu=use_relu,
            use_feature_normalization=use_feature_normalization,
        )

        weight_init = nn.init.orthogonal_ if use_orthogonal else nn.init.xavier_uniform_
        gain = nn.init.calculate_gain("relu" if use_relu else "tanh")

        def make_head():
            layer = nn.Linear(hidden_size, self.action_dim)
            weight_init(layer.weight.data, gain=gain)
            nn.init.constant_(layer.bias.data, 0)
            return layer

        self.mean_head = make_head()
        self.log_std_head = make_head()

    def forward(self, obs):
        feat = self.encoder(obs)
        mean = self.mean_head(feat)
        log_std = self.log_std_head(feat)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, obs, deterministic=False):
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        dist = torch.distributions.Normal(mean, std)

        if deterministic:
            pre_tanh = mean
        else:
            pre_tanh = dist.rsample()

        squashed = torch.tanh(pre_tanh)

        log_prob = dist.log_prob(pre_tanh).sum(dim=-1, keepdim=True)
        correction = torch.log(1.0 - squashed.pow(2) + LOG_EPS).sum(dim=-1, keepdim=True)
        log_prob = log_prob - correction

        squashed_mean = torch.tanh(mean)
        return squashed, log_prob, squashed_mean


class QCritic(nn.Module):
    def __init__(
        self,
        obs_dim,
        action_dim,
        hidden_size=128,
        layer_N=1,
        use_orthogonal=True,
        use_relu=True,
        use_feature_normalization=True,
    ):
        super().__init__()
        self.encoder = _MLPEncoder(
            input_dim=int(obs_dim) + int(action_dim),
            hidden_size=hidden_size,
            layer_N=layer_N,
            use_orthogonal=use_orthogonal,
            use_relu=use_relu,
            use_feature_normalization=use_feature_normalization,
        )

        weight_init = nn.init.orthogonal_ if use_orthogonal else nn.init.xavier_uniform_
        gain = nn.init.calculate_gain("relu" if use_relu else "tanh")
        self.q_head = nn.Linear(hidden_size, 1)
        weight_init(self.q_head.weight.data, gain=gain)
        nn.init.constant_(self.q_head.bias.data, 0)

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        feat = self.encoder(x)
        q = self.q_head(feat)
        return q.squeeze(-1)


class SACContinuousAgent:
    """SAC agent for Box action spaces."""

    def __init__(self, args, obs_space, action_space, device, tag="qp"):
        if action_space.__class__.__name__ != "Box":
            raise NotImplementedError(
                f"sac_continuous only supports Box action spaces, got {action_space.__class__.__name__}"
            )

        self.args = args
        self.device = device
        self.tag = tag

        self.obs_dim = int(obs_space.shape[0])
        self.action_dim = int(action_space.shape[0])

        self.action_low = torch.as_tensor(action_space.low, dtype=torch.float32, device=self.device)
        self.action_high = torch.as_tensor(action_space.high, dtype=torch.float32, device=self.device)

        self.actor = SquashedGaussianActor(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            hidden_size=args.hidden_size,
            layer_N=args.layer_N,
            use_orthogonal=args.use_orthogonal,
            use_relu=args.use_ReLU,
            use_feature_normalization=args.use_feature_normalization,
            log_std_min=float(args.sac_log_std_min),
            log_std_max=float(args.sac_log_std_max),
        ).to(self.device)

        self.critic1 = QCritic(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            hidden_size=args.hidden_size,
            layer_N=args.layer_N,
            use_orthogonal=args.use_orthogonal,
            use_relu=args.use_ReLU,
            use_feature_normalization=args.use_feature_normalization,
        ).to(self.device)
        self.critic2 = QCritic(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            hidden_size=args.hidden_size,
            layer_N=args.layer_N,
            use_orthogonal=args.use_orthogonal,
            use_relu=args.use_ReLU,
            use_feature_normalization=args.use_feature_normalization,
        ).to(self.device)

        self.target_critic1 = QCritic(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            hidden_size=args.hidden_size,
            layer_N=args.layer_N,
            use_orthogonal=args.use_orthogonal,
            use_relu=args.use_ReLU,
            use_feature_normalization=args.use_feature_normalization,
        ).to(self.device)
        self.target_critic2 = QCritic(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            hidden_size=args.hidden_size,
            layer_N=args.layer_N,
            use_orthogonal=args.use_orthogonal,
            use_relu=args.use_ReLU,
            use_feature_normalization=args.use_feature_normalization,
        ).to(self.device)

        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=float(args.sac_actor_lr),
            eps=args.opti_eps,
            weight_decay=args.weight_decay,
        )
        self.critic1_optimizer = torch.optim.Adam(
            self.critic1.parameters(),
            lr=float(args.sac_critic_lr),
            eps=args.opti_eps,
            weight_decay=args.weight_decay,
        )
        self.critic2_optimizer = torch.optim.Adam(
            self.critic2.parameters(),
            lr=float(args.sac_critic_lr),
            eps=args.opti_eps,
            weight_decay=args.weight_decay,
        )

        self.auto_alpha = bool(args.sac_auto_alpha)
        init_alpha = max(float(args.sac_init_alpha), 1e-8)
        self.log_alpha = torch.tensor(np.log(init_alpha), dtype=torch.float32, device=self.device)
        self.log_alpha = nn.Parameter(self.log_alpha)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=float(args.sac_alpha_lr))

        self.batch_size = int(args.sac_batch_size)
        self.gamma = float(args.gamma)
        self.tau = float(args.sac_tau)
        self.policy_update_interval = max(1, int(args.sac_policy_update_interval))

        self.grad_clip = float(args.max_grad_norm)
        self.use_max_grad_norm = bool(args.use_max_grad_norm)

        self.update_count = 0
        self.target_entropy = -float(self.action_dim) * float(args.sac_target_entropy_scale)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def _soft_update(self, online, target):
        tau = self.tau
        with torch.no_grad():
            for p_online, p_target in zip(online.parameters(), target.parameters()):
                p_target.data.mul_(1.0 - tau).add_(tau * p_online.data)

    def _to_env_action(self, squashed_action):
        scale = 0.5 * (self.action_high - self.action_low)
        center = 0.5 * (self.action_high + self.action_low)
        return squashed_action * scale + center

    def _sample_env_action(self, obs, deterministic=False):
        squashed_action, log_prob, squashed_mean = self.actor.sample(obs, deterministic=deterministic)
        if deterministic:
            env_action = self._to_env_action(squashed_mean)
        else:
            env_action = self._to_env_action(squashed_action)
        return env_action, log_prob

    def select_actions(self, obs_np, deterministic=False, random_actions=False):
        obs_np = np.asarray(obs_np, dtype=np.float32)
        if obs_np.ndim != 2:
            raise ValueError(f"obs must be 2-D [batch, obs_dim], got shape={obs_np.shape}")

        if random_actions:
            low = self.action_low.detach().cpu().numpy()
            high = self.action_high.detach().cpu().numpy()
            return np.random.uniform(low=low, high=high, size=(obs_np.shape[0], self.action_dim)).astype(np.float32)

        with torch.no_grad():
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
            actions_t, _ = self._sample_env_action(obs_t, deterministic=deterministic)
        return actions_t.cpu().numpy().astype(np.float32)

    def train_step(self, replay_buffer):
        if not replay_buffer.can_sample(self.batch_size):
            return None

        batch = replay_buffer.sample(self.batch_size, self.device)
        obs = batch["obs"]
        actions = batch["actions"].float()
        rewards = batch["rewards"]
        next_obs = batch["next_obs"]
        dones = batch["dones"]

        with torch.no_grad():
            next_actions, next_log_prob = self._sample_env_action(next_obs, deterministic=False)
            next_q1 = self.target_critic1(next_obs, next_actions)
            next_q2 = self.target_critic2(next_obs, next_actions)
            next_q = torch.min(next_q1, next_q2) - self.alpha.detach() * next_log_prob.squeeze(-1)
            td_target = rewards + self.gamma * (1.0 - dones) * next_q

        q1 = self.critic1(obs, actions)
        q2 = self.critic2(obs, actions)
        critic1_loss = F.mse_loss(q1, td_target)
        critic2_loss = F.mse_loss(q2, td_target)

        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()
        critic1_grad_norm = 0.0
        if self.use_max_grad_norm:
            critic1_grad_norm = float(
                torch.nn.utils.clip_grad_norm_(self.critic1.parameters(), self.grad_clip).item()
            )
        self.critic1_optimizer.step()

        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        critic2_grad_norm = 0.0
        if self.use_max_grad_norm:
            critic2_grad_norm = float(
                torch.nn.utils.clip_grad_norm_(self.critic2.parameters(), self.grad_clip).item()
            )
        self.critic2_optimizer.step()

        self.update_count += 1
        actor_loss_value = 0.0
        alpha_loss_value = 0.0
        entropy_value = 0.0
        actor_grad_norm = 0.0

        if self.update_count % self.policy_update_interval == 0:
            new_actions, log_prob = self._sample_env_action(obs, deterministic=False)
            q1_pi = self.critic1(obs, new_actions)
            q2_pi = self.critic2(obs, new_actions)
            min_q_pi = torch.min(q1_pi, q2_pi)

            actor_loss = (self.alpha.detach() * log_prob.squeeze(-1) - min_q_pi).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            if self.use_max_grad_norm:
                actor_grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip).item()
                )
            self.actor_optimizer.step()

            actor_loss_value = float(actor_loss.item())
            entropy_value = float((-log_prob).mean().item())

            if self.auto_alpha:
                alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
                self.alpha_optimizer.zero_grad()
                alpha_loss.backward()
                self.alpha_optimizer.step()
                alpha_loss_value = float(alpha_loss.item())

        self._soft_update(self.critic1, self.target_critic1)
        self._soft_update(self.critic2, self.target_critic2)

        return {
            f"loss_critic1/{self.tag}": float(critic1_loss.item()),
            f"loss_critic2/{self.tag}": float(critic2_loss.item()),
            f"loss_actor/{self.tag}": actor_loss_value,
            f"loss_alpha/{self.tag}": alpha_loss_value,
            f"alpha/{self.tag}": float(self.alpha.detach().item()),
            f"entropy/{self.tag}": entropy_value,
            f"q_mean/{self.tag}": float(0.5 * (q1.mean().item() + q2.mean().item())),
            f"grad_norm_actor/{self.tag}": actor_grad_norm,
            f"grad_norm_critic1/{self.tag}": critic1_grad_norm,
            f"grad_norm_critic2/{self.tag}": critic2_grad_norm,
        }

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            "actor": self.actor.state_dict(),
            "critic1": self.critic1.state_dict(),
            "critic2": self.critic2.state_dict(),
            "target_critic1": self.target_critic1.state_dict(),
            "target_critic2": self.target_critic2.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic1_optimizer": self.critic1_optimizer.state_dict(),
            "critic2_optimizer": self.critic2_optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "update_count": self.update_count,
            "target_entropy": self.target_entropy,
        }
        torch.save(state, path)

    def load(self, path):
        state = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(state["actor"])
        self.critic1.load_state_dict(state["critic1"])
        self.critic2.load_state_dict(state["critic2"])
        if "target_critic1" in state and "target_critic2" in state:
            self.target_critic1.load_state_dict(state["target_critic1"])
            self.target_critic2.load_state_dict(state["target_critic2"])
        else:
            self.target_critic1.load_state_dict(state["critic1"])
            self.target_critic2.load_state_dict(state["critic2"])

        if "actor_optimizer" in state:
            self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        if "critic1_optimizer" in state:
            self.critic1_optimizer.load_state_dict(state["critic1_optimizer"])
        if "critic2_optimizer" in state:
            self.critic2_optimizer.load_state_dict(state["critic2_optimizer"])
        if "log_alpha" in state:
            self.log_alpha.data.copy_(state["log_alpha"].to(self.device))
        if "alpha_optimizer" in state:
            self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])

        self.update_count = int(state.get("update_count", 0))
        self.target_entropy = float(state.get("target_entropy", self.target_entropy))
