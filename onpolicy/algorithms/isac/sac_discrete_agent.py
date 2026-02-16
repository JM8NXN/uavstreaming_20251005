import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _MLPEncoder(nn.Module):
    def __init__(
        self,
        obs_dim,
        hidden_size=128,
        layer_N=1,
        use_orthogonal=True,
        use_relu=True,
        use_feature_normalization=True,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.hidden_size = int(hidden_size)
        self.layer_N = int(layer_N)
        self.use_feature_normalization = bool(use_feature_normalization)

        self.weight_init = nn.init.orthogonal_ if use_orthogonal else nn.init.xavier_uniform_
        self.gain = nn.init.calculate_gain("relu" if use_relu else "tanh")

        if self.use_feature_normalization:
            self.input_norm = nn.LayerNorm(self.obs_dim)

        self.input_layer = self._make_block(self.obs_dim, self.hidden_size, use_relu)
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

    def forward(self, obs):
        x = obs
        if self.use_feature_normalization:
            x = self.input_norm(x)
        x = self.input_layer(x)
        for layer in self.hidden_layers:
            x = layer(x)
        return x


class BranchingCategoricalActor(nn.Module):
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
        self.action_dims = [int(a) for a in action_dims]
        self.encoder = _MLPEncoder(
            obs_dim=obs_dim,
            hidden_size=hidden_size,
            layer_N=layer_N,
            use_orthogonal=use_orthogonal,
            use_relu=use_relu,
            use_feature_normalization=use_feature_normalization,
        )

        self.weight_init = nn.init.orthogonal_ if use_orthogonal else nn.init.xavier_uniform_
        self.gain = nn.init.calculate_gain("relu" if use_relu else "tanh")
        self.logit_heads = nn.ModuleList([self._make_linear(hidden_size, dim) for dim in self.action_dims])

    def _make_linear(self, in_dim, out_dim):
        layer = nn.Linear(in_dim, out_dim)
        self.weight_init(layer.weight.data, gain=self.gain)
        nn.init.constant_(layer.bias.data, 0)
        return layer

    def forward(self, obs):
        feat = self.encoder(obs)
        return [head(feat) for head in self.logit_heads]

    def sample(self, obs, deterministic=False):
        logits = self.forward(obs)
        actions = []
        for branch_logits in logits:
            if deterministic:
                act = torch.argmax(branch_logits, dim=1)
            else:
                dist = torch.distributions.Categorical(logits=branch_logits)
                act = dist.sample()
            actions.append(act)
        return torch.stack(actions, dim=1)


class BranchingQCritic(nn.Module):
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
        self.action_dims = [int(a) for a in action_dims]
        self.encoder = _MLPEncoder(
            obs_dim=obs_dim,
            hidden_size=hidden_size,
            layer_N=layer_N,
            use_orthogonal=use_orthogonal,
            use_relu=use_relu,
            use_feature_normalization=use_feature_normalization,
        )

        self.weight_init = nn.init.orthogonal_ if use_orthogonal else nn.init.xavier_uniform_
        self.gain = nn.init.calculate_gain("relu" if use_relu else "tanh")
        self.q_heads = nn.ModuleList([self._make_linear(hidden_size, dim) for dim in self.action_dims])

    def _make_linear(self, in_dim, out_dim):
        layer = nn.Linear(in_dim, out_dim)
        self.weight_init(layer.weight.data, gain=self.gain)
        nn.init.constant_(layer.bias.data, 0)
        return layer

    def forward(self, obs):
        feat = self.encoder(obs)
        return [head(feat) for head in self.q_heads]

    def q_total(self, obs, actions):
        q_branches = self.forward(obs)
        q_total = torch.zeros((obs.shape[0],), dtype=obs.dtype, device=obs.device)
        for branch_idx, q_branch in enumerate(q_branches):
            a = actions[:, branch_idx].long().unsqueeze(1)
            q_total = q_total + q_branch.gather(1, a).squeeze(1)
        return q_total, q_branches


class SACDiscreteAgent:
    """Branching SAC for Discrete/MultiDiscrete action spaces."""

    def __init__(self, args, obs_space, action_space, device, tag="qp"):
        self.args = args
        self.device = device
        self.tag = tag

        self.obs_dim = int(obs_space.shape[0])
        self.action_dims = self._extract_action_dims(action_space)
        self.num_branches = len(self.action_dims)

        self.actor = BranchingCategoricalActor(
            obs_dim=self.obs_dim,
            action_dims=self.action_dims,
            hidden_size=args.hidden_size,
            layer_N=args.layer_N,
            use_orthogonal=args.use_orthogonal,
            use_relu=args.use_ReLU,
            use_feature_normalization=args.use_feature_normalization,
        ).to(self.device)

        self.critic1 = BranchingQCritic(
            obs_dim=self.obs_dim,
            action_dims=self.action_dims,
            hidden_size=args.hidden_size,
            layer_N=args.layer_N,
            use_orthogonal=args.use_orthogonal,
            use_relu=args.use_ReLU,
            use_feature_normalization=args.use_feature_normalization,
        ).to(self.device)
        self.critic2 = BranchingQCritic(
            obs_dim=self.obs_dim,
            action_dims=self.action_dims,
            hidden_size=args.hidden_size,
            layer_N=args.layer_N,
            use_orthogonal=args.use_orthogonal,
            use_relu=args.use_ReLU,
            use_feature_normalization=args.use_feature_normalization,
        ).to(self.device)

        self.target_critic1 = BranchingQCritic(
            obs_dim=self.obs_dim,
            action_dims=self.action_dims,
            hidden_size=args.hidden_size,
            layer_N=args.layer_N,
            use_orthogonal=args.use_orthogonal,
            use_relu=args.use_ReLU,
            use_feature_normalization=args.use_feature_normalization,
        ).to(self.device)
        self.target_critic2 = BranchingQCritic(
            obs_dim=self.obs_dim,
            action_dims=self.action_dims,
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
        self.target_entropy = float(args.sac_target_entropy_scale) * float(
            np.sum(np.log(np.asarray(self.action_dims, dtype=np.float64)))
        )

    @staticmethod
    def _extract_action_dims(action_space):
        name = action_space.__class__.__name__
        if name == "Discrete":
            return [int(action_space.n)]
        if name == "MultiDiscrete":
            if hasattr(action_space, "nvec"):
                return [int(v) for v in action_space.nvec.tolist()]
            return [int(v + 1) for v in np.asarray(action_space.high, dtype=np.int64)]
        raise NotImplementedError(f"sac_discrete only supports Discrete/MultiDiscrete, got {name}")

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def _soft_update(self, online, target):
        tau = self.tau
        with torch.no_grad():
            for p_online, p_target in zip(online.parameters(), target.parameters()):
                p_target.data.mul_(1.0 - tau).add_(tau * p_online.data)

    def select_actions(self, obs_np, deterministic=False, random_actions=False):
        obs_np = np.asarray(obs_np, dtype=np.float32)
        if obs_np.ndim != 2:
            raise ValueError(f"obs must be 2-D [batch, obs_dim], got shape={obs_np.shape}")

        batch_size = obs_np.shape[0]
        if random_actions:
            actions = np.stack(
                [
                    np.random.randint(0, self.action_dims[i], size=batch_size, dtype=np.int64)
                    for i in range(self.num_branches)
                ],
                axis=1,
            )
            return actions

        with torch.no_grad():
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
            act_t = self.actor.sample(obs_t, deterministic=deterministic)
        return act_t.cpu().numpy().astype(np.int64)

    def _compute_branch_expectation(self, logits, q1, q2, alpha):
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        min_q = torch.min(q1, q2)
        value = torch.sum(probs * (min_q - alpha * log_probs), dim=-1)
        entropy = -torch.sum(probs * log_probs, dim=-1)
        return value, entropy, probs, log_probs, min_q

    def train_step(self, replay_buffer):
        if not replay_buffer.can_sample(self.batch_size):
            return None

        batch = replay_buffer.sample(self.batch_size, self.device)
        obs = batch["obs"]
        actions = batch["actions"].long()
        rewards = batch["rewards"]
        next_obs = batch["next_obs"]
        dones = batch["dones"]

        with torch.no_grad():
            alpha_now = self.alpha.detach()
            next_logits = self.actor(next_obs)
            next_q1 = self.target_critic1(next_obs)
            next_q2 = self.target_critic2(next_obs)

            next_v_total = torch.zeros_like(rewards)
            for branch_idx in range(self.num_branches):
                next_v_i, _entropy_i, _probs_i, _log_probs_i, _min_q_i = self._compute_branch_expectation(
                    next_logits[branch_idx],
                    next_q1[branch_idx],
                    next_q2[branch_idx],
                    alpha_now,
                )
                next_v_total = next_v_total + next_v_i

            td_target = rewards + self.gamma * (1.0 - dones) * next_v_total

        q1_total, _ = self.critic1.q_total(obs, actions)
        q2_total, _ = self.critic2.q_total(obs, actions)
        critic1_loss = F.mse_loss(q1_total, td_target)
        critic2_loss = F.mse_loss(q2_total, td_target)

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
        entropy_value = 0.0
        alpha_loss_value = 0.0
        actor_grad_norm = 0.0

        if self.update_count % self.policy_update_interval == 0:
            logits = self.actor(obs)
            q1_all = self.critic1(obs)
            q2_all = self.critic2(obs)

            alpha_now = self.alpha.detach()
            actor_loss = 0.0
            entropy_total = torch.zeros((obs.shape[0],), dtype=obs.dtype, device=obs.device)

            for branch_idx in range(self.num_branches):
                _v_i, entropy_i, probs_i, log_probs_i, min_q_i = self._compute_branch_expectation(
                    logits[branch_idx],
                    q1_all[branch_idx],
                    q2_all[branch_idx],
                    alpha_now,
                )
                min_q_i = min_q_i.detach()
                actor_loss = actor_loss + torch.mean(torch.sum(probs_i * (alpha_now * log_probs_i - min_q_i), dim=-1))
                entropy_total = entropy_total + entropy_i

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            if self.use_max_grad_norm:
                actor_grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip).item()
                )
            self.actor_optimizer.step()

            actor_loss_value = float(actor_loss.item())
            entropy_value = float(entropy_total.mean().item())

            if self.auto_alpha:
                alpha_loss = torch.mean(self.log_alpha * (entropy_total.detach() - self.target_entropy))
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
            f"q_mean/{self.tag}": float(0.5 * (q1_total.mean().item() + q2_total.mean().item())),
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
