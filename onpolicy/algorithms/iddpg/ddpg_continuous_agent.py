import os

import numpy as np
import torch
import torch.nn.functional as F

from onpolicy.algorithms.itd3.td3_continuous_agent import DeterministicActor, QCritic


class DDPGContinuousAgent:
    """Single-critic DDPG agent for Box action spaces."""

    def __init__(self, args, obs_space, action_space, device, tag="allocator"):
        if action_space.__class__.__name__ != "Box":
            raise NotImplementedError(
                f"ddpg only supports Box action spaces, got {action_space.__class__.__name__}"
            )
        self.args, self.device, self.tag = args, device, tag
        self.obs_dim = int(obs_space.shape[0])
        self.action_dim = int(action_space.shape[0])
        self.action_low = torch.as_tensor(action_space.low, dtype=torch.float32, device=device)
        self.action_high = torch.as_tensor(action_space.high, dtype=torch.float32, device=device)
        self.action_scale = 0.5 * (self.action_high - self.action_low)
        self.action_center = 0.5 * (self.action_high + self.action_low)

        network = dict(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            hidden_size=args.hidden_size,
            layer_N=args.layer_N,
            use_orthogonal=args.use_orthogonal,
            use_relu=args.use_ReLU,
            use_feature_normalization=args.use_feature_normalization,
        )
        self.actor = DeterministicActor(**network).to(device)
        self.target_actor = DeterministicActor(**network).to(device)
        self.critic = QCritic(**network).to(device)
        self.target_critic = QCritic(**network).to(device)
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=float(args.ddpg_actor_lr), eps=args.opti_eps,
            weight_decay=args.weight_decay,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=float(args.ddpg_critic_lr), eps=args.opti_eps,
            weight_decay=args.weight_decay,
        )
        self.batch_size = int(args.ddpg_batch_size)
        self.gamma = float(args.gamma)
        self.tau = float(args.ddpg_tau)
        self.exploration_noise = max(0.0, float(args.ddpg_exploration_noise))
        self.grad_clip = float(args.max_grad_norm)
        self.use_max_grad_norm = bool(args.use_max_grad_norm)
        self.update_count = 0

    def _soft_update(self, online, target):
        with torch.no_grad():
            for online_param, target_param in zip(online.parameters(), target.parameters()):
                target_param.data.mul_(1.0 - self.tau).add_(self.tau * online_param.data)

    def _to_env_action(self, normalized_action):
        return normalized_action * self.action_scale + self.action_center

    def _actor_action(self, obs):
        return self._to_env_action(self.actor(obs))

    def _target_action(self, obs):
        action = self._to_env_action(self.target_actor(obs))
        return torch.max(torch.min(action, self.action_high), self.action_low)

    def select_actions(self, obs_np, deterministic=False, random_actions=False):
        obs_np = np.asarray(obs_np, dtype=np.float32)
        if obs_np.ndim != 2:
            raise ValueError(f"obs must be 2-D [batch, obs_dim], got shape={obs_np.shape}")
        if random_actions:
            return np.random.uniform(
                low=self.action_low.cpu().numpy(), high=self.action_high.cpu().numpy(),
                size=(obs_np.shape[0], self.action_dim),
            ).astype(np.float32)
        with torch.no_grad():
            obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
            actions = self._actor_action(obs)
            if not deterministic and self.exploration_noise > 0.0:
                actions = actions + torch.randn_like(actions) * self.exploration_noise
                actions = torch.max(torch.min(actions, self.action_high), self.action_low)
        return actions.cpu().numpy().astype(np.float32)

    def train_step(self, replay_buffer):
        if not replay_buffer.can_sample(self.batch_size):
            return None
        batch = replay_buffer.sample(self.batch_size, self.device)
        obs, actions = batch["obs"], batch["actions"].float()
        rewards, next_obs, dones = batch["rewards"], batch["next_obs"], batch["dones"]
        with torch.no_grad():
            next_q = self.target_critic(next_obs, self._target_action(next_obs))
            target = rewards + self.gamma * (1.0 - dones) * next_q

        q = self.critic(obs, actions)
        critic_loss = F.mse_loss(q, target)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_grad_norm = 0.0
        if self.use_max_grad_norm:
            critic_grad_norm = float(torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip).item())
        self.critic_optimizer.step()

        actor_loss = -self.critic(obs, self._actor_action(obs)).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        actor_grad_norm = 0.0
        if self.use_max_grad_norm:
            actor_grad_norm = float(torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip).item())
        self.actor_optimizer.step()
        self._soft_update(self.actor, self.target_actor)
        self._soft_update(self.critic, self.target_critic)
        self.update_count += 1
        return {
            f"loss_critic/{self.tag}": float(critic_loss.item()),
            f"loss_actor/{self.tag}": float(actor_loss.item()),
            f"q_mean/{self.tag}": float(q.mean().item()),
            f"grad_norm_actor/{self.tag}": actor_grad_norm,
            f"grad_norm_critic/{self.tag}": critic_grad_norm,
        }

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "actor": self.actor.state_dict(), "target_actor": self.target_actor.state_dict(),
            "critic": self.critic.state_dict(), "target_critic": self.target_critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "update_count": self.update_count,
        }, path)

    def load(self, path):
        state = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(state["actor"])
        self.target_actor.load_state_dict(state.get("target_actor", state["actor"]))
        self.critic.load_state_dict(state["critic"])
        self.target_critic.load_state_dict(state.get("target_critic", state["critic"]))
        if "actor_optimizer" in state:
            self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        if "critic_optimizer" in state:
            self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.update_count = int(state.get("update_count", 0))
