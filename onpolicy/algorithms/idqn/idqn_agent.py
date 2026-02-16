import os
import numpy as np
import torch
import torch.nn.functional as F

from onpolicy.algorithms.idqn.branching_q_network import BranchingQNetwork


class IDQNAgent:
    """Independent DQN agent for discrete/MultiDiscrete actions."""

    def __init__(self, args, obs_space, action_space, device, tag="qp"):
        self.args = args
        self.device = device
        self.tag = tag

        self.obs_dim = int(obs_space.shape[0])
        self.action_dims = self._extract_action_dims(action_space)
        self.num_branches = len(self.action_dims)

        self.online = BranchingQNetwork(
            obs_dim=self.obs_dim,
            action_dims=self.action_dims,
            hidden_size=args.hidden_size,
            layer_N=args.layer_N,
            use_orthogonal=args.use_orthogonal,
            use_relu=args.use_ReLU,
            use_feature_normalization=args.use_feature_normalization,
        ).to(self.device)

        self.target = BranchingQNetwork(
            obs_dim=self.obs_dim,
            action_dims=self.action_dims,
            hidden_size=args.hidden_size,
            layer_N=args.layer_N,
            use_orthogonal=args.use_orthogonal,
            use_relu=args.use_ReLU,
            use_feature_normalization=args.use_feature_normalization,
        ).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.optimizer = torch.optim.Adam(
            self.online.parameters(),
            lr=args.dqn_lr,
            eps=args.opti_eps,
            weight_decay=args.weight_decay,
        )

        self.batch_size = int(args.dqn_batch_size)
        self.gamma = float(args.gamma)
        self.target_update_interval = int(args.dqn_target_update_interval)
        self.grad_clip = float(args.max_grad_norm)
        self.use_max_grad_norm = bool(args.use_max_grad_norm)

        self.update_count = 0

    @staticmethod
    def _extract_action_dims(action_space):
        name = action_space.__class__.__name__
        if name == "Discrete":
            return [int(action_space.n)]
        if name == "MultiDiscrete":
            if hasattr(action_space, "nvec"):
                return [int(v) for v in action_space.nvec.tolist()]
            # Fallback for uncommon MultiDiscrete implementations.
            return [int(v + 1) for v in np.asarray(action_space.high, dtype=np.int64)]
        raise NotImplementedError(f"DQN only supports Discrete/MultiDiscrete, got {name}")

    def select_actions(self, obs_np, epsilon=0.0, deterministic=False):
        obs_np = np.asarray(obs_np, dtype=np.float32)
        if obs_np.ndim != 2:
            raise ValueError(f"obs must be 2-D [batch, obs_dim], got shape={obs_np.shape}")
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        eps = 0.0 if deterministic else float(epsilon)
        return self.online.select_action(obs_t, epsilon=eps)

    def update_target_network(self):
        self.target.load_state_dict(self.online.state_dict())

    def train_step(self, replay_buffer):
        if not replay_buffer.can_sample(self.batch_size):
            return None

        batch = replay_buffer.sample(self.batch_size, self.device)
        obs = batch["obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        next_obs = batch["next_obs"]
        dones = batch["dones"]

        q_total, _ = self.online.q_total(obs, actions)

        with torch.no_grad():
            next_q_online = self.online(next_obs)
            next_actions = [torch.argmax(q, dim=1, keepdim=True) for q in next_q_online]
            next_q_target = self.target(next_obs)

            next_q_total = torch.zeros_like(rewards)
            for branch_idx, q_branch in enumerate(next_q_target):
                next_q_total = next_q_total + q_branch.gather(1, next_actions[branch_idx]).squeeze(1)

            td_target = rewards + self.gamma * (1.0 - dones) * next_q_total

        loss = F.smooth_l1_loss(q_total, td_target)

        self.optimizer.zero_grad()
        loss.backward()

        grad_norm = 0.0
        if self.use_max_grad_norm:
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip).item()
            )

        self.optimizer.step()

        self.update_count += 1
        if self.update_count % self.target_update_interval == 0:
            self.update_target_network()

        return {
            f"loss/{self.tag}": float(loss.item()),
            f"q_mean/{self.tag}": float(q_total.mean().item()),
            f"grad_norm/{self.tag}": grad_norm,
        }

    def save(self, online_path, target_path):
        os.makedirs(os.path.dirname(online_path), exist_ok=True)
        torch.save(self.online.state_dict(), online_path)
        torch.save(self.target.state_dict(), target_path)

    def load(self, online_path, target_path=None):
        online_sd = torch.load(online_path, map_location=self.device)
        self.online.load_state_dict(online_sd)

        if target_path is not None and os.path.exists(target_path):
            target_sd = torch.load(target_path, map_location=self.device)
            self.target.load_state_dict(target_sd)
        else:
            self.target.load_state_dict(online_sd)
