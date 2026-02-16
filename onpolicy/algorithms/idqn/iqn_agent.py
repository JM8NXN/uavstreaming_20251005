import os
import numpy as np
import torch
import torch.nn.functional as F

from onpolicy.algorithms.idqn.branching_quantile_q_network import BranchingQuantileQNetwork
from onpolicy.algorithms.idqn.idqn_agent import IDQNAgent


class IQNAgent(IDQNAgent):
    """Quantile value-learning agent (IQN/QR style) for Discrete/MultiDiscrete actions."""

    def __init__(self, args, obs_space, action_space, device, tag="qp", cvar_alpha=1.0):
        self.args = args
        self.device = device
        self.tag = tag

        self.obs_dim = int(obs_space.shape[0])
        self.action_dims = self._extract_action_dims(action_space)
        self.num_branches = len(self.action_dims)
        self.num_quantiles = int(getattr(args, "num_quantiles", 32))
        self.cvar_alpha = float(cvar_alpha)

        self.online = BranchingQuantileQNetwork(
            obs_dim=self.obs_dim,
            action_dims=self.action_dims,
            num_quantiles=self.num_quantiles,
            hidden_size=args.hidden_size,
            layer_N=args.layer_N,
            use_orthogonal=args.use_orthogonal,
            use_relu=args.use_ReLU,
            use_feature_normalization=args.use_feature_normalization,
        ).to(self.device)

        self.target = BranchingQuantileQNetwork(
            obs_dim=self.obs_dim,
            action_dims=self.action_dims,
            num_quantiles=self.num_quantiles,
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
        self.kappa = 1.0
        self.update_count = 0

    def select_actions(self, obs_np, epsilon=0.0, deterministic=False):
        obs_np = np.asarray(obs_np, dtype=np.float32)
        if obs_np.ndim != 2:
            raise ValueError(f"obs must be 2-D [batch, obs_dim], got shape={obs_np.shape}")
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        eps = 0.0 if deterministic else float(epsilon)
        return self.online.select_action(obs_t, epsilon=eps, cvar_alpha=self.cvar_alpha)

    def _quantile_huber_loss(self, pred, target):
        """
        pred: [B, Np], target: [B, Nt]
        """
        delta = target.unsqueeze(1) - pred.unsqueeze(2)  # [B, Np, Nt]
        abs_delta = torch.abs(delta)
        huber = torch.where(
            abs_delta <= self.kappa,
            0.5 * delta.pow(2),
            self.kappa * (abs_delta - 0.5 * self.kappa),
        )

        n_pred = pred.shape[1]
        taus = (torch.arange(n_pred, dtype=pred.dtype, device=pred.device) + 0.5) / float(n_pred)
        taus = taus.view(1, n_pred, 1)
        weight = torch.abs(taus - (delta.detach() < 0).to(pred.dtype))
        return (weight * huber / self.kappa).mean()

    def _tail(self, z):
        # Lower tail -> CVaR_alpha; full tail when alpha=1.0.
        n = z.shape[1]
        k = max(1, int(np.ceil(float(np.clip(self.cvar_alpha, 1e-6, 1.0)) * n)))
        return z[:, :k]

    def train_step(self, replay_buffer):
        if not replay_buffer.can_sample(self.batch_size):
            return None

        batch = replay_buffer.sample(self.batch_size, self.device)
        obs = batch["obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        next_obs = batch["next_obs"]
        dones = batch["dones"]

        pred_z, _ = self.online.q_total_quantiles(obs, actions)  # [B, Nq]

        with torch.no_grad():
            next_q_online = self.online(next_obs)
            next_actions = []
            for q_branch in next_q_online:
                risk_q = self.online.risk_q(q_branch, cvar_alpha=self.cvar_alpha)
                next_actions.append(torch.argmax(risk_q, dim=1).view(-1, 1))

            next_actions = torch.cat(next_actions, dim=1)
            next_z, _ = self.target.q_total_quantiles(next_obs, next_actions)
            target_z = rewards.unsqueeze(1) + self.gamma * (1.0 - dones).unsqueeze(1) * next_z

        pred_tail = self._tail(pred_z)
        target_tail = self._tail(target_z)
        loss = self._quantile_huber_loss(pred_tail, target_tail)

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

        with torch.no_grad():
            risk_q_mean = pred_tail.mean(dim=1).mean().item()

        return {
            f"loss/{self.tag}": float(loss.item()),
            f"q_mean/{self.tag}": float(risk_q_mean),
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
