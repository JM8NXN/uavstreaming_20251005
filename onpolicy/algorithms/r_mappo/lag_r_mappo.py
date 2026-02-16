import numpy as np
import torch
import torch.nn as nn

from onpolicy.algorithms.r_mappo.r_mappo import R_MAPPO
from onpolicy.algorithms.utils.util import check
from onpolicy.utils.util import get_gard_norm


class LagR_MAPPO(R_MAPPO):
    """
    Lagrangian variant of MAPPO.

    Constraint proxy:
    - Stall indicator is estimated from observation success flag.
    - success_flag=1 means no stall on previous step; stall = 1-success.
    """

    def __init__(self, args, policy, device=torch.device("cpu")):
        super().__init__(args, policy, device=device)
        self.stall_rate_target = float(getattr(args, "stall_rate_target", 0.10))
        self.lambda_lr = float(getattr(args, "lambda_lr", 1e-3))
        self.lagrangian_lambda = 0.0
        self._stall_rate_acc = 0.0
        self._violation_acc = 0.0
        self._stall_count = 0

    @staticmethod
    def _extract_stall_from_obs(obs_batch):
        obs_np = np.asarray(obs_batch, dtype=np.float32)
        if obs_np.ndim < 2 or obs_np.shape[-1] <= 0:
            return np.zeros((obs_np.shape[0],), dtype=np.float32)

        # compact obs: success at last index.
        # full obs in UAV env: success at index 5.
        success_idx = 5 if obs_np.shape[-1] > 5 else (obs_np.shape[-1] - 1)
        success = np.clip(obs_np[:, success_idx], 0.0, 1.0)
        stall = 1.0 - success
        return stall.astype(np.float32)

    def ppo_update(self, sample, update_actor=True):
        if len(sample) == 12:
            share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
            value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
            adv_targ, available_actions_batch = sample
        else:
            share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
            value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
            adv_targ, available_actions_batch, _ = sample

        old_action_log_probs_batch = check(old_action_log_probs_batch).to(**self.tpdv)
        adv_targ = check(adv_targ).to(**self.tpdv)
        value_preds_batch = check(value_preds_batch).to(**self.tpdv)
        return_batch = check(return_batch).to(**self.tpdv)
        active_masks_batch = check(active_masks_batch).to(**self.tpdv)

        stall_np = self._extract_stall_from_obs(obs_batch)
        stall_t = torch.as_tensor(stall_np, dtype=torch.float32, device=self.device).unsqueeze(-1)
        stall_rate_batch = float(stall_t.mean().item())
        violation_batch = stall_rate_batch - self.stall_rate_target

        values, action_log_probs, dist_entropy = self.policy.evaluate_actions(
            share_obs_batch,
            obs_batch,
            rnn_states_batch,
            rnn_states_critic_batch,
            actions_batch,
            masks_batch,
            available_actions_batch,
            active_masks_batch,
        )

        imp_weights = torch.exp(action_log_probs - old_action_log_probs_batch)

        with torch.no_grad():
            approx_kl = (old_action_log_probs_batch - action_log_probs).mean()
            clipfrac = ((imp_weights - 1.0).abs() > self.clip_param).float().mean()

        adv_penalized = adv_targ - float(self.lagrangian_lambda) * stall_t
        surr1 = imp_weights * adv_penalized
        surr2 = torch.clamp(imp_weights, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_penalized

        if self._use_policy_active_masks:
            policy_action_loss = (-torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True) * active_masks_batch).sum() / active_masks_batch.sum()
        else:
            policy_action_loss = -torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True).mean()

        policy_loss = policy_action_loss

        self.policy.actor_optimizer.zero_grad()
        if update_actor:
            (policy_loss - dist_entropy * self.entropy_coef).backward()

        if self._use_max_grad_norm:
            actor_grad_norm = nn.utils.clip_grad_norm_(self.policy.actor.parameters(), self.max_grad_norm)
        else:
            actor_grad_norm = get_gard_norm(self.policy.actor.parameters())

        self.policy.actor_optimizer.step()

        value_loss = self.cal_value_loss(values, value_preds_batch, return_batch, active_masks_batch)
        self.policy.critic_optimizer.zero_grad()
        (value_loss * self.value_loss_coef).backward()

        if self._use_max_grad_norm:
            critic_grad_norm = nn.utils.clip_grad_norm_(self.policy.critic.parameters(), self.max_grad_norm)
        else:
            critic_grad_norm = get_gard_norm(self.policy.critic.parameters())

        self.policy.critic_optimizer.step()

        # Dual ascent update after primal step.
        self.lagrangian_lambda = max(0.0, self.lagrangian_lambda + self.lambda_lr * violation_batch)
        self._stall_rate_acc += stall_rate_batch
        self._violation_acc += violation_batch
        self._stall_count += 1

        return value_loss, critic_grad_norm, policy_loss, dist_entropy, actor_grad_norm, imp_weights, approx_kl, clipfrac

    def train(self, buffer, update_actor=True):
        self._stall_rate_acc = 0.0
        self._violation_acc = 0.0
        self._stall_count = 0

        train_info = super().train(buffer, update_actor=update_actor)
        if self._stall_count > 0:
            train_info["stall_rate_est"] = self._stall_rate_acc / float(self._stall_count)
            train_info["constraint_violation"] = self._violation_acc / float(self._stall_count)
        else:
            train_info["stall_rate_est"] = 0.0
            train_info["constraint_violation"] = -self.stall_rate_target
        train_info["lagrangian_lambda"] = float(self.lagrangian_lambda)
        return train_info
