import numpy as np
import torch
import torch.nn as nn

from onpolicy.algorithms.r_mappo.algorithm.r_actor_critic import R_Critic
from onpolicy.algorithms.r_mappo.r_mappo import R_MAPPO
from onpolicy.algorithms.utils.util import check
from onpolicy.utils.util import get_gard_norm, huber_loss, mse_loss
from onpolicy.utils.valuenorm import ValueNorm


class LagR_MAPPO(R_MAPPO):
    """
    CMDP-style Lagrangian MAPPO with an additional cost critic.
    """

    def __init__(self, args, policy, device=torch.device("cpu")):
        super().__init__(args, policy, device=device)

        self.stall_rate_target = float(getattr(args, "stall_rate_target", 0.10))
        self.lambda_lr = float(getattr(args, "lambda_lr", 1e-3))
        self.lagrangian_lambda = float(getattr(args, "lagrangian_lambda_init", 0.0))
        self.lagrangian_lambda_max = float(getattr(args, "lagrangian_lambda_max", 100.0))
        self.cost_value_loss_coef = float(getattr(args, "cost_value_loss_coef", 0.5))

        cost_critic_lr = float(getattr(args, "cost_critic_lr", -1.0))
        if cost_critic_lr <= 0.0:
            cost_critic_lr = float(args.critic_lr)

        self.cost_critic = R_Critic(args, self.policy.share_obs_space, device=self.device)
        self.cost_critic_optimizer = torch.optim.Adam(
            self.cost_critic.parameters(),
            lr=cost_critic_lr,
            eps=args.opti_eps,
            weight_decay=args.weight_decay,
        )

        if self._use_popart:
            self.cost_value_normalizer = self.cost_critic.v_out
        elif self._use_valuenorm:
            self.cost_value_normalizer = ValueNorm(1, device=self.device)
        else:
            self.cost_value_normalizer = None

        self.constraint_enabled = True
        self.dual_update_enabled = True

    def set_constraint_enabled(self, enabled):
        self.constraint_enabled = bool(enabled)

    def set_dual_update_enabled(self, enabled):
        self.dual_update_enabled = bool(enabled)

    def set_lagrangian_lambda(self, value):
        self.lagrangian_lambda = float(np.clip(value, 0.0, self.lagrangian_lambda_max))

    def get_cost_values(self, cent_obs, rnn_states_critic, masks):
        cost_values, _ = self.cost_critic(cent_obs, rnn_states_critic, masks)
        return cost_values

    def cal_cost_value_loss(self, cost_values, cost_value_preds_batch, cost_return_batch, active_masks_batch):
        value_pred_clipped = cost_value_preds_batch + (cost_values - cost_value_preds_batch).clamp(
            -self.clip_param, self.clip_param
        )

        if self._use_popart or self._use_valuenorm:
            self.cost_value_normalizer.update(cost_return_batch)
            error_clipped = self.cost_value_normalizer.normalize(cost_return_batch) - value_pred_clipped
            error_original = self.cost_value_normalizer.normalize(cost_return_batch) - cost_values
        else:
            error_clipped = cost_return_batch - value_pred_clipped
            error_original = cost_return_batch - cost_values

        if self._use_huber_loss:
            value_loss_clipped = huber_loss(error_clipped, self.huber_delta)
            value_loss_original = huber_loss(error_original, self.huber_delta)
        else:
            value_loss_clipped = mse_loss(error_clipped)
            value_loss_original = mse_loss(error_original)

        if self._use_clipped_value_loss:
            cost_value_loss = torch.max(value_loss_original, value_loss_clipped)
        else:
            cost_value_loss = value_loss_original

        if self._use_value_active_masks:
            cost_value_loss = (cost_value_loss * active_masks_batch).sum() / active_masks_batch.sum()
        else:
            cost_value_loss = cost_value_loss.mean()

        return cost_value_loss

    def _parse_sample(self, sample):
        if len(sample) < 15:
            raise ValueError(
                "lagppo requires cost tensors in samples. "
                "Expected at least 15 entries, got {}.".format(len(sample))
            )

        share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
            value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
            adv_targ, available_actions_batch = sample[:12]

        cost_value_preds_batch, cost_return_batch, cost_adv_targ = sample[12:15]
        factor_batch = sample[15] if len(sample) > 15 else None

        return (
            share_obs_batch,
            obs_batch,
            rnn_states_batch,
            rnn_states_critic_batch,
            actions_batch,
            value_preds_batch,
            return_batch,
            masks_batch,
            active_masks_batch,
            old_action_log_probs_batch,
            adv_targ,
            available_actions_batch,
            cost_value_preds_batch,
            cost_return_batch,
            cost_adv_targ,
            factor_batch,
        )

    @staticmethod
    def _normalize_log_probs(log_probs, prefer_broadcast_first=False):
        """
        Ensure log-prob tensors are [B, 1].
        For buffered old log-probs, handle broadcasted storage from [B,1] -> [B,action_dim].
        """
        if log_probs.dim() == 1:
            return log_probs.unsqueeze(-1)
        if log_probs.shape[-1] == 1:
            return log_probs

        if prefer_broadcast_first:
            first = log_probs[..., :1]
            if torch.allclose(log_probs, first.expand_as(log_probs), atol=1e-6, rtol=1e-6):
                return first
        return torch.sum(log_probs, dim=-1, keepdim=True)

    def ppo_update(self, sample, update_actor=True):
        (
            share_obs_batch,
            obs_batch,
            rnn_states_batch,
            rnn_states_critic_batch,
            actions_batch,
            value_preds_batch,
            return_batch,
            masks_batch,
            active_masks_batch,
            old_action_log_probs_batch,
            adv_targ,
            available_actions_batch,
            cost_value_preds_batch,
            cost_return_batch,
            cost_adv_targ,
            factor_batch,
        ) = self._parse_sample(sample)

        old_action_log_probs_batch = check(old_action_log_probs_batch).to(**self.tpdv)
        adv_targ = check(adv_targ).to(**self.tpdv)
        value_preds_batch = check(value_preds_batch).to(**self.tpdv)
        return_batch = check(return_batch).to(**self.tpdv)
        active_masks_batch = check(active_masks_batch).to(**self.tpdv)
        cost_value_preds_batch = check(cost_value_preds_batch).to(**self.tpdv)
        cost_return_batch = check(cost_return_batch).to(**self.tpdv)
        cost_adv_targ = check(cost_adv_targ).to(**self.tpdv)
        if factor_batch is not None:
            factor_batch = check(factor_batch).to(**self.tpdv)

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

        cost_values, _ = self.cost_critic(share_obs_batch, rnn_states_critic_batch, masks_batch)

        old_action_log_probs_batch = self._normalize_log_probs(
            old_action_log_probs_batch, prefer_broadcast_first=True
        )
        action_log_probs = self._normalize_log_probs(action_log_probs)

        imp_weights = torch.exp(action_log_probs - old_action_log_probs_batch)
        with torch.no_grad():
            approx_kl = (old_action_log_probs_batch - action_log_probs).mean()
            clipfrac = ((imp_weights - 1.0).abs() > self.clip_param).float().mean()

        lag_weight = float(self.lagrangian_lambda) if self.constraint_enabled else 0.0
        adv_penalized = adv_targ - lag_weight * cost_adv_targ
        surr1 = imp_weights * adv_penalized
        surr2 = torch.clamp(imp_weights, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_penalized
        min_surr = torch.min(surr1, surr2)
        if factor_batch is not None:
            min_surr = factor_batch * min_surr

        if self._use_policy_active_masks:
            policy_action_loss = (-torch.sum(min_surr, dim=-1, keepdim=True) * active_masks_batch).sum() / active_masks_batch.sum()
        else:
            policy_action_loss = -torch.sum(min_surr, dim=-1, keepdim=True).mean()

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

        cost_value_loss = self.cal_cost_value_loss(
            cost_values, cost_value_preds_batch, cost_return_batch, active_masks_batch
        )
        self.cost_critic_optimizer.zero_grad()
        (cost_value_loss * self.cost_value_loss_coef).backward()
        if self._use_max_grad_norm:
            cost_critic_grad_norm = nn.utils.clip_grad_norm_(self.cost_critic.parameters(), self.max_grad_norm)
        else:
            cost_critic_grad_norm = get_gard_norm(self.cost_critic.parameters())
        self.cost_critic_optimizer.step()

        return (
            value_loss,
            critic_grad_norm,
            policy_loss,
            dist_entropy,
            actor_grad_norm,
            imp_weights,
            approx_kl,
            clipfrac,
            cost_value_loss,
            cost_critic_grad_norm,
        )

    def train(self, buffer, update_actor=True):
        if self._use_popart or self._use_valuenorm:
            advantages = buffer.returns[:-1] - self.value_normalizer.denormalize(buffer.value_preds[:-1])
            cost_advantages = buffer.cost_returns[:-1] - self.cost_value_normalizer.denormalize(buffer.cost_value_preds[:-1])
        else:
            advantages = buffer.returns[:-1] - buffer.value_preds[:-1]
            cost_advantages = buffer.cost_returns[:-1] - buffer.cost_value_preds[:-1]

        advantages_copy = advantages.copy()
        advantages_copy[buffer.active_masks[:-1] == 0.0] = np.nan
        mean_advantages = np.nanmean(advantages_copy)
        std_advantages = np.nanstd(advantages_copy)
        advantages = (advantages - mean_advantages) / (std_advantages + 1e-5)

        cost_adv_copy = cost_advantages.copy()
        cost_adv_copy[buffer.active_masks[:-1] == 0.0] = np.nan
        mean_cost_adv = np.nanmean(cost_adv_copy)
        std_cost_adv = np.nanstd(cost_adv_copy)
        cost_advantages = (cost_advantages - mean_cost_adv) / (std_cost_adv + 1e-5)

        train_info = {
            "value_loss": 0.0,
            "cost_value_loss": 0.0,
            "policy_loss": 0.0,
            "dist_entropy": 0.0,
            "actor_grad_norm": 0.0,
            "critic_grad_norm": 0.0,
            "cost_critic_grad_norm": 0.0,
            "ratio": 0.0,
            "ratio_std": 0.0,
            "approx_kl": 0.0,
            "clipfrac": 0.0,
        }

        for _ in range(self.ppo_epoch):
            if self._use_recurrent_policy:
                data_generator = buffer.recurrent_generator(
                    advantages, self.num_mini_batch, self.data_chunk_length, cost_advantages=cost_advantages
                )
            elif self._use_naive_recurrent:
                data_generator = buffer.naive_recurrent_generator(
                    advantages, self.num_mini_batch, cost_advantages=cost_advantages
                )
            else:
                data_generator = buffer.feed_forward_generator(
                    advantages, self.num_mini_batch, cost_advantages=cost_advantages
                )

            for sample in data_generator:
                value_loss, critic_grad_norm, policy_loss, dist_entropy, actor_grad_norm, imp_weights, \
                    approx_kl, clipfrac, cost_value_loss, cost_critic_grad_norm = self.ppo_update(sample, update_actor)

                train_info["value_loss"] += value_loss.item()
                train_info["cost_value_loss"] += cost_value_loss.item()
                train_info["policy_loss"] += policy_loss.item()
                train_info["dist_entropy"] += dist_entropy.item()
                train_info["actor_grad_norm"] += actor_grad_norm
                train_info["critic_grad_norm"] += critic_grad_norm
                train_info["cost_critic_grad_norm"] += cost_critic_grad_norm
                train_info["ratio"] += imp_weights.mean()
                train_info["ratio_std"] += imp_weights.std().item()
                train_info["approx_kl"] += approx_kl.item()
                train_info["clipfrac"] += clipfrac.item()

        num_updates = self.ppo_epoch * self.num_mini_batch
        for k in train_info.keys():
            train_info[k] /= num_updates

        active = buffer.active_masks[:-1]
        active_sum = float(np.sum(active))
        if active_sum > 0.0:
            constraint_cost_mean = float(np.sum(buffer.costs * active) / active_sum)
        else:
            constraint_cost_mean = 0.0
        violation = constraint_cost_mean - self.stall_rate_target

        if self.constraint_enabled and self.dual_update_enabled:
            self.lagrangian_lambda = float(np.clip(
                self.lagrangian_lambda + self.lambda_lr * violation,
                0.0,
                self.lagrangian_lambda_max,
            ))

        train_info["constraint_cost_mean"] = constraint_cost_mean
        train_info["constraint_violation"] = violation
        train_info["lagrangian_lambda"] = float(self.lagrangian_lambda)
        train_info["stall_rate_est"] = constraint_cost_mean

        return train_info

    def prep_training(self):
        super().prep_training()
        self.cost_critic.train()

    def prep_rollout(self):
        super().prep_rollout()
        self.cost_critic.eval()
