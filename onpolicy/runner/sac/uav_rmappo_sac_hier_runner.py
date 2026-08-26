import json
import os
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import wandb

from onpolicy.algorithms.iddpg.ddpg_continuous_agent import DDPGContinuousAgent
from onpolicy.algorithms.isac.sac_continuous_agent import SACContinuousAgent
from onpolicy.runner.separated.base_runner import Runner
from onpolicy.utils.offpolicy_replay_buffer import OffPolicyReplayBuffer
from onpolicy.utils.separated_buffer import SeparatedReplayBuffer

_HIER_LINK_SELECTION_MODES = frozenset(("rl_score",))


def _t2n(x):
    return x.detach().cpu().numpy()


class UAVRMAPPOSACHierRunner(Runner):
    """Hierarchical runner with PPO link/QP policies and an off-policy allocator."""

    def __init__(self, config):
        all_args = config["all_args"]
        self.allocator_algorithm = (
            "ddpg" if all_args.algorithm_name == "rmappo_ddpg_alloc" else "sac"
        )
        self.runner_tag = f"rmappo_{self.allocator_algorithm}_alloc"
        self.n_uavs = int(all_args.num_agents)
        self.use_link_stage = getattr(all_args, "link_selection_mode", "greedy_best") in _HIER_LINK_SELECTION_MODES
        self.use_allocator_stage = all_args.time_allocation_mode == "dirichlet"
        self._use_link_mappo = bool(getattr(all_args, "use_mappo_for_link_selection", False))
        self.link_agent_ids = list(range(self.n_uavs)) if self.use_link_stage else []
        self.alloc_agent_id = len(self.link_agent_ids) if self.use_allocator_stage else None
        self.qp_agent_offset = len(self.link_agent_ids) + (1 if self.use_allocator_stage else 0)
        self.qp_agent_ids = list(range(self.qp_agent_offset, self.qp_agent_offset + self.n_uavs))

        if not self.use_link_stage:
            raise ValueError(
                f"{self.runner_tag} requires a hierarchical link-selection mode such as rl_score."
            )
        if not self.use_allocator_stage:
            raise ValueError(f"{self.runner_tag} requires --time_allocation_mode dirichlet.")

        original_model_dir = all_args.model_dir
        all_args.model_dir = None
        super().__init__(config)
        all_args.model_dir = original_model_dir
        self.model_dir = original_model_dir
        eval_summary_json_path = getattr(all_args, "eval_summary_json_path", None)
        self.eval_summary_json_path = None
        if eval_summary_json_path:
            if not bool(getattr(all_args, "eval_only", False)):
                raise ValueError("--eval_summary_json_path requires --eval_only.")
            self.eval_summary_json_path = Path(eval_summary_json_path).expanduser()
            if not self.eval_summary_json_path.is_absolute():
                self.eval_summary_json_path = Path.cwd() / self.eval_summary_json_path
            if self.eval_summary_json_path.exists():
                raise FileExistsError(
                    f"Refusing to overwrite evaluation summary: {self.eval_summary_json_path}"
                )

        self.entropy_start = self.all_args.entropy_coef_start \
                             if hasattr(self.all_args, "entropy_coef_start") else self.trainer[0].entropy_coef
        self.entropy_end = self.all_args.entropy_coef_end \
                           if hasattr(self.all_args, "entropy_coef_end") else self.trainer[0].entropy_coef
        self.entropy_steps_end = getattr(self.all_args, "entropy_steps_end", None)
        self.use_entropy_decay = getattr(self.all_args, "use_linear_entropy_decay", False)

        if self.use_entropy_decay and self.entropy_steps_end > self.num_env_steps:
            raise ValueError("entropy_steps_end should be smaller than num_env_steps")

        expected_agents = len(self.link_agent_ids) + self.n_uavs + 1
        if self.num_agents != expected_agents:
            raise ValueError(f"Expected {expected_agents} agents in hierarchical env, got {self.num_agents}.")

        self._share_group_policies = bool(self.all_args.share_policy)
        if self._share_group_policies:
            self._validate_group_compatibility(self.link_agent_ids, "link")
            self._validate_group_compatibility(self.qp_agent_ids, "qp")
            self._bind_shared_group(self.link_agent_ids)
            self._bind_shared_group(self.qp_agent_ids)
            print(
                f"[{self.runner_tag}] shared policy enabled for link agents {self.link_agent_ids} "
                f"and QP agents {self.qp_agent_ids}; allocator stays "
                f"{self.allocator_algorithm.upper()}-separated."
            )
        else:
            print(
                f"[{self.runner_tag}] separated PPO policies for link agents {self.link_agent_ids} "
                f"and QP agents {self.qp_agent_ids}; allocator stays "
                f"{self.allocator_algorithm.upper()}-separated."
            )

        self._policy_groups = self._build_policy_groups()
        self._shared_group_buffers = {}
        for agent_ids in self._policy_groups:
            if self._group_uses_shared_policy(agent_ids):
                self._shared_group_buffers[tuple(agent_ids)] = self._make_shared_group_buffer(agent_ids)
                for agent_id in agent_ids:
                    self.buffer[agent_id] = None

        alloc_obs_space = self.envs.observation_space[self.alloc_agent_id]
        alloc_action_space = self.envs.action_space[self.alloc_agent_id]
        allocator_agent_cls = (
            DDPGContinuousAgent if self.allocator_algorithm == "ddpg" else SACContinuousAgent
        )
        self.alloc_agent = allocator_agent_cls(
            self.all_args,
            alloc_obs_space,
            alloc_action_space,
            self.device,
            tag="allocator",
        )
        self.alloc_obs_dim = self.alloc_agent.obs_dim
        self.alloc_action_dim = self.alloc_agent.action_dim
        allocator_buffer_size = int(
            self.all_args.ddpg_buffer_size
            if self.allocator_algorithm == "ddpg"
            else self.all_args.sac_buffer_size
        )
        self.alloc_buffer = OffPolicyReplayBuffer(
            capacity=allocator_buffer_size,
            obs_dim=self.alloc_obs_dim,
            action_dim=self.alloc_action_dim,
            action_dtype="float32",
        )

        if self.allocator_algorithm == "ddpg":
            self.allocator_learning_starts = int(self.all_args.ddpg_learning_starts)
            self.allocator_train_interval = max(1, int(self.all_args.ddpg_train_interval))
            self.allocator_gradient_steps = max(1, int(self.all_args.ddpg_gradient_steps))
        else:
            self.allocator_learning_starts = int(self.all_args.sac_learning_starts)
            self.allocator_train_interval = max(1, int(self.all_args.sac_train_interval))
            self.allocator_gradient_steps = max(1, int(self.all_args.sac_gradient_steps))

        self._env_step_count = 0
        self._pending_allocator = None
        self._pending_qp = None

        if self.model_dir is not None:
            self.restore()

    def _stage_groups(self):
        return [
            ("link", list(self.link_agent_ids)),
            ("allocator", [self.alloc_agent_id]),
            ("qp", list(self.qp_agent_ids)),
        ]

    def _get_policy_args(self, agent_id):
        policy_args = Namespace(**vars(self.all_args))
        if agent_id in self.link_agent_ids:
            policy_args.agent_role = "link"
        elif agent_id == self.alloc_agent_id:
            policy_args.agent_role = "allocator"
        else:
            policy_args.agent_role = "agent"
        return policy_args

    def _get_buffer_args(self, agent_id):
        buffer_args = Namespace(**vars(self.all_args))
        buffer_args.share_obs_is_obs = self._space_compatible(
            self._get_effective_share_observation_space(agent_id),
            self.envs.observation_space[agent_id],
        )
        return buffer_args

    @staticmethod
    def _coerce_metric_value(value):
        if isinstance(value, torch.Tensor):
            return float(value.detach().cpu().item())
        if isinstance(value, np.ndarray):
            if value.size != 1:
                raise ValueError(f"Expected scalar metric, got array with shape {value.shape}.")
            return float(value.reshape(-1)[0])
        return float(value)

    def _mean_metric_dicts(self, metric_dicts):
        if not metric_dicts:
            return {}

        aggregated = {}
        for key in metric_dicts[0].keys():
            aggregated[key] = float(
                np.mean([self._coerce_metric_value(metric_dict[key]) for metric_dict in metric_dicts])
            )
        return aggregated

    def _summarize_stage_train_infos(self, train_infos, allocator_info=None):
        stage_train_infos = {}
        for stage_name, agent_ids in (("link", self.link_agent_ids), ("qp", self.qp_agent_ids)):
            metric_dicts = [train_infos[agent_id] for agent_id in agent_ids if train_infos[agent_id] is not None]
            if not metric_dicts:
                continue

            if self._group_uses_shared_policy(agent_ids):
                stage_train_infos[stage_name] = self._mean_metric_dicts([metric_dicts[0]])
            else:
                stage_train_infos[stage_name] = self._mean_metric_dicts(metric_dicts)

        if allocator_info is not None:
            stage_train_infos["allocator"] = dict(allocator_info)

        return stage_train_infos

    def _use_centralized_v_for_agent(self, agent_id):
        return self.use_link_stage and self._use_link_mappo and agent_id in self.link_agent_ids

    def _get_effective_share_observation_space(self, agent_id):
        if self._use_centralized_v_for_agent(agent_id):
            return self.envs.share_observation_space[agent_id]
        return self.envs.observation_space[agent_id]

    @staticmethod
    def _space_signature(space):
        name = space.__class__.__name__
        if name == "Discrete":
            return name, int(space.n)
        if name == "MultiDiscrete":
            return name, tuple(np.asarray(space.nvec, dtype=np.int64).tolist())
        if name == "Box":
            return name, tuple(space.shape), str(space.dtype)
        return name, repr(space)

    @classmethod
    def _space_compatible(cls, left_space, right_space):
        return cls._space_signature(left_space) == cls._space_signature(right_space)

    def _validate_group_compatibility(self, agent_ids, tag):
        if len(agent_ids) <= 1:
            return

        master_id = agent_ids[0]
        master_obs = self.envs.observation_space[master_id]
        master_share_obs = self._get_effective_share_observation_space(master_id)
        master_action = self.envs.action_space[master_id]

        for agent_id in agent_ids[1:]:
            if not self._space_compatible(master_obs, self.envs.observation_space[agent_id]):
                raise ValueError(f"share_policy=True requires compatible {tag} obs spaces.")
            if not self._space_compatible(master_share_obs, self._get_effective_share_observation_space(agent_id)):
                raise ValueError(f"share_policy=True requires compatible {tag} share-obs spaces.")
            if not self._space_compatible(master_action, self.envs.action_space[agent_id]):
                raise ValueError(f"share_policy=True requires compatible {tag} action spaces.")

    def _bind_shared_group(self, agent_ids):
        if len(agent_ids) <= 1:
            return

        master_id = agent_ids[0]
        master_policy = self.policy[master_id]
        master_trainer = self.trainer[master_id]
        for agent_id in agent_ids[1:]:
            self.policy[agent_id] = master_policy
            self.trainer[agent_id] = master_trainer

    def _build_policy_groups(self):
        if self._share_group_policies:
            return [list(self.link_agent_ids), list(self.qp_agent_ids)]
        return [[agent_id] for agent_id in self.link_agent_ids] + [[agent_id] for agent_id in self.qp_agent_ids]

    def _make_shared_group_buffer(self, agent_ids):
        master_id = agent_ids[0]
        args = Namespace(**vars(self.all_args))
        args.n_rollout_threads = self.n_rollout_threads * len(agent_ids)
        args.share_obs_is_obs = self._group_share_obs_matches_obs(agent_ids)
        share_obs_space = self._get_effective_share_observation_space(master_id)
        return SeparatedReplayBuffer(
            args,
            self.envs.observation_space[master_id],
            share_obs_space,
            self.envs.action_space[master_id],
        )

    def _get_shared_group_buffer(self, agent_ids):
        if not self._group_uses_shared_policy(agent_ids):
            return None
        return self._shared_group_buffers.get(tuple(agent_ids))

    def _group_share_obs_matches_obs(self, agent_ids):
        if not agent_ids:
            return False
        master_id = agent_ids[0]
        return self._space_compatible(
            self._get_effective_share_observation_space(master_id),
            self.envs.observation_space[master_id],
        )

    def _build_group_share_obs(self, obs_batch, agent_ids):
        obs_batch = np.asarray(obs_batch, dtype=np.float32)
        if obs_batch.ndim == 2:
            obs_batch = obs_batch[:, None, :]

        if agent_ids and self._use_centralized_v_for_agent(agent_ids[0]):
            share_obs = obs_batch.reshape(obs_batch.shape[0], -1)
            return {agent_id: share_obs for agent_id in agent_ids}

        return {
            agent_id: np.asarray(obs_batch[:, local_idx], dtype=np.float32)
            for local_idx, agent_id in enumerate(agent_ids)
        }

    @staticmethod
    def _flatten_group_batch(batch):
        batch = np.asarray(batch)
        if batch.ndim < 2:
            raise ValueError(f"Expected group batch with agent axis, got shape {batch.shape}.")
        return np.swapaxes(batch, 0, 1).reshape(-1, *batch.shape[2:])

    def _build_flat_group_share_obs(self, obs_batch, agent_ids):
        obs_batch = np.asarray(obs_batch, dtype=np.float32)
        if obs_batch.ndim == 2:
            obs_batch = obs_batch[:, None, :]

        if self._group_share_obs_matches_obs(agent_ids):
            return self._flatten_group_batch(obs_batch).astype(np.float32, copy=False)

        if agent_ids and self._use_centralized_v_for_agent(agent_ids[0]):
            share_obs = obs_batch.reshape(obs_batch.shape[0], -1)
            return np.tile(share_obs, (len(agent_ids), 1)).astype(np.float32, copy=False)

        return self._flatten_group_batch(obs_batch).astype(np.float32, copy=False)

    def _reshape_flat_group_output(self, flat_batch, agent_ids):
        flat_batch = np.asarray(flat_batch)
        group_size = len(agent_ids)
        if group_size == 0:
            raise ValueError("agent_ids must not be empty.")
        if flat_batch.shape[0] != self.n_rollout_threads * group_size:
            raise ValueError(
                f"Expected leading dimension {self.n_rollout_threads * group_size}, got {flat_batch.shape[0]}."
            )
        return flat_batch.reshape(group_size, self.n_rollout_threads, *flat_batch.shape[1:])

    def _write_shared_group_obs(self, agent_ids, step, obs_batch):
        buffer = self._get_shared_group_buffer(agent_ids)
        flat_obs = self._flatten_group_batch(np.asarray(obs_batch, dtype=np.float32)).astype(np.float32, copy=False)
        buffer.obs[step] = flat_obs
        if not buffer.share_obs_is_obs:
            buffer.share_obs[step] = self._build_flat_group_share_obs(obs_batch, agent_ids)
        return buffer

    def _insert_shared_group_transition(self, agent_ids, next_obs_batch, data, reward_batch, done_batch):
        buffer = self._get_shared_group_buffer(agent_ids)
        next_obs_batch = np.asarray(next_obs_batch, dtype=np.float32)
        reward_batch = np.asarray(reward_batch, dtype=np.float32)
        done_batch = np.asarray(done_batch, dtype=bool)

        if reward_batch.ndim == 2:
            reward_batch = reward_batch[..., None]
        elif reward_batch.ndim != 3 or reward_batch.shape[-1] != 1:
            raise ValueError(
                f"Expected reward batch shape (threads, agents) or (threads, agents, 1), got {reward_batch.shape}."
            )

        if done_batch.ndim == 3 and done_batch.shape[-1] == 1:
            done_batch = done_batch[..., 0]
        elif done_batch.ndim != 2:
            raise ValueError(
                f"Expected done batch shape (threads, agents) or (threads, agents, 1), got {done_batch.shape}."
            )

        flat_next_obs = self._flatten_group_batch(next_obs_batch).astype(np.float32, copy=False)
        if buffer.share_obs_is_obs:
            flat_next_share_obs = flat_next_obs
        else:
            flat_next_share_obs = self._build_flat_group_share_obs(next_obs_batch, agent_ids)

        flat_done = self._flatten_group_batch(done_batch).reshape(-1)
        flat_rewards = self._flatten_group_batch(reward_batch).astype(np.float32, copy=False)
        masks = np.ones((buffer.n_rollout_threads, 1), dtype=np.float32)
        masks[flat_done] = 0.0

        rnn_states = data["_flat_rnn_states"].copy()
        rnn_states_critic = data["_flat_rnn_states_critic"].copy()
        rnn_states[flat_done] = 0.0
        rnn_states_critic[flat_done] = 0.0

        buffer.insert(
            flat_next_share_obs,
            flat_next_obs,
            rnn_states,
            rnn_states_critic,
            data["_flat_actions"],
            data["_flat_action_log_probs"],
            data["_flat_values"],
            flat_rewards,
            masks,
        )

    def _get_zero_group_obs(self, agent_ids):
        obs_shape = self.envs.observation_space[agent_ids[0]].shape
        return np.zeros((self.n_rollout_threads, len(agent_ids), *obs_shape), dtype=np.float32)

    def _group_uses_shared_policy(self, agent_ids):
        if len(agent_ids) <= 1:
            return False
        master_policy = self.policy[agent_ids[0]]
        return all(self.policy[agent_id] is master_policy for agent_id in agent_ids[1:])

    def _apply_lr_decay_unique_policies(self, episode, episodes):
        visited = set()
        for agent_ids in self._policy_groups:
            master_id = agent_ids[0]
            policy = self.trainer[master_id].policy
            policy_id = id(policy)
            if policy_id in visited:
                continue
            policy.lr_decay(episode, episodes)
            visited.add(policy_id)

    def _apply_entropy_decay_unique_trainers(self, total_num_steps):
        steps_elapsed = min(total_num_steps, self.entropy_steps_end)
        frac = (self.entropy_end - self.entropy_start) / self.entropy_steps_end
        new_coef = self.entropy_start + frac * steps_elapsed

        visited = set()
        for agent_ids in self._policy_groups:
            master_id = agent_ids[0]
            trainer = self.trainer[master_id]
            trainer_id = id(trainer)
            if trainer_id in visited:
                continue
            trainer.entropy_coef = new_coef
            visited.add(trainer_id)

        if self.use_wandb:
            wandb.log({"entropy_coef": new_coef}, step=total_num_steps)

        return new_coef

    @torch.no_grad()
    def compute(self):
        for agent_ids in self._policy_groups:
            master_id = agent_ids[0]
            trainer = self.trainer[master_id]
            trainer.prep_rollout()
            shared_buffer = self._get_shared_group_buffer(agent_ids)

            if shared_buffer is not None:
                next_value = trainer.policy.get_values(
                    shared_buffer.share_obs[-1],
                    shared_buffer.rnn_states_critic[-1],
                    shared_buffer.masks[-1],
                )
                shared_buffer.compute_returns(_t2n(next_value), trainer.value_normalizer)
                continue

            buffer = self.buffer[master_id]
            next_value = trainer.policy.get_values(
                buffer.share_obs[-1],
                buffer.rnn_states_critic[-1],
                buffer.masks[-1],
            )
            buffer.compute_returns(_t2n(next_value), trainer.value_normalizer)

    def train(self):
        train_infos = [None for _ in range(self.num_agents)]

        for agent_ids in self._policy_groups:
            master_id = agent_ids[0]
            trainer = self.trainer[master_id]
            trainer.prep_training()
            shared_buffer = self._get_shared_group_buffer(agent_ids)

            if shared_buffer is not None:
                train_info = trainer.train(shared_buffer)
                shared_buffer.after_update()
            else:
                train_info = trainer.train(self.buffer[master_id])
                self.buffer[master_id].after_update()

            for agent_id in agent_ids:
                train_infos[agent_id] = dict(train_info)

        return train_infos

    def warmup(self):
        stage_obs = np.asarray(self.envs.reset_link(), dtype=np.float32)
        shared_buffer = self._get_shared_group_buffer(self.link_agent_ids)
        if shared_buffer is not None:
            self._write_shared_group_obs(self.link_agent_ids, 0, stage_obs)
        else:
            share_obs = self._build_group_share_obs(stage_obs, self.link_agent_ids)
            for local_idx, agent_id in enumerate(self.link_agent_ids):
                obs_agent = np.asarray(stage_obs[:, local_idx], dtype=np.float32)
                self.buffer[agent_id].obs[0] = obs_agent
                self.buffer[agent_id].share_obs[0] = share_obs[agent_id]
        return stage_obs

    @torch.no_grad()
    def _collect_group(self, step, obs_batch, agent_ids):
        obs_batch = np.asarray(obs_batch, dtype=np.float32)
        if obs_batch.ndim == 2:
            obs_batch = obs_batch[:, None, :]

        group = {
            "values": {},
            "actions": {},
            "action_log_probs": {},
            "rnn_states": {},
            "rnn_states_critic": {},
        }

        shared_buffer = self._get_shared_group_buffer(agent_ids)
        if shared_buffer is not None:
            master_id = agent_ids[0]
            shared_buffer = self._write_shared_group_obs(agent_ids, step, obs_batch)
            flat_obs = shared_buffer.obs[step]
            flat_share_obs = shared_buffer.share_obs[step]
            flat_rnn_states = shared_buffer.rnn_states[step]
            flat_rnn_states_critic = shared_buffer.rnn_states_critic[step]
            flat_masks = shared_buffer.masks[step]

            self.trainer[master_id].prep_rollout()
            value, action, action_log_prob, rnn_state, rnn_state_critic = self.trainer[master_id].policy.get_actions(
                flat_share_obs,
                flat_obs,
                flat_rnn_states,
                flat_rnn_states_critic,
                flat_masks,
            )

            group["_flat_values"] = _t2n(value)
            group["_flat_actions"] = _t2n(action)
            group["_flat_action_log_probs"] = _t2n(action_log_prob)
            group["_flat_rnn_states"] = _t2n(rnn_state)
            group["_flat_rnn_states_critic"] = _t2n(rnn_state_critic)

            value_chunks = self._reshape_flat_group_output(group["_flat_values"], agent_ids)
            action_chunks = self._reshape_flat_group_output(group["_flat_actions"], agent_ids)
            action_log_prob_chunks = self._reshape_flat_group_output(group["_flat_action_log_probs"], agent_ids)
            rnn_state_chunks = self._reshape_flat_group_output(group["_flat_rnn_states"], agent_ids)
            rnn_state_critic_chunks = self._reshape_flat_group_output(group["_flat_rnn_states_critic"], agent_ids)

            for agent_id, value_chunk, action_chunk, log_prob_chunk, rnn_chunk, critic_chunk in zip(
                agent_ids,
                value_chunks,
                action_chunks,
                action_log_prob_chunks,
                rnn_state_chunks,
                rnn_state_critic_chunks,
            ):
                group["values"][agent_id] = value_chunk
                group["actions"][agent_id] = action_chunk
                group["action_log_probs"][agent_id] = log_prob_chunk
                group["rnn_states"][agent_id] = rnn_chunk
                group["rnn_states_critic"][agent_id] = critic_chunk
            if len(agent_ids) == 1:
                group["actions_env"] = action_chunks[0]
            else:
                group["actions_env"] = np.swapaxes(action_chunks, 0, 1)
        else:
            share_obs_batch = self._build_group_share_obs(obs_batch, agent_ids)
            actions_env = []
            for local_idx, agent_id in enumerate(agent_ids):
                obs_agent = np.asarray(obs_batch[:, local_idx], dtype=np.float32)
                self.buffer[agent_id].obs[step] = obs_agent
                self.buffer[agent_id].share_obs[step] = share_obs_batch[agent_id]

            for agent_id in agent_ids:
                self.trainer[agent_id].prep_rollout()
                value, action, action_log_prob, rnn_state, rnn_state_critic = self.trainer[agent_id].policy.get_actions(
                    self.buffer[agent_id].share_obs[step],
                    self.buffer[agent_id].obs[step],
                    self.buffer[agent_id].rnn_states[step],
                    self.buffer[agent_id].rnn_states_critic[step],
                    self.buffer[agent_id].masks[step],
                )

                group["values"][agent_id] = _t2n(value)
                group["actions"][agent_id] = _t2n(action)
                group["action_log_probs"][agent_id] = _t2n(action_log_prob)
                group["rnn_states"][agent_id] = _t2n(rnn_state)
                group["rnn_states_critic"][agent_id] = _t2n(rnn_state_critic)
                actions_env.append(group["actions"][agent_id])
            if len(agent_ids) == 1:
                group["actions_env"] = actions_env[0]
            else:
                group["actions_env"] = np.stack(actions_env, axis=1)
        return group

    def _insert_transition(self, agent_id, next_obs, data, reward, done, next_share_obs=None):
        next_obs = np.asarray(next_obs, dtype=np.float32)
        if next_share_obs is None:
            next_share_obs = next_obs
        next_share_obs = np.asarray(next_share_obs, dtype=np.float32)
        masks = np.ones((self.n_rollout_threads, 1), dtype=np.float32)
        masks[done] = 0.0

        rnn_states = data["rnn_states"][agent_id].copy()
        rnn_states_critic = data["rnn_states_critic"][agent_id].copy()
        rnn_states[done] = 0.0
        rnn_states_critic[done] = 0.0

        self.buffer[agent_id].insert(
            next_share_obs,
            next_obs,
            rnn_states,
            rnn_states_critic,
            data["actions"][agent_id],
            data["action_log_probs"][agent_id],
            data["values"][agent_id],
            reward,
            masks,
        )

    def _insert_link_transitions(self, link_data, next_link_obs, rewards, dones):
        next_link_obs = np.asarray(next_link_obs, dtype=np.float32)
        rewards = np.asarray(rewards, dtype=np.float32)
        dones = np.asarray(dones, dtype=bool)
        shared_buffer = self._get_shared_group_buffer(self.link_agent_ids)
        if shared_buffer is not None:
            self._insert_shared_group_transition(
                self.link_agent_ids,
                next_link_obs,
                link_data,
                rewards[:, self.link_agent_ids],
                dones[:, self.link_agent_ids],
            )
            return
        share_obs = self._build_group_share_obs(next_link_obs, self.link_agent_ids)
        for local_idx, agent_id in enumerate(self.link_agent_ids):
            self._insert_transition(
                agent_id=agent_id,
                next_obs=next_link_obs[:, local_idx],
                next_share_obs=share_obs[agent_id],
                data=link_data,
                reward=rewards[:, agent_id],
                done=dones[:, agent_id],
            )

    def _finalize_pending_allocator(self, alloc_obs):
        if self._pending_allocator is None:
            return

        next_obs = np.asarray(alloc_obs, dtype=np.float32)
        self.alloc_buffer.add_batch(
            obs=self._pending_allocator["obs"],
            actions=self._pending_allocator["actions"],
            rewards=self._pending_allocator["rewards"],
            next_obs=next_obs,
            dones=self._pending_allocator["dones"],
        )
        self._pending_allocator = None

    def _insert_pending_qp(self, qp_obs):
        if self._pending_qp is None:
            return

        qp_obs = np.asarray(qp_obs, dtype=np.float32)
        shared_buffer = self._get_shared_group_buffer(self.qp_agent_ids)
        if shared_buffer is not None:
            self._insert_shared_group_transition(
                self.qp_agent_ids,
                qp_obs,
                self._pending_qp,
                self._pending_qp["_shared_reward_batch"],
                self._pending_qp["_shared_done_batch"],
            )
            self._pending_qp = None
            return

        share_obs = self._build_group_share_obs(qp_obs, self.qp_agent_ids)
        for local_idx, agent_id in enumerate(self.qp_agent_ids):
            pending = self._pending_qp[agent_id]
            self._insert_transition(
                agent_id=agent_id,
                next_obs=qp_obs[:, local_idx],
                next_share_obs=share_obs[agent_id],
                data=self._pending_qp,
                reward=pending["reward"],
                done=pending["done"],
            )
        self._pending_qp = None

    def _flush_pending_terminal(self):
        if self._pending_allocator is not None:
            zero_next = np.zeros_like(self._pending_allocator["obs"], dtype=np.float32)
            done = np.ones_like(self._pending_allocator["dones"], dtype=np.float32)
            self.alloc_buffer.add_batch(
                obs=self._pending_allocator["obs"],
                actions=self._pending_allocator["actions"],
                rewards=self._pending_allocator["rewards"],
                next_obs=zero_next,
                dones=done,
            )
            self._pending_allocator = None

        if self._pending_qp is not None:
            shared_buffer = self._get_shared_group_buffer(self.qp_agent_ids)
            if shared_buffer is not None:
                done = np.ones((self.n_rollout_threads, len(self.qp_agent_ids)), dtype=bool)
                self._insert_shared_group_transition(
                    self.qp_agent_ids,
                    self._get_zero_group_obs(self.qp_agent_ids),
                    self._pending_qp,
                    self._pending_qp["_shared_reward_batch"],
                    done,
                )
            else:
                for agent_id in self.qp_agent_ids:
                    next_obs = np.zeros_like(self.buffer[agent_id].obs[0], dtype=np.float32)
                    done = np.ones((self.n_rollout_threads,), dtype=bool)
                    self._insert_transition(
                        agent_id=agent_id,
                        next_obs=next_obs,
                        data=self._pending_qp,
                        reward=self._pending_qp[agent_id]["reward"],
                        done=done,
                    )
            self._pending_qp = None

    def _record_pending_allocator(self, alloc_obs, alloc_actions, rewards, dones):
        self._pending_allocator = {
            "obs": np.asarray(alloc_obs, dtype=np.float32),
            "actions": np.asarray(alloc_actions, dtype=np.float32),
            "rewards": np.asarray(rewards[:, self.alloc_agent_id], dtype=np.float32),
            "dones": np.asarray(dones[:, self.alloc_agent_id], dtype=np.float32),
        }

    def _record_pending_qp(self, qp_data, rewards, dones):
        pending = {
            "values": qp_data["values"],
            "actions": qp_data["actions"],
            "action_log_probs": qp_data["action_log_probs"],
            "rnn_states": qp_data["rnn_states"],
            "rnn_states_critic": qp_data["rnn_states_critic"],
        }
        if "_flat_values" in qp_data:
            pending["_flat_values"] = qp_data["_flat_values"]
            pending["_flat_actions"] = qp_data["_flat_actions"]
            pending["_flat_action_log_probs"] = qp_data["_flat_action_log_probs"]
            pending["_flat_rnn_states"] = qp_data["_flat_rnn_states"]
            pending["_flat_rnn_states_critic"] = qp_data["_flat_rnn_states_critic"]
            pending["_shared_reward_batch"] = np.asarray(rewards[:, self.qp_agent_ids], dtype=np.float32)
            pending["_shared_done_batch"] = np.asarray(dones[:, self.qp_agent_ids], dtype=bool)
        for agent_id in self.qp_agent_ids:
            pending[agent_id] = {
                "reward": np.asarray(rewards[:, agent_id], dtype=np.float32),
                "done": np.asarray(dones[:, agent_id], dtype=bool),
            }
        self._pending_qp = pending

    def _maybe_train_allocator(self):
        if self._env_step_count % self.allocator_train_interval != 0:
            return {}
        if len(self.alloc_buffer) < max(self.allocator_learning_starts, self.alloc_agent.batch_size):
            return {}

        metrics = {}
        count = 0
        for _ in range(self.allocator_gradient_steps):
            out = self.alloc_agent.train_step(self.alloc_buffer)
            if out is None:
                continue
            count += 1
            for key, value in out.items():
                metrics[key] = metrics.get(key, 0.0) + float(value)

        if count == 0:
            return {}
        return {key: value / float(count) for key, value in metrics.items()}

    def _extract_env_infos(self, infos):
        env_infos = {}
        if infos is None:
            return env_infos

        ep_stats = []
        for info in infos:
            if isinstance(info, dict) and info.get("episode_done", False) and "stats" in info:
                ep_stats.append(info["stats"])

        if ep_stats:
            for key in ep_stats[0].keys():
                env_infos[f"stats/{key}"] = [float(np.mean([d[key] for d in ep_stats]))]
        return env_infos

    def _build_stage_train_infos(self, train_infos, allocator_info, episode_reward_sums, infos):
        stage_train_infos = self._summarize_stage_train_infos(train_infos, allocator_info)

        for stage_name, agent_ids in self._stage_groups():
            stage_train_infos.setdefault(stage_name, {})
            stage_train_infos[stage_name]["average_episode_rewards"] = float(
                np.mean(np.asarray(episode_reward_sums[:, agent_ids], dtype=np.float32))
            )

            stage_individual_rewards = []
            if infos is not None:
                for info in infos:
                    ir = info.get("individual_reward", None)
                    if ir is None:
                        continue
                    stage_values = [float(ir[agent_id]) for agent_id in agent_ids if len(ir) > agent_id]
                    if stage_values:
                        stage_individual_rewards.append(float(np.mean(stage_values)))
            if stage_individual_rewards:
                stage_train_infos[stage_name]["individual_rewards"] = float(np.mean(stage_individual_rewards))

        stage_train_infos.setdefault("allocator", {})
        stage_train_infos["allocator"][f"{self.allocator_algorithm}/random_action"] = float(
            1.0 if len(self.alloc_buffer) < self.allocator_learning_starts else 0.0
        )
        return stage_train_infos

    def log_train(self, stage_train_infos, total_num_steps):
        for stage_name, metrics in stage_train_infos.items():
            for metric_name, value in metrics.items():
                stage_key = f"{stage_name}/{metric_name}"
                scalar = self._coerce_metric_value(value)
                if self.use_wandb:
                    wandb.log({stage_key: scalar}, step=total_num_steps)
                else:
                    self.writter.add_scalars(stage_key, {stage_key: scalar}, total_num_steps)

    def log_env(self, env_infos, total_num_steps):
        for key, value in env_infos.items():
            if len(value) == 0:
                continue
            if self.use_wandb:
                wandb.log({key: np.mean(value)}, step=total_num_steps)
            else:
                self.writter.add_scalars(key, {key: np.mean(value)}, total_num_steps)

    def run(self):
        stage_obs = self.warmup()

        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads

        for episode in range(episodes):
            if self.use_linear_lr_decay:
                self._apply_lr_decay_unique_policies(episode, episodes)

            if self.use_entropy_decay:
                total_num_steps = episode * self.episode_length * self.n_rollout_threads
                self._apply_entropy_decay_unique_trainers(total_num_steps)

            infos = None
            self._pending_allocator = None
            self._pending_qp = None
            episode_reward_sums = np.zeros((self.n_rollout_threads, self.num_agents), dtype=np.float32)
            last_allocator_info = {}

            for step in range(self.episode_length):
                link_data = self._collect_group(step, stage_obs, self.link_agent_ids)
                alloc_obs = np.asarray(self.envs.step_link(link_data["actions_env"]), dtype=np.float32)

                self._finalize_pending_allocator(alloc_obs)
                alloc_random = len(self.alloc_buffer) < self.allocator_learning_starts
                alloc_actions = self.alloc_agent.select_actions(
                    alloc_obs,
                    deterministic=False,
                    random_actions=alloc_random,
                )
                qp_obs = np.asarray(self.envs.step_allocator(alloc_actions), dtype=np.float32)

                self._insert_pending_qp(qp_obs)
                qp_data = self._collect_group(step, qp_obs, self.qp_agent_ids)

                next_stage_obs, rewards, dones, infos = self.envs.step_qp(qp_data["actions_env"])
                next_stage_obs = np.asarray(next_stage_obs, dtype=np.float32)
                rewards = np.asarray(rewards, dtype=np.float32)
                dones = np.asarray(dones, dtype=bool)
                episode_reward_sums += rewards[:, :, 0]

                self._insert_link_transitions(link_data, next_stage_obs, rewards, dones)
                self._record_pending_allocator(alloc_obs, alloc_actions, rewards[:, :, 0], dones)
                self._record_pending_qp(qp_data, rewards, dones)
                stage_obs = next_stage_obs

                self._env_step_count += 1
                allocator_info = self._maybe_train_allocator()
                if allocator_info:
                    last_allocator_info = allocator_info

            self._flush_pending_terminal()

            self.compute()
            train_infos = self.train()
            stage_train_infos = self._build_stage_train_infos(
                train_infos,
                last_allocator_info,
                episode_reward_sums,
                infos,
            )
            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads

            if episode % self.save_interval == 0 or episode == episodes - 1:
                self.save()

            if episode % self.log_interval == 0:
                end = time.time()
                print(
                    "\n Algo {} Exp {} updates {}/{} episodes, total num timesteps {}/{}, FPS {}.\n".format(
                        self.algorithm_name,
                        self.experiment_name,
                        episode,
                        episodes,
                        total_num_steps,
                        self.num_env_steps,
                        int(total_num_steps / (end - start)),
                    )
                )
                self.log_train(stage_train_infos, total_num_steps)
                self.log_env(self._extract_env_infos(infos), total_num_steps)

            if episode % self.eval_interval == 0 and self.use_eval:
                self.eval(total_num_steps)

    @torch.no_grad()
    def _act_group(self, obs_batch, agent_ids, rnn_states, masks):
        obs_batch = np.asarray(obs_batch, dtype=np.float32)
        if obs_batch.ndim == 2:
            obs_batch = obs_batch[:, None, :]

        actions = []
        next_rnn_states = {}
        if self._group_uses_shared_policy(agent_ids):
            master_id = agent_ids[0]
            flat_obs = np.concatenate(
                [np.asarray(obs_batch[:, local_idx], dtype=np.float32) for local_idx in range(len(agent_ids))],
                axis=0,
            )
            flat_rnn_states = np.concatenate([rnn_states[:, agent_id] for agent_id in agent_ids], axis=0)
            flat_masks = np.concatenate([masks[:, agent_id] for agent_id in agent_ids], axis=0)

            self.trainer[master_id].prep_rollout()
            action, rnn_state = self.trainer[master_id].policy.act(
                flat_obs,
                flat_rnn_states,
                flat_masks,
                deterministic=True,
            )

            action_chunks = np.split(_t2n(action), len(agent_ids), axis=0)
            rnn_state_chunks = np.split(_t2n(rnn_state), len(agent_ids), axis=0)
            for agent_id, action_chunk, rnn_chunk in zip(agent_ids, action_chunks, rnn_state_chunks):
                actions.append(action_chunk)
                next_rnn_states[agent_id] = rnn_chunk
        else:
            for local_idx, agent_id in enumerate(agent_ids):
                self.trainer[agent_id].prep_rollout()
                action, rnn_state = self.trainer[agent_id].policy.act(
                    np.asarray(obs_batch[:, local_idx], dtype=np.float32),
                    rnn_states[:, agent_id],
                    masks[:, agent_id],
                    deterministic=True,
                )
                actions.append(_t2n(action))
                next_rnn_states[agent_id] = _t2n(rnn_state)

        if len(agent_ids) == 1:
            action_env = actions[0]
        else:
            action_env = np.stack(actions, axis=1)
        return action_env, next_rnn_states

    def _eval_seed_base(self):
        configured = getattr(self.all_args, "eval_seed_base", None)
        if configured is not None:
            return int(configured)
        return int(self.all_args.seed * 50000)

    def _eval_episode_seeds(self, batch_idx):
        start = self._eval_seed_base() + batch_idx * self.n_eval_rollout_threads
        return [start + rank for rank in range(self.n_eval_rollout_threads)]

    def _write_eval_summary(self, eval_env_infos):
        if self.eval_summary_json_path is None:
            return None
        summary = {
            key: float(values[0])
            for key, values in eval_env_infos.items()
            if values
        }
        summary.update(
            {
                "algorithm_name": str(self.all_args.algorithm_name),
                "seed": int(self.all_args.seed),
                "eval_seed_base": int(self._eval_seed_base()),
                "eval_episodes": int(self.all_args.eval_episodes),
                "model_dir": str(Path(self.model_dir).resolve()),
            }
        )
        self.eval_summary_json_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.eval_summary_json_path.with_name(
            f".{self.eval_summary_json_path.name}.tmp-{os.getpid()}"
        )
        temporary.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.eval_summary_json_path)
        print(f"wrote evaluation summary: {self.eval_summary_json_path}")
        return summary

    @torch.no_grad()
    def eval(self, total_num_steps):
        eval_episode_rewards = []
        ep_stats = []
        idv_lists = [[] for _ in range(self.num_agents)]

        for batch_idx in range(self.all_args.eval_episodes // self.n_eval_rollout_threads):
            stage_obs = np.asarray(
                self.eval_envs.reset_link(seeds=self._eval_episode_seeds(batch_idx)),
                dtype=np.float32,
            )
            eval_rnn_states = np.zeros(
                (self.n_eval_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size),
                dtype=np.float32,
            )
            eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)

            for _step in range(self.episode_length):
                link_actions, link_rnn = self._act_group(stage_obs, self.link_agent_ids, eval_rnn_states, eval_masks)
                for agent_id, value in link_rnn.items():
                    eval_rnn_states[:, agent_id] = value
                alloc_obs = np.asarray(self.eval_envs.step_link(link_actions), dtype=np.float32)

                alloc_action = self.alloc_agent.select_actions(
                    alloc_obs,
                    deterministic=True,
                    random_actions=False,
                )
                qp_obs = np.asarray(self.eval_envs.step_allocator(alloc_action), dtype=np.float32)

                qp_actions, qp_rnn = self._act_group(qp_obs, self.qp_agent_ids, eval_rnn_states, eval_masks)
                for agent_id, value in qp_rnn.items():
                    eval_rnn_states[:, agent_id] = value

                stage_obs, rewards, dones, infos = self.eval_envs.step_qp(qp_actions)
                stage_obs = np.asarray(stage_obs, dtype=np.float32)
                rewards = np.asarray(rewards, dtype=np.float32)
                dones = np.asarray(dones, dtype=bool)
                eval_episode_rewards.append(rewards)

                for info in infos:
                    if info.get("episode_done", False):
                        ep_stats.append(info["stats"])
                    ir = info.get("individual_reward", None)
                    if ir is not None:
                        for agent_id in range(min(self.num_agents, len(ir))):
                            idv_lists[agent_id].append(float(ir[agent_id]))

                eval_rnn_states[dones == True] = 0.0
                eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
                eval_masks[dones == True] = 0.0

        eval_episode_rewards = np.concatenate(eval_episode_rewards, axis=0)
        eval_env_infos = {}
        if ep_stats:
            mean_stats = {k: np.mean([d[k] for d in ep_stats]) for k in ep_stats[0]}
            for k, v in mean_stats.items():
                eval_env_infos[f"eval_stats/{k}"] = [float(v)]
        for agent_id, arr in enumerate(idv_lists):
            if arr:
                eval_env_infos[f"eval_agents/agent{agent_id}/reward"] = [float(np.mean(arr))]
        eval_env_infos["eval_average_episode_rewards"] = [float(np.mean(eval_episode_rewards))]
        self.log_env(eval_env_infos, total_num_steps)
        self._write_eval_summary(eval_env_infos)
        return eval_env_infos

    def save(self):
        Runner.save(self)
        self.alloc_agent.save(
            path=os.path.join(self.save_dir, f"allocator_{self.allocator_algorithm}.pt")
        )

    def restore(self):
        Runner.restore(self)
        self.alloc_agent.load(
            path=os.path.join(self.model_dir, f"allocator_{self.allocator_algorithm}.pt")
        )
