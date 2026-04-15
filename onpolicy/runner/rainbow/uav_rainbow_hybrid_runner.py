import os
import time
from argparse import Namespace

import numpy as np
import torch
import wandb
from tensorboardX import SummaryWriter

from onpolicy.algorithms.r_mappo.algorithm.rMAPPOPolicy import R_MAPPOPolicy
from onpolicy.algorithms.r_mappo.r_mappo import R_MAPPO
from onpolicy.algorithms.rainbow.rainbow_agent import RainbowAgent
from onpolicy.utils.n_step_buffer import NStepTransitionAccumulator
from onpolicy.utils.prioritized_replay_buffer import PrioritizedReplayBuffer
from onpolicy.utils.separated_buffer import SeparatedReplayBuffer


def _t2n(x):
    return x.detach().cpu().numpy()


class UAVRainbowHybridRunner:
    """Hybrid runner: Rainbow for link/QP, PPO for the allocator stage."""

    _HIER_LINK_SELECTION_MODES = frozenset(
        ("rl_topk", "rl_top2", "rl_all", "rl_all_crossattn", "rl_all_temporal", "rl_all_featureattn", "rl_all_global")
    )

    def __init__(self, config):
        self.all_args = config["all_args"]
        self.envs = config["envs"]
        self.eval_envs = config["eval_envs"]
        self.device = config["device"]
        self.num_agents = int(config["num_agents"])

        self.algorithm_name = self.all_args.algorithm_name
        self.experiment_name = self.all_args.experiment_name
        self.env_name = self.all_args.env_name

        self.num_env_steps = int(self.all_args.num_env_steps)
        self.episode_length = int(self.all_args.episode_length)
        self.n_rollout_threads = int(self.all_args.n_rollout_threads)
        self.n_eval_rollout_threads = int(self.all_args.n_eval_rollout_threads)
        self.hidden_size = int(self.all_args.hidden_size)
        self.recurrent_N = int(self.all_args.recurrent_N)

        self.save_interval = int(self.all_args.save_interval)
        self.log_interval = int(self.all_args.log_interval)
        self.use_eval = bool(self.all_args.use_eval)
        self.eval_interval = int(self.all_args.eval_interval)
        self.eval_episodes = int(self.all_args.eval_episodes)
        self.use_linear_lr_decay = bool(self.all_args.use_linear_lr_decay)

        self.use_wandb = bool(self.all_args.use_wandb)
        self.model_dir = self.all_args.model_dir

        self.dqn_learning_starts = int(self.all_args.dqn_learning_starts)
        self.dqn_train_interval = max(1, int(self.all_args.dqn_train_interval))
        self.dqn_gradient_steps = max(1, int(self.all_args.dqn_gradient_steps))
        self.replay_alpha = float(getattr(self.all_args, "rainbow_replay_alpha", 0.6))
        self.replay_beta_start = float(getattr(self.all_args, "rainbow_replay_beta_start", 0.4))
        self.replay_beta_end = float(getattr(self.all_args, "rainbow_replay_beta_end", 1.0))
        self.replay_beta_steps = max(1, int(getattr(self.all_args, "rainbow_replay_beta_steps", 2_000_000)))
        self.n_step = max(1, int(getattr(self.all_args, "rainbow_n_step", 3)))
        self.disable_noisy = bool(getattr(self.all_args, "rainbow_disable_noisy", False))

        self.n_uavs = int(self.all_args.num_agents)
        self.use_link_stage = self.all_args.link_selection_mode in self._HIER_LINK_SELECTION_MODES
        self.use_allocator_stage = self.all_args.time_allocation_mode in ("alpha_fairness", "residual_continuous", "dirichlet")
        self.n_link_agents = self.n_uavs if self.use_link_stage else 0
        self.alloc_agent_id = self.n_link_agents if self.use_allocator_stage else None
        self.qp_agent_offset = self.n_link_agents + (1 if self.use_allocator_stage else 0)
        self.qp_agent_ids = list(range(self.qp_agent_offset, self.qp_agent_offset + self.n_uavs))

        if not self.use_link_stage or not self.use_allocator_stage:
            raise ValueError("rainbow_hybrid requires hierarchical link selection and an allocator stage.")

        expected_agents = self.n_link_agents + 1 + self.n_uavs
        if self.num_agents != expected_agents:
            raise ValueError(f"Expected {expected_agents} agents in hierarchical env, got {self.num_agents}.")

        if self.use_wandb:
            self.run_dir = str(wandb.run.dir)
            self.save_dir = self.run_dir
        else:
            self.run_dir = str(config["run_dir"])
            self.log_dir = str(config["run_dir"] / "logs")
            os.makedirs(self.log_dir, exist_ok=True)
            self.writter = SummaryWriter(self.log_dir)
            self.save_dir = str(config["run_dir"] / "models")
            os.makedirs(self.save_dir, exist_ok=True)

        self._env_step_count = 0
        self._pending_allocator = None
        self._pending_qp = None

        link_obs_space = self.envs.observation_space[0]
        link_action_space = self.envs.action_space[0]
        alloc_obs_space = self.envs.observation_space[self.alloc_agent_id]
        alloc_action_space = self.envs.action_space[self.alloc_agent_id]
        qp_obs_space = self.envs.observation_space[self.qp_agent_offset]
        qp_action_space = self.envs.action_space[self.qp_agent_offset]

        self.link_agent = RainbowAgent(self.all_args, link_obs_space, link_action_space, self.device, tag="link")
        self.qp_agent = RainbowAgent(self.all_args, qp_obs_space, qp_action_space, self.device, tag="qp")
        self.link_obs_dim = self.link_agent.obs_dim
        self.link_action_dim = self.link_agent.num_branches
        self.qp_obs_dim = self.qp_agent.obs_dim
        self.qp_action_dim = self.qp_agent.num_branches

        self.link_buffer = PrioritizedReplayBuffer(
            capacity=self.all_args.dqn_buffer_size,
            obs_dim=self.link_obs_dim,
            action_dim=self.link_action_dim,
            alpha=self.replay_alpha,
        )
        self.qp_buffer = PrioritizedReplayBuffer(
            capacity=self.all_args.dqn_buffer_size,
            obs_dim=self.qp_obs_dim,
            action_dim=self.qp_action_dim,
            alpha=self.replay_alpha,
        )
        self.link_nstep = NStepTransitionAccumulator(self.n_step, self.all_args.gamma)
        self.qp_nstep = NStepTransitionAccumulator(self.n_step, self.all_args.gamma)
        self._link_stream_ids = np.arange(self.n_rollout_threads * self.n_link_agents, dtype=np.int64).reshape(
            self.n_rollout_threads, self.n_link_agents
        )
        self._qp_stream_ids = np.arange(self.n_rollout_threads * self.n_uavs, dtype=np.int64).reshape(
            self.n_rollout_threads, self.n_uavs
        )

        alloc_policy_args = Namespace(**vars(self.all_args))
        alloc_policy_args.agent_role = "allocator"
        self.alloc_policy = R_MAPPOPolicy(
            alloc_policy_args,
            alloc_obs_space,
            alloc_obs_space,
            alloc_action_space,
            device=self.device,
        )
        self.alloc_trainer = R_MAPPO(self.all_args, self.alloc_policy, device=self.device)
        alloc_buffer_args = Namespace(**vars(self.all_args))
        alloc_buffer_args.share_obs_is_obs = True
        self.alloc_buffer = SeparatedReplayBuffer(
            alloc_buffer_args,
            alloc_obs_space,
            alloc_obs_space,
            alloc_action_space,
        )

        if self.model_dir is not None:
            self.restore(self.model_dir)

    def _get_epsilon(self, total_num_steps):
        if not self.disable_noisy:
            return 0.0
        eps_start = float(self.all_args.dqn_eps_start)
        eps_end = float(self.all_args.dqn_eps_end)
        decay_steps = max(1, int(self.all_args.dqn_eps_decay_steps))
        frac = min(float(total_num_steps) / float(decay_steps), 1.0)
        return eps_start + frac * (eps_end - eps_start)

    def _get_beta(self, total_num_steps):
        frac = min(float(total_num_steps) / float(self.replay_beta_steps), 1.0)
        return self.replay_beta_start + frac * (self.replay_beta_end - self.replay_beta_start)

    def _add_to_replay(self, accumulator, replay_buffer, obs, actions, rewards, next_obs, dones, stream_ids):
        emitted = accumulator.add_batch(
            obs=obs,
            actions=actions,
            rewards=rewards,
            next_obs=next_obs,
            dones=dones,
            stream_ids=stream_ids,
        )
        if emitted is None:
            return
        replay_buffer.add_batch(
            obs=emitted["obs"],
            actions=emitted["actions"],
            rewards=emitted["rewards"],
            next_obs=emitted["next_obs"],
            dones=emitted["dones"],
            discounts=emitted["discounts"],
        )

    def _collect_allocator(self, step, alloc_obs):
        alloc_obs = np.asarray(alloc_obs, dtype=np.float32)
        self.alloc_buffer.obs[step] = alloc_obs.copy()
        self.alloc_buffer.share_obs[step] = alloc_obs.copy()

        self.alloc_trainer.prep_rollout()
        value, action, action_log_prob, rnn_state, rnn_state_critic = self.alloc_policy.get_actions(
            self.alloc_buffer.share_obs[step],
            self.alloc_buffer.obs[step],
            self.alloc_buffer.rnn_states[step],
            self.alloc_buffer.rnn_states_critic[step],
            self.alloc_buffer.masks[step],
            deterministic=False,
        )
        return {
            "values": _t2n(value),
            "actions": _t2n(action),
            "action_log_probs": _t2n(action_log_prob),
            "rnn_states": _t2n(rnn_state),
            "rnn_states_critic": _t2n(rnn_state_critic),
        }

    def _insert_allocator_transition(self, next_obs, pending, done_override=None):
        next_obs = np.asarray(next_obs, dtype=np.float32)
        done = np.asarray(pending["done"] if done_override is None else done_override, dtype=bool)
        masks = np.ones((self.n_rollout_threads, 1), dtype=np.float32)
        masks[done] = 0.0

        rnn_states = pending["rnn_states"].copy()
        rnn_states_critic = pending["rnn_states_critic"].copy()
        rnn_states[done] = 0.0
        rnn_states_critic[done] = 0.0

        self.alloc_buffer.insert(
            next_obs,
            next_obs,
            rnn_states,
            rnn_states_critic,
            pending["actions"],
            pending["action_log_probs"],
            pending["values"],
            pending["reward"],
            masks,
        )

    def _finalize_pending_allocator(self, alloc_obs):
        if self._pending_allocator is None:
            return
        self._insert_allocator_transition(alloc_obs, self._pending_allocator)
        self._pending_allocator = None

    def _record_pending_allocator(self, alloc_data, rewards, dones):
        self._pending_allocator = {
            "values": alloc_data["values"],
            "actions": alloc_data["actions"],
            "action_log_probs": alloc_data["action_log_probs"],
            "rnn_states": alloc_data["rnn_states"],
            "rnn_states_critic": alloc_data["rnn_states_critic"],
            "reward": np.asarray(rewards[:, self.alloc_agent_id], dtype=np.float32),
            "done": np.asarray(dones[:, self.alloc_agent_id], dtype=bool),
        }

    def _finalize_pending_qp(self, qp_obs):
        if self._pending_qp is None:
            return
        qp_next = np.asarray(qp_obs, dtype=np.float32)[self._pending_qp["env_indices"]].reshape(-1, self.qp_obs_dim)
        self._add_to_replay(
            self.qp_nstep,
            self.qp_buffer,
            obs=self._pending_qp["obs"],
            actions=self._pending_qp["actions"],
            rewards=self._pending_qp["rewards"],
            next_obs=qp_next,
            dones=self._pending_qp["dones"],
            stream_ids=self._pending_qp["stream_ids"],
        )
        self._pending_qp = None

    def _flush_pending_terminal(self):
        if self._pending_allocator is not None:
            zero_next = np.zeros_like(self.alloc_buffer.obs[0], dtype=np.float32)
            done = np.ones((self.n_rollout_threads,), dtype=bool)
            self._insert_allocator_transition(zero_next, self._pending_allocator, done_override=done)
            self._pending_allocator = None

        if self._pending_qp is not None:
            zero_next = np.zeros((self._pending_qp["obs"].shape[0], self.qp_obs_dim), dtype=np.float32)
            self._add_to_replay(
                self.qp_nstep,
                self.qp_buffer,
                obs=self._pending_qp["obs"],
                actions=self._pending_qp["actions"],
                rewards=self._pending_qp["rewards"],
                next_obs=zero_next,
                dones=np.ones_like(self._pending_qp["dones"], dtype=np.float32),
                stream_ids=self._pending_qp["stream_ids"],
            )
            self._pending_qp = None

    def _compute_allocator_returns(self):
        self.alloc_trainer.prep_rollout()
        next_value = self.alloc_policy.get_values(
            self.alloc_buffer.share_obs[-1],
            self.alloc_buffer.rnn_states_critic[-1],
            self.alloc_buffer.masks[-1],
        )
        self.alloc_buffer.compute_returns(_t2n(next_value), self.alloc_trainer.value_normalizer)

    def _train_allocator(self):
        self.alloc_trainer.prep_training()
        train_info = self.alloc_trainer.train(self.alloc_buffer)
        self.alloc_buffer.after_update()
        return train_info

    def _maybe_train_rainbow(self, total_num_steps):
        if self._env_step_count % self.dqn_train_interval != 0:
            return {}

        train_infos = {}
        beta = self._get_beta(total_num_steps)
        min_ready = max(self.dqn_learning_starts, self.all_args.dqn_batch_size)

        for agent_name, agent, replay_buffer in (
            ("link", self.link_agent, self.link_buffer),
            ("qp", self.qp_agent, self.qp_buffer),
        ):
            if len(replay_buffer) < min_ready:
                continue
            values = {}
            count = 0
            for _ in range(self.dqn_gradient_steps):
                out = agent.train_step(replay_buffer, beta=beta)
                if out is None:
                    continue
                count += 1
                for k, v in out.items():
                    values[k] = values.get(k, 0.0) + float(v)
            if count <= 0:
                continue
            train_infos[agent_name] = {k.split("/", 1)[-1]: v / float(count) for k, v in values.items()}

        return train_infos

    def _collect_link_actions(self, link_obs, epsilon, deterministic=False):
        link_obs = np.asarray(link_obs, dtype=np.float32)
        batch_threads = int(link_obs.shape[0])
        flat_obs = link_obs.reshape(-1, self.link_obs_dim)
        flat_actions = self.link_agent.select_actions(flat_obs, epsilon=epsilon, deterministic=deterministic)
        env_actions = flat_actions.reshape(batch_threads, self.n_link_agents, self.link_action_dim)
        return flat_obs, flat_actions, env_actions

    def _collect_qp_actions(self, qp_obs, epsilon, deterministic=False):
        qp_obs = np.asarray(qp_obs, dtype=np.float32)
        batch_threads = int(qp_obs.shape[0])
        flat_obs = qp_obs.reshape(-1, self.qp_obs_dim)
        flat_actions = self.qp_agent.select_actions(flat_obs, epsilon=epsilon, deterministic=deterministic)
        env_actions = flat_actions.reshape(batch_threads, self.n_uavs, self.qp_action_dim)
        return flat_obs, flat_actions, env_actions

    def _extract_env_infos(self, infos, prefix="stats/"):
        env_infos = {}
        if infos is None:
            return env_infos

        ep_stats = []
        idv_lists = [[] for _ in range(self.num_agents)]

        for info in infos:
            if not isinstance(info, dict):
                continue
            if info.get("episode_done", False) and "stats" in info:
                ep_stats.append(info["stats"])
            individual_reward = info.get("individual_reward", None)
            if individual_reward is not None:
                for agent_id in range(min(self.num_agents, len(individual_reward))):
                    idv_lists[agent_id].append(float(individual_reward[agent_id]))

        if ep_stats:
            for key in ep_stats[0].keys():
                env_infos[f"{prefix}{key}"] = [float(np.mean([d[key] for d in ep_stats]))]

        for agent_id, arr in enumerate(idv_lists):
            if arr:
                env_infos[f"agent{agent_id}/reward"] = [float(np.mean(arr))]

        return env_infos

    @staticmethod
    def _scalarize(value):
        if isinstance(value, torch.Tensor):
            return float(value.detach().cpu().item())
        if isinstance(value, np.ndarray):
            return float(value.reshape(-1)[0])
        return float(value)

    def _build_stage_train_infos(self, rainbow_infos, allocator_info, rewards):
        stage_infos = {}
        if "link" in rainbow_infos:
            stage_infos["link"] = dict(rainbow_infos["link"])
        if allocator_info is not None:
            stage_infos["allocator"] = dict(allocator_info)
        if "qp" in rainbow_infos:
            stage_infos["qp"] = dict(rainbow_infos["qp"])

        rewards = np.asarray(rewards, dtype=np.float32)
        stage_infos.setdefault("link", {})
        stage_infos["link"]["average_episode_rewards"] = float(np.mean(rewards[:, : self.n_link_agents]))
        stage_infos.setdefault("allocator", {})
        stage_infos["allocator"]["average_episode_rewards"] = float(np.mean(rewards[:, self.alloc_agent_id]))
        stage_infos.setdefault("qp", {})
        stage_infos["qp"]["average_episode_rewards"] = float(
            np.mean(rewards[:, self.qp_agent_offset : self.qp_agent_offset + self.n_uavs])
        )
        return stage_infos

    def log_train(self, stage_train_infos, total_num_steps):
        for stage_name, metrics in stage_train_infos.items():
            for metric_name, value in metrics.items():
                stage_key = f"{stage_name}/{metric_name}"
                scalar = self._scalarize(value)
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
        link_obs = np.asarray(self.envs.reset_link(), dtype=np.float32)
        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads

        for episode in range(episodes):
            if self.use_linear_lr_decay:
                self.alloc_policy.lr_decay(episode, episodes)

            infos = None
            episode_rewards = []
            self._pending_allocator = None
            self._pending_qp = None
            last_rainbow_info = {}

            for step in range(self.episode_length):
                epsilon = self._get_epsilon(self._env_step_count * self.n_rollout_threads)

                link_flat_obs, link_flat_actions, link_actions_env = self._collect_link_actions(
                    link_obs, epsilon=epsilon, deterministic=False
                )
                alloc_obs = np.asarray(self.envs.step_link(link_actions_env), dtype=np.float32)
                self._finalize_pending_allocator(alloc_obs)

                alloc_data = self._collect_allocator(step, alloc_obs)
                qp_obs = np.asarray(self.envs.step_allocator(alloc_data["actions"]), dtype=np.float32)
                self._finalize_pending_qp(qp_obs)

                qp_flat_obs, qp_flat_actions, qp_actions_env = self._collect_qp_actions(
                    qp_obs, epsilon=epsilon, deterministic=False
                )
                next_link_obs, rewards, dones, infos = self.envs.step_qp(qp_actions_env)
                next_link_obs = np.asarray(next_link_obs, dtype=np.float32)
                rewards = np.asarray(rewards, dtype=np.float32)
                dones = np.asarray(dones, dtype=bool)
                episode_rewards.append(rewards)

                link_done_env = np.all(dones[:, : self.n_link_agents], axis=1)
                link_next = next_link_obs.copy()
                link_next[link_done_env] = 0.0
                self._add_to_replay(
                    self.link_nstep,
                    self.link_buffer,
                    obs=link_flat_obs,
                    actions=link_flat_actions,
                    rewards=rewards[:, : self.n_link_agents, 0].reshape(-1),
                    next_obs=link_next.reshape(-1, self.link_obs_dim),
                    dones=np.repeat(link_done_env.astype(np.float32), self.n_link_agents),
                    stream_ids=self._link_stream_ids.reshape(-1),
                )

                self._record_pending_allocator(alloc_data, rewards, dones)

                qp_done_env = np.all(dones[:, self.qp_agent_offset : self.qp_agent_offset + self.n_uavs], axis=1)
                qp_rewards = rewards[:, self.qp_agent_offset : self.qp_agent_offset + self.n_uavs, 0]
                qp_done_mask = np.asarray(qp_done_env, dtype=bool)
                qp_obs_env = qp_flat_obs.reshape(self.n_rollout_threads, self.n_uavs, self.qp_obs_dim)
                qp_actions_env_full = qp_flat_actions.reshape(self.n_rollout_threads, self.n_uavs, self.qp_action_dim)
                if np.any(qp_done_mask):
                    self._add_to_replay(
                        self.qp_nstep,
                        self.qp_buffer,
                        obs=qp_obs_env[qp_done_mask].reshape(-1, self.qp_obs_dim),
                        actions=qp_actions_env_full[qp_done_mask].reshape(-1, self.qp_action_dim),
                        rewards=qp_rewards[qp_done_mask].reshape(-1),
                        next_obs=np.zeros((int(np.sum(qp_done_mask)) * self.n_uavs, self.qp_obs_dim), dtype=np.float32),
                        dones=np.ones(int(np.sum(qp_done_mask)) * self.n_uavs, dtype=np.float32),
                        stream_ids=self._qp_stream_ids[qp_done_mask].reshape(-1),
                    )
                keep_qp = ~qp_done_mask
                self._pending_qp = None
                if np.any(keep_qp):
                    self._pending_qp = {
                        "env_indices": np.flatnonzero(keep_qp),
                        "obs": qp_obs_env[keep_qp].reshape(-1, self.qp_obs_dim),
                        "actions": qp_actions_env_full[keep_qp].reshape(-1, self.qp_action_dim),
                        "rewards": qp_rewards[keep_qp].reshape(-1),
                        "dones": np.zeros(int(np.sum(keep_qp)) * self.n_uavs, dtype=np.float32),
                        "stream_ids": self._qp_stream_ids[keep_qp].reshape(-1),
                    }

                link_obs = next_link_obs
                self._env_step_count += 1
                total_num_steps = self._env_step_count * self.n_rollout_threads
                rainbow_info = self._maybe_train_rainbow(total_num_steps)
                if rainbow_info:
                    last_rainbow_info = rainbow_info

            self._flush_pending_terminal()
            self._compute_allocator_returns()
            allocator_info = self._train_allocator()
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
                        int(total_num_steps / max(end - start, 1e-6)),
                    )
                )
                stage_train_infos = self._build_stage_train_infos(
                    last_rainbow_info,
                    allocator_info,
                    np.asarray(episode_rewards, dtype=np.float32),
                )
                self.log_train(stage_train_infos, total_num_steps)
                self.log_env(self._extract_env_infos(infos), total_num_steps)

            if episode % self.eval_interval == 0 and self.use_eval:
                self.eval(total_num_steps)

    @torch.no_grad()
    def eval(self, total_num_steps=0):
        if self.eval_envs is None:
            return

        episode_returns = []
        ep_stats = []
        collected = 0

        while collected < self.eval_episodes:
            link_obs = np.asarray(self.eval_envs.reset_link(), dtype=np.float32)
            alloc_rnn_states = np.zeros(
                (self.n_eval_rollout_threads, self.recurrent_N, self.hidden_size),
                dtype=np.float32,
            )
            alloc_masks = np.ones((self.n_eval_rollout_threads, 1), dtype=np.float32)
            step_rewards = []

            for _ in range(self.episode_length):
                _link_obs_flat, _link_actions_flat, link_actions_env = self._collect_link_actions(
                    link_obs, epsilon=0.0, deterministic=True
                )
                alloc_obs = np.asarray(self.eval_envs.step_link(link_actions_env), dtype=np.float32)

                self.alloc_trainer.prep_rollout()
                alloc_action, alloc_rnn_state = self.alloc_policy.act(
                    alloc_obs,
                    alloc_rnn_states,
                    alloc_masks,
                    deterministic=True,
                )
                alloc_action = _t2n(alloc_action)
                alloc_rnn_states = _t2n(alloc_rnn_state)
                qp_obs = np.asarray(self.eval_envs.step_allocator(alloc_action), dtype=np.float32)

                _qp_obs_flat, _qp_actions_flat, qp_actions_env = self._collect_qp_actions(
                    qp_obs, epsilon=0.0, deterministic=True
                )
                link_obs, rewards, dones, infos = self.eval_envs.step_qp(qp_actions_env)
                link_obs = np.asarray(link_obs, dtype=np.float32)
                rewards = np.asarray(rewards, dtype=np.float32)
                dones = np.asarray(dones, dtype=bool)
                step_rewards.append(rewards)

                alloc_done = dones[:, self.alloc_agent_id]
                alloc_rnn_states[alloc_done] = 0.0
                alloc_masks = np.ones((self.n_eval_rollout_threads, 1), dtype=np.float32)
                alloc_masks[alloc_done] = 0.0

                for info in infos:
                    if isinstance(info, dict) and info.get("episode_done", False) and "stats" in info:
                        ep_stats.append(info["stats"])

            step_rewards = np.asarray(step_rewards, dtype=np.float32)
            returns = np.sum(step_rewards, axis=0).squeeze(-1)
            episode_returns.append(returns)
            collected += self.n_eval_rollout_threads

        stacked_returns = np.concatenate(episode_returns, axis=0)
        stacked_returns = stacked_returns[: self.eval_episodes]

        eval_info = {
            "eval_average_episode_rewards": [float(np.mean(stacked_returns))],
        }
        for agent_id in range(self.num_agents):
            eval_info[f"eval_agent{agent_id}/reward"] = [float(np.mean(stacked_returns[:, agent_id]))]

        if ep_stats:
            for key in ep_stats[0].keys():
                eval_info[f"eval_stats/{key}"] = [float(np.mean([d[key] for d in ep_stats]))]

        self.log_env(eval_info, total_num_steps)

    @torch.no_grad()
    def render(self):
        raise NotImplementedError("Render path is not implemented for UAVRainbowHybridRunner.")

    def save(self):
        self.link_agent.save(
            online_path=os.path.join(self.save_dir, "link_online.pt"),
            target_path=os.path.join(self.save_dir, "link_target.pt"),
        )
        self.qp_agent.save(
            online_path=os.path.join(self.save_dir, "qp_online.pt"),
            target_path=os.path.join(self.save_dir, "qp_target.pt"),
        )
        torch.save(self.alloc_policy.actor.state_dict(), os.path.join(self.save_dir, "allocator_actor.pt"))
        torch.save(self.alloc_policy.critic.state_dict(), os.path.join(self.save_dir, "allocator_critic.pt"))
        if self.alloc_trainer._use_valuenorm and self.alloc_trainer.value_normalizer is not None:
            torch.save(self.alloc_trainer.value_normalizer.state_dict(), os.path.join(self.save_dir, "allocator_vnorm.pt"))

    def restore(self, model_dir):
        self.link_agent.load(
            online_path=os.path.join(model_dir, "link_online.pt"),
            target_path=os.path.join(model_dir, "link_target.pt"),
        )
        self.qp_agent.load(
            online_path=os.path.join(model_dir, "qp_online.pt"),
            target_path=os.path.join(model_dir, "qp_target.pt"),
        )
        self.alloc_policy.actor.load_state_dict(
            torch.load(os.path.join(model_dir, "allocator_actor.pt"), map_location=self.device)
        )
        self.alloc_policy.critic.load_state_dict(
            torch.load(os.path.join(model_dir, "allocator_critic.pt"), map_location=self.device)
        )
        vnorm_path = os.path.join(model_dir, "allocator_vnorm.pt")
        if self.alloc_trainer._use_valuenorm and self.alloc_trainer.value_normalizer is not None and os.path.exists(vnorm_path):
            self.alloc_trainer.value_normalizer.load_state_dict(torch.load(vnorm_path, map_location=self.device))
