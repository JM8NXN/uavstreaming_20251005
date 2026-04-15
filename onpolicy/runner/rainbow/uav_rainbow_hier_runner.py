import os
import time

import numpy as np
import torch
import wandb
from tensorboardX import SummaryWriter

from onpolicy.algorithms.rainbow.rainbow_agent import RainbowAgent
from onpolicy.utils.n_step_buffer import NStepTransitionAccumulator
from onpolicy.utils.prioritized_replay_buffer import PrioritizedReplayBuffer


class UAVRainbowHierRunner:
    """Rainbow-based hierarchical runner for link -> allocator -> QP UAV control."""

    _HIER_LINK_SELECTION_MODES = frozenset(
        ("rl_topk", "rl_top2", "rl_all", "rl_all_crossattn", "rl_all_temporal", "rl_all_featureattn", "rl_all_global")
    )
    _ALLOCATOR_STAGE_MODES = frozenset(("alpha_fairness", "residual_continuous", "dirichlet"))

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

        self.save_interval = int(self.all_args.save_interval)
        self.log_interval = int(self.all_args.log_interval)
        self.use_eval = bool(self.all_args.use_eval)
        self.eval_interval = int(self.all_args.eval_interval)
        self.eval_episodes = int(self.all_args.eval_episodes)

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

        self._env_step_count = 0

        self.n_uavs = int(self.all_args.num_agents)
        self.n_link_agents = self.n_uavs if self.all_args.link_selection_mode in self._HIER_LINK_SELECTION_MODES else 0
        self.n_allocator_agents = 1 if self.all_args.time_allocation_mode in self._ALLOCATOR_STAGE_MODES else 0
        self.qp_agent_offset = self.n_link_agents + self.n_allocator_agents
        self.qp_agent_ids = list(range(self.qp_agent_offset, self.qp_agent_offset + self.n_uavs))
        self.alloc_agent_id = self.n_link_agents if self.n_allocator_agents else None

        if self.n_link_agents != self.n_uavs or self.n_allocator_agents != 1:
            raise ValueError(
                "UAVRainbowHierRunner currently requires hierarchical link selection and a single allocator stage."
            )
        expected_agents = self.n_link_agents + self.n_allocator_agents + self.n_uavs
        if self.num_agents != expected_agents:
            raise ValueError(f"Expected {expected_agents} agents from hierarchical env, got {self.num_agents}.")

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

        link_obs_space = self.envs.observation_space[0]
        link_action_space = self.envs.action_space[0]
        alloc_obs_space = self.envs.observation_space[self.alloc_agent_id]
        alloc_action_space = self.envs.action_space[self.alloc_agent_id]
        qp_obs_space = self.envs.observation_space[self.qp_agent_offset]
        qp_action_space = self.envs.action_space[self.qp_agent_offset]

        self.link_agent = RainbowAgent(self.all_args, link_obs_space, link_action_space, self.device, tag="link")
        self.alloc_agent = RainbowAgent(
            self.all_args,
            alloc_obs_space,
            alloc_action_space,
            self.device,
            tag="allocator",
        )
        self.qp_agent = RainbowAgent(self.all_args, qp_obs_space, qp_action_space, self.device, tag="qp")

        self.link_obs_dim = self.link_agent.obs_dim
        self.link_action_dim = self.link_agent.num_branches
        self.alloc_obs_dim = self.alloc_agent.obs_dim
        self.alloc_action_dim = self.alloc_agent.num_branches
        self.qp_obs_dim = self.qp_agent.obs_dim
        self.qp_action_dim = self.qp_agent.num_branches

        self.link_buffer = PrioritizedReplayBuffer(
            capacity=self.all_args.dqn_buffer_size,
            obs_dim=self.link_obs_dim,
            action_dim=self.link_action_dim,
            alpha=self.replay_alpha,
        )
        self.alloc_buffer = PrioritizedReplayBuffer(
            capacity=self.all_args.dqn_buffer_size,
            obs_dim=self.alloc_obs_dim,
            action_dim=self.alloc_action_dim,
            alpha=self.replay_alpha,
        )
        self.qp_buffer = PrioritizedReplayBuffer(
            capacity=self.all_args.dqn_buffer_size,
            obs_dim=self.qp_obs_dim,
            action_dim=self.qp_action_dim,
            alpha=self.replay_alpha,
        )

        self.link_nstep = NStepTransitionAccumulator(self.n_step, self.all_args.gamma)
        self.alloc_nstep = NStepTransitionAccumulator(self.n_step, self.all_args.gamma)
        self.qp_nstep = NStepTransitionAccumulator(self.n_step, self.all_args.gamma)

        self._link_stream_ids = np.arange(self.n_rollout_threads * self.n_link_agents, dtype=np.int64).reshape(
            self.n_rollout_threads, self.n_link_agents
        )
        self._alloc_stream_ids = np.arange(self.n_rollout_threads, dtype=np.int64)
        self._qp_stream_ids = np.arange(self.n_rollout_threads * self.n_uavs, dtype=np.int64).reshape(
            self.n_rollout_threads, self.n_uavs
        )

        self._pending_alloc = None
        self._pending_qp = None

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

    def _finalize_pending_alloc(self, alloc_obs):
        if self._pending_alloc is None:
            return

        next_obs = np.asarray(alloc_obs, dtype=np.float32)[self._pending_alloc["env_indices"]]
        self._add_to_replay(
            self.alloc_nstep,
            self.alloc_buffer,
            obs=self._pending_alloc["obs"],
            actions=self._pending_alloc["actions"],
            rewards=self._pending_alloc["rewards"],
            next_obs=next_obs,
            dones=self._pending_alloc["dones"],
            stream_ids=self._pending_alloc["stream_ids"],
        )
        self._pending_alloc = None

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
        if self._pending_alloc is not None:
            zero_next = np.zeros((self._pending_alloc["obs"].shape[0], self.alloc_obs_dim), dtype=np.float32)
            self._add_to_replay(
                self.alloc_nstep,
                self.alloc_buffer,
                obs=self._pending_alloc["obs"],
                actions=self._pending_alloc["actions"],
                rewards=self._pending_alloc["rewards"],
                next_obs=zero_next,
                dones=np.ones_like(self._pending_alloc["dones"], dtype=np.float32),
                stream_ids=self._pending_alloc["stream_ids"],
            )
            self._pending_alloc = None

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

    def _maybe_train(self, total_num_steps):
        if self._env_step_count % self.dqn_train_interval != 0:
            return {}

        train_infos = {}
        beta = self._get_beta(total_num_steps)
        min_ready = max(self.dqn_learning_starts, self.all_args.dqn_batch_size)

        agent_specs = (
            ("link", self.link_agent, self.link_buffer),
            ("allocator", self.alloc_agent, self.alloc_buffer),
            ("qp", self.qp_agent, self.qp_buffer),
        )

        for _name, agent, replay_buffer in agent_specs:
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
            for k, v in values.items():
                train_infos[k] = v / float(count)

        return train_infos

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

    def run(self):
        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads
        total_num_steps = 0

        link_obs = np.asarray(self.envs.reset_link(), dtype=np.float32)

        for episode in range(episodes):
            infos = None
            self._pending_alloc = None
            self._pending_qp = None
            episode_reward_mean = 0.0
            last_train_info = {}

            for _ in range(self.episode_length):
                epsilon = self._get_epsilon(total_num_steps)

                link_flat_obs = link_obs.reshape(-1, self.link_obs_dim)
                link_flat_actions = self.link_agent.select_actions(
                    link_flat_obs,
                    epsilon=epsilon,
                    deterministic=False,
                )
                link_actions_env = link_flat_actions.reshape(
                    self.n_rollout_threads,
                    self.n_link_agents,
                    self.link_action_dim,
                )

                alloc_obs = np.asarray(self.envs.step_link(link_actions_env), dtype=np.float32)
                self._finalize_pending_alloc(alloc_obs)

                alloc_actions = self.alloc_agent.select_actions(
                    alloc_obs,
                    epsilon=epsilon,
                    deterministic=False,
                )
                qp_obs = np.asarray(self.envs.step_allocator(alloc_actions), dtype=np.float32)
                self._finalize_pending_qp(qp_obs)

                qp_flat_obs = qp_obs.reshape(-1, self.qp_obs_dim)
                qp_flat_actions = self.qp_agent.select_actions(
                    qp_flat_obs,
                    epsilon=epsilon,
                    deterministic=False,
                )
                qp_actions_env = qp_flat_actions.reshape(
                    self.n_rollout_threads,
                    self.n_uavs,
                    self.qp_action_dim,
                )

                next_link_obs, rewards, dones, infos = self.envs.step_qp(qp_actions_env)
                next_link_obs = np.asarray(next_link_obs, dtype=np.float32)
                rewards = np.asarray(rewards, dtype=np.float32)
                dones = np.asarray(dones, dtype=bool)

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

                alloc_done_env = dones[:, self.alloc_agent_id]
                alloc_rewards = rewards[:, self.alloc_agent_id, 0]
                alloc_done_mask = np.asarray(alloc_done_env, dtype=bool)
                if np.any(alloc_done_mask):
                    self._add_to_replay(
                        self.alloc_nstep,
                        self.alloc_buffer,
                        obs=alloc_obs[alloc_done_mask],
                        actions=alloc_actions[alloc_done_mask],
                        rewards=alloc_rewards[alloc_done_mask],
                        next_obs=np.zeros((int(np.sum(alloc_done_mask)), self.alloc_obs_dim), dtype=np.float32),
                        dones=np.ones(int(np.sum(alloc_done_mask)), dtype=np.float32),
                        stream_ids=self._alloc_stream_ids[alloc_done_mask],
                    )
                keep_alloc = ~alloc_done_mask
                self._pending_alloc = None
                if np.any(keep_alloc):
                    self._pending_alloc = {
                        "env_indices": np.flatnonzero(keep_alloc),
                        "obs": alloc_obs[keep_alloc],
                        "actions": alloc_actions[keep_alloc],
                        "rewards": alloc_rewards[keep_alloc],
                        "dones": np.zeros(int(np.sum(keep_alloc)), dtype=np.float32),
                        "stream_ids": self._alloc_stream_ids[keep_alloc],
                    }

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
                        next_obs=np.zeros(
                            (int(np.sum(qp_done_mask)) * self.n_uavs, self.qp_obs_dim),
                            dtype=np.float32,
                        ),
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
                episode_reward_mean += float(np.mean(rewards))

                self._env_step_count += 1
                total_num_steps += self.n_rollout_threads
                train_info = self._maybe_train(total_num_steps)
                if train_info:
                    last_train_info = train_info

            self._flush_pending_terminal()

            if episode % self.save_interval == 0 or episode == episodes - 1:
                self.save()

            if episode % self.log_interval == 0:
                end = time.time()
                fps = int(total_num_steps / max(end - start, 1e-6))
                print(
                    "\n Algo {} Exp {} updates {}/{} episodes, total num timesteps {}/{}, FPS {}.\n".format(
                        self.algorithm_name,
                        self.experiment_name,
                        episode,
                        episodes,
                        total_num_steps,
                        self.num_env_steps,
                        fps,
                    )
                )

                log_train = dict(last_train_info)
                log_train["beta"] = float(self._get_beta(total_num_steps))
                log_train["epsilon"] = float(self._get_epsilon(total_num_steps))
                log_train["average_episode_rewards"] = float(episode_reward_mean)

                self.log_train(log_train, total_num_steps)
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
            step_rewards = []

            for _ in range(self.episode_length):
                link_actions = self.link_agent.select_actions(
                    link_obs.reshape(-1, self.link_obs_dim),
                    epsilon=0.0,
                    deterministic=True,
                )
                link_actions_env = link_actions.reshape(
                    self.n_eval_rollout_threads,
                    self.n_link_agents,
                    self.link_action_dim,
                )
                alloc_obs = np.asarray(self.eval_envs.step_link(link_actions_env), dtype=np.float32)

                alloc_actions = self.alloc_agent.select_actions(
                    alloc_obs,
                    epsilon=0.0,
                    deterministic=True,
                )
                qp_obs = np.asarray(self.eval_envs.step_allocator(alloc_actions), dtype=np.float32)

                qp_actions = self.qp_agent.select_actions(
                    qp_obs.reshape(-1, self.qp_obs_dim),
                    epsilon=0.0,
                    deterministic=True,
                )
                qp_actions_env = qp_actions.reshape(
                    self.n_eval_rollout_threads,
                    self.n_uavs,
                    self.qp_action_dim,
                )

                link_obs, rewards, _dones, infos = self.eval_envs.step_qp(qp_actions_env)
                link_obs = np.asarray(link_obs, dtype=np.float32)
                rewards = np.asarray(rewards, dtype=np.float32)
                step_rewards.append(rewards)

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
            print(
                "eval average episode rewards of agent%i: %s"
                % (agent_id, str(float(np.mean(stacked_returns[:, agent_id]))))
            )

        if ep_stats:
            for key in ep_stats[0].keys():
                eval_info[f"eval_stats/{key}"] = [float(np.mean([d[key] for d in ep_stats]))]

        self.log_env(eval_info, total_num_steps)

    @torch.no_grad()
    def render(self):
        raise NotImplementedError("Render path is not implemented for UAVRainbowHierRunner.")

    def save(self):
        self.link_agent.save(
            online_path=os.path.join(self.save_dir, "link_online.pt"),
            target_path=os.path.join(self.save_dir, "link_target.pt"),
        )
        self.alloc_agent.save(
            online_path=os.path.join(self.save_dir, "allocator_online.pt"),
            target_path=os.path.join(self.save_dir, "allocator_target.pt"),
        )
        self.qp_agent.save(
            online_path=os.path.join(self.save_dir, "qp_online.pt"),
            target_path=os.path.join(self.save_dir, "qp_target.pt"),
        )

    def restore(self, model_dir):
        self.link_agent.load(
            online_path=os.path.join(model_dir, "link_online.pt"),
            target_path=os.path.join(model_dir, "link_target.pt"),
        )
        self.alloc_agent.load(
            online_path=os.path.join(model_dir, "allocator_online.pt"),
            target_path=os.path.join(model_dir, "allocator_target.pt"),
        )
        self.qp_agent.load(
            online_path=os.path.join(model_dir, "qp_online.pt"),
            target_path=os.path.join(model_dir, "qp_target.pt"),
        )

    def log_train(self, train_infos, total_num_steps):
        for key, value in train_infos.items():
            if self.use_wandb:
                wandb.log({key: value}, step=total_num_steps)
            else:
                self.writter.add_scalars(key, {key: value}, total_num_steps)

    def log_env(self, env_infos, total_num_steps):
        for key, value in env_infos.items():
            if len(value) == 0:
                continue
            if self.use_wandb:
                wandb.log({key: np.mean(value)}, step=total_num_steps)
            else:
                self.writter.add_scalars(key, {key: np.mean(value)}, total_num_steps)
