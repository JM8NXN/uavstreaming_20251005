import os
import time

import numpy as np
import torch
import wandb
from tensorboardX import SummaryWriter

from onpolicy.algorithms.idqn.idqn_agent import IDQNAgent
from onpolicy.utils.offpolicy_replay_buffer import OffPolicyReplayBuffer


class UAVDQNSeqRunner:
    """Off-policy independent DQN runner for two-stage UAV sequential variants."""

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

        self._env_step_count = 0

        self.alloc_agent_id = self.num_agents - 1
        self.qp_agent_ids = list(range(self.alloc_agent_id))
        if len(self.qp_agent_ids) <= 0:
            raise ValueError("eq-div-seq requires at least one QP agent.")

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

        qp_obs_space = self.envs.observation_space[0]
        qp_action_space = self.envs.action_space[0]
        alloc_obs_space = self.envs.observation_space[self.alloc_agent_id]
        alloc_action_space = self.envs.action_space[self.alloc_agent_id]

        self.qp_agent = IDQNAgent(self.all_args, qp_obs_space, qp_action_space, self.device, tag="qp")
        self.alloc_agent = IDQNAgent(
            self.all_args,
            alloc_obs_space,
            alloc_action_space,
            self.device,
            tag="allocator",
        )

        self.qp_obs_dim = self.qp_agent.obs_dim
        self.qp_action_dim = self.qp_agent.num_branches
        self.alloc_obs_dim = self.alloc_agent.obs_dim
        self.alloc_action_dim = self.alloc_agent.num_branches

        self.qp_buffer = OffPolicyReplayBuffer(
            capacity=self.all_args.dqn_buffer_size,
            obs_dim=self.qp_obs_dim,
            action_dim=self.qp_action_dim,
        )
        self.alloc_buffer = OffPolicyReplayBuffer(
            capacity=self.all_args.dqn_buffer_size,
            obs_dim=self.alloc_obs_dim,
            action_dim=self.alloc_action_dim,
        )

        self._pending_qp = None

        if self.model_dir is not None:
            self.restore(self.model_dir)

    def _get_epsilon(self, total_num_steps):
        eps_start = float(self.all_args.dqn_eps_start)
        eps_end = float(self.all_args.dqn_eps_end)
        decay_steps = max(1, int(self.all_args.dqn_eps_decay_steps))

        frac = min(float(total_num_steps) / float(decay_steps), 1.0)
        return eps_start + frac * (eps_end - eps_start)

    def _finalize_pending_qp(self, qp_obs):
        if self._pending_qp is None:
            return

        next_obs = np.asarray(qp_obs, dtype=np.float32).reshape(-1, self.qp_obs_dim)
        self.qp_buffer.add_batch(
            obs=self._pending_qp["obs"],
            actions=self._pending_qp["actions"],
            rewards=self._pending_qp["rewards"],
            next_obs=next_obs,
            dones=self._pending_qp["dones"],
        )
        self._pending_qp = None

    def _flush_pending_qp_terminal(self):
        if self._pending_qp is None:
            return

        next_obs = np.zeros_like(self._pending_qp["obs"], dtype=np.float32)
        done = np.ones_like(self._pending_qp["dones"], dtype=np.float32)
        self.qp_buffer.add_batch(
            obs=self._pending_qp["obs"],
            actions=self._pending_qp["actions"],
            rewards=self._pending_qp["rewards"],
            next_obs=next_obs,
            dones=done,
        )
        self._pending_qp = None

    def _maybe_train(self):
        if self._env_step_count % self.dqn_train_interval != 0:
            return {}

        train_infos = {}

        qp_ready = len(self.qp_buffer) >= max(self.dqn_learning_starts, self.all_args.dqn_batch_size)
        alloc_ready = len(self.alloc_buffer) >= max(self.dqn_learning_starts, self.all_args.dqn_batch_size)

        if qp_ready:
            qp_values = {}
            qp_count = 0
            for _ in range(self.dqn_gradient_steps):
                out = self.qp_agent.train_step(self.qp_buffer)
                if out is None:
                    continue
                qp_count += 1
                for k, v in out.items():
                    qp_values[k] = qp_values.get(k, 0.0) + float(v)
            if qp_count > 0:
                for k in qp_values:
                    train_infos[k] = qp_values[k] / float(qp_count)

        if alloc_ready:
            alloc_values = {}
            alloc_count = 0
            for _ in range(self.dqn_gradient_steps):
                out = self.alloc_agent.train_step(self.alloc_buffer)
                if out is None:
                    continue
                alloc_count += 1
                for k, v in out.items():
                    alloc_values[k] = alloc_values.get(k, 0.0) + float(v)
            if alloc_count > 0:
                for k in alloc_values:
                    train_infos[k] = alloc_values[k] / float(alloc_count)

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

            ir = info.get("individual_reward", None)
            if ir is not None:
                for agent_id in range(min(self.num_agents, len(ir))):
                    idv_lists[agent_id].append(float(ir[agent_id]))

        if ep_stats:
            for k in ep_stats[0].keys():
                env_infos[f"{prefix}{k}"] = [float(np.mean([d[k] for d in ep_stats]))]

        for agent_id, arr in enumerate(idv_lists):
            if arr:
                env_infos[f"agent{agent_id}/reward"] = [float(np.mean(arr))]

        return env_infos

    def run(self):
        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads
        total_num_steps = 0

        alloc_obs = np.asarray(self.envs.reset_allocator(), dtype=np.float32)

        for episode in range(episodes):
            infos = None
            self._pending_qp = None
            episode_reward_mean = 0.0
            last_train_info = {}

            for _ in range(self.episode_length):
                epsilon = self._get_epsilon(total_num_steps)

                alloc_actions = self.alloc_agent.select_actions(
                    alloc_obs,
                    epsilon=epsilon,
                    deterministic=False,
                )
                qp_obs = self.envs.step_allocator(alloc_actions)
                qp_obs = np.asarray(qp_obs, dtype=np.float32)

                self._finalize_pending_qp(qp_obs)

                qp_flat_obs = qp_obs.reshape(-1, self.qp_obs_dim)
                qp_flat_actions = self.qp_agent.select_actions(
                    qp_flat_obs,
                    epsilon=epsilon,
                    deterministic=False,
                )
                qp_actions_env = qp_flat_actions.reshape(
                    self.n_rollout_threads,
                    len(self.qp_agent_ids),
                    self.qp_action_dim,
                )

                next_alloc_obs, rewards, dones, infos = self.envs.step_qp(qp_actions_env)
                next_alloc_obs = np.asarray(next_alloc_obs, dtype=np.float32)
                rewards = np.asarray(rewards, dtype=np.float32)
                dones = np.asarray(dones, dtype=np.float32)

                alloc_rewards = rewards[:, self.alloc_agent_id, 0]
                alloc_dones = dones[:, self.alloc_agent_id]
                self.alloc_buffer.add_batch(
                    obs=alloc_obs,
                    actions=alloc_actions,
                    rewards=alloc_rewards,
                    next_obs=next_alloc_obs,
                    dones=alloc_dones,
                )

                qp_rewards = rewards[:, : len(self.qp_agent_ids), 0].reshape(-1)
                qp_dones = dones[:, : len(self.qp_agent_ids)].reshape(-1)
                self._pending_qp = {
                    "obs": qp_flat_obs,
                    "actions": qp_flat_actions,
                    "rewards": qp_rewards,
                    "dones": qp_dones,
                }

                alloc_obs = next_alloc_obs
                episode_reward_mean += float(np.mean(rewards))

                self._env_step_count += 1
                total_num_steps += self.n_rollout_threads
                train_info = self._maybe_train()
                if train_info:
                    last_train_info = train_info

            self._flush_pending_qp_terminal()

            if episode % self.save_interval == 0 or episode == episodes - 1:
                self.save()

            if episode % self.log_interval == 0:
                end = time.time()
                fps = int(total_num_steps / max(end - start, 1e-6))
                print(
                    "\n Scenario {} Algo {} Exp {} updates {}/{} episodes, total num timesteps {}/{}, FPS {}.\n".format(
                        self.all_args.scenario_name,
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
            alloc_obs = np.asarray(self.eval_envs.reset_allocator(), dtype=np.float32)
            step_rewards = []

            for _ in range(self.episode_length):
                alloc_actions = self.alloc_agent.select_actions(
                    alloc_obs,
                    epsilon=0.0,
                    deterministic=True,
                )
                qp_obs = self.eval_envs.step_allocator(alloc_actions)
                qp_obs = np.asarray(qp_obs, dtype=np.float32)

                qp_actions = self.qp_agent.select_actions(
                    qp_obs.reshape(-1, self.qp_obs_dim),
                    epsilon=0.0,
                    deterministic=True,
                )
                qp_actions_env = qp_actions.reshape(
                    self.n_eval_rollout_threads,
                    len(self.qp_agent_ids),
                    self.qp_action_dim,
                )

                alloc_obs, rewards, _dones, infos = self.eval_envs.step_qp(qp_actions_env)
                alloc_obs = np.asarray(alloc_obs, dtype=np.float32)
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
            for k in ep_stats[0].keys():
                eval_info[f"eval_stats/{k}"] = [float(np.mean([d[k] for d in ep_stats]))]

        self.log_env(eval_info, total_num_steps)

    @torch.no_grad()
    def render(self):
        raise NotImplementedError("Render path is not implemented for UAVDQNSeqRunner.")

    def save(self):
        self.qp_agent.save(
            online_path=os.path.join(self.save_dir, "qp_online.pt"),
            target_path=os.path.join(self.save_dir, "qp_target.pt"),
        )
        self.alloc_agent.save(
            online_path=os.path.join(self.save_dir, "allocator_online.pt"),
            target_path=os.path.join(self.save_dir, "allocator_target.pt"),
        )

    def restore(self, model_dir):
        self.qp_agent.load(
            online_path=os.path.join(model_dir, "qp_online.pt"),
            target_path=os.path.join(model_dir, "qp_target.pt"),
        )
        self.alloc_agent.load(
            online_path=os.path.join(model_dir, "allocator_online.pt"),
            target_path=os.path.join(model_dir, "allocator_target.pt"),
        )

    def log_train(self, train_infos, total_num_steps):
        for k, v in train_infos.items():
            if self.use_wandb:
                wandb.log({k: v}, step=total_num_steps)
            else:
                self.writter.add_scalars(k, {k: v}, total_num_steps)

    def log_env(self, env_infos, total_num_steps):
        for k, v in env_infos.items():
            if len(v) == 0:
                continue
            if self.use_wandb:
                wandb.log({k: np.mean(v)}, step=total_num_steps)
            else:
                self.writter.add_scalars(k, {k: np.mean(v)}, total_num_steps)
