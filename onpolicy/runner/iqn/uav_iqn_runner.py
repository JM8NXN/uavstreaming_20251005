import os
import time

import numpy as np
import torch
import wandb
from tensorboardX import SummaryWriter

from onpolicy.algorithms.idqn.iqn_agent import IQNAgent
from onpolicy.utils.offpolicy_replay_buffer import OffPolicyReplayBuffer


class UAVIQNRunner:
    """Off-policy runner for IQN/CVaR-DQN on non-sequential UAV variants."""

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

        obs_space = self.envs.observation_space[0]
        act_space = self.envs.action_space[0]
        cvar_alpha = float(self.all_args.cvar_alpha) if self.algorithm_name == "cvar_dqn" else 1.0

        self.qp_agent = IQNAgent(
            self.all_args,
            obs_space,
            act_space,
            self.device,
            tag="qp",
            cvar_alpha=cvar_alpha,
        )
        self.obs_dim = self.qp_agent.obs_dim
        self.action_dim = self.qp_agent.num_branches

        self.qp_buffer = OffPolicyReplayBuffer(
            capacity=self.all_args.dqn_buffer_size,
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
        )

        if self.model_dir is not None:
            self.restore(self.model_dir)

    def _get_epsilon(self, total_num_steps):
        eps_start = float(self.all_args.dqn_eps_start)
        eps_end = float(self.all_args.dqn_eps_end)
        decay_steps = max(1, int(self.all_args.dqn_eps_decay_steps))

        frac = min(float(total_num_steps) / float(decay_steps), 1.0)
        return eps_start + frac * (eps_end - eps_start)

    def _format_obs(self, obs):
        arr = np.asarray(obs, dtype=np.float32)
        if arr.ndim != 3:
            raise RuntimeError(f"expected obs [threads, agents, obs_dim], got {arr.shape}")
        return arr

    def _collect_actions(self, obs, epsilon, deterministic=False):
        flat_obs = obs.reshape(-1, obs.shape[-1])
        flat_actions = self.qp_agent.select_actions(flat_obs, epsilon=epsilon, deterministic=deterministic)
        env_actions = flat_actions.reshape(self.n_rollout_threads, self.num_agents, self.action_dim)
        return flat_actions, env_actions

    def _maybe_train(self):
        if len(self.qp_buffer) < max(self.dqn_learning_starts, self.all_args.dqn_batch_size):
            return {}
        if self._env_step_count % self.dqn_train_interval != 0:
            return {}

        values = {}
        count = 0
        for _ in range(self.dqn_gradient_steps):
            out = self.qp_agent.train_step(self.qp_buffer)
            if out is None:
                continue
            count += 1
            for k, v in out.items():
                values[k] = values.get(k, 0.0) + float(v)

        if count == 0:
            return {}
        for k in values:
            values[k] /= float(count)
        return values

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

        obs = self._format_obs(self.envs.reset())

        for episode in range(episodes):
            infos = None
            episode_reward_mean = 0.0
            last_train_info = {}

            for _ in range(self.episode_length):
                epsilon = self._get_epsilon(total_num_steps)
                flat_actions, actions_env = self._collect_actions(obs, epsilon=epsilon, deterministic=False)

                next_obs, rewards, dones, infos = self.envs.step(actions_env)
                next_obs = self._format_obs(next_obs)

                rewards = np.asarray(rewards, dtype=np.float32).reshape(-1)
                dones = np.asarray(dones, dtype=np.float32).reshape(-1)

                self.qp_buffer.add_batch(
                    obs=obs.reshape(-1, self.obs_dim),
                    actions=flat_actions,
                    rewards=rewards,
                    next_obs=next_obs.reshape(-1, self.obs_dim),
                    dones=dones,
                )

                obs = next_obs
                episode_reward_mean += float(np.mean(rewards))

                self._env_step_count += 1
                total_num_steps += self.n_rollout_threads
                train_info = self._maybe_train()
                if train_info:
                    last_train_info = train_info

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
        collected = 0
        ep_stats = []

        while collected < self.eval_episodes:
            obs = self._format_obs(self.eval_envs.reset())
            step_rewards = []

            for _ in range(self.episode_length):
                flat_obs = obs.reshape(-1, self.obs_dim)
                flat_actions = self.qp_agent.select_actions(flat_obs, epsilon=0.0, deterministic=True)
                actions_env = flat_actions.reshape(self.n_eval_rollout_threads, self.num_agents, self.action_dim)

                obs, rewards, _dones, infos = self.eval_envs.step(actions_env)
                obs = self._format_obs(obs)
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
        raise NotImplementedError("Render path is not implemented for UAVIQNRunner.")

    def save(self):
        self.qp_agent.save(
            online_path=os.path.join(self.save_dir, "qp_online.pt"),
            target_path=os.path.join(self.save_dir, "qp_target.pt"),
        )

    def restore(self, model_dir):
        online_path = os.path.join(model_dir, "qp_online.pt")
        target_path = os.path.join(model_dir, "qp_target.pt")
        self.qp_agent.load(online_path=online_path, target_path=target_path)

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
