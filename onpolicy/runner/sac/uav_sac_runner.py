import os
import time

import numpy as np
import torch
from tensorboardX import SummaryWriter

from onpolicy.algorithms.isac.sac_continuous_agent import SACContinuousAgent
from onpolicy.algorithms.isac.sac_discrete_agent import SACDiscreteAgent
from onpolicy.utils.offpolicy_replay_buffer import OffPolicyReplayBuffer

try:
    import wandb
except Exception:
    wandb = None


class UAVSACRunner:
    """Off-policy independent SAC runner for non-sequential UAV variants."""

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

        self.sac_learning_starts = int(self.all_args.sac_learning_starts)
        self.sac_train_interval = max(1, int(self.all_args.sac_train_interval))
        self.sac_gradient_steps = max(1, int(self.all_args.sac_gradient_steps))
        self.sac_batch_size = int(self.all_args.sac_batch_size)

        self._env_step_count = 0

        if self.use_wandb:
            if wandb is None:
                raise ImportError("wandb is required when --use_wandb is enabled.")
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

        if self.algorithm_name == "sac_discrete":
            self.qp_agent = SACDiscreteAgent(self.all_args, obs_space, act_space, self.device, tag="qp")
            action_dtype = "int64"
            self.action_dim = self.qp_agent.num_branches
        elif self.algorithm_name == "sac_continuous":
            self.qp_agent = SACContinuousAgent(self.all_args, obs_space, act_space, self.device, tag="qp")
            action_dtype = "float32"
            self.action_dim = self.qp_agent.action_dim
        else:
            raise NotImplementedError(f"Unsupported SAC algorithm: {self.algorithm_name}")

        self.obs_dim = self.qp_agent.obs_dim
        self.qp_buffer = OffPolicyReplayBuffer(
            capacity=self.all_args.sac_buffer_size,
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            action_dtype=action_dtype,
        )

        if self.model_dir is not None:
            self.restore(self.model_dir)

    def _format_obs(self, obs):
        arr = np.asarray(obs, dtype=np.float32)
        if arr.ndim != 3:
            raise RuntimeError(f"expected obs [threads, agents, obs_dim], got {arr.shape}")
        return arr

    def _collect_actions(self, obs, deterministic=False, random_actions=False, threads=None):
        threads = self.n_rollout_threads if threads is None else int(threads)
        flat_obs = obs.reshape(-1, obs.shape[-1])
        flat_actions = self.qp_agent.select_actions(
            flat_obs,
            deterministic=deterministic,
            random_actions=random_actions,
        )
        env_actions = flat_actions.reshape(threads, self.num_agents, self.action_dim)
        return flat_actions, env_actions

    def _maybe_train(self):
        if len(self.qp_buffer) < max(self.sac_learning_starts, self.sac_batch_size):
            return {}
        if self._env_step_count % self.sac_train_interval != 0:
            return {}

        values = {}
        count = 0
        for _ in range(self.sac_gradient_steps):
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
                use_random = len(self.qp_buffer) < self.sac_learning_starts
                flat_actions, actions_env = self._collect_actions(
                    obs,
                    deterministic=False,
                    random_actions=use_random,
                    threads=self.n_rollout_threads,
                )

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
                log_train["average_episode_rewards"] = float(episode_reward_mean)
                log_train["sac/random_action"] = float(1.0 if len(self.qp_buffer) < self.sac_learning_starts else 0.0)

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
                flat_actions, actions_env = self._collect_actions(
                    obs,
                    deterministic=True,
                    random_actions=False,
                    threads=self.n_eval_rollout_threads,
                )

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
        raise NotImplementedError("Render path is not implemented for UAVSACRunner.")

    def save(self):
        self.qp_agent.save(path=os.path.join(self.save_dir, "qp_sac.pt"))

    def restore(self, model_dir):
        self.qp_agent.load(path=os.path.join(model_dir, "qp_sac.pt"))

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
