import time
import numpy as np
import torch

from onpolicy.runner.separated.base_runner import Runner


def _t2n(x):
    return x.detach().cpu().numpy()


class UAVRunnerSeq(Runner):
    """Separated runner for two-stage UAV env: allocator stage -> QP stage."""

    def __init__(self, config):
        super(UAVRunnerSeq, self).__init__(config)

        if self.use_centralized_V:
            raise ValueError("eq-div-rb-seq/eq-div-seq requires --use_centralized_V=False (non-CTDE).")

        self.alloc_agent_id = self.num_agents - 1
        self.qp_agent_ids = list(range(self.alloc_agent_id))
        if len(self.qp_agent_ids) <= 0:
            raise ValueError("eq-div-rb-seq/eq-div-seq requires at least one QP agent.")

        self._share_qp_policy = bool(self.all_args.share_policy)
        if self._share_qp_policy:
            self._validate_qp_space_compatibility()
            self._bind_shared_qp_policy()
            print(
                f"[alpha_fairness] shared QP model enabled for agent ids {self.qp_agent_ids}; "
                f"allocator agent {self.alloc_agent_id} remains separated."
            )
        else:
            print(
                f"[alpha_fairness] separated model mode for all agents; allocator agent "
                f"{self.alloc_agent_id}, QP agents {self.qp_agent_ids}."
            )

        self._pending_qp = None
        self._lagppo_shared_qp_lambda = 0.0
        self._use_lagppo_constraint = self.algorithm_name in ("lagppo", "lagppo_continuous")

        if self._use_lagppo_constraint:
            alloc_trainer = self.trainer[self.alloc_agent_id]
            if hasattr(alloc_trainer, "set_constraint_enabled"):
                alloc_trainer.set_constraint_enabled(False)
            if hasattr(alloc_trainer, "set_dual_update_enabled"):
                alloc_trainer.set_dual_update_enabled(False)

            for agent_id in self.qp_agent_ids:
                qp_trainer = self.trainer[agent_id]
                if hasattr(qp_trainer, "set_constraint_enabled"):
                    qp_trainer.set_constraint_enabled(True)
                if hasattr(qp_trainer, "set_dual_update_enabled"):
                    qp_trainer.set_dual_update_enabled(False)

            self._lagppo_shared_qp_lambda = float(self.trainer[self.qp_agent_ids[0]].lagrangian_lambda)
            for agent_id in self.qp_agent_ids:
                self.trainer[agent_id].set_lagrangian_lambda(self._lagppo_shared_qp_lambda)

    @staticmethod
    def _space_signature(space):
        space_name = space.__class__.__name__
        if space_name == "Discrete":
            return space_name, int(space.n)
        if space_name == "MultiDiscrete":
            return space_name, tuple(np.asarray(space.nvec, dtype=np.int64).tolist())
        if space_name == "Box":
            return space_name, tuple(space.shape), str(space.dtype)
        if space_name == "MultiBinary":
            n = int(space.n) if np.isscalar(space.n) else tuple(np.asarray(space.n).tolist())
            return space_name, n
        return space_name, repr(space)

    @classmethod
    def _space_compatible(cls, left_space, right_space):
        return cls._space_signature(left_space) == cls._space_signature(right_space)

    def _validate_qp_space_compatibility(self):
        if len(self.qp_agent_ids) <= 1:
            return

        master_id = self.qp_agent_ids[0]
        master_obs = self.envs.observation_space[master_id]
        master_share_obs = self.envs.share_observation_space[master_id]
        master_action = self.envs.action_space[master_id]

        for agent_id in self.qp_agent_ids[1:]:
            obs_space = self.envs.observation_space[agent_id]
            share_obs_space = self.envs.share_observation_space[agent_id]
            action_space = self.envs.action_space[agent_id]

            if not self._space_compatible(master_obs, obs_space):
                raise ValueError(
                    "share_policy=True requires compatible QP observation spaces. "
                    f"master agent {master_id}: {self._space_signature(master_obs)}, "
                    f"agent {agent_id}: {self._space_signature(obs_space)}."
                )
            if not self._space_compatible(master_share_obs, share_obs_space):
                raise ValueError(
                    "share_policy=True requires compatible QP shared-observation spaces. "
                    f"master agent {master_id}: {self._space_signature(master_share_obs)}, "
                    f"agent {agent_id}: {self._space_signature(share_obs_space)}."
                )
            if not self._space_compatible(master_action, action_space):
                raise ValueError(
                    "share_policy=True requires compatible QP action spaces. "
                    f"master agent {master_id}: {self._space_signature(master_action)}, "
                    f"agent {agent_id}: {self._space_signature(action_space)}."
                )

    def _bind_shared_qp_policy(self):
        if len(self.qp_agent_ids) <= 1:
            return

        master_id = self.qp_agent_ids[0]
        master_policy = self.policy[master_id]
        master_trainer = self.trainer[master_id]

        for agent_id in self.qp_agent_ids[1:]:
            self.policy[agent_id] = master_policy
            self.trainer[agent_id] = master_trainer

    def _apply_lr_decay_unique_policies(self, episode, episodes):
        visited = set()
        for agent_id in range(self.num_agents):
            policy = self.trainer[agent_id].policy
            policy_id = id(policy)
            if policy_id in visited:
                continue
            policy.lr_decay(episode, episodes)
            visited.add(policy_id)

    def warmup(self):
        alloc_obs = self.envs.reset_allocator().astype(np.float32)

        self.buffer[self.alloc_agent_id].obs[0] = alloc_obs.copy()
        self.buffer[self.alloc_agent_id].share_obs[0] = alloc_obs.copy()

    def _insert_pending_qp(self, qp_obs_next):
        if self._pending_qp is None:
            return

        qp_obs_next = qp_obs_next.astype(np.float32)

        for agent_id in self.qp_agent_ids:
            data = self._pending_qp[agent_id]

            next_obs = np.asarray(qp_obs_next[:, agent_id], dtype=np.float32)
            masks = np.ones((self.n_rollout_threads, 1), dtype=np.float32)
            masks[data["dones"]] = 0.0

            rnn_states = data["rnn_states"].copy()
            rnn_states_critic = data["rnn_states_critic"].copy()
            rnn_states[data["dones"]] = 0.0
            rnn_states_critic[data["dones"]] = 0.0

            self.buffer[agent_id].insert(
                next_obs,
                next_obs,
                rnn_states,
                rnn_states_critic,
                data["actions"],
                data["action_log_probs"],
                data["values"],
                data["rewards"],
                masks,
                costs=data.get("costs", None),
                cost_value_preds=data.get("cost_values", None),
            )

        self._pending_qp = None

    def _flush_pending_qp_terminal(self):
        if self._pending_qp is None:
            return

        for agent_id in self.qp_agent_ids:
            data = self._pending_qp[agent_id]
            next_obs = np.zeros_like(self.buffer[agent_id].obs[0], dtype=np.float32)
            masks = np.zeros((self.n_rollout_threads, 1), dtype=np.float32)
            rnn_states = np.zeros_like(data["rnn_states"], dtype=np.float32)
            rnn_states_critic = np.zeros_like(data["rnn_states_critic"], dtype=np.float32)

            self.buffer[agent_id].insert(
                next_obs,
                next_obs,
                rnn_states,
                rnn_states_critic,
                data["actions"],
                data["action_log_probs"],
                data["values"],
                data["rewards"],
                masks,
                costs=data.get("costs", None),
                cost_value_preds=data.get("cost_values", None),
            )

        self._pending_qp = None

    @torch.no_grad()
    def _collect_allocator(self, step):
        agent_id = self.alloc_agent_id
        self.trainer[agent_id].prep_rollout()

        value, action, action_log_prob, rnn_state, rnn_state_critic = self.trainer[agent_id].policy.get_actions(
            self.buffer[agent_id].share_obs[step],
            self.buffer[agent_id].obs[step],
            self.buffer[agent_id].rnn_states[step],
            self.buffer[agent_id].rnn_states_critic[step],
            self.buffer[agent_id].masks[step],
        )

        return {
            "values": _t2n(value),
            "actions": _t2n(action),
            "action_log_probs": _t2n(action_log_prob),
            "rnn_states": _t2n(rnn_state),
            "rnn_states_critic": _t2n(rnn_state_critic),
        }

    @torch.no_grad()
    def _collect_qp(self, step, qp_obs):
        qp_values = {}
        qp_cost_values = {}
        qp_actions = {}
        qp_action_log_probs = {}
        qp_rnn_states = {}
        qp_rnn_states_critic = {}

        for agent_id in self.qp_agent_ids:
            obs_agent = np.asarray(qp_obs[:, agent_id], dtype=np.float32)
            self.buffer[agent_id].obs[step] = obs_agent.copy()
            self.buffer[agent_id].share_obs[step] = obs_agent.copy()

            self.trainer[agent_id].prep_rollout()
            value, action, action_log_prob, rnn_state, rnn_state_critic = self.trainer[agent_id].policy.get_actions(
                self.buffer[agent_id].share_obs[step],
                self.buffer[agent_id].obs[step],
                self.buffer[agent_id].rnn_states[step],
                self.buffer[agent_id].rnn_states_critic[step],
                self.buffer[agent_id].masks[step],
            )

            qp_values[agent_id] = _t2n(value)
            qp_actions[agent_id] = _t2n(action)
            qp_action_log_probs[agent_id] = _t2n(action_log_prob)
            qp_rnn_states[agent_id] = _t2n(rnn_state)
            qp_rnn_states_critic[agent_id] = _t2n(rnn_state_critic)
            if self._use_lagppo_constraint:
                qp_cost_values[agent_id] = _t2n(
                    self.trainer[agent_id].get_cost_values(
                        self.buffer[agent_id].share_obs[step],
                        self.buffer[agent_id].rnn_states_critic[step],
                        self.buffer[agent_id].masks[step],
                    )
                )

        action_env = np.stack([qp_actions[i] for i in self.qp_agent_ids], axis=1)

        return {
            "values": qp_values,
            "actions": qp_actions,
            "action_log_probs": qp_action_log_probs,
            "rnn_states": qp_rnn_states,
            "rnn_states_critic": qp_rnn_states_critic,
            "actions_env": action_env,
            "cost_values": qp_cost_values,
        }

    @staticmethod
    def _extract_cost_from_infos(infos):
        costs = []
        for info in infos:
            if isinstance(info, dict):
                if "stall_rate_qp" in info:
                    costs.append(float(info["stall_rate_qp"]))
                    continue
                stall_flags = info.get("stall_flags_qp", None)
                if stall_flags is not None:
                    sf = np.asarray(stall_flags, dtype=np.float32).reshape(-1)
                    costs.append(float(np.mean(sf)) if sf.size > 0 else 0.0)
                    continue
            costs.append(0.0)
        return np.asarray(costs, dtype=np.float32).reshape(-1, 1)

    def run(self):
        self.warmup()

        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads

        for episode in range(episodes):
            if self.use_linear_lr_decay:
                self._apply_lr_decay_unique_policies(episode, episodes)

            infos = None
            self._pending_qp = None

            for step in range(self.episode_length):
                alloc_data = self._collect_allocator(step)

                qp_obs = self.envs.step_allocator(alloc_data["actions"])
                self._insert_pending_qp(qp_obs)

                qp_data = self._collect_qp(step, qp_obs)

                next_alloc_obs, rewards, dones, infos = self.envs.step_qp(qp_data["actions_env"])
                next_alloc_obs = next_alloc_obs.astype(np.float32)

                alloc_done = np.asarray(dones[:, self.alloc_agent_id], dtype=bool)
                alloc_masks = np.ones((self.n_rollout_threads, 1), dtype=np.float32)
                alloc_masks[alloc_done] = 0.0

                alloc_rnn_states = alloc_data["rnn_states"].copy()
                alloc_rnn_states_critic = alloc_data["rnn_states_critic"].copy()
                alloc_rnn_states[alloc_done] = 0.0
                alloc_rnn_states_critic[alloc_done] = 0.0

                self.buffer[self.alloc_agent_id].insert(
                    next_alloc_obs,
                    next_alloc_obs,
                    alloc_rnn_states,
                    alloc_rnn_states_critic,
                    alloc_data["actions"],
                    alloc_data["action_log_probs"],
                    alloc_data["values"],
                    rewards[:, self.alloc_agent_id],
                    alloc_masks,
                    costs=np.zeros((self.n_rollout_threads, 1), dtype=np.float32),
                    cost_value_preds=np.zeros_like(alloc_data["values"], dtype=np.float32),
                )

                qp_costs = self._extract_cost_from_infos(infos)
                pending = {}
                for agent_id in self.qp_agent_ids:
                    qp_done = np.asarray(dones[:, agent_id], dtype=bool)
                    pending[agent_id] = {
                        "actions": qp_data["actions"][agent_id],
                        "action_log_probs": qp_data["action_log_probs"][agent_id],
                        "values": qp_data["values"][agent_id],
                        "rewards": rewards[:, agent_id],
                        "dones": qp_done,
                        "rnn_states": qp_data["rnn_states"][agent_id],
                        "rnn_states_critic": qp_data["rnn_states_critic"][agent_id],
                        "costs": qp_costs,
                        "cost_values": qp_data["cost_values"].get(agent_id, np.zeros((self.n_rollout_threads, 1), dtype=np.float32)),
                    }
                self._pending_qp = pending

            self._flush_pending_qp_terminal()

            self.compute()
            train_infos = self.train()
            if self._use_lagppo_constraint and len(self.qp_agent_ids) > 0:
                qp_cost_means = []
                for agent_id in self.qp_agent_ids:
                    c = float(train_infos[agent_id].get("constraint_cost_mean", 0.0))
                    qp_cost_means.append(c)
                shared_cost_mean = float(np.mean(qp_cost_means)) if qp_cost_means else 0.0

                qp_ref = self.trainer[self.qp_agent_ids[0]]
                violation = shared_cost_mean - qp_ref.stall_rate_target
                new_lambda = np.clip(
                    qp_ref.lagrangian_lambda + qp_ref.lambda_lr * violation,
                    0.0,
                    qp_ref.lagrangian_lambda_max,
                )
                self._lagppo_shared_qp_lambda = float(new_lambda)

                for agent_id in self.qp_agent_ids:
                    self.trainer[agent_id].set_lagrangian_lambda(self._lagppo_shared_qp_lambda)
                    train_infos[agent_id]["constraint_cost_mean"] = shared_cost_mean
                    train_infos[agent_id]["constraint_violation"] = violation
                    train_infos[agent_id]["lagrangian_lambda"] = self._lagppo_shared_qp_lambda

                train_infos[self.alloc_agent_id]["lagrangian_lambda"] = self._lagppo_shared_qp_lambda

            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads

            if (episode % self.save_interval == 0 or episode == episodes - 1):
                self.save()

            if episode % self.log_interval == 0:
                end = time.time()
                print("\n Scenario {} Algo {} Exp {} updates {}/{} episodes, total num timesteps {}/{}, FPS {}.\n"
                      .format(self.all_args.scenario_name,
                              self.algorithm_name,
                              self.experiment_name,
                              episode,
                              episodes,
                              total_num_steps,
                              self.num_env_steps,
                              int(total_num_steps / (end - start))))

                env_infos = {}
                if infos is not None:
                    ep_stats = []
                    for info in infos:
                        if info.get("episode_done", False):
                            stats = info.get("stats", None)
                            if stats is not None:
                                ep_stats.append(stats)

                    for agent_id in range(self.num_agents):
                        idv_rews = []
                        for info in infos:
                            ir = info.get("individual_reward", None)
                            if ir is not None and len(ir) > agent_id:
                                idv_rews.append(float(ir[agent_id]))
                        if idv_rews:
                            train_infos[agent_id].update({"individual_rewards": float(np.mean(idv_rews))})

                        train_infos[agent_id].update({
                            "average_episode_rewards": float(np.mean(self.buffer[agent_id].rewards) * self.episode_length)
                        })

                    if ep_stats:
                        mean_stats = {k: np.mean([d[k] for d in ep_stats]) for k in ep_stats[0]}
                        for k, v in mean_stats.items():
                            env_infos[f"stats/{k}"] = [float(v)]

                self.log_train(train_infos, total_num_steps)
                if env_infos:
                    self.log_env(env_infos, total_num_steps)

            if episode % self.eval_interval == 0 and self.use_eval:
                self.eval(total_num_steps)

    @torch.no_grad()
    def eval(self, total_num_steps):
        eval_episode_rewards = []
        ep_stats = []

        eval_alloc_obs = self.eval_envs.reset_allocator().astype(np.float32)

        eval_rnn_states = np.zeros(
            (self.n_eval_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size),
            dtype=np.float32,
        )
        eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)

        for _ in range(self.episode_length):
            self.trainer[self.alloc_agent_id].prep_rollout()
            alloc_action, alloc_rnn_state = self.trainer[self.alloc_agent_id].policy.act(
                eval_alloc_obs,
                eval_rnn_states[:, self.alloc_agent_id],
                eval_masks[:, self.alloc_agent_id],
                deterministic=True,
            )
            alloc_action = _t2n(alloc_action)
            eval_rnn_states[:, self.alloc_agent_id] = _t2n(alloc_rnn_state)

            eval_qp_obs = self.eval_envs.step_allocator(alloc_action)

            qp_actions_env = []
            for agent_id in self.qp_agent_ids:
                self.trainer[agent_id].prep_rollout()
                obs_agent = np.asarray(eval_qp_obs[:, agent_id], dtype=np.float32)
                action, rnn_state = self.trainer[agent_id].policy.act(
                    obs_agent,
                    eval_rnn_states[:, agent_id],
                    eval_masks[:, agent_id],
                    deterministic=True,
                )
                qp_actions_env.append(_t2n(action))
                eval_rnn_states[:, agent_id] = _t2n(rnn_state)

            qp_actions_env = np.stack(qp_actions_env, axis=1)
            eval_alloc_obs, eval_rewards, eval_dones, eval_infos = self.eval_envs.step_qp(qp_actions_env)
            eval_alloc_obs = eval_alloc_obs.astype(np.float32)
            for info in eval_infos:
                if info.get("episode_done", False):
                    stats = info.get("stats", None)
                    if stats is not None:
                        ep_stats.append(stats)

            eval_episode_rewards.append(eval_rewards)

            eval_rnn_states[eval_dones == True] = 0
            eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
            eval_masks[eval_dones == True] = 0

        eval_episode_rewards = np.array(eval_episode_rewards)

        eval_train_infos = []
        for agent_id in range(self.num_agents):
            eval_average_episode_rewards = np.mean(np.sum(eval_episode_rewards[:, :, agent_id], axis=0))
            eval_train_infos.append({"eval_average_episode_rewards": eval_average_episode_rewards})
            print("eval average episode rewards of agent%i: " % agent_id + str(eval_average_episode_rewards))

        self.log_train(eval_train_infos, total_num_steps)
        if ep_stats:
            eval_env_infos = {}
            mean_stats = {k: np.mean([d[k] for d in ep_stats]) for k in ep_stats[0]}
            for k, v in mean_stats.items():
                eval_env_infos[f"eval_stats/{k}"] = [float(v)]
            self.log_env(eval_env_infos, total_num_steps)

    @torch.no_grad()
    def render(self):
        raise NotImplementedError("Render path is not implemented for two-stage UAV runner.")
