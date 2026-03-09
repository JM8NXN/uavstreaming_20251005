import time
import numpy as np
import torch

from onpolicy.runner.separated.base_runner import Runner


def _t2n(x):
    return x.detach().cpu().numpy()


class UAVRunnerHierSeq(Runner):
    """Hierarchical runner for link -> optional allocator -> QP stages."""

    def __init__(self, config):
        super(UAVRunnerHierSeq, self).__init__(config)

        if self.use_centralized_V:
            raise ValueError("Hierarchical link-selection mode requires --use_centralized_V=False.")

        self.n_uavs = int(self.all_args.num_agents)
        self.use_allocator_stage = self.all_args.time_allocation_mode in (
            "alpha_fairness",
            "residual_discrete",
            "residual_continuous",
        )
        self.link_agent_ids = list(range(self.n_uavs))
        self.alloc_agent_id = self.n_uavs if self.use_allocator_stage else None
        self.qp_agent_offset = self.n_uavs + (1 if self.use_allocator_stage else 0)
        self.qp_agent_ids = list(range(self.qp_agent_offset, self.qp_agent_offset + self.n_uavs))

        expected_agents = self.n_uavs * 2 + (1 if self.use_allocator_stage else 0)
        if self.num_agents != expected_agents:
            raise ValueError(f"Expected {expected_agents} agents in hierarchical env, got {self.num_agents}.")

        self._share_group_policies = bool(self.all_args.share_policy)
        if self._share_group_policies:
            self._validate_group_compatibility(self.link_agent_ids, "link")
            self._validate_group_compatibility(self.qp_agent_ids, "qp")
            self._bind_shared_group(self.link_agent_ids)
            self._bind_shared_group(self.qp_agent_ids)
            print(
                f"[hier_link] shared policy enabled for link agents {self.link_agent_ids} "
                f"and QP agents {self.qp_agent_ids}."
            )
        else:
            print(
                f"[hier_link] separated policy mode; link agents {self.link_agent_ids}, "
                f"allocator {self.alloc_agent_id}, QP agents {self.qp_agent_ids}."
            )

        self._pending_allocator = None
        self._pending_qp = None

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
        master_share_obs = self.envs.share_observation_space[master_id]
        master_action = self.envs.action_space[master_id]

        for agent_id in agent_ids[1:]:
            if not self._space_compatible(master_obs, self.envs.observation_space[agent_id]):
                raise ValueError(f"share_policy=True requires compatible {tag} obs spaces.")
            if not self._space_compatible(master_share_obs, self.envs.share_observation_space[agent_id]):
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
        link_obs = np.asarray(self.envs.reset_link(), dtype=np.float32)
        for local_idx, agent_id in enumerate(self.link_agent_ids):
            obs_agent = np.asarray(link_obs[:, local_idx], dtype=np.float32)
            self.buffer[agent_id].obs[0] = obs_agent.copy()
            self.buffer[agent_id].share_obs[0] = obs_agent.copy()
        return link_obs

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

        actions_env = []
        for local_idx, agent_id in enumerate(agent_ids):
            obs_agent = np.asarray(obs_batch[:, local_idx], dtype=np.float32)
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

    def _insert_transition(self, agent_id, next_obs, data, reward, done):
        next_obs = np.asarray(next_obs, dtype=np.float32)
        masks = np.ones((self.n_rollout_threads, 1), dtype=np.float32)
        masks[done] = 0.0

        rnn_states = data["rnn_states"][agent_id].copy()
        rnn_states_critic = data["rnn_states_critic"][agent_id].copy()
        rnn_states[done] = 0.0
        rnn_states_critic[done] = 0.0

        self.buffer[agent_id].insert(
            next_obs,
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
        for local_idx, agent_id in enumerate(self.link_agent_ids):
            self._insert_transition(
                agent_id=agent_id,
                next_obs=next_link_obs[:, local_idx],
                data=link_data,
                reward=rewards[:, agent_id],
                done=dones[:, agent_id],
            )

    def _insert_pending_allocator(self, alloc_obs):
        if self._pending_allocator is None:
            return

        alloc_obs = np.asarray(alloc_obs, dtype=np.float32)
        agent_id = self.alloc_agent_id
        self._insert_transition(
            agent_id=agent_id,
            next_obs=alloc_obs,
            data=self._pending_allocator,
            reward=self._pending_allocator["reward"],
            done=self._pending_allocator["done"],
        )
        self._pending_allocator = None

    def _insert_pending_qp(self, qp_obs):
        if self._pending_qp is None:
            return

        qp_obs = np.asarray(qp_obs, dtype=np.float32)
        for local_idx, agent_id in enumerate(self.qp_agent_ids):
            pending = self._pending_qp[agent_id]
            self._insert_transition(
                agent_id=agent_id,
                next_obs=qp_obs[:, local_idx],
                data=self._pending_qp,
                reward=pending["reward"],
                done=pending["done"],
            )
        self._pending_qp = None

    def _flush_pending_terminal(self):
        if self._pending_allocator is not None:
            agent_id = self.alloc_agent_id
            next_obs = np.zeros_like(self.buffer[agent_id].obs[0], dtype=np.float32)
            done = np.ones((self.n_rollout_threads,), dtype=bool)
            self._insert_transition(
                agent_id=agent_id,
                next_obs=next_obs,
                data=self._pending_allocator,
                reward=self._pending_allocator["reward"],
                done=done,
            )
            self._pending_allocator = None

        if self._pending_qp is not None:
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

    def _record_pending_qp(self, qp_data, rewards, dones):
        pending = {
            "values": qp_data["values"],
            "actions": qp_data["actions"],
            "action_log_probs": qp_data["action_log_probs"],
            "rnn_states": qp_data["rnn_states"],
            "rnn_states_critic": qp_data["rnn_states_critic"],
        }
        for local_idx, agent_id in enumerate(self.qp_agent_ids):
            pending[agent_id] = {
                "reward": np.asarray(rewards[:, agent_id], dtype=np.float32),
                "done": np.asarray(dones[:, agent_id], dtype=bool),
            }
        self._pending_qp = pending

    def _log_episode_infos(self, infos, train_infos):
        env_infos = {}
        if infos is None:
            return env_infos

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
        return env_infos

    def run(self):
        link_obs = self.warmup()

        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads

        for episode in range(episodes):
            if self.use_linear_lr_decay:
                self._apply_lr_decay_unique_policies(episode, episodes)

            infos = None
            self._pending_allocator = None
            self._pending_qp = None

            for step in range(self.episode_length):
                link_data = self._collect_group(step, link_obs, self.link_agent_ids)
                stage_obs = np.asarray(self.envs.step_link(link_data["actions_env"]), dtype=np.float32)

                if self.use_allocator_stage:
                    self._insert_pending_allocator(stage_obs)
                    alloc_data = self._collect_group(step, stage_obs, [self.alloc_agent_id])
                    qp_obs = np.asarray(self.envs.step_allocator(alloc_data["actions_env"]), dtype=np.float32)
                else:
                    alloc_data = None
                    qp_obs = stage_obs

                self._insert_pending_qp(qp_obs)
                qp_data = self._collect_group(step, qp_obs, self.qp_agent_ids)

                next_link_obs, rewards, dones, infos = self.envs.step_qp(qp_data["actions_env"])
                next_link_obs = np.asarray(next_link_obs, dtype=np.float32)
                rewards = np.asarray(rewards, dtype=np.float32)
                dones = np.asarray(dones, dtype=bool)

                self._insert_link_transitions(link_data, next_link_obs, rewards, dones)
                if self.use_allocator_stage:
                    self._record_pending_allocator(alloc_data, rewards, dones)
                self._record_pending_qp(qp_data, rewards, dones)
                link_obs = next_link_obs

            self._flush_pending_terminal()

            self.compute()
            train_infos = self.train()
            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads

            if episode % self.save_interval == 0 or episode == episodes - 1:
                self.save()

            if episode % self.log_interval == 0:
                end = time.time()
                print(
                    "\n Scenario {} Algo {} Exp {} updates {}/{} episodes, total num timesteps {}/{}, FPS {}.\n".format(
                        self.all_args.scenario_name,
                        self.algorithm_name,
                        self.experiment_name,
                        episode,
                        episodes,
                        total_num_steps,
                        self.num_env_steps,
                        int(total_num_steps / (end - start)),
                    )
                )
                env_infos = self._log_episode_infos(infos, train_infos)
                self.log_train(train_infos, total_num_steps)
                self.log_env(env_infos, total_num_steps)

            if episode % self.eval_interval == 0 and self.use_eval:
                self.eval(total_num_steps)

    @torch.no_grad()
    def _act_group(self, obs_batch, agent_ids, rnn_states, masks):
        obs_batch = np.asarray(obs_batch, dtype=np.float32)
        if obs_batch.ndim == 2:
            obs_batch = obs_batch[:, None, :]

        actions = []
        next_rnn_states = {}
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

    @torch.no_grad()
    def eval(self, total_num_steps):
        eval_episode_rewards = []
        ep_stats = []
        idv_lists = [[] for _ in range(self.num_agents)]

        for _ in range(self.all_args.eval_episodes // self.n_eval_rollout_threads):
            link_obs = np.asarray(self.eval_envs.reset_link(), dtype=np.float32)
            eval_rnn_states = np.zeros(
                (self.n_eval_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size),
                dtype=np.float32,
            )
            eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)

            for _step in range(self.episode_length):
                link_actions, link_rnn = self._act_group(link_obs, self.link_agent_ids, eval_rnn_states, eval_masks)
                for agent_id, value in link_rnn.items():
                    eval_rnn_states[:, agent_id] = value
                stage_obs = np.asarray(self.eval_envs.step_link(link_actions), dtype=np.float32)

                if self.use_allocator_stage:
                    alloc_action, alloc_rnn = self._act_group(stage_obs, [self.alloc_agent_id], eval_rnn_states, eval_masks)
                    eval_rnn_states[:, self.alloc_agent_id] = alloc_rnn[self.alloc_agent_id]
                    qp_obs = np.asarray(self.eval_envs.step_allocator(alloc_action), dtype=np.float32)
                else:
                    qp_obs = stage_obs

                qp_actions, qp_rnn = self._act_group(qp_obs, self.qp_agent_ids, eval_rnn_states, eval_masks)
                for agent_id, value in qp_rnn.items():
                    eval_rnn_states[:, agent_id] = value

                link_obs, rewards, dones, infos = self.eval_envs.step_qp(qp_actions)
                link_obs = np.asarray(link_obs, dtype=np.float32)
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
                eval_env_infos[f"eval_agent{agent_id}/reward"] = [float(np.mean(arr))]
        eval_env_infos["eval_average_episode_rewards"] = [float(np.mean(eval_episode_rewards))]
        self.log_env(eval_env_infos, total_num_steps)
