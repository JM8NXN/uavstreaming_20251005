import time
import numpy as np
import torch
from onpolicy.runner.shared.base_runner import Runner
import wandb
import imageio
from inspect import signature
from pathlib import Path

def _t2n(x):
    return x.detach().cpu().numpy()

class UAVRunner(Runner):
    """Runner class to perform training, evaluation. and data collection for the UAVs. See parent class for details."""
    def __init__(self, config):
        super(UAVRunner, self).__init__(config)

        self.entropy_start = self.all_args.entropy_coef_start \
                             if hasattr(self.all_args, "entropy_coef_start") else self.trainer.entropy_coef
        self.entropy_end   = self.all_args.entropy_coef_end \
                             if hasattr(self.all_args, "entropy_coef_end")   else self.trainer.entropy_coef
        self.entropy_steps_end = getattr(self.all_args, "entropy_steps_end", None)
        self.use_entropy_decay = getattr(self.all_args, "use_linear_entropy_decay", False)

        if self.entropy_steps_end > self.num_env_steps:
            raise ValueError("entropy_steps_end should be smaller than num_env_steps")

    def run(self):
        self.warmup()   

        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads

        for episode in range(episodes):
            if self.use_linear_lr_decay or self.use_cosine_lr_decay:
                self.trainer.policy.lr_decay(episode, episodes)

            if self.use_entropy_decay:
                # frac = episode / float(episodes)            # 0→1
                # new_coef = self.entropy_start + frac * (self.entropy_end - self.entropy_start)
                total_num_steps = episode * self.episode_length * self.n_rollout_threads
                # half_steps = 0.5 * self.num_env_steps
                frac = (self.entropy_end - self.entropy_start) / self.entropy_steps_end
                steps_elapsed = min(total_num_steps, self.entropy_steps_end)
                new_coef = self.entropy_start + frac * steps_elapsed
                self.trainer.entropy_coef = new_coef
                if self.use_wandb:
                    wandb.log({"entropy_coef": new_coef},
                              step=episode * self.episode_length * self.n_rollout_threads)

            for step in range(self.episode_length):
                # Sample actions
                values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env, cost_values = self.collect(step)
                    
                # Obser reward and next obs
                obs, rewards, dones, infos = self.envs.step(actions_env)

                data = obs, rewards, dones, infos, values, actions, action_log_probs, rnn_states, rnn_states_critic, cost_values

                # insert data into buffer
                self.insert(data)

            # compute return and update network
            self.compute()
            train_infos = self.train()
            
            # post process
            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads
            
            # save model
            if (episode % self.save_interval == 0 or episode == episodes - 1):
                self.save()

            # log information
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

                # if self.env_name == "UAV":
                env_infos = {}
                # ---- スレッドごとに episode_done をチェック ----
                ep_stats  = []            # ここに episode 終了時の dict を溜める
                idv_lists = [[] for _ in range(self.num_agents)]

                for info in infos:        # infos = list(n_threads)
                    if info["episode_done"]:
                        ep_stats.append(info["stats"])
                    # 個別報酬は毎ステップ収集で OK
                    for agent_id in range(self.num_agents):
                        idv_lists[agent_id].append(info["individual_reward"][agent_id])

                # ---- 統計値を平均して env_infos に ----
                if ep_stats:                                  # 少なくとも1スレッド終わっていれば
                    mean_stats = {k: np.mean([d[k] for d in ep_stats]) for k in ep_stats[0]}
                    for k, v in mean_stats.items():
                        env_infos[f"stats/{k}"] = [float(v)]  # リストで包む

                # ---- 個別報酬も平均 ----
                for agent_id, lst in enumerate(idv_lists):
                    if lst:
                        env_infos[f"agent{agent_id}/reward"] = [float(np.mean(lst))]

                train_infos["average_episode_rewards"] = np.mean(self.buffer.rewards) * self.episode_length
                print("average episode rewards is {}".format(train_infos["average_episode_rewards"]))
                self.log_train(train_infos, total_num_steps)
                self.log_env(env_infos, total_num_steps)

            # eval
            if episode % self.eval_interval == 0 and self.use_eval:
                self.eval(total_num_steps)

    def warmup(self):
        # reset env
        raw_obs = self.envs.reset()

        obs = np.stack([np.stack(o, axis=0) for o in raw_obs], axis=0).astype(np.float32)

        # replay buffer
        if self.use_centralized_V:
            share_obs = obs.reshape(self.n_rollout_threads, -1)
            share_obs = np.expand_dims(share_obs, 1).repeat(self.num_agents, axis=1)
        else:
            share_obs = obs

        self.buffer.share_obs[0] = share_obs.copy()
        self.buffer.obs[0] = obs.copy()

    @torch.no_grad()
    def collect(self, step):
        self.trainer.prep_rollout()
        value, action, action_log_prob, rnn_states, rnn_states_critic \
            = self.trainer.policy.get_actions(np.concatenate(self.buffer.share_obs[step]),
                            np.concatenate(self.buffer.obs[step]),
                            np.concatenate(self.buffer.rnn_states[step]),
                            np.concatenate(self.buffer.rnn_states_critic[step]),
                            np.concatenate(self.buffer.masks[step]))
        # [self.envs, agents, dim]
        values = np.array(np.split(_t2n(value), self.n_rollout_threads))
        actions = np.array(np.split(_t2n(action), self.n_rollout_threads))
        action_log_probs = np.array(np.split(_t2n(action_log_prob), self.n_rollout_threads))
        rnn_states = np.array(np.split(_t2n(rnn_states), self.n_rollout_threads))
        rnn_states_critic = np.array(np.split(_t2n(rnn_states_critic), self.n_rollout_threads))
        if self.algorithm_name in ("lagppo", "lagppo_continuous"):
            cost_value = self.trainer.get_cost_values(
                np.concatenate(self.buffer.share_obs[step]),
                np.concatenate(self.buffer.rnn_states_critic[step]),
                np.concatenate(self.buffer.masks[step]),
            )
            cost_values = np.array(np.split(_t2n(cost_value), self.n_rollout_threads))
        else:
            cost_values = None
        # rearrange action
        if self.envs.action_space[0].__class__.__name__ == 'MultiDiscrete':
            actions_env = actions
        elif self.envs.action_space[0].__class__.__name__ == 'Discrete':
            actions_env = np.squeeze(np.eye(self.envs.action_space[0].n)[actions], 2)
        elif self.envs.action_space[0].__class__.__name__ == 'Box':
            actions_env = np.clip(actions,  self.envs.action_space[0].low,  self.envs.action_space[0].high).astype(np.float32, copy=False)
        else:
            raise NotImplementedError

        return values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env, cost_values

    @staticmethod
    def _extract_cost_from_info(info):
        if isinstance(info, dict):
            if "stall_rate_qp" in info:
                return float(info["stall_rate_qp"])
            stall_flags = info.get("stall_flags_qp", None)
            if stall_flags is not None:
                sf = np.asarray(stall_flags, dtype=np.float32).reshape(-1)
                if sf.size > 0:
                    return float(np.mean(sf))
        return 0.0

    def insert(self, data):
        raw_obs, rewards, dones, infos, values, actions, action_log_probs, rnn_states, rnn_states_critic, cost_values = data
        obs = np.stack([np.stack(o, axis=0) for o in raw_obs], axis=0).astype(np.float32)

        rnn_states[dones == True] = np.zeros(((dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)
        rnn_states_critic[dones == True] = np.zeros(((dones == True).sum(), *self.buffer.rnn_states_critic.shape[3:]), dtype=np.float32)
        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)

        if self.use_centralized_V:
            share_obs = obs.reshape(self.n_rollout_threads, -1)
            share_obs = np.expand_dims(share_obs, 1).repeat(self.num_agents, axis=1)
        else:
            share_obs = obs

        costs = np.zeros((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        for t_idx, info in enumerate(infos):
            costs[t_idx, :, 0] = self._extract_cost_from_info(info)

        if cost_values is None:
            cost_values = np.zeros_like(values, dtype=np.float32)

        self.buffer.insert(
            share_obs,
            obs,
            rnn_states,
            rnn_states_critic,
            actions,
            action_log_probs,
            values,
            rewards,
            masks,
            costs=costs,
            cost_value_preds=cost_values,
        )

    @torch.no_grad()
    def eval(self, total_num_steps):
        """Evaluation whose集計粒度＝Trainingと同一"""

        # ① 初期化 ----------------------------------------------------------
        eval_episode_rewards = []
        ep_stats  = []
        idv_lists = [[] for _ in range(self.num_agents)]

        for _ in range(self.all_args.eval_episodes // self.n_eval_rollout_threads):
            raw_obs = self.eval_envs.reset()
            eval_obs = np.stack([np.stack(o, axis=0) for o in raw_obs], axis=0).astype(np.float32)

            eval_rnn_states = np.zeros_like(self.buffer.rnn_states[0][:self.n_eval_rollout_threads])
            eval_masks      = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)

            # ② 1 エピソード分のロールアウト ------------------------------------
            for _ in range(self.episode_length):

                # --- 集中 or 分散観測の切替（既存ロジック） ---
                cent_obs = eval_obs.reshape(self.n_eval_rollout_threads, -1)
                cent_obs = np.expand_dims(cent_obs, 1).repeat(self.num_agents, axis=1) \
                        if self.use_centralized_V else eval_obs

                # --- 行動選択 ---
                self.trainer.prep_rollout()
                eval_action, eval_rnn_states = self.trainer.policy.act(
                    obs=np.concatenate(eval_obs),
                    rnn_states_actor=np.concatenate(eval_rnn_states),
                    masks=np.concatenate(eval_masks),
                    deterministic=True
                )
                eval_actions = np.array(np.split(_t2n(eval_action), self.n_eval_rollout_threads))
                eval_rnn_states = np.array(np.split(_t2n(eval_rnn_states), self.n_eval_rollout_threads))

                # --- env へステップ ---
                if self.eval_envs.action_space[0].__class__.__name__ == 'MultiDiscrete':
                    eval_actions_env = eval_actions
                elif self.eval_envs.action_space[0].__class__.__name__ == 'Discrete':
                    eval_actions_env = np.squeeze(
                        np.eye(self.eval_envs.action_space[0].n)[eval_actions], 2)
                elif self.envs.action_space[0].__class__.__name__ == 'Box':
                    eval_actions_env = np.clip(
                        eval_actions, self.envs.action_space[0].low, self.envs.action_space[0].high
                        ).astype(np.float32, copy=False)
                else:
                    raise NotImplementedError

                eval_obs, eval_rewards, eval_dones, eval_infos = self.eval_envs.step(eval_actions_env)

                # --- ロギング用に蓄積 ---
                eval_episode_rewards.append(eval_rewards)           # shape: (n_eval_threads, n_agents)

                for info in eval_infos:
                    if info.get("episode_done", False):
                        ep_stats.append(info["stats"])
                    for agent_id in range(self.num_agents):
                        idv_lists[agent_id].append(info["individual_reward"][agent_id])

                # --- マスク更新 ---
                eval_rnn_states[eval_dones == True] = 0
                eval_masks.fill(1.0)
                eval_masks[eval_dones == True] = 0

        # ③ Training と同じ定義でスカラー化 ---------------------------------
        step_avg_reward = np.mean(eval_episode_rewards)                 # 全 step/thread/agent 平均
        eval_avg_ep_reward = float(step_avg_reward * self.episode_length)

        # ④ W&B へ渡す dict 構築 -------------------------------------------
        eval_env_infos = {
            "eval_average_episode_rewards": [eval_avg_ep_reward]        # スカラーをリスト包み
        }

        if ep_stats:
            mean_stats = {k: float(np.mean([d[k] for d in ep_stats])) for k in ep_stats[0]}
            for k, v in mean_stats.items():
                eval_env_infos[f"eval_stats/{k}"] = [v]

        for agent_id, lst in enumerate(idv_lists):
            if lst:
                eval_env_infos[f"eval_agent{agent_id}/reward"] = [float(np.mean(lst))]

        # ⑤ ログとコンソール出力 -------------------------------------------
        print(f"eval average episode rewards is {eval_avg_ep_reward}")
        self.log_env(eval_env_infos, total_num_steps)

    @torch.no_grad()
    def render(self):
        """Visualize the env."""
        envs = self.envs
        
        all_frames = []
        for episode in range(self.all_args.render_episodes):
            obs = envs.reset()
            if self.all_args.save_gifs:
                image = envs.render('rgb_array')[0]
                all_frames.append(image)
            else:
                envs.render()

            rnn_states = np.zeros((self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
            masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
            
            episode_rewards = []
            
            for step in range(self.episode_length):
                calc_start = time.time()

                self.trainer.prep_rollout()
                action, rnn_states = self.trainer.policy.act(np.concatenate(obs),
                                                    np.concatenate(rnn_states),
                                                    np.concatenate(masks),
                                                    deterministic=True)
                actions = np.array(np.split(_t2n(action), self.n_rollout_threads))
                rnn_states = np.array(np.split(_t2n(rnn_states), self.n_rollout_threads))

                if envs.action_space[0].__class__.__name__ == 'MultiDiscrete':
                    actions_env = actions
                elif envs.action_space[0].__class__.__name__ == 'Discrete':
                    actions_env = np.squeeze(np.eye(envs.action_space[0].n)[actions], 2)
                elif self.envs.action_space[0].__class__.__name__ == 'Box':
                    actions_env = np.clip(
                        actions, envs.action_space[0].low, envs.action_space[0].high
                        ).astype(np.float32, copy=False)
                else:
                    raise NotImplementedError

                # Obser reward and next obs
                obs, rewards, dones, infos = envs.step(actions_env)
                episode_rewards.append(rewards)

                rnn_states[dones == True] = np.zeros(((dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)
                masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
                masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)

                if self.all_args.save_gifs:
                    image = envs.render('rgb_array')[0]
                    all_frames.append(image)
                    calc_end = time.time()
                    elapsed = calc_end - calc_start
                    if elapsed < self.all_args.ifi:
                        time.sleep(self.all_args.ifi - elapsed)
                else:
                    envs.render('human')

            print("average episode rewards is: " + str(np.mean(np.sum(np.array(episode_rewards), axis=0))))

        if self.all_args.save_gifs:
            # gif_dir は Path オブジェクトにしておくと便利
            gif_dir = Path(self.gif_dir)
            gif_dir.mkdir(parents=True, exist_ok=True)  # 念のためディレクトリを作成
            
            # ベース名と拡張子
            base_name = "render"
            ext = ".gif"
            # 最初は render.gif を狙う
            gif_path = gif_dir / f"{base_name}{ext}"
            
            # もし既にあるなら枝番を振る
            if gif_path.exists():
                i = 2
                while True:
                    candidate = gif_dir / f"{base_name}_{i}{ext}"
                    if not candidate.exists():
                        gif_path = candidate
                        break
                    i += 1
            
            # 実際に保存
            imageio.mimsave(str(gif_path), all_frames, duration=self.all_args.ifi)
            print(f"Saved GIF to {gif_path}")
