import argparse


def _parse_fixed_alpha(raw_value):
    value = float(raw_value)
    if abs(value + 1.0) < 1e-8:
        return -1.0
    if value <= 0.0:
        raise argparse.ArgumentTypeError(
            f"--fixed_alpha must be > 0 or exactly -1, got {raw_value}."
        )
    return value


def get_config():
    """
    The configuration parser for common hyperparameters of all environment. 
    Please reach each `scripts/train/<env>_runner.py` file to find private hyperparameters
    only used in <env>.

    Prepare parameters:
        --algorithm_name <algorithm_name>
            specifiy the algorithm, including `["rmappo", "mappo", "rmappg", "mappg", "trpo"]`
        --experiment_name <str>
            an identifier to distinguish different experiment.
        --seed <int>
            set seed for numpy and torch 
        --cuda
            by default True, will use GPU to train; or else will use CPU; 
        --cuda_deterministic
            by default, make sure random seed effective. if set, bypass such function.
        --n_training_threads <int>
            number of training threads working in parallel. by default 1
        --n_rollout_threads <int>
            number of parallel envs for training rollout. by default 32
        --n_eval_rollout_threads <int>
            number of parallel envs for evaluating rollout. by default 1
        --n_render_rollout_threads <int>
            number of parallel envs for rendering, could only be set as 1 for some environments.
        --num_env_steps <int>
            number of env steps to train (default: 10e6)
        --user_name <str>
            [for wandb usage], to specify user's name for simply collecting training data.
        --use_wandb
            [for wandb usage], by default True, will log date to wandb server. or else will use tensorboard to log data.
    
    Env parameters:
        --env_name <str>
            specify the name of environment
        --use_obs_instead_of_state
            [only for some env] by default False, will use global state; or else will use concatenated local obs.
    
    Replay Buffer parameters:
        --episode_length <int>
            the max length of episode in the buffer. 
    
    Network parameters:
        --share_policy
            by default True, all agents will share the same network; set to make training agents use different policies. 
        --use_centralized_V
            by default True, use centralized training mode; or else will decentralized training mode.
        --stacked_frames <int>
            Number of input frames which should be stack together.
        --hidden_size <int>
            Dimension of hidden layers for actor/critic networks
        --layer_N <int>
            Number of layers for actor/critic networks
        --use_ReLU
            by default True, will use ReLU. or else will use Tanh.
        --use_popart
            by default True, use PopArt to normalize rewards. 
        --use_valuenorm
            by default True, use running mean and std to normalize rewards. 
        --use_feature_normalization
            by default True, apply layernorm to normalize inputs. 
        --use_orthogonal
            by default True, use Orthogonal initialization for weights and 0 initialization for biases. or else, will use xavier uniform inilialization.
        --gain
            by default 0.01, use the gain # of last action layer
        --use_naive_recurrent_policy
            by default False, use the whole trajectory to calculate hidden states.
        --use_recurrent_policy
            by default, use Recurrent Policy. If set, do not use.
        --recurrent_N <int>
            The number of recurrent layers ( default 1).
        --data_chunk_length <int>
            Time length of chunks used to train a recurrent_policy, default 10.
    
    Optimizer parameters:
        --lr <float>
            learning rate parameter,  (default: 5e-4, fixed).
        --critic_lr <float>
            learning rate of critic  (default: 5e-4, fixed)
        --opti_eps <float>
            RMSprop optimizer epsilon (default: 1e-5)
        --weight_decay <float>
            coefficience of weight decay (default: 0)
    
    PPO parameters:
        --ppo_epoch <int>
            number of ppo epochs (default: 15)
        --use_clipped_value_loss 
            by default, clip loss value. If set, do not clip loss value.
        --clip_param <float>
            ppo clip parameter (default: 0.2)
        --num_mini_batch <int>
            number of batches for ppo (default: 1)
        --entropy_coef <float>
            entropy term coefficient (default: 0.01)
        --use_max_grad_norm 
            by default, use max norm of gradients. If set, do not use.
        --max_grad_norm <float>
            max norm of gradients (default: 0.5)
        --use_gae
            by default, use generalized advantage estimation. If set, do not use gae.
        --gamma <float>
            discount factor for rewards (default: 0.99)
        --gae_lambda <float>
            gae lambda parameter (default: 0.95)
        --use_proper_time_limits
            by default, the return value does consider limits of time. If set, compute returns with considering time limits factor.
        --use_huber_loss
            by default, use huber loss. If set, do not use huber loss.
        --use_value_active_masks
            by default True, whether to mask useless data in value loss.  
        --huber_delta <float>
            coefficient of huber loss.  
    
    PPG parameters:
        --aux_epoch <int>
            number of auxiliary epochs. (default: 4)
        --clone_coef <float>
            clone term coefficient (default: 0.01)
    
    Run parameters：
        --use_linear_lr_decay
            by default, do not apply linear decay to learning rate. If set, use a linear schedule on the learning rate
    
    Save & Log parameters:
        --save_interval <int>
            time duration between contiunous twice models saving.
        --log_interval <int>
            time duration between contiunous twice log printing.
    
    Eval parameters:
        --use_eval
            by default, do not start evaluation. If set`, start evaluation alongside with training.
        --eval_interval <int>
            time duration between contiunous twice evaluation progress.
        --eval_episodes <int>
            number of episodes of a single evaluation.
    
    Render parameters:
        --save_gifs
            by default, do not save render video. If set, save video.
        --use_render
            by default, do not render the env during training. If set, start render. Note: something, the environment has internal render process which is not controlled by this hyperparam.
        --render_episodes <int>
            the number of episodes to render a given env
        --ifi <float>
            the play interval of each rendered image in saved video.
    
    Pretrained parameters:
        --model_dir <str>
            by default None. set the path to pretrained model.
    """
    parser = argparse.ArgumentParser(
        description='onpolicy', formatter_class=argparse.RawDescriptionHelpFormatter)

    # prepare parameters
    parser.add_argument("--algorithm_name", type=str,
                        default='mappo', choices=[
                            "rmappo", "mappo", "happo", "hatrpo", "mat", "mat_dec",
                            "idqn", "dqn", "iqn", "cvar_dqn", "rainbow", "rainbow_hybrid", "rmappo_td3_alloc", "lagppo", "lagppo_continuous",
                            "sac_discrete", "sac_continuous",
                        ])

    parser.add_argument("--experiment_name", type=str, default="maxmin", help="an identifier to distinguish different experiment.")
    parser.add_argument("--seed", type=int, default=1, help="Random seed for numpy/torch")
    parser.add_argument("--cuda", action='store_false', default=True, help="by default True, will use GPU to train; or else will use CPU;")
    parser.add_argument("--cuda_deterministic",
                        action='store_false', default=True, help="by default, make sure random seed effective. if set, bypass such function.")
    parser.add_argument("--n_training_threads", type=int,
                        default=1, help="Number of torch threads for training")
    parser.add_argument("--n_rollout_threads", type=int, default=48,
                        help="Number of parallel envs for training rollouts")
    parser.add_argument("--n_eval_rollout_threads", type=int, default=1,
                        help="Number of parallel envs for evaluating rollouts")
    parser.add_argument("--n_render_rollout_threads", type=int, default=1,
                        help="Number of parallel envs for rendering rollouts")
    parser.add_argument("--num_env_steps", type=int, default=10e6,
                        help='Number of environment steps to train (default: 10e6)')
    parser.add_argument("--user_name", type=str, default='marl', help="[for wandb usage], to specify user's name for simply collecting training data.")
    parser.add_argument("--wandb_name", type=str, default=None,
                        help="Optional WandB entity/name kept for compatibility with existing experiment scripts.")
    parser.add_argument("--use_wandb", action='store_false', default=True, help="[for wandb usage], by default True, will log date to wandb server. or else will use tensorboard to log data.")

    # env parameters

    parser.add_argument("--env_name", type=str, default='uavstreaming', help="specify the name of environment")
    parser.add_argument(
        "--movement_mode",
        type=str,
        choices=["sweep", "es", "ts", "mix"],
        required=True,
        help="UAV movement mode",
    )
    parser.add_argument("--use_obs_instead_of_state", action='store_true',
                        default=False, help="Whether to use global state or concatenated obs")

    # replay buffer parameters
    parser.add_argument("--episode_length", type=int,
                        default=200, help="Max length for any episode")

    # network parameters
    parser.add_argument("--share_policy", action='store_false',
                        default=True, help='Whether agent share the same policy')
    parser.add_argument("--use_centralized_V", action='store_false',
                        default=True, help="Whether to use centralized V function")
    parser.add_argument("--stacked_frames", type=int, default=1,
                        help="Dimension of hidden layers for actor/critic networks")
    parser.add_argument("--use_stacked_frames", action='store_true',
                        default=False, help="Whether to use stacked_frames")
    parser.add_argument("--hidden_size", type=int, default=64,
                        help="Dimension of hidden layers for actor/critic networks") 
    parser.add_argument("--layer_N", type=int, default=1,
                        help="Number of layers for actor/critic networks")
    parser.add_argument("--actor_layer_N", type=int, default=1,
                        help="Number of layers for actor networks")
    parser.add_argument("--critic_layer_N", type=int, default=1,
                        help="Number of layers for critic networks")
    parser.add_argument("--use_ReLU", action='store_false',
                        default=True, help="Whether to use ReLU")
    parser.add_argument("--use_popart", action='store_true', default=False, help="by default False, use PopArt to normalize rewards.")
    parser.add_argument("--use_valuenorm", action='store_false', default=True, help="by default True, use running mean and std to normalize rewards.")
    parser.add_argument("--use_feature_normalization", action='store_false',
                        default=True, help="Whether to apply layernorm to the inputs")
    parser.add_argument("--use_orthogonal", action='store_false', default=True,
                        help="Whether to use Orthogonal initialization for weights and 0 initialization for biases")
    parser.add_argument("--gain", type=float, default=0.01,
                        help="The gain # of last action layer")

    # recurrent parameters
    parser.add_argument("--use_naive_recurrent_policy", action='store_true',
                        default=False, help='Whether to use a naive recurrent policy')
    parser.add_argument("--use_recurrent_policy", action='store_false',
                        default=True, help='use a recurrent policy')
    parser.add_argument("--recurrent_N", type=int, default=1, help="The number of recurrent layers.")
    parser.add_argument("--data_chunk_length", type=int, default=10,
                        help="Time length of chunks used to train a recurrent_policy")

    # optimizer parameters
    parser.add_argument("--lr", type=float, default=1.5e-3,
                        help='learning rate (default: 5e-4)')
    parser.add_argument("--lr_end", type=float, default=3.0e-4,
                        help="minimum learning rate after decay")
    parser.add_argument("--critic_lr", type=float, default=5e-4,
                        help='critic learning rate (default: 5e-4)')
    parser.add_argument("--critic_lr_end", type=float, default=5e-5,
                        help="minimum critic learning rate after decay")
    parser.add_argument("--opti_eps", type=float, default=1e-5,
                        help='RMSprop optimizer epsilon (default: 1e-5)')
    parser.add_argument("--weight_decay", type=float, default=0)

    # trpo parameters
    parser.add_argument("--kl_threshold", type=float, 
                        default=0.01, help='the threshold of kl-divergence (default: 0.01)')
    parser.add_argument("--ls_step", type=int, 
                        default=10, help='number of line search (default: 10)')
    parser.add_argument("--accept_ratio", type=float, 
                        default=0.5, help='accept ratio of loss improve (default: 0.5)')

    # ppo parameters
    parser.add_argument("--ppo_epoch", type=int, default=15,
                        help='number of ppo epochs (default: 15)')
    parser.add_argument("--use_clipped_value_loss",
                        action='store_false', default=True, help="by default, clip loss value. If set, do not clip loss value.")
    parser.add_argument("--clip_param", type=float, default=0.2,
                        help='ppo clip parameter (default: 0.2)')
    parser.add_argument("--num_mini_batch", type=int, default=1,
                        help='number of batches for ppo (default: 1)')
    parser.add_argument("--entropy_coef", type=float, default=0.01,
                        help='entropy term coefficient (default: 0.01)')
    parser.add_argument("--entropy_coef_start", type=float, default=0.03)
    parser.add_argument("--entropy_coef_end",   type=float, default=0.005)
    parser.add_argument("--entropy_steps_end",   type=float, default=5e6)
    parser.add_argument("--use_linear_entropy_decay", action="store_true")    
    parser.add_argument("--value_loss_coef", type=float,
                        default=0.5, help='value loss coefficient (default: 0.5)')
    parser.add_argument("--use_max_grad_norm",
                        action='store_false', default=True, help="by default, use max norm of gradients. If set, do not use.")
    parser.add_argument("--max_grad_norm", type=float, default=10.0,
                        help='max norm of gradients (default: 0.5)')
    parser.add_argument("--use_gae", action='store_false',
                        default=True, help='use generalized advantage estimation')
    parser.add_argument("--gamma", type=float, default=0.99,
                        help='discount factor for rewards (default: 0.99)')
    parser.add_argument("--gae_lambda", type=float, default=0.95,
                        help='gae lambda parameter (default: 0.95)')
    parser.add_argument("--use_proper_time_limits", action='store_true',
                        default=False, help='compute returns taking into account time limits')
    parser.add_argument("--use_huber_loss", action='store_false', default=True, help="by default, use huber loss. If set, do not use huber loss.")
    parser.add_argument("--use_value_active_masks",
                        action='store_false', default=True, help="by default True, whether to mask useless data in value loss.")
    parser.add_argument("--use_policy_active_masks",
                        action='store_false', default=True, help="by default True, whether to mask useless data in policy loss.")
    parser.add_argument("--huber_delta", type=float, default=10.0, help=" coefficience of huber loss.")

    # dqn parameters
    parser.add_argument("--dqn_lr", type=float, default=1e-4,
                        help="learning rate for DQN optimizer.")
    parser.add_argument("--dqn_buffer_size", type=int, default=200000,
                        help="replay buffer capacity for DQN.")
    parser.add_argument("--dqn_batch_size", type=int, default=256,
                        help="batch size for DQN updates.")
    parser.add_argument("--dqn_learning_starts", type=int, default=10000,
                        help="number of stored transitions before starting DQN updates.")
    parser.add_argument("--dqn_train_interval", type=int, default=1,
                        help="perform DQN updates every N env steps.")
    parser.add_argument("--dqn_gradient_steps", type=int, default=1,
                        help="number of gradient updates per DQN training step.")
    parser.add_argument("--dqn_target_update_interval", type=int, default=1000,
                        help="target network sync interval (in gradient steps).")
    parser.add_argument("--dqn_eps_start", type=float, default=1.0,
                        help="initial epsilon for epsilon-greedy exploration.")
    parser.add_argument("--dqn_eps_end", type=float, default=0.05,
                        help="final epsilon for epsilon-greedy exploration.")
    parser.add_argument("--dqn_eps_decay_steps", type=int, default=2000000,
                        help="number of env steps for linear epsilon decay.")
    parser.add_argument("--num_quantiles", type=int, default=32,
                        help="number of quantile atoms for IQN/QR-style value learning.")
    parser.add_argument("--cvar_alpha", type=float, default=0.25,
                        help="CVaR tail fraction for cvar_dqn (0,1].")
    parser.add_argument("--rainbow_n_step", type=int, default=3,
                        help="n-step return horizon for rainbow.")
    parser.add_argument("--rainbow_replay_alpha", type=float, default=0.6,
                        help="priority exponent alpha for rainbow prioritized replay.")
    parser.add_argument("--rainbow_replay_beta_start", type=float, default=0.4,
                        help="initial importance-sampling beta for rainbow prioritized replay.")
    parser.add_argument("--rainbow_replay_beta_end", type=float, default=1.0,
                        help="final importance-sampling beta for rainbow prioritized replay.")
    parser.add_argument("--rainbow_replay_beta_steps", type=int, default=2000000,
                        help="linear annealing steps for rainbow prioritized replay beta.")
    parser.add_argument("--rainbow_priority_eps", type=float, default=1e-6,
                        help="small positive constant added to rainbow priorities.")
    parser.add_argument("--rainbow_noisy_std_init", type=float, default=0.5,
                        help="initial sigma for rainbow noisy linear layers.")
    parser.add_argument("--rainbow_disable_noisy", action="store_true", default=False,
                        help="disable noisy layers and fall back to epsilon-greedy exploration for rainbow.")
    parser.add_argument("--rainbow_dirichlet_lattice_order", type=int, default=3,
                        help="simplex lattice order used to discretize dirichlet allocation for rainbow.")
    parser.add_argument("--rainbow_dirichlet_prior", type=float, default=0.05,
                        help="positive prior added before normalizing rainbow dirichlet codebook actions.")
    parser.add_argument("--stall_rate_target", type=float, default=0.10,
                        help="target stall rate for lagrangian PPO style optimization.")
    parser.add_argument("--lambda_lr", type=float, default=1e-3,
                        help="learning rate for lagrangian multiplier update.")
    parser.add_argument("--lagrangian_lambda_init", type=float, default=0.0,
                        help="initial value of lagrangian multiplier for lagppo.")
    parser.add_argument("--lagrangian_lambda_max", type=float, default=100.0,
                        help="upper bound of lagrangian multiplier for lagppo.")
    parser.add_argument("--cost_critic_lr", type=float, default=-1.0,
                        help="learning rate for lagppo cost critic (-1 uses critic_lr).")
    parser.add_argument("--cost_value_loss_coef", type=float, default=0.5,
                        help="coefficient for lagppo cost critic loss.")
    parser.add_argument("--cost_gae_lambda", type=float, default=-1.0,
                        help="gae lambda for lagppo cost return (-1 uses gae_lambda).")

    # sac parameters
    parser.add_argument("--sac_actor_lr", type=float, default=3e-4,
                        help="learning rate for SAC actor optimizer.")
    parser.add_argument("--sac_critic_lr", type=float, default=3e-4,
                        help="learning rate for SAC critic optimizer.")
    parser.add_argument("--sac_alpha_lr", type=float, default=3e-4,
                        help="learning rate for SAC entropy temperature optimizer.")
    parser.add_argument("--sac_buffer_size", type=int, default=200000,
                        help="replay buffer capacity for SAC.")
    parser.add_argument("--sac_batch_size", type=int, default=256,
                        help="batch size for SAC updates.")
    parser.add_argument("--sac_learning_starts", type=int, default=10000,
                        help="number of stored transitions before starting SAC updates.")
    parser.add_argument("--sac_train_interval", type=int, default=1,
                        help="perform SAC updates every N env steps.")
    parser.add_argument("--sac_gradient_steps", type=int, default=1,
                        help="number of gradient updates per SAC training step.")
    parser.add_argument("--sac_tau", type=float, default=0.005,
                        help="soft update coefficient for SAC target critics.")
    parser.add_argument("--sac_init_alpha", type=float, default=0.2,
                        help="initial entropy temperature alpha for SAC.")
    parser.add_argument("--sac_auto_alpha", action='store_false', default=True,
                        help="by default True, automatically tune SAC alpha. If set, do not tune alpha.")
    parser.add_argument("--sac_target_entropy_scale", type=float, default=1.0,
                        help="multiplier for SAC target entropy.")
    parser.add_argument("--sac_log_std_min", type=float, default=-20.0,
                        help="minimum log standard deviation for SAC Gaussian policy.")
    parser.add_argument("--sac_log_std_max", type=float, default=2.0,
                        help="maximum log standard deviation for SAC Gaussian policy.")
    parser.add_argument("--sac_policy_update_interval", type=int, default=1,
                        help="update actor/alpha every N critic updates.")
    parser.add_argument("--td3_actor_lr", type=float, default=3e-4,
                        help="learning rate for TD3 actor optimizer.")
    parser.add_argument("--td3_critic_lr", type=float, default=3e-4,
                        help="learning rate for TD3 critic optimizers.")
    parser.add_argument("--td3_buffer_size", type=int, default=200000,
                        help="replay buffer capacity for TD3.")
    parser.add_argument("--td3_batch_size", type=int, default=256,
                        help="batch size for TD3 updates.")
    parser.add_argument("--td3_learning_starts", type=int, default=10000,
                        help="number of stored transitions before starting TD3 updates.")
    parser.add_argument("--td3_train_interval", type=int, default=1,
                        help="perform TD3 updates every N env steps.")
    parser.add_argument("--td3_gradient_steps", type=int, default=1,
                        help="number of gradient updates per TD3 training step.")
    parser.add_argument("--td3_tau", type=float, default=0.005,
                        help="soft update coefficient for TD3 target networks.")
    parser.add_argument("--td3_policy_delay", type=int, default=2,
                        help="update the TD3 actor and target networks every N critic updates.")
    parser.add_argument("--td3_exploration_noise", type=float, default=0.1,
                        help="stddev of Gaussian exploration noise added to TD3 actions during rollout.")
    parser.add_argument("--td3_target_noise", type=float, default=0.2,
                        help="stddev of Gaussian smoothing noise added to TD3 target actions.")
    parser.add_argument("--td3_target_noise_clip", type=float, default=0.5,
                        help="absolute clip applied to TD3 target action smoothing noise.")

    # run parameters
    parser.add_argument("--use_linear_lr_decay", action='store_true',
                        default=False, help='use a linear schedule on the learning rate')
    parser.add_argument("--use_cosine_lr_decay", action='store_true',
                        default=False, help='use a cosine schedule on the learning rate')
    # save parameters
    parser.add_argument("--save_interval", type=int, default=1_000_000, help="time duration between contiunous twice models saving.")

    # log parameters
    parser.add_argument("--log_interval", type=int, default=5, help="time duration between contiunous twice log printing.")

    # eval parameters
    parser.add_argument("--use_eval", action='store_true', default=False, help="by default, do not start evaluation. If set`, start evaluation alongside with training.")
    parser.add_argument("--eval_interval", type=int, default=25, help="time duration between contiunous twice evaluation progress.")
    parser.add_argument("--eval_episodes", type=int, default=32, help="number of episodes of a single evaluation.")
    parser.add_argument(
        "--eval_seed_base",
        type=int,
        default=None,
        help="Optional fixed base seed for evaluation episodes. When omitted, derive from --seed.",
    )

    # render parameters
    parser.add_argument("--save_gifs", action='store_true', default=False, help="by default, do not save render video. If set, save video.")
    parser.add_argument("--use_render", action='store_true', default=False, help="by default, do not render the env during training. If set, start render. Note: something, the environment has internal render process which is not controlled by this hyperparam.")
    parser.add_argument("--render_episodes", type=int, default=5, help="the number of episodes to render a given env")
    parser.add_argument("--ifi", type=float, default=0.1, help="the play interval of each rendered image in saved video.")

    # pretrained parameters
    parser.add_argument("--model_dir", type=str, default=None, help="by default None. set the path to pretrained model.")
    
    # add for transformer
    parser.add_argument("--encode_state", action='store_true', default=False)
    parser.add_argument("--n_block", type=int, default=1)
    parser.add_argument("--n_embd", type=int, default=64)
    parser.add_argument("--n_head", type=int, default=1)
    parser.add_argument("--dec_actor", action='store_true', default=False)
    parser.add_argument("--share_actor", action='store_true', default=False)

    # add for online multi-task
    parser.add_argument("--train_maps", type=str, nargs='+', default=None)
    parser.add_argument("--eval_maps", type=str, nargs='+', default=None)


    parser.add_argument("--eval_only", action='store_true', default=False,
        help="Evaluate pretrained model at --model_dir for --eval_episodes episodes and exit (no training).")

    # uav streaming parameters
    parser.add_argument("--carrier_frequency", type=float, default=2.0e9,
        help="the carrier frequency.")
    parser.add_argument("--resource_model", type=str, default="ofdma_share_relaxed",
        choices=["ofdma_share_relaxed"],
        help="Resource-allocation abstraction for the UAV env. "
             "'ofdma_share_relaxed' models an OFDMA-based system via continuous orthogonal "
             "resource shares over the total bandwidth, without RB-level scheduling or "
             "frequency selectivity.")
    parser.add_argument("--total_bandwidth", type=float, default=20.0e6,
        help="the total bandwidth.")
    parser.add_argument("--uav_tx_psd_mw_per_mhz", type=float, default=5.0,
        help="UAV transmit PSD in mW/MHz.")
    parser.add_argument("--min_rate_margin", type=float, default=5.0,
        help="the carrier frequency.")
    parser.add_argument("--bitrate_profile", type=str, default="scene3",
        choices=["scene3", "scene4", "scene5"],
        help="QP/bitrate lookup table profile used by the UAV video model.")
    # parser.add_argument("--hotspot_pattern_mode", type=str, default="mix",
    #     choices=["es", "ts", "mix"], help="the movement pattern of UAV.")
    parser.add_argument("--weight_space_jit", type=float, default=1.0,
        help="the weight of spacial jitter penalty.")
    parser.add_argument("--weight_temp_jit", type=float, default=1.0,
        help="the weight of temporal jitter penalty.")
    parser.add_argument("--weight_peak_drop", type=float, default=2.0,
        help="the weight of spacial jitter penalty.")
    parser.add_argument("--stall_penalty", type=float, default=10.0,
        help="the video stall penalty.")
    parser.add_argument("--area_side", type=float, default=1000.0,
        help="the side length of the SAR region.")
    parser.add_argument("--uav_speed_mps", type=float, default=5.0,
        help="UAV displacement per step.")
    parser.add_argument("--theta_H_deg", type=float, default=100.0,
        help="Horizontal FoV parameter in degrees.")
    parser.add_argument("--phi_S_deg", type=float, default=70.0,
        help="South-side vertical FoV parameter magnitude in degrees.")
    parser.add_argument("--phi_N_deg", type=float, default=10.0,
        help="North-side vertical FoV parameter in degrees.")
    parser.add_argument("--time_allocation_mode", type=str, default=None,
        choices=[
            "equal",
            "maxmin",
            "alpha_fixed",
            "alpha_fairness",
            "residual_continuous",
            "dirichlet",
        ],
        help="Time allocation policy mode for UAV env.")
    parser.add_argument("--fixed_alpha", type=_parse_fixed_alpha, default=1.0,
        help="Fixed alpha used by deterministic alpha-fair scheduling; use 1.0 for equal share or -1 for max-min.")
    parser.add_argument("--relay_mode", type=str, default=None,
        choices=["on", "off"],
        help="Whether relay is enabled in UAV env.")
    parser.add_argument("--tile_split_mode", type=str, default=None,
        choices=["split", "no_split"],
        help="Tile encoding mode in UAV env.")
    parser.add_argument("--link_selection_mode", type=str, default="greedy_best",
        choices=["greedy_best", "rl_topk", "rl_top2", "rl_all", "rl_all_crossattn", "rl_all_temporal", "rl_all_featureattn", "rl_all_global"],
        help="Link selection policy mode for UAV env. rl_topk uses a configurable candidate count via --link_candidate_count; rl_top2 is kept as a legacy alias; rl_all scores every direct/relay link with a shared link scorer; rl_all_crossattn augments rl_all with cross-attention over other link options; rl_all_temporal augments rl_all with temporal attention over recent link observations; rl_all_featureattn replaces the per-link MLP scorer with feature-token self-attention; rl_all_global exposes all UAV/all-link tokens plus a target-UAV query to each link agent.")
    parser.add_argument("--link_candidate_count", type=int, default=2,
        help="Number of relay candidates exposed to the hierarchical link-selection policy.")
    parser.add_argument("--use_mappo_for_link_selection", action="store_true", default=False,
        help="Enable a centralized critic only for the hierarchical link-selection stage while keeping allocator/QP critics decentralized.")
    parser.add_argument("--link_attention_heads", type=int, default=4,
        help="Number of attention heads used by rl_all_crossattn link scorer.")
    parser.add_argument("--link_attention_layers", type=int, default=1,
        help="Number of cross-attention refinement layers used by rl_all_crossattn.")
    parser.add_argument("--link_attention_ffn_mult", type=int, default=2,
        help="Expansion multiplier for the rl_all_crossattn feed-forward block width.")
    parser.add_argument("--link_attention_dropout", type=float, default=0.0,
        help="Dropout applied inside the rl_all_crossattn cross-attention scorer.")
    parser.add_argument("--link_temporal_history_len", type=int, default=2,
        help="Number of recent link observations exposed to rl_all_temporal.")
    parser.add_argument("--link_temporal_heads", type=int, default=1,
        help="Number of attention heads used by rl_all_temporal link scorer.")
    parser.add_argument("--link_temporal_layers", type=int, default=1,
        help="Number of temporal self-attention blocks used by rl_all_temporal.")
    parser.add_argument("--link_temporal_ffn_mult", type=int, default=1,
        help="Expansion multiplier for the rl_all_temporal feed-forward block width.")
    parser.add_argument("--link_temporal_dropout", type=float, default=0.0,
        help="Dropout applied inside the rl_all_temporal temporal attention scorer.")
    parser.add_argument("--link_feature_heads", type=int, default=1,
        help="Number of attention heads used by rl_all_featureattn within each link's feature-token sequence.")
    parser.add_argument("--link_feature_layers", type=int, default=1,
        help="Number of self-attention blocks used by rl_all_featureattn within each link.")
    parser.add_argument("--link_feature_ffn_mult", type=int, default=1,
        help="Expansion multiplier for the rl_all_featureattn feed-forward block width.")
    parser.add_argument("--link_feature_dropout", type=float, default=0.0,
        help="Dropout applied inside the rl_all_featureattn feature-token scorer.")
    parser.add_argument("--link_global_heads", type=int, default=4,
        help="Number of attention heads used by rl_all_global over global UAV-link tokens.")
    parser.add_argument("--link_global_layers", type=int, default=1,
        help="Number of self-attention blocks used by rl_all_global.")
    parser.add_argument("--link_global_ffn_mult", type=int, default=2,
        help="Expansion multiplier for the rl_all_global feed-forward block width.")
    parser.add_argument("--link_global_dropout", type=float, default=0.0,
        help="Dropout applied inside the rl_all_global scorer.")
    parser.add_argument("--allocator_actor_arch", type=str, default="mlp",
        choices=["mlp", "transformer"],
        help="Actor architecture for the hierarchical allocator stage. mlp keeps the existing MLP actor; transformer uses UAV-token self-attention for Dirichlet allocation.")
    parser.add_argument("--allocator_transformer_heads", type=int, default=1,
        help="Number of attention heads used by the transformer allocator actor.")
    parser.add_argument("--allocator_transformer_layers", type=int, default=1,
        help="Number of self-attention blocks used by the transformer allocator actor.")
    parser.add_argument("--allocator_transformer_ffn_mult", type=int, default=1,
        help="Expansion multiplier for the transformer allocator feed-forward block width.")
    parser.add_argument("--allocator_transformer_dropout", type=float, default=0.0,
        help="Dropout applied inside the transformer allocator actor.")
    parser.add_argument("--use_statistical_reliability_obs", action="store_true", default=False,
        help="Expose observable channel reliability features such as measured LoS flags and predicted NLoS probabilities in hierarchical link/QP observations.")
    parser.add_argument("--disable_reliability_std_obs", action="store_true", default=False,
        help="Deprecated compatibility flag; throughput/capacity standard deviation reliability features are always omitted.")
    parser.add_argument("--alpha_min", type=float, default=1.0,
        help="Lower bound of alpha-fairness parameter selected by the allocator agent.")
    parser.add_argument("--alpha_bins", type=int, default=21,
        help="Number of discrete bins for allocator alpha action.")
    parser.add_argument("--alpha_max", type=float, default=10.0,
        help="Upper bound of alpha-fairness parameter selected by the allocator agent.")
    parser.add_argument("--residual_mix", type=float, default=0.35,
        help="Mixture weight between equal share and the residual allocator policy share.")
    parser.add_argument("--allocator_softmax_temp", type=float, default=1.0,
        help="Softmax temperature used when converting residual allocator logits into shares.")
    
    
    return parser
