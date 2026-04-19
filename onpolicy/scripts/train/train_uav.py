#!/usr/bin/env python
# import multiprocessing as mp
# mp.set_start_method('spawn', force=True) 
import sys
import os
import socket
from datetime import datetime
import numpy as np
from pathlib import Path
import torch

try:
    import setproctitle
except Exception:
    class _SetProcTitleFallback:
        @staticmethod
        def setproctitle(_title):
            return None

    setproctitle = _SetProcTitleFallback()

try:
    import wandb
except Exception:
    wandb = None

# 直接スクリプト実行時の import 解決のため
for candidate in Path(__file__).resolve().parents:
    package_init = candidate / "onpolicy" / "__init__.py"
    if package_init.exists():
        candidate_str = str(candidate)
        if candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)
        break

from onpolicy.config import get_config
from onpolicy.envs.uav.env_eq_div import UAVStreamEqualDivisionEnv
from onpolicy.envs.uav.env_eq_div_seq import UAVStreamEqualDivisionSeqEnv
from onpolicy.envs.uav.env_eq_div_seq_cont import UAVStreamEqualDivisionSeqContEnv
from onpolicy.envs.uav.env_link_hier import (
    UAVStreamLinkHierEnv,
    UAVStreamLinkHierSingleQPEnv,
)
from onpolicy.envs.uav.env_continuous_variants import (
    UAVStreamEqualDivisionContEnv,
)
from onpolicy.envs.env_wrappers import SubprocVecEnv, DummyVecEnv

"""Train script for UAVs."""

LAGPPO_ALGOS = ("lagppo", "lagppo_continuous")
SEQ_SUPPORTED_ALGOS = (
    "rmappo",
    "lagppo",
    "lagppo_continuous",
    "idqn",
    "dqn",
    "sac_discrete",
)
HIER_ALLOCATOR_MODES = ("residual_continuous", "dirichlet")
HIER_LINK_SELECTION_MODES = ("rl_topk", "rl_top2", "rl_all", "rl_all_crossattn", "rl_all_temporal", "rl_all_featureattn", "rl_all_global")


def _is_seq_mode(all_args):
    return all_args.time_allocation_mode == "alpha_fairness"


def _is_hier_link_mode(all_args):
    return all_args.link_selection_mode in HIER_LINK_SELECTION_MODES


def _uses_hierarchical_allocator_env(all_args):
    return all_args.time_allocation_mode in HIER_ALLOCATOR_MODES


def _uses_hierarchical_runner(all_args):
    return _is_hier_link_mode(all_args) or _uses_hierarchical_allocator_env(all_args)


def _is_residual_allocator_mode(all_args):
    return all_args.time_allocation_mode in HIER_ALLOCATOR_MODES


def _is_continuous_action_algorithm(all_args):
    return all_args.algorithm_name in ("sac_continuous", "lagppo_continuous")


def resolve_env_class(all_args):
    if _uses_hierarchical_runner(all_args):
        if all_args.tile_split_mode == "no_split":
            return UAVStreamLinkHierSingleQPEnv
        return UAVStreamLinkHierEnv

    if _is_seq_mode(all_args):
        if _is_continuous_action_algorithm(all_args):
            return UAVStreamEqualDivisionSeqContEnv
        return UAVStreamEqualDivisionSeqEnv

    if _is_continuous_action_algorithm(all_args):
        return UAVStreamEqualDivisionContEnv
    return UAVStreamEqualDivisionEnv


def make_train_env(all_args, env_cls):
    def get_env_fn(rank):
        def init_env():
            env = env_cls(all_args)
            env.seed(all_args.seed + rank * 1000)
            return env
        return init_env
    if all_args.n_rollout_threads == 1:
        return DummyVecEnv([get_env_fn(0)])
    else:
        return SubprocVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)])


def make_eval_env(all_args, env_cls):
    eval_seed_base = (
        int(all_args.eval_seed_base)
        if getattr(all_args, "eval_seed_base", None) is not None
        else int(all_args.seed * 50000)
    )

    def get_env_fn(rank):
        def init_env():
            env = env_cls(all_args)
            env.seed(eval_seed_base + rank * 10000)
            return env
        return init_env
    # if all_args.n_rollout_threads == 1:
    if all_args.n_eval_rollout_threads == 1:
        return DummyVecEnv([get_env_fn(0)])
    else:
        # return SubprocVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)])
        return SubprocVecEnv([get_env_fn(i) for i in range(all_args.n_eval_rollout_threads)])


def parse_args(args, parser):
    parser.add_argument('--scenario_name', type=str,
                        default='default', help="Deprecated compatibility argument for older UAV commands.")
    parser.add_argument('--num_agents', type=int,
                        default=5, help="number of players")

    all_args = parser.parse_args(args)

    return all_args


def main(args):
    parser = get_config()
    all_args = parse_args(args, parser)
    is_value_based = all_args.algorithm_name in ("idqn", "dqn", "iqn", "cvar_dqn")
    is_rainbow = all_args.algorithm_name == "rainbow"
    is_rainbow_hybrid = all_args.algorithm_name == "rainbow_hybrid"
    is_rmappo_td3_alloc = all_args.algorithm_name == "rmappo_td3_alloc"
    is_sac_discrete = all_args.algorithm_name == "sac_discrete"
    is_sac_continuous = all_args.algorithm_name == "sac_continuous"
    is_sac = is_sac_discrete or is_sac_continuous
    is_lagppo_discrete = all_args.algorithm_name == "lagppo"
    is_lagppo_continuous = all_args.algorithm_name == "lagppo_continuous"
    is_hier_link_mode = _is_hier_link_mode(all_args)
    uses_hier_runner = _uses_hierarchical_runner(all_args)
    is_residual_allocator_mode = _is_residual_allocator_mode(all_args)

    required_mode_args = ("time_allocation_mode", "relay_mode", "tile_split_mode")
    missing_mode_args = [k for k in required_mode_args if getattr(all_args, k) is None]
    if missing_mode_args:
        raise ValueError(
            "Missing required UAV mode arguments: "
            + ", ".join(f"--{name}" for name in missing_mode_args)
        )

    is_seq_mode = _is_seq_mode(all_args)
    env_cls = resolve_env_class(all_args)

    if all_args.use_mappo_for_link_selection and not is_hier_link_mode:
        raise ValueError(
            "--use_mappo_for_link_selection is supported only with "
            "--link_selection_mode rl_topk, rl_top2, rl_all, rl_all_crossattn, rl_all_temporal, rl_all_featureattn, or rl_all_global."
        )

    if uses_hier_runner:
        if int(all_args.link_candidate_count) < 1:
            raise ValueError("--link_candidate_count must be >= 1 when hierarchical UAV link candidates are enabled.")
        if all_args.algorithm_name not in ("rmappo", "rainbow", "rainbow_hybrid", "rmappo_td3_alloc"):
            raise ValueError(
                "Hierarchical UAV link/allocator training currently supports only --algorithm_name rmappo, rainbow, rainbow_hybrid, or rmappo_td3_alloc."
            )
        if _is_continuous_action_algorithm(all_args) or is_sac or is_value_based:
            raise ValueError("Hierarchical UAV link/allocator training currently supports only rmappo/rainbow variants.")
        if is_rmappo_td3_alloc:
            if not is_hier_link_mode:
                raise ValueError("rmappo_td3_alloc requires a hierarchical link-selection mode such as rl_all.")
            if all_args.time_allocation_mode != "dirichlet":
                raise ValueError("rmappo_td3_alloc currently supports only --time_allocation_mode dirichlet.")
        all_args.use_centralized_V = False
        if is_rainbow:
            all_args.use_recurrent_policy = False
            all_args.use_naive_recurrent_policy = False
            link_stage_name = "Rainbow"
        elif is_rainbow_hybrid:
            all_args.use_recurrent_policy = True
            all_args.use_naive_recurrent_policy = False
            link_stage_name = "Rainbow+PPO"
        elif is_rmappo_td3_alloc:
            all_args.use_recurrent_policy = True
            all_args.use_naive_recurrent_policy = False
            link_stage_name = "MAPPO+TD3" if all_args.use_mappo_for_link_selection else "IPPO+TD3"
        elif is_hier_link_mode:
            link_stage_name = "MAPPO" if all_args.use_mappo_for_link_selection else "IPPO"
        else:
            link_stage_name = "greedy"
        print(f"[hier_link] link stage: {link_stage_name}, allocator/QP: independent critic.")

    if all_args.algorithm_name == "rmappo":
        print("u are choosing to use rmappo, we set use_recurrent_policy to be True")
        all_args.use_recurrent_policy = True
        all_args.use_naive_recurrent_policy = False
    elif is_rmappo_td3_alloc:
        print("u are choosing rmappo_td3_alloc, using recurrent PPO for link/QP and TD3 for allocator.")
        all_args.use_recurrent_policy = True
        all_args.use_naive_recurrent_policy = False
        all_args.use_centralized_V = False
    elif all_args.algorithm_name == "mappo":
        print("u are choosing to use mappo, we set use_recurrent_policy & use_naive_recurrent_policy to be False")
        all_args.use_recurrent_policy = False 
        all_args.use_naive_recurrent_policy = False
    elif all_args.algorithm_name == "ippo":
        print("u are choosing to use ippo, we set use_centralized_V to be False")
        all_args.use_centralized_V = False
    elif all_args.algorithm_name in ["mat", "mat_dec"]:
        print(f"u are choosing {all_args.algorithm_name}, we disable RNN flags")
        all_args.use_recurrent_policy = False
        all_args.use_naive_recurrent_policy = False
        if all_args.algorithm_name == "mat_dec":
            all_args.use_centralized_V = False
    elif all_args.algorithm_name in ("happo", "hatrpo"):
        print(f"u are choosing {all_args.algorithm_name}, using separated policy training.")
        if all_args.share_policy:
            raise ValueError(
                f"{all_args.algorithm_name} requires separated policies in this codebase. "
                "Please specify --share_policy to disable shared policy."
            )
    elif all_args.algorithm_name in LAGPPO_ALGOS:
        print(f"u are choosing {all_args.algorithm_name}, we set use_recurrent_policy to be True")
        all_args.use_recurrent_policy = True
        all_args.use_naive_recurrent_policy = False
    elif is_sac:
        print(f"u are choosing {all_args.algorithm_name}, using independent SAC.")
        all_args.use_recurrent_policy = False
        all_args.use_naive_recurrent_policy = False
        all_args.use_centralized_V = False
        print(
            f"[warn] SAC ignores --share_policy (received {all_args.share_policy}). "
            "Using fixed QP-shared policy (and allocator-separated policy for seq)."
        )
    elif is_value_based:
        print(f"u are choosing {all_args.algorithm_name}, using independent DQN.")
        all_args.use_recurrent_policy = False
        all_args.use_naive_recurrent_policy = False
        all_args.use_centralized_V = False
        if all_args.algorithm_name == "cvar_dqn":
            if not (0.0 < float(all_args.cvar_alpha) <= 1.0):
                raise ValueError("--cvar_alpha must be in (0, 1] for cvar_dqn.")
        print(
            f"[warn] DQN ignores --share_policy (received {all_args.share_policy}). "
            "Using fixed QP-shared policy (and allocator-separated policy for seq)."
        )
    elif is_rainbow:
        print("u are choosing rainbow, using independent noisy quantile Q-learning.")
        all_args.use_recurrent_policy = False
        all_args.use_naive_recurrent_policy = False
        all_args.use_centralized_V = False
        print(
            f"[warn] Rainbow ignores --share_policy (received {all_args.share_policy}). "
            "Using shared stage-wise value networks."
        )
    elif is_rainbow_hybrid:
        print("u are choosing rainbow_hybrid, using Rainbow for link/QP and PPO for allocator.")
        all_args.use_recurrent_policy = True
        all_args.use_naive_recurrent_policy = False
        all_args.use_centralized_V = False
    else:
        raise NotImplementedError

    if is_seq_mode:
        if all_args.algorithm_name not in SEQ_SUPPORTED_ALGOS:
            supported = ", ".join(SEQ_SUPPORTED_ALGOS)
            raise ValueError(
                f"--time_allocation_mode alpha_fairness supports only: {supported}."
            )
        if is_sac_continuous:
            raise ValueError(
                "--algorithm_name sac_continuous is not supported with --time_allocation_mode alpha_fairness."
            )
        if all_args.algorithm_name in ("rmappo", "lagppo", "lagppo_continuous"):
            if all_args.use_centralized_V:
                raise ValueError(
                    "alpha_fairness sequential mode requires --use_centralized_V=False (non-CTDE)."
                )
            if all_args.share_policy:
                print(
                    "[alpha_fairness] share_policy=True: QP agents share Actor/Critic "
                    "(and Cost Critic for lagppo), allocator policy remains separated."
                )
            else:
                print(
                    "[alpha_fairness] share_policy=False: allocator and all QP agents "
                    "use separated policies."
                )

    # cuda
    if all_args.cuda and torch.cuda.is_available():
        print("choose to use gpu...")
        device = torch.device("cuda:0")
        torch.set_num_threads(all_args.n_training_threads)
        if all_args.cuda_deterministic:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    else:
        print("choose to use cpu...")
        device = torch.device("cpu")
        torch.set_num_threads(all_args.n_training_threads)


    penalty_tag = (
        f"wstj{str(all_args.weight_temp_jit).replace('.', 'p')}-"
        # f"wpd{str(all_args.weight_peak_drop).replace('.', 'p')}-"
        f"wsj{str(all_args.weight_space_jit).replace('.', 'p')}-"
        f"stall{str(all_args.stall_penalty).replace('.', 'p')}"
    )
    job_type = "evaluation" if all_args.eval_only else "training"

    # run dir
    run_dir = Path(os.path.split(os.path.dirname(os.path.abspath(__file__)))[0] + "/results") \
            / all_args.env_name / all_args.algorithm_name \
            / all_args.movement_mode / f"agents-{all_args.num_agents}" / penalty_tag \
            / all_args.experiment_name / job_type
    if not run_dir.exists():
        os.makedirs(str(run_dir))

    # wandb
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = (
        f"{all_args.env_name}_"
        f"{all_args.algorithm_name}_"
        f"{all_args.movement_mode}_"
        f"{all_args.num_agents}agents_"
        f"{penalty_tag}_"
        f"{all_args.experiment_name}_"
        f"{job_type}_"
        f"seed{all_args.seed}_"
        f"{now}"
    )
    if all_args.use_wandb:
        if wandb is None:
            raise ImportError("wandb is required when --use_wandb is enabled.")
        project_name = all_args.env_name if job_type == "training" else f"{all_args.env_name}_eval"
        run = wandb.init(config=all_args,
                         project=project_name,
                         entity=all_args.user_name,
                         notes=socket.gethostname(),
                         name=run_name,
                         group=(
                            f"{all_args.env_name}_"
                            f"{all_args.algorithm_name}_"
                            f"{all_args.movement_mode}_"
                            f"{all_args.num_agents}agents_"
                            f"{penalty_tag}_"
                            f"{all_args.experiment_name}_"
                            f"{job_type}"
                         ),
                         dir=str(run_dir),
                         job_type=job_type,
                         settings=wandb.Settings(console="off"),
                         reinit=True)
                         
    else:
        if not run_dir.exists():
            curr_run = 'run1'
        else:
            exst_run_nums = [int(str(folder.name).split('run')[1]) for folder in run_dir.iterdir() if str(folder.name).startswith('run')]
            if len(exst_run_nums) == 0:
                curr_run = 'run1'
            else:
                curr_run = 'run%i' % (max(exst_run_nums) + 1)
        run_dir = run_dir / curr_run
        if not run_dir.exists():
            os.makedirs(str(run_dir))

    setproctitle.setproctitle(run_name + f"@{all_args.user_name}")

    # seed
    torch.manual_seed(all_args.seed)
    torch.cuda.manual_seed_all(all_args.seed)
    np.random.seed(all_args.seed)

    # env init
    envs = make_train_env(all_args, env_cls)
    eval_envs = make_eval_env(all_args, env_cls) if (all_args.use_eval or all_args.eval_only) else None
    num_agents = len(envs.action_space)

    action_space_names = [space.__class__.__name__ for space in envs.action_space]
    if is_sac_discrete:
        if not all(name in ("Discrete", "MultiDiscrete") for name in action_space_names):
            raise ValueError(
                f"sac_discrete requires Discrete/MultiDiscrete action spaces, got {action_space_names}."
            )
    if is_rainbow:
        if not all(name in ("Discrete", "MultiDiscrete") for name in action_space_names):
            raise ValueError(
                f"rainbow requires Discrete/MultiDiscrete action spaces, got {action_space_names}."
            )
    if is_rmappo_td3_alloc:
        alloc_idx = int(all_args.num_agents)
        if alloc_idx >= len(action_space_names):
            raise ValueError("rmappo_td3_alloc could not locate the allocator action space.")
        if action_space_names[alloc_idx] != "Box":
            raise ValueError(
                f"rmappo_td3_alloc requires a Box allocator action space, got {action_space_names[alloc_idx]}."
            )
    if is_sac_continuous:
        if not all(name == "Box" for name in action_space_names):
            raise ValueError(f"sac_continuous requires Box action spaces, got {action_space_names}.")
    if is_lagppo_discrete:
        if not all(name in ("Discrete", "MultiDiscrete") for name in action_space_names):
            raise ValueError(
                f"lagppo requires Discrete/MultiDiscrete action spaces, got {action_space_names}. "
                "Use --algorithm_name lagppo_continuous for Box action spaces."
            )
    if is_lagppo_continuous:
        if not all(name == "Box" for name in action_space_names):
            raise ValueError(
                f"lagppo_continuous requires Box action spaces, got {action_space_names}."
            )

    config = {
        "all_args": all_args,
        "envs": envs,
        "eval_envs": eval_envs,
        "num_agents": num_agents,
        "device": device,
        "run_dir": run_dir
    }

    # run experiments
    if is_rainbow:
        if not uses_hier_runner:
            raise ValueError("rainbow currently supports only hierarchical UAV link/allocator environments.")
        from onpolicy.runner.rainbow.uav_rainbow_hier_runner import UAVRainbowHierRunner as Runner
    elif is_rainbow_hybrid:
        if not uses_hier_runner:
            raise ValueError("rainbow_hybrid currently supports only hierarchical UAV link/allocator environments.")
        from onpolicy.runner.rainbow.uav_rainbow_hybrid_runner import UAVRainbowHybridRunner as Runner
    elif is_value_based:
        if all_args.algorithm_name in ("iqn", "cvar_dqn") and is_seq_mode:
            raise ValueError("iqn/cvar_dqn currently supports non-sequential environments only.")

        if is_seq_mode:
            from onpolicy.runner.dqn.uav_dqn_seq_runner import UAVDQNSeqRunner as Runner
        elif all_args.algorithm_name in ("iqn", "cvar_dqn"):
            from onpolicy.runner.iqn.uav_iqn_runner import UAVIQNRunner as Runner
        else:
            from onpolicy.runner.dqn.uav_dqn_runner import UAVDQNRunner as Runner
    elif is_sac:
        if is_seq_mode:
            from onpolicy.runner.sac.uav_sac_seq_runner import UAVSACSeqRunner as Runner
        else:
            from onpolicy.runner.sac.uav_sac_runner import UAVSACRunner as Runner
    elif is_rmappo_td3_alloc:
        if not uses_hier_runner:
            raise ValueError("rmappo_td3_alloc currently supports only hierarchical UAV link/allocator environments.")
        from onpolicy.runner.td3.uav_rmappo_td3_hier_runner import UAVRMAPPOTD3HierRunner as Runner
    elif uses_hier_runner:
        from onpolicy.runner.separated.uav_runner_hier_seq import UAVRunnerHierSeq as Runner
    elif is_seq_mode:
        from onpolicy.runner.separated.uav_runner_seq import UAVRunnerSeq as Runner
    elif all_args.algorithm_name in ("happo", "hatrpo"):
        from onpolicy.runner.separated.uav_runner import UAVRunner as Runner
    elif all_args.algorithm_name in LAGPPO_ALGOS:
        from onpolicy.runner.lagppo.uav_lagppo_runner import UAVLagPPORunner as Runner
    elif all_args.share_policy:
        from onpolicy.runner.shared.uav_runner import UAVRunner as Runner
    else:
        from onpolicy.runner.separated.uav_runner import UAVRunner as Runner

    runner = Runner(config)
    runner.gif_dir = Path(run_dir)              # 例: results/.../runX
    os.makedirs(runner.gif_dir, exist_ok=True)


    if all_args.eval_only:
        assert all_args.model_dir is not None, "No --model_dir given"
        print(f"[eval_only] Load from: {all_args.model_dir}")
        print(f"[eval_only] Episodes:  {all_args.eval_episodes}  |  Threads: {all_args.n_eval_rollout_threads}")
        runner.eval(total_num_steps=0)
    else:
        runner.run()

    if all_args.use_render:
        runner.render()
    
    # post process
    envs.close()
    if all_args.use_eval and eval_envs is not envs:
        eval_envs.close()

    if all_args.use_wandb:
        run.finish()
    else:
        runner.writter.export_scalars_to_json(str(runner.log_dir + '/summary.json'))
        runner.writter.close()


if __name__ == "__main__":
    main(sys.argv[1:])
