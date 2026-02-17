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
from onpolicy.envs.uav.env_maxmin import UAVStreamEnv
from onpolicy.envs.uav.env_nonrelay import UAVStreamNonRelayEnv
from onpolicy.envs.uav.env_nonrelay_qp import UAVStreamNonRelayQPEnv
from onpolicy.envs.uav.env_nontilesplit import UAVStreamNonTileSplitEnv
from onpolicy.envs.uav.env_eq_div import UAVStreamEqualDivisionEnv
from onpolicy.envs.uav.env_eq_div_qp import UAVStreamEqualDivisionQPEnv
from onpolicy.envs.uav.env_eq_div_seq import UAVStreamEqualDivisionSeqEnv
from onpolicy.envs.uav.env_eq_div_seq_cont import UAVStreamEqualDivisionSeqContEnv
from onpolicy.envs.uav.env_maxmin_qp import UAVStreamMaxminQPEnv
from onpolicy.envs.uav.env_continuous_variants import (
    UAVStreamMaxminContEnv,
    UAVStreamMaxminQPContEnv,
    UAVStreamEqualDivisionContEnv,
    UAVStreamEqualDivisionQPContEnv,
    UAVStreamNonRelayContEnv,
    UAVStreamNonRelayQPContEnv,
    UAVStreamNonTileSplitContEnv,
)
from onpolicy.envs.env_wrappers import SubprocVecEnv, DummyVecEnv

try:
    from onpolicy.envs.uav.env_continuous import UAVStreamContEnv
except Exception:
    UAVStreamContEnv = None

try:
    from onpolicy.envs.uav.env_test import UAVStreamTestEnv
except Exception:
    UAVStreamTestEnv = None

"""Train script for UAVs."""

METHOD_TABLE = {
    "maxmin": UAVStreamEnv,
    "maxmin-qp": UAVStreamMaxminQPEnv,
    "eq-div": UAVStreamEqualDivisionEnv,
    "eq-div-qp": UAVStreamEqualDivisionQPEnv,
    "eq-div-rb": UAVStreamEqualDivisionEnv,
    "eq-div-seq": UAVStreamEqualDivisionSeqEnv,
    "eq-div-rb-seq": UAVStreamEqualDivisionSeqEnv,
    "non-relay": UAVStreamNonRelayEnv,
    "non-relay-qp": UAVStreamNonRelayQPEnv,
    "non-tile-split": UAVStreamNonTileSplitEnv,
    "maxmin-cont": UAVStreamMaxminContEnv,
    "maxmin-qp-cont": UAVStreamMaxminQPContEnv,
    "eq-div-cont": UAVStreamEqualDivisionContEnv,
    "eq-div-qp-cont": UAVStreamEqualDivisionQPContEnv,
    "eq-div-rb-cont": UAVStreamEqualDivisionContEnv,
    "eq-div-seq-cont": UAVStreamEqualDivisionSeqContEnv,
    "eq-div-rb-seq-cont": UAVStreamEqualDivisionSeqContEnv,
    "non-relay-cont": UAVStreamNonRelayContEnv,
    "non-relay-qp-cont": UAVStreamNonRelayQPContEnv,
    "non-tile-split-cont": UAVStreamNonTileSplitContEnv,
}

SEQ_EXPERIMENTS = (
    "eq-div-seq",
    "eq-div-rb-seq",
    "eq-div-seq-cont",
    "eq-div-rb-seq-cont",
)
LAGPPO_ALGOS = ("lagppo", "lagppo_continuous")

# Recommended for two-stage alpha allocation:
#   --experiment_name eq-div-rb-seq --algorithm_name rmappo --share_policy --use_centralized_V
#   --alpha_bins 21 --alpha_max 10.0

if UAVStreamContEnv is not None:
    METHOD_TABLE["continuous"] = UAVStreamContEnv
if UAVStreamTestEnv is not None:
    METHOD_TABLE["test"] = UAVStreamTestEnv

def make_train_env(all_args):
    def get_env_fn(rank):
        def init_env():
            EnvCls = METHOD_TABLE[all_args.experiment_name]
            env = EnvCls(all_args)
            env.seed(all_args.seed + rank * 1000)
            return env
        return init_env
    if all_args.n_rollout_threads == 1:
        return DummyVecEnv([get_env_fn(0)])
    else:
        return SubprocVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)])


def make_eval_env(all_args):
    def get_env_fn(rank):
        def init_env():
            EnvCls = METHOD_TABLE[all_args.experiment_name]
            env = EnvCls(all_args)
            env.seed(all_args.seed * 50000 + rank * 10000)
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
                        default='chicago', help="Which scenario to run on")
    parser.add_argument('--num_agents', type=int,
                        default=5, help="number of players")

    all_args = parser.parse_known_args(args)[0]

    return all_args


def main(args):
    parser = get_config()
    all_args = parse_args(args, parser)
    is_value_based = all_args.algorithm_name in ("idqn", "dqn", "iqn", "cvar_dqn")
    is_sac_discrete = all_args.algorithm_name == "sac_discrete"
    is_sac_continuous = all_args.algorithm_name == "sac_continuous"
    is_sac = is_sac_discrete or is_sac_continuous
    is_lagppo_discrete = all_args.algorithm_name == "lagppo"
    is_lagppo_continuous = all_args.algorithm_name == "lagppo_continuous"

    if all_args.experiment_name not in METHOD_TABLE:
        supported = ", ".join(sorted(METHOD_TABLE.keys()))
        raise ValueError(
            f"Unsupported --experiment_name '{all_args.experiment_name}'. "
            f"Supported values: {supported}"
        )

    if all_args.algorithm_name == "rmappo":
        print("u are choosing to use rmappo, we set use_recurrent_policy to be True")
        all_args.use_recurrent_policy = True
        all_args.use_naive_recurrent_policy = False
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
    else:
        raise NotImplementedError

    if all_args.experiment_name in SEQ_EXPERIMENTS:
        if all_args.algorithm_name not in ("rmappo", "lagppo", "lagppo_continuous", "idqn", "dqn", "sac_discrete", "sac_continuous"):
            raise ValueError(
                "eq-div-rb-seq/eq-div-seq (+cont) currently supports rmappo/lagppo/lagppo_continuous, "
                "idqn/dqn, and sac_discrete."
            )
        if is_sac_continuous:
            raise ValueError("sac_continuous is not supported for eq-div-seq/eq-div-rb-seq variants.")
        if all_args.algorithm_name in ("rmappo", "lagppo", "lagppo_continuous"):
            if all_args.share_policy:
                raise ValueError("eq-div-rb-seq/eq-div-seq requires --share_policy (i.e., separated policies).")
            if all_args.use_centralized_V:
                raise ValueError("eq-div-rb-seq/eq-div-seq requires --use_centralized_V=False (non-CTDE).")

    assert (all_args.share_policy == True and all_args.scenario_name == 'simple_speaker_listener') == False, (
        "The simple_speaker_listener scenario can not use shared policy. Please check the config.py.")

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
            / all_args.env_name / all_args.algorithm_name / all_args.scenario_name \
            / all_args.movement_mode / f"agents-{all_args.num_agents}" / penalty_tag \
            / all_args.experiment_name / job_type
    if not run_dir.exists():
        os.makedirs(str(run_dir))

    # wandb
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = (
        f"{all_args.env_name}_"
        f"{all_args.algorithm_name}_"
        f"{all_args.scenario_name}_"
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
                            # f"{all_args.scenario_name}-"
                            # f"{job_type}-"
                            # f"{all_args.env_name}-"
                            # f"{all_args.scenario_name}-"
                            # f"{all_args.movement_mode}-"
                            # f"{penalty_tag}"
                            f"{all_args.env_name}_"
                            f"{all_args.algorithm_name}_"
                            f"{all_args.scenario_name}_"
                            f"{all_args.movement_mode}_"
                            f"{all_args.num_agents}agents_"
                            f"{penalty_tag}_"
                            f"{all_args.experiment_name}_"
                            f"{job_type}"
                         ),
                         dir=str(run_dir),
                         job_type=job_type,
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
    envs = make_train_env(all_args)
    eval_envs = make_eval_env(all_args) if all_args.use_eval else None
    num_agents = len(envs.action_space)

    action_space_names = [space.__class__.__name__ for space in envs.action_space]
    if is_sac_discrete:
        if not all(name in ("Discrete", "MultiDiscrete") for name in action_space_names):
            raise ValueError(
                f"sac_discrete requires Discrete/MultiDiscrete action spaces, got {action_space_names}."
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
    if is_value_based:
        if all_args.algorithm_name in ("iqn", "cvar_dqn") and all_args.experiment_name in SEQ_EXPERIMENTS:
            raise ValueError("iqn/cvar_dqn currently supports non-sequential environments only.")

        if all_args.experiment_name in SEQ_EXPERIMENTS:
            from onpolicy.runner.dqn.uav_dqn_seq_runner import UAVDQNSeqRunner as Runner
        elif all_args.algorithm_name in ("iqn", "cvar_dqn"):
            from onpolicy.runner.iqn.uav_iqn_runner import UAVIQNRunner as Runner
        else:
            from onpolicy.runner.dqn.uav_dqn_runner import UAVDQNRunner as Runner
    elif is_sac:
        if all_args.experiment_name in SEQ_EXPERIMENTS:
            from onpolicy.runner.sac.uav_sac_seq_runner import UAVSACSeqRunner as Runner
        else:
            from onpolicy.runner.sac.uav_sac_runner import UAVSACRunner as Runner
    elif all_args.experiment_name in SEQ_EXPERIMENTS:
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
