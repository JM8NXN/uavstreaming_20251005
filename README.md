# Multi-UAV Reinforcement Learning for Video Streaming

This repository contains a multi-agent UAV video-streaming environment and training code for both cooperative and independent reinforcement learning methods. The current codebase focuses on bitrate allocation, relay selection, and encoding decisions rather than on the original benchmark suite shipped with upstream MAPPO.

For the UAV experiments, the wireless resource model is intentionally abstracted as an OFDMA-based share-relaxed model: each step uses a frequency-flat effective link over the total bandwidth, and the scheduler allocates continuous orthogonal resource shares over the bandwidth-time resource without explicit RB-level scheduling or frequency selectivity.

The main training entrypoint is [onpolicy/scripts/train/train_uav.py](onpolicy/scripts/train/train_uav.py). The repository supports deterministic `alpha_fixed` allocation, sequential `alpha_fairness` allocation, relay on/off, tile-split vs. single-QP encoding, and hierarchical RL-based link selection via `rl_topk`. Legacy `equal`, `maxmin`, and `rl_top2` names are still accepted as compatibility aliases. Representative experiment scripts are provided under [onpolicy/scripts](onpolicy/scripts), and the supported algorithms include both shared-policy multi-agent methods and independent learner variants.

This repository is adapted from the MAPPO/on-policy codebase and extended for UAV streaming experiments.

## Key capabilities

- UAV streaming environment variants under [onpolicy/envs/uav](onpolicy/envs/uav)
- On-policy and off-policy training support through [onpolicy/scripts/train/train_uav.py](onpolicy/scripts/train/train_uav.py)
- Sequential `alpha_fairness` mode for two-stage allocation
- Hierarchical top-k relay link selection via `rl_topk`
- Unit tests for the link scheduler and hierarchical link environment

## Repository layout

- [onpolicy/scripts/train/train_uav.py](onpolicy/scripts/train/train_uav.py): main UAV training and eval entrypoint
- [onpolicy/config.py](onpolicy/config.py): shared CLI arguments and UAV experiment flags
- [onpolicy/envs/uav](onpolicy/envs/uav): UAV streaming environments, schedulers, and variants
- [onpolicy/runner](onpolicy/runner): runners for MAPPO-style, Lagrangian PPO, DQN/IQN, SAC, and sequential variants
- [onpolicy/scripts](onpolicy/scripts): example training, evaluation, and result-management shell scripts
- [tests](tests): focused tests for the hierarchical link-selection stack

## Setup

Run commands from the repository root.

Recommended setup:

```bash
conda env create -f environment.yaml
conda activate marl
pip install -e .
```

Notes:

- [environment.yaml](environment.yaml) is the legacy reproducibility environment shipped with the repo.
- [requirements.txt](requirements.txt) exists, but `pip install -e .` is still recommended so `onpolicy` imports resolve cleanly.
- If you do not install the package, run commands such as `pytest` with `PYTHONPATH=.`

## Quick start

Canonical direct command:

```bash
python onpolicy/scripts/train/train_uav.py \
  --env_name uavstream102 \
  --movement_mode ts \
  --algorithm_name rmappo \
  --experiment_name proposal \
  --time_allocation_mode alpha_fixed \
  --fixed_alpha 1.0 \
  --relay_mode on \
  --tile_split_mode split \
  --scenario_name chicago \
  --num_agents 10 \
  --seed 1 \
  --n_training_threads 8 \
  --n_rollout_threads 40 \
  --episode_length 200 \
  --num_env_steps 5000000 \
  --hidden_size 128 \
  --actor_layer_N 2 \
  --critic_layer_N 2 \
  --lr 1.5e-4 \
  --critic_lr 1.0e-4 \
  --ppo_epoch 4 \
  --num_mini_batch 4 \
  --clip_param 0.3 \
  --gae_lambda 0.97 \
  --weight_temp_jit 0.4 \
  --weight_space_jit 1.0 \
  --stall_penalty 15.0 \
  --uav_speed_mps 5.0 \
  --total_bandwidth 20e6 \
  --uav_tx_psd_mw_per_mhz 5.0 \
  --use_eval \
  --n_eval_rollout_threads 8 \
  --eval_episodes 128
```

Representative shell-script entrypoints:

- [train_uav_proposal_hotspot.sh](onpolicy/scripts/train_uav_proposal_hotspot.sh): hotspot RMAPPO run with deterministic `alpha_fixed` allocation (`alpha=1.0`), relay enabled, and tile split
- [train_uav_linkseq.sh](onpolicy/scripts/train_uav_linkseq.sh): hierarchical link-selection run with `rl_topk` and tile split
- [train_uav_linkseq_qp.sh](onpolicy/scripts/train_uav_linkseq_qp.sh): hierarchical link-selection run with `rl_topk` and single-QP encoding
- [train_uav_lagppo_continuous_alphafair_split.sh](onpolicy/scripts/train_uav_lagppo_continuous_alphafair_split.sh): continuous Lagrangian PPO example for `alpha_fairness`

## Experiment modes and important flags

- Required UAV mode flags for training are `--movement_mode`, `--time_allocation_mode`, `--relay_mode`, and `--tile_split_mode`
- `movement_mode`: `sweep`, `es`, `ts`, `mix` for the UAV mobility pattern
- `scenario_name`: `chicago`, `miami` for the bitrate/profile setting used by the environment
- `algorithm_name`: parser-supported choices are `rmappo`, `mappo`, `happo`, `hatrpo`, `mat`, `mat_dec`, `idqn`, `dqn`, `iqn`, `cvar_dqn`, `lagppo`, `lagppo_continuous`, `sac_discrete`, and `sac_continuous`; UAV-focused choices are `rmappo`, `lagppo`, `lagppo_continuous`, `dqn`, `idqn`, `iqn`, `sac_discrete`, and `sac_continuous`
- `time_allocation_mode`: `alpha_fixed` for deterministic alpha-fair scheduling and `alpha_fairness` for sequential allocator-agent mode; legacy `equal` and `maxmin` remain available as compatibility aliases
- `resource_model`: `ofdma_share_relaxed` for the current OFDMA-based share-relaxed abstraction over the total bandwidth-time resource; this is the only supported UAV resource model in the current codebase
- `fixed_alpha`: deterministic alpha value used when `time_allocation_mode=alpha_fixed`; `1.0` gives equal share and `-1.0` reproduces max-min
- `relay_mode`: `on` or `off` to enable or disable relay transmission
- `tile_split_mode`: `split` for tile-wise encoding or `no_split` for single-QP encoding
- `link_selection_mode`: `greedy_best` for heuristic link selection or `rl_topk` for hierarchical RL-based selection (`rl_top2` is a legacy alias)
- `link_candidate_count`: number of relay candidates exposed when `link_selection_mode=rl_topk`
- `use_mappo_for_link_selection`: when used with `rl_topk`, enables a centralized critic only for the link-selection stage; allocator and QP stages stay decentralized
- `alpha_min`, `alpha_bins`, `alpha_max`: discrete action range for the allocator agent in `alpha_fairness`

See [onpolicy/config.py](onpolicy/config.py) for the full argument list.

## Mode constraints and caveats

Resource-model caveat:

- The published UAV environment is `OFDMA-based` in the sense of orthogonal multi-user resource sharing over the system bandwidth.
- Each achieved rate is interpreted as `resource_share * total_bandwidth * spectral_efficiency`.
- It does not perform explicit RB/subcarrier optimization.
- It does not model frequency selectivity; each link is treated as a frequency-flat effective wideband channel within a step.

The CLI accepts many combinations, but [onpolicy/scripts/train/train_uav.py](onpolicy/scripts/train/train_uav.py) enforces additional constraints:

- `rl_topk` currently supports only discrete `rmappo`
- `rl_topk` requires `link_candidate_count >= 1`
- `rl_topk` ignores the global `use_centralized_V` runner setting; use `--use_mappo_for_link_selection` to enable only-link CTDE
- `alpha_fairness` supports only `rmappo`, `lagppo`, `lagppo_continuous`, `idqn`, `dqn`, and `sac_discrete`
- `sac_continuous` is not supported with `alpha_fairness`
- For `rmappo`, `lagppo`, and `lagppo_continuous` in `alpha_fairness`, centralized-V must be disabled

Important CLI caveat:

- Several legacy flags in [onpolicy/config.py](onpolicy/config.py) use `argparse` `store_false`, so passing the flag disables the feature even if the name sounds positive.
- `--use_wandb` disables WandB and falls back to local TensorBoard logging.
- `--use_centralized_V` disables centralized value training.
- `--share_policy` disables shared policies and switches to separated policies.

## Logging and output directories

Training and evaluation outputs are written under:

```text
onpolicy/scripts/results/<env_name>/<algorithm>/<scenario>/<movement>/agents-<num_agents>/<penalty_tag>/<experiment_name>/{training|evaluation}
```

`penalty_tag` is derived from the temporal jitter weight, spatial jitter weight, and stall penalty in [train_uav.py](onpolicy/scripts/train/train_uav.py).

Logging behavior:

- WandB is enabled by default.
- Passing `--use_wandb` switches to local TensorBoard logging because the flag is defined with `store_false`.
- Several provided shell scripts contain hard-coded, user-specific WandB entity values in `--user_name`; replace those before running them in your own environment.
- `--wandb_name` is accepted as a compatibility flag for existing scripts.
- Unknown CLI flags are rejected so mistyped experiment parameters fail fast instead of being silently ignored.

## Evaluation

Evaluation uses the same entrypoint, [onpolicy/scripts/train/train_uav.py](onpolicy/scripts/train/train_uav.py), with `--eval_only` and a pretrained model directory:

```bash
python onpolicy/scripts/train/train_uav.py \
  --env_name uavstream102 \
  --movement_mode ts \
  --algorithm_name rmappo \
  --experiment_name proposal \
  --time_allocation_mode alpha_fixed \
  --fixed_alpha 1.0 \
  --relay_mode on \
  --tile_split_mode split \
  --scenario_name chicago \
  --num_agents 10 \
  --eval_only \
  --model_dir /path/to/model/files \
  --eval_episodes 128 \
  --n_eval_rollout_threads 8
```

## Testing

Verified test command:

```bash
PYTHONPATH=. pytest -q tests/test_uav_link_scheduler.py tests/test_uav_link_hier_env.py tests/test_uav_runner_hier_seq.py
```

These tests cover:

- top-k relay candidate ordering and padding in the scheduler
- hierarchical link-environment stage ordering
- reward consistency between link, allocator, and QP stages

For the current proposal-method direction and comparison intent shared with Codex, see [AGENTS.md](AGENTS.md).
