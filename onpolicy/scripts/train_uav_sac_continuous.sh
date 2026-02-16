#!/bin/sh
# Minimal launcher for independent SAC on continuous action space.

set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

env="uavstream-sac-continuous"
scenario="chicago"
movement_mode="shuffle"
algo="sac_continuous"
exp="continuous"       # Box action space (env_continuous.py)
num_agents=5
seed_max=3

gpu="${CUDA_VISIBLE_DEVICES:-0}"

echo "[SAC-Continuous] scenario=${scenario}, exp=${exp}, seeds=1..${seed_max}"

for seed in $(seq 1 "${seed_max}"); do
    echo "→ seed ${seed}"

    CUDA_VISIBLE_DEVICES="${gpu}" python "${SCRIPT_DIR}/train/train_uav.py" \
        --env_name "${env}" \
        --algorithm_name "${algo}" \
        --experiment_name "${exp}" \
        --scenario_name "${scenario}" \
        --movement_mode "${movement_mode}" \
        --num_agents "${num_agents}" \
        --seed "${seed}" \
        --n_training_threads 8 \
        --n_rollout_threads 16 \
        --episode_length 200 \
        --num_env_steps 500000 \
        --hidden_size 128 \
        --layer_N 2 \
        --actor_layer_N 2 \
        --critic_layer_N 2 \
        --gamma 0.99 \
        --sac_actor_lr 3e-4 \
        --sac_critic_lr 3e-4 \
        --sac_alpha_lr 3e-4 \
        --sac_buffer_size 200000 \
        --sac_batch_size 256 \
        --sac_learning_starts 10000 \
        --sac_train_interval 1 \
        --sac_gradient_steps 1 \
        --sac_tau 0.005 \
        --sac_init_alpha 0.2 \
        --sac_target_entropy_scale 1.0 \
        --sac_log_std_min -20.0 \
        --sac_log_std_max 2.0 \
        --sac_policy_update_interval 1 \
        --use_eval \
        --n_eval_rollout_threads 4 \
        --eval_interval 10 \
        --eval_episodes 32 \
        --save_interval 10 \
        --log_interval 2 \
        --use_wandb

done
