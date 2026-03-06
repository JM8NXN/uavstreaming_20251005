#!/bin/sh
# Minimal launcher for independent SAC on continuous action space.

set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

env="uavstream-sac-continuous"
scenario="chicago"
algo="sac_continuous"
exp="continuous"       # Box action space (env_continuous.py)
time_allocation_mode="equal"
relay_mode="on"
tile_split_mode="split"
num_agents=5

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "Usage: $0 <movement_mode:{sweep|es|ts|mix}> [seed_max]" >&2
    exit 1
fi

movement_mode="$1"
case "${movement_mode}" in
    sweep|es|ts|mix) ;;
    *)
        echo "[ERROR] invalid movement_mode: ${movement_mode}" >&2
        echo "Allowed movement modes: sweep, es, ts, mix" >&2
        exit 2
        ;;
esac

seed_max="${2:-3}"

gpu="${CUDA_VISIBLE_DEVICES:-0}"

echo "[SAC-Continuous] scenario=${scenario}, movement_mode=${movement_mode}, exp=${exp}, seeds=1..${seed_max}"

for seed in $(seq 1 "${seed_max}"); do
    echo "→ seed ${seed}"

    CUDA_VISIBLE_DEVICES="${gpu}" python "${SCRIPT_DIR}/train/train_uav.py" \
        --env_name "${env}" \
        --algorithm_name "${algo}" \
        --experiment_name "${exp}" \
        --time_allocation_mode "${time_allocation_mode}" \
        --relay_mode "${relay_mode}" \
        --tile_split_mode "${tile_split_mode}" \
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
