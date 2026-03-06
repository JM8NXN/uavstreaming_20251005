#!/bin/sh
# Run both chicago & miami scenarios sequentially.

set -eu

env="uavstream-test8"
# 実行するシナリオ（スペース区切り）
scenarios="chicago miami"

# 固定の移動モード（必要なら下の「応用」参照）
movement_mode="sweep"     # "sweep", "es", "ts", or "mix"

num_agents=5
algo="sac_continuous"       # "sac_continuous"
exp="continuous"              # "non-relay" or "non-tile-split"
time_allocation_mode="equal"
relay_mode="on"
tile_split_mode="split"
seed_max=5

# GPU が未設定なら 0 を使う
gpu="${CUDA_VISIBLE_DEVICES:-0}"

echo "movement mode: ${movement_mode}"
echo "---------------------------------------------"

for scenario in ${scenarios}; do
    echo "=== scenario=${scenario}, algo=${algo}, exp=${exp}, seeds=1..${seed_max} ==="
    # for seed in $(seq 1 "${seed_max}"); do
    for seed in $(seq 1 "${seed_max}"); do
        echo "→ ${scenario} | seed ${seed}"

        CUDA_VISIBLE_DEVICES="${gpu}" python train/train_uav.py \
            --wandb_name "jm8nxn-university-of-electro-communications" \
            --user_name "jm8nxn-university-of-electro-communications" \
            --env_name "${env}" \
            --movement_mode "${movement_mode}" \
            --algorithm_name "${algo}" \
            --experiment_name "${exp}" \
            --time_allocation_mode "${time_allocation_mode}" \
            --relay_mode "${relay_mode}" \
            --tile_split_mode "${tile_split_mode}" \
            --scenario_name "${scenario}" \
            --num_agents "${num_agents}" \
            --seed "${seed}" \
            --n_training_threads 8 \
            --n_rollout_threads 40 \
            --episode_length 100 \
            --num_env_steps 5_000_000 \
            --num_mini_batch 1 \
            --ppo_epoch 5 \
            --use_ReLU \
            --gain 0.01 \
            --lr 6e-5 \
            --critic_lr 3e-4 \
            --hidden_size 128 \
            --actor_layer_N 2 \
            --critic_layer_N 2 \
            --use_eval \
            --n_eval_rollout_threads 8 \
            --eval_episodes 128 \
            --use_centralized_V \
            --clip_param 0.15 \
            --use_popart \
            --use_valuenorm \
            --gae_lambda 0.95 \
            --use_linear_lr_decay \
            --use_linear_entropy_decay \
            --entropy_steps_end 4.5e6 \
            --entropy_coef_start 0.03 \
            --entropy_coef_end 0.003
    done
done
