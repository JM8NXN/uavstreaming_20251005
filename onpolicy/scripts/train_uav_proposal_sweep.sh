#!/bin/sh
# Run both chicago & miami scenarios sequentially.

set -eu

env="uavstream61"
# 実行するシナリオ（スペース区切り）
scenarios="chicago"

# 固定の移動モード
movement_mode="ts"     # "mix", "sweep", "ts", "es"

num_agents=4
algo="rmappo"               # "mappo" or "ippo"
exp="proposal"              # "non-relay", "non-tile-split", "max-rate", "eq-div"
time_allocation_mode="equal"
relay_mode="on"
tile_split_mode="split"
seed_max=1

# GPU が未設定なら 0 を使う
gpu="${CUDA_VISIBLE_DEVICES:-0}"

echo "movement mode: ${movement_mode}"
echo "---------------------------------------------"

# ここで weight の候補を定義（1.0 と 2.0 の2パターン）
weight_coeffs="0.6"

for scenario in ${scenarios}; do
    for w in ${weight_coeffs}; do
        echo "=== scenario=${scenario}, algo=${algo}, exp=${exp}, weight=${w}, seeds=1..${seed_max} ==="

        for seed in $(seq 1 "${seed_max}"); do
        # for seed in $(seq 5 5); do
            echo "→ ${scenario} | seed ${seed} | weight_peak_drop=${w}, weight_space_jit=${w}"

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
                --gain 0.05 \
                --use_feature_normalization \
                --hidden_size 128 \
                --use_linear_lr_decay \
                --lr 1.5e-4 --critic_lr 1.0e-4 \
                --ppo_epoch 4 --num_mini_batch 4 \
                --clip_param 0.3 \
                --max_grad_norm 5.0 \
                --use_linear_entropy_decay \
                --entropy_coef_start 0.2 \
                --entropy_coef_end 0.05 \
                --actor_layer_N 2 \
                --critic_layer_N 2 \
                --use_eval \
                --n_eval_rollout_threads 8 \
                --eval_episodes 128 \
                --use_centralized_V \
                --gae_lambda 0.97 \
                --weight_temp_jit 0.4 \
                --weight_space_jit 0.6 \
                --qp_penalty 0.1
        done
    done
done
