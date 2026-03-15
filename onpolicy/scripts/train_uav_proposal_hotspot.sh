#!/bin/sh
# Run both chicago & miami scenarios sequentially.

set -eu

env="uavstream102"
# 実行するシナリオ（スペース区切り）
scenarios="chicago"

# 固定の移動モード
movement_mode="ts"     # "mix", "sweep", "ts", "es"

# num_agents=4
algo="rmappo"               # "dqn" or "sac_discrete"
exp="obs_masked2-alphafixed-a1p0"          # "non-relay", "non-tile-split", "max-rate", "eq-div-seq"
time_allocation_mode="alpha_fixed"
fixed_alpha="1.0"
relay_mode="on"
tile_split_mode="split"
seed_max=5

# Example for sac_discrete:
#   algo="sac_discrete"
#   add args if needed:
#     --sac_actor_lr 3e-4 --sac_critic_lr 3e-4 --sac_alpha_lr 3e-4

# GPU が未設定なら 0 を使う
gpu="${CUDA_VISIBLE_DEVICES:-0}"

echo "movement mode: ${movement_mode}"
echo "---------------------------------------------"

for scenario in ${scenarios}; do
    for move in ${movement_mode}; do
        echo "=== scenario=${scenario}, algo=${algo}, exp=${exp}, seeds=1..${seed_max} ==="
        # for seed in $(seq 1 4); do
        for seed in $(seq 1 "${seed_max}"); do
            for temp_weight in 0.4; do
                for sp_weight in 1.0; do
                    for stall_penalty in 15.0; do
                        for num_agents in 10; do
                            for bandwidth in 20e6; do
                            echo "→ ${scenario} | seed ${seed} |"

                            CUDA_VISIBLE_DEVICES="${gpu}" python train/train_uav.py \
                                --wandb_name "jm8nxn-university-of-electro-communications" \
                                --user_name "jm8nxn-university-of-electro-communications" \
                                --env_name "${env}" \
                                --movement_mode "${move}" \
                                --algorithm_name "${algo}" \
                                --experiment_name "${exp}" \
                                --time_allocation_mode "${time_allocation_mode}" \
                                --fixed_alpha "${fixed_alpha}" \
                                --relay_mode "${relay_mode}" \
                                --tile_split_mode "${tile_split_mode}" \
                                --scenario_name "${scenario}" \
                                --num_agents "${num_agents}" \
                                --seed "${seed}" \
                                --n_training_threads 8 \
                                --n_rollout_threads 40 \
                                --episode_length 200 \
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
                                --weight_temp_jit "${temp_weight}" \
                                --weight_space_jit "${sp_weight}" \
                                --stall_penalty "${stall_penalty}" \
                                --uav_speed_mps 5.0 \
                                --qp_penalty 0.1 \
                                --total_bandwidth "${bandwidth}" \
                                --uav_tx_psd_mw_per_mhz 5.0
                            done
                        done
                    done
                done
            done
        done
    done
done
