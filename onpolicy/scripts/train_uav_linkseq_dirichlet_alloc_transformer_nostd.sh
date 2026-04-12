#!/bin/sh
# RMAPPo hierarchical rl_all link-selection training script with a Transformer Dirichlet allocator.
# Reliability observations keep LoS-related signals but omit predicted std.

set -eu

env="uavstream112"
movement_mode="ts"
algo="rmappo"
time_allocation_mode="dirichlet"
relay_mode="on"
tile_split_mode="split"
link_selection_mode="rl_all"
link_candidate_count=4
exp="rl-link-all-split-dirichlet-alloc-transformer-nostd"
seed_max=5

gpu="${CUDA_VISIBLE_DEVICES:-0}"


echo "movement mode: ${movement_mode}"
echo "---------------------------------------------"

for move in ${movement_mode}; do
    echo "=== algo=${algo}, exp=${exp}, seeds=1..${seed_max} ==="
    for seed in $(seq 1 "${seed_max}"); do
        for temp_weight in 0.4; do
            for sp_weight in 1.0; do
                for stall_penalty in 15.0; do
                    for num_agents in 10; do
                        for bandwidth in 20e6; do
                            echo "seed ${seed} |"

                            CUDA_VISIBLE_DEVICES="${gpu}" python train/train_uav.py \
                                --wandb_name "jm8nxn-university-of-electro-communications" \
                                --user_name "jm8nxn-university-of-electro-communications" \
                                --env_name "${env}" \
                                --movement_mode "${move}" \
                                --algorithm_name "${algo}" \
                                --experiment_name "${exp}" \
                                --time_allocation_mode "${time_allocation_mode}" \
                                --relay_mode "${relay_mode}" \
                                --tile_split_mode "${tile_split_mode}" \
                                --link_selection_mode "${link_selection_mode}" \
                                --link_candidate_count "${link_candidate_count}" \
                                --num_agents "${num_agents}" \
                                --seed "${seed}" \
                                --n_training_threads 8 \
                                --n_rollout_threads 40 \
                                --episode_length 200 \
                                --num_env_steps 10_000_000 \
                                --gain 0.05 \
                                --use_feature_normalization \
                                --hidden_size 128 \
                                --use_linear_lr_decay \
                                --lr 1.5e-4 --critic_lr 1.0e-4 \
                                --ppo_epoch 4 --num_mini_batch 4 \
                                --clip_param 0.2 \
                                --max_grad_norm 5.0 \
                                --entropy_coef 0.01 \
                                --actor_layer_N 2 \
                                --critic_layer_N 2 \
                                --allocator_actor_arch transformer \
                                --allocator_transformer_heads 1 \
                                --allocator_transformer_layers 1 \
                                --allocator_transformer_ffn_mult 1 \
                                --allocator_transformer_dropout 0.0 \
                                --use_eval \
                                --n_eval_rollout_threads 8 \
                                --eval_episodes 128 \
                                --use_centralized_V \
                                --gae_lambda 0.97 \
                                --weight_temp_jit "${temp_weight}" \
                                --weight_space_jit "${sp_weight}" \
                                --stall_penalty "${stall_penalty}" \
                                --uav_speed_mps 5.0 \
                                --total_bandwidth "${bandwidth}" \
                                --use_statistical_reliability_obs \
                                --disable_reliability_std_obs \
                                --use_mappo_for_link_selection \
                                --uav_tx_psd_mw_per_mhz 5.0
                        done
                    done
                done
            done
        done
    done
done
