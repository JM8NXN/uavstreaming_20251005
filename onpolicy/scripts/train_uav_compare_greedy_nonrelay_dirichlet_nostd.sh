#!/bin/sh
# Baseline comparison script:
# 1) greedy relay selection + PPO Dirichlet allocator + PPO QP
# 2) non-relay + PPO Dirichlet allocator + PPO QP
# Reliability observations keep LoS-related signals but omit predicted std.

set -eu

env="uavstream_journal"
movement_mode="ts"
algo="rmappo"
time_allocation_mode="dirichlet"
tile_split_mode="split"
link_candidate_count=4
seed_max=5

gpu="${CUDA_VISIBLE_DEVICES:-0}"

if [ "$#" -gt 0 ]; then
    experiments="$*"
else
    experiments="greedy_link nonrelay"
fi

echo "movement mode: ${movement_mode}"
echo "experiments: ${experiments}"
echo "---------------------------------------------"

for experiment in ${experiments}; do
    case "${experiment}" in
        greedy_link)
            relay_mode="on"
            link_selection_mode="greedy_best"
            exp="greedy-link-split-dirichlet-nostd"
            ;;
        nonrelay)
            relay_mode="off"
            link_selection_mode="greedy_best"
            exp="nonrelay-split-dirichlet-nostd"
            ;;
        *)
            echo "Unsupported experiment: ${experiment}" >&2
            echo "Supported experiments: greedy_link nonrelay" >&2
            exit 1
            ;;
    esac

    echo "=== algo=${algo}, exp=${exp}, seeds=1..${seed_max} ==="
    for move in ${movement_mode}; do
        for seed in $(seq 1 "${seed_max}"); do
            for temp_weight in 0.4; do
                for sp_weight in 1.0; do
                    for stall_penalty in 15.0; do
                        for num_agents in 10; do
                            for bandwidth in 20e6; do
                                echo "→ ${experiment} | seed ${seed}"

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
                                    --uav_tx_psd_mw_per_mhz 5.0
                            done
                        done
                    done
                done
            done
        done
    done
done
