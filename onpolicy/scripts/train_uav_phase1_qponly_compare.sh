#!/bin/sh
# Phase 1: immediate comparison on QP-only environments (3 seeds).

set -eu

env="uavstream101"
scenarios="chicago"
movement_mode="ts"   # "mix", "sweep", "ts", "es"
experiments="eq-div-qp non-relay-qp maxmin-qp non-tile-split"
algorithms="ippo rmappo happo hatrpo idqn"
seed_max=3
gpu="${CUDA_VISIBLE_DEVICES:-0}"

echo "movement mode: ${movement_mode}"
echo "experiments: ${experiments}"
echo "algorithms: ${algorithms}"
echo "---------------------------------------------"

for scenario in ${scenarios}; do
    for move in ${movement_mode}; do
        for exp in ${experiments}; do
            case "${exp}" in
                eq-div-qp)
                    time_allocation_mode="equal"; relay_mode="on";  tile_split_mode="no_split" ;;
                non-relay-qp)
                    time_allocation_mode="equal"; relay_mode="off"; tile_split_mode="no_split" ;;
                maxmin-qp)
                    time_allocation_mode="maxmin"; relay_mode="on"; tile_split_mode="no_split" ;;
                non-tile-split)
                    time_allocation_mode="equal"; relay_mode="on"; tile_split_mode="no_split" ;;
                *)
                    echo "[ERROR] unsupported exp label: ${exp}" >&2
                    exit 2 ;;
            esac
            for algo in ${algorithms}; do
                echo "=== scenario=${scenario}, algo=${algo}, exp=${exp}, seeds=1..${seed_max} ==="
                for seed in $(seq 1 "${seed_max}"); do
                    for temp_weight in 0.4; do
                        for sp_weight in 1.0; do
                            for stall_penalty in 15.0; do
                                for num_agents in 4; do
                                    for bandwidth in 9e6; do
                                        echo "→ ${scenario} | exp ${exp} | algo ${algo} | seed ${seed}"

                                        common_args="\
                                            --wandb_name jm8nxn-university-of-electro-communications \
                                            --user_name jm8nxn-university-of-electro-communications \
                                            --env_name ${env} \
                                            --movement_mode ${move} \
                                            --algorithm_name ${algo} \
                                            --experiment_name ${exp} \
                                            --time_allocation_mode ${time_allocation_mode} \
                                            --relay_mode ${relay_mode} \
                                            --tile_split_mode ${tile_split_mode} \
                                            --scenario_name ${scenario} \
                                            --num_agents ${num_agents} \
                                            --seed ${seed} \
                                            --n_training_threads 8 \
                                            --n_rollout_threads 40 \
                                            --episode_length 200 \
                                            --num_env_steps 5_000_000 \
                                            --gain 0.05 \
                                            --use_feature_normalization \
                                            --hidden_size 128 \
                                            --use_linear_lr_decay \
                                            --actor_layer_N 2 \
                                            --critic_layer_N 2 \
                                            --use_eval \
                                            --n_eval_rollout_threads 8 \
                                            --eval_episodes 128 \
                                            --weight_temp_jit ${temp_weight} \
                                            --weight_space_jit ${sp_weight} \
                                            --stall_penalty ${stall_penalty} \
                                            --uav_speed_mps 5.0 \
                                            --qp_penalty 0.1 \
                                            --total_bandwidth ${bandwidth}"

                                        if [ "${algo}" = "idqn" ]; then
                                            CUDA_VISIBLE_DEVICES="${gpu}" python train/train_uav.py \
                                                ${common_args} \
                                                --dqn_lr 1e-4 \
                                                --dqn_batch_size 256 \
                                                --dqn_buffer_size 200000 \
                                                --dqn_learning_starts 10000 \
                                                --dqn_target_update_interval 1000 \
                                                --dqn_eps_start 1.0 \
                                                --dqn_eps_end 0.05 \
                                                --dqn_eps_decay_steps 2000000
                                        elif [ "${algo}" = "happo" ]; then
                                            CUDA_VISIBLE_DEVICES="${gpu}" python train/train_uav.py \
                                                ${common_args} \
                                                --share_policy \
                                                --lr 1.5e-4 --critic_lr 1.0e-4 \
                                                --ppo_epoch 4 --num_mini_batch 4 \
                                                --clip_param 0.3 \
                                                --max_grad_norm 5.0 \
                                                --use_linear_entropy_decay \
                                                --entropy_coef_start 0.2 \
                                                --entropy_coef_end 0.05 \
                                                --gae_lambda 0.97
                                        elif [ "${algo}" = "hatrpo" ]; then
                                            CUDA_VISIBLE_DEVICES="${gpu}" python train/train_uav.py \
                                                ${common_args} \
                                                --share_policy \
                                                --lr 1.5e-4 --critic_lr 1.0e-4 \
                                                --num_mini_batch 4 \
                                                --max_grad_norm 5.0 \
                                                --kl_threshold 0.01 \
                                                --ls_step 10 \
                                                --accept_ratio 0.5
                                        else
                                            CUDA_VISIBLE_DEVICES="${gpu}" python train/train_uav.py \
                                                ${common_args} \
                                                --lr 1.5e-4 --critic_lr 1.0e-4 \
                                                --ppo_epoch 4 --num_mini_batch 4 \
                                                --clip_param 0.3 \
                                                --max_grad_norm 5.0 \
                                                --use_linear_entropy_decay \
                                                --entropy_coef_start 0.2 \
                                                --entropy_coef_end 0.05 \
                                                --gae_lambda 0.97
                                        fi
                                    done
                                done
                            done
                        done
                    done
                done
            done
        done
    done
done
