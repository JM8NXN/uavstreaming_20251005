#!/bin/sh

# 対象の環境と移動モード
env_list=("proposal" "non_relay" "no_region" )
movement_modes=("shuffle" "sweep")

scenario="uav"
num_landmarks=3
num_agents=5
algo="rmappo"  # "mappo" や "ippo" も選べる
exp="uav"
seed_max=5

echo "scenario=${scenario}, algo=${algo}, exp=${exp}, seed_max=${seed_max}"
echo "target environments: ${env_list[@]}"
echo "movement modes: ${movement_modes[@]}"
echo "---------------------------------------------"

for env in "${env_list[@]}"; do
    for move in "${movement_modes[@]}"; do
        echo "=============================================="
        echo " Running env=${env}, movement_mode=${move}"
        echo "=============================================="

        for seed in $(seq ${seed_max}); do
            echo "→ seed ${seed}"

            CUDA_VISIBLE_DEVICES=0 python train/train_uav.py \
                --env_name ${env} \
                --movement_mode ${move} \
                --algorithm_name ${algo} \
                --experiment_name ${exp} \
                --scenario_name ${scenario} \
                --num_agents ${num_agents} \
                --seed ${seed} \
                --n_training_threads 8 \
                --n_rollout_threads 40 \
                --num_mini_batch 1 \
                --episode_length 100 \
                --num_env_steps 5_000_000 \
                --ppo_epoch 6 \
                --use_ReLU \
                --gain 0.01 \
                --lr 1e-4 \
                --critic_lr 1e-4 \
                --wandb_name "jm8nxn-university-of-electro-communications" \
                --user_name "jm8nxn-university-of-electro-communications" \
                --hidden_size 128 \
                --layer_N 2 \
                --use_eval \
                --n_eval_rollout_threads 8 \
                --eval_episodes 128 \
                --entropy_coef 0.03 \
                --use_centralized_V

            # もしエントロピー係数を線形減衰させたいなら:
            # --use_linear_entropy_decay --entropy_coef_start 0.03 --entropy_coef_end 0.005
        done
    done
done