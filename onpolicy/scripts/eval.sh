#!/bin/sh

# 対象の環境と移動モード
env="uav"
env="proposal"        # "non-tile-split" "non-relay" "proposal"
# movement_mode can be "sweep", "es", "ts", or "mix"
movement_mode="sweep"

scenario="uav"
num_landmarks=3
num_agents=5
algo="rmappo"  # "mappo" や "ippo" も選べる
exp="eval"
seed_max=1

case "${env}" in
    non-relay)
        time_allocation_mode="equal"; relay_mode="off"; tile_split_mode="split" ;;
    non-tile-split)
        time_allocation_mode="equal"; relay_mode="on"; tile_split_mode="no_split" ;;
    *)
        time_allocation_mode="equal"; relay_mode="on"; tile_split_mode="split" ;;
esac

echo "scenario=${scenario}, algo=${algo}, exp=${exp}, seed_max=${seed_max}"
echo "target environment: ${env[@]}"
echo "movement mode: ${movement_mode[@]}"
echo "---------------------------------------------"

echo "=============================================="
echo " Running env=${env}, movement_mode=${movement_mode}"
echo "=============================================="

for seed in $(seq ${seed_max}); do
    echo "→ seed ${seed}"

    CUDA_VISIBLE_DEVICES=0 python train/train_uav.py \
        --env_name ${env} \
        --movement_mode ${movement_mode} \
        --algorithm_name ${algo} \
        --experiment_name ${exp} \
        --time_allocation_mode ${time_allocation_mode} \
        --relay_mode ${relay_mode} \
        --tile_split_mode ${tile_split_mode} \
        --scenario_name ${scenario} \
        --num_agents ${num_agents} \
        --seed ${seed} \
        --n_training_threads 48 \
        --n_rollout_threads 48 \
        --num_mini_batch 1 \
        --episode_length 100 \
        --num_env_steps 0 \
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
        --n_eval_rollout_threads 48 \
        --eval_episodes 480 \
        --entropy_coef 0.03 \
        --use_centralized_V \
        --eval_only \
        --weight_temp_jit 0.1\
        --weight_space_jit 0.1\
        --bitrate_profile "scene3" \
        --model_dir ~/uavstreaming_20251005/onpolicy/scripts/results/proposal/uav/proposal/rmappo/sweep/uav/wandb/run-20251010_001207-tfem6jx8/files

    # --use_linear_entropy_decay --entropy_coef_start 0.03 --entropy_coef_end 0.005
done
