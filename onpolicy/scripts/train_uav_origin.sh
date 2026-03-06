#!/bin/sh
env="proposal"
scenario="uav" 
# num_landmarks=3
num_agents=5
algo="rmappo" #"mappo" "ippo"
exp="uav"
time_allocation_mode="equal"
relay_mode="on"
tile_split_mode="split"
seed_max=5

echo "env is ${env}, scenario is ${scenario}, algo is ${algo}, exp is ${exp}, max seed is ${seed_max}"
for seed in `seq ${seed_max}`;
# for seed in 2 3 4 5;
do
    echo "seed is ${seed}:"
    CUDA_VISIBLE_DEVICES=0 python train/train_uav.py --env_name ${env} --algorithm_name ${algo} --experiment_name ${exp} \
    --time_allocation_mode ${time_allocation_mode} --relay_mode ${relay_mode} --tile_split_mode ${tile_split_mode} \
    --scenario_name ${scenario} --num_agents ${num_agents}  --seed ${seed}\
    --n_training_threads 8 --n_rollout_threads 40 --num_mini_batch 1 --episode_length 100 --num_env_steps 5_000_000 \
    --ppo_epoch 6 --use_ReLU --gain 0.01 --lr 1e-4 --critic_lr 1e-4 --wandb_name "jm8nxn-university-of-electro-communications" --user_name "jm8nxn-university-of-electro-communications" \
    --hidden_size 128 --layer_N 2 --use_eval --n_eval_rollout_threads 8  --eval_episodes 128 --entropy_coef 0.03 --use_centralized_V \
    # --use_linear_entropy_decay  --entropy_coef_start  0.03  --entropy_coef_end  0.005  
done
