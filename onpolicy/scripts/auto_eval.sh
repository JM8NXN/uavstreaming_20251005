#!/bin/bash
# auto_eval_proposal_sweep.sh
# Run eval-only for all W&B runs under the specified directory,
# with params matched to your training script.

set -euo pipefail

# ======= 基本パラメータ（学習時と同じに揃える） =======
env="proposal"              # "non-tile-split" "non-relay" "proposal"
movement_mode="sweep"       # "sweep", "es", "ts", or "mix"
scenario="uav"
num_landmarks=3
num_agents=5
algo="rmappo"               # "mappo", "ippo" でもOK
exp="eval"
seed=10000

case "${env}" in
  non-relay)
    time_allocation_mode="equal"; relay_mode="off"; tile_split_mode="split" ;;
  non-tile-split)
    time_allocation_mode="equal"; relay_mode="on"; tile_split_mode="no_split" ;;
  *)
    time_allocation_mode="equal"; relay_mode="on"; tile_split_mode="split" ;;
esac

# 学習時に使った重み・プロファイル（ログのサブディレクトリにも反映されている想定）
bitrate_profile="chicago"
weight_space_jit="0.1"
weight_temp_jit="0.1"

# ======= 評価の並列と本数（マシンに合わせて調整OK） =======
threads="${1:-48}"          # 第1引数: n_eval_rollout_threads（デフォルト48）
episodes="${2:-4992}"       # 第2引数: eval_episodes（48の倍数を推奨）

# ======= 走査する W&B ルート（あなたの構造に合わせてある） =======
ROOT_DIR="./results/${env}/${scenario}/${env}/${algo}/${movement_mode}/${scenario}/wandb/by_profile_weight/${bitrate_profile}/space${weight_space_jit}_temp${weight_temp_jit}"

echo "=============================================="
echo " [EVAL-ONLY] env=${env}, movement_mode=${movement_mode}, algo=${algo}, exp=${exp}"
echo " scenario=${scenario}, agents=${num_agents}, threads=${threads}, episodes=${episodes}"
echo " ROOT_DIR=${ROOT_DIR}"
echo "=============================================="

# ルート存在チェック
if [ ! -d "${ROOT_DIR}" ]; then
  echo "[ERROR] ROOT_DIR not found: ${ROOT_DIR}"
  exit 1
fi

# GPU 指定（必要に応じて変更/削除OK）
export CUDA_VISIBLE_DEVICES=0

# 各 run を順に評価
for run_path in "${ROOT_DIR}"/run-*; do
  [ -d "${run_path}" ] || continue
  model_dir="${run_path}/files"

  if [ -f "${model_dir}/actor.pt" ] && [ -f "${model_dir}/critic.pt" ]; then
    run_name="$(basename "${run_path}")"
    echo "--------------------------------------------"
    echo "[RUN] ${run_name}"
    echo "  model_dir=${model_dir}"
    echo "--------------------------------------------"

    # 評価シード（環境初期化に影響）を必要本数だけ回す
    echo "  -> eval seed ${seed}"

    python train/train_uav.py \
    --n_rollout_threads 48 \
    --env_name "${env}" \
    --movement_mode "${movement_mode}" \
    --algorithm_name "${algo}" \
    --experiment_name "${exp}" \
    --time_allocation_mode "${time_allocation_mode}" \
    --relay_mode "${relay_mode}" \
    --tile_split_mode "${tile_split_mode}" \
    --scenario_name "${scenario}" \
    --num_agents "${num_agents}" \
    --num_landmarks "${num_landmarks}" \
    --seed "${seed}" \
    --num_mini_batch 1 \
    --episode_length 100 \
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
    --entropy_coef 0.03 \
    --use_centralized_V \
    --eval_only \
    --weight_temp_jit "${weight_temp_jit}" \
    --weight_space_jit "${weight_space_jit}" \
    --bitrate_profile "${bitrate_profile}" \
    --n_eval_rollout_threads "${threads}" \
    --eval_episodes "${episodes}" \
    --model_dir "${model_dir}" \
    --use_wandb True \
    --experiment_name "eval_${exp}_${run_name}"
    # ↑ experiment_name を eval_* にして学習ログと分離
    #    W&B project は train_uav.py 側のルールに従います

    echo "[DONE] ${run_name} ✅"
  else
    echo "[SKIP] Missing actor.pt or critic.pt in ${run_path}"
  fi
done

echo "=============================================="
echo " [ALL DONE] evaluations finished 🎉"
echo "=============================================="
