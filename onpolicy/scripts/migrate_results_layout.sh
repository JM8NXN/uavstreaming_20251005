#!/bin/bash
# 並べ替え: results/<env>/<scenario>/<algo>/<movement>/<experiment>/(eval/)?wandb/run-...
# 既存の run を config.yaml と wandb-metadata.json から読み取り、移動します。
# 既定は DRYRUN=1（移動せず計画だけ表示）。本番移動は DRYRUN=0 で。

set -euo pipefail

ROOT="${1:-results}"              # 走査ルート
DRYRUN="${DRYRUN:-1}"             # 1=計画だけ, 0=実移動
SEPARATE_EVAL="${SEPARATE_EVAL:-1}" # 1=eval配下に分離, 0=分離しない

moved=0
skipped=0

# run-*/files/config.yaml を探す
while IFS= read -r -d '' conf; do
  files_dir="$(dirname "$conf")"                  # .../wandb/run-.../files
  run_dir="$(dirname "$files_dir")"               # .../wandb/run-...
  run_base="$(basename "$run_dir")"

  # ---- config.yaml から主要キー抽出（無ければデフォルト） ----
  get_field(){ grep -E "^[[:space:]]+$1:" "$conf" 2>/dev/null | awk '{print $2}' | head -n1 || true; }
  env_name="$(get_field env_name)";            [ -z "${env_name}" ] && env_name="UAV"
  scenario_name="$(get_field scenario_name)";  [ -z "${scenario_name}" ] && scenario_name="uav"
  algorithm_name="$(get_field algorithm_name)";[ -z "${algorithm_name}" ] && algorithm_name="rmappo"
  movement_mode="$(get_field movement_mode)";  [ -z "${movement_mode}" ] && movement_mode="sweep"
  experiment_name="$(get_field experiment_name)"; [ -z "${experiment_name}" ] && experiment_name="uav"

  # ---- jobType（evaluation / training）を wandb-metadata.json から推定 ----
  meta="$files_dir/wandb-metadata.json"
  jobType="training"
  if [ -f "$meta" ]; then
    if command -v jq >/dev/null 2>&1; then
      jobType="$(jq -r '.jobType // .jobtype // "training"' "$meta")"
    else
      jt="$(grep -o '"jobType":[^,}]*' "$meta" | head -n1 | sed 's/.*"jobType":[[:space:]]*"\([^"]*\)".*/\1/')"
      [ -n "$jt" ] && jobType="$jt"
    fi
  fi

  # ---- 目的地を組み立て ----
  dest_dir="$ROOT/$env_name/$scenario_name/$algorithm_name/$movement_mode/$experiment_name"
  if [ "$SEPARATE_EVAL" = "1" ] && [ "$jobType" = "evaluation" ]; then
    dest_dir="$dest_dir/eval"
  fi
  dest_wandb="$dest_dir/wandb"
  dest_run="$dest_wandb/$run_base"

  # 既に目的地にいる run はスキップ
  if [ "$run_dir" = "$dest_run" ]; then
    echo "[SKIP] already placed: $run_dir"
    ((skipped++))
    continue
  fi

  # 同名があれば枝番を振る
  if [ -e "$dest_run" ]; then
    i=2
    while [ -e "${dest_run}_$i" ]; do ((i++)); done
    dest_run="${dest_run}_$i"
  fi

  echo "[PLAN] $run_dir  -->  $dest_run"
  if [ "$DRYRUN" = "0" ]; then
    mkdir -p "$dest_wandb"
    mv "$run_dir" "$dest_run"
    ((moved++))
  fi
done < <(find "$ROOT" -type f -path "*/wandb/run-*/files/config.yaml" -print0)

echo "---- summary ----"
echo "moved : $moved"
echo "skipped: $skipped"
echo "DRYRUN=$DRYRUN  (0なら実移動)"
echo "SEPARATE_EVAL=$SEPARATE_EVAL  (1なら eval/ に振り分け)"
