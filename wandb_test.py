import os, wandb
api = wandb.Api()

ENTITY  = "jm8nxn-university-of-electro-communications"      # 例: "labliu" や 自分のユーザー名
PROJECT = "uavstream"     # 例: "uavstreaming_20251005"
path = f"{ENTITY}/{PROJECT}"

group_name = "uavstream_rmappo_miami_shuffle_5agents_wtj0p1-wsj0p1-stall10p0_non-tile-split_training"

# まずは group だけで存在確認
runs = api.runs(path, filters={"group": group_name})
print(len(runs), [r.name for r in runs])

# 追加で config 条件をかける（数値/文字列両対応）
filters = {
    "group": group_name,
    "config.scenario_name": "miami",
    "config.movement_mode": "shuffle",
    "$or": [
        {"config.weight_space_jitter": 0.1},
        {"config.weight_space_jitter": "0.1"},
    ],
}
runs = api.runs(path, filters=filters)
print(len(runs), [(r.name, r.state) for r in runs])
