# Codex Project Guide

## 現在の研究目的
このリポジトリでは、UAV ストリーミングにおける階層型意思決定の提案手法を検討している。いまの主眼は、リンク選択・リソース割当・QP 制御をどう組み合わせると QoE を改善できるかを整理し、論文化しやすい形で提案手法と比較手法を固定することである。

## 提案手法
- 提案手法のリンク選択は `rl_topk` ではなく `rl_all` を採用する。
- 採用理由は、`rl_topk` から `rl_all` に変更したことで QoE が向上したことと、全リンクを同一のスコアラで扱うためロジックがよりシンプルで論文化しやすいことの 2 点である。
- `rl_all` の基本方針は維持しつつ、共同研究者から出ている案として、リンクごとの MLP scorer 部分を Transformer や attention 系の構造に置き換える検討にも取り組んでいる。現状では `rl_all_temporal` などの派生実装を使い、過去のリンク観測を軽量な temporal attention で扱う方向を試している。
- 提案手法のリソース割当は `dirichlet` を用いる。
- 以前は `residual_continuous` のように一部のリソースを固定寄りに扱う案も検討していたが、現方針では採用しない。
- 現在の提案手法では、固定リソースを残さず、全リソースを RL によって決定する方針を採用する。
- reliability observation は LoS flag と推定 NLoS 確率を主に使う。throughput/capacity の標準偏差特徴量は今後は使わない方針で、`disable_reliability_std_obs` は互換用の扱いに近い。

## 比較手法
- リレーを禁止する手法: `relay_mode=off`
- 推定スループットに基づく Greedy relay selection: `link_selection_mode=greedy_best`
- リソース割当を均等割当にする手法: `time_allocation_mode=alpha_fixed` かつ `fixed_alpha=1.0`。互換エイリアスとして `equal` も存在する。
- 前ステップから得られる推定スループット情報をもとに QP を選択するヒューリスティック手法: greedy 系の QP baseline
- 上のうち、Greedy relay selection と均等リソース割当は、VTC 論文に投稿した提案手法に基づく比較手法として位置づける。

## 現在の主張
- リンク選択では `rl_all` を提案手法として採用予定である。
- `rl_all` は QoE 改善に加えて、`rl_topk` より説明しやすい構造を持つため、論文上の主張を作りやすい。
- `rl_all` の MLP scorer を Transformer / attention 系に置き換える案は、提案手法の中核である「全リンクを同一スコアラで扱う」主張を保ったまま表現力を上げる派生案として検討する。
- リソース割当では `dirichlet` により配分全体を RL で決める方針を採る。
- 重要なのは、以前の residual 的な「一部だけ学習し、一部は固定する」設計ではなく、配分全体を学習対象にする点である。
- reliability feature の解釈では、LoS / NLoS 確率情報は使うが、標準偏差特徴量を追加して不確実性まで明示的に渡す設計は採用しない。
- 比較手法は、リレーを切る、リレーだけ Greedy にする、リソースだけ均等割当にする、QP をヒューリスティックにする、というように、提案手法の各要素を切り分けて比較できる形で整理する。
- ここでは数値表を固定せず、「`rl_topk` より `rl_all` の方が良い」「固定配分ではなく全量 RL 配分を採用する」という定性的結論を共有する。

## まず見るファイル
- [onpolicy/envs/uav/env_link_hier.py](onpolicy/envs/uav/env_link_hier.py)
- [onpolicy/scripts/train_uav_linkseq_dirichlet_nostd.sh](onpolicy/scripts/train_uav_linkseq_dirichlet_nostd.sh)
- temporal attention 版を見る場合は [onpolicy/scripts/train_uav_linkseq_dirichlet_temporal_nostd.sh](onpolicy/scripts/train_uav_linkseq_dirichlet_temporal_nostd.sh) と [onpolicy/algorithms/r_mappo/algorithm/r_actor_critic.py](onpolicy/algorithms/r_mappo/algorithm/r_actor_critic.py) も参照する。
- [onpolicy/scripts/train/train_uav.py](onpolicy/scripts/train/train_uav.py)
- 参考として、Greedy baseline のロジックは [onpolicy/envs/uav/greedy.py](onpolicy/envs/uav/greedy.py) も参照する。

## Codex への依頼方針
- 以後の相談では、この文書を前提に提案手法の改善、比較手法の妥当性確認、論文用の整理を優先してほしい。
- 提案手法を説明するときは、リンク選択は `rl_all`、リソース割当は `dirichlet`、全リソースを RL で決める、という前提で議論を始めてよい。
- `rl_all_temporal` や Transformer / attention 系 scorer の相談では、標準偏差特徴量を使わず、LoS flag と推定 NLoS 確率を残す前提で考えてよい。
- 比較手法を提案するときは、上記 4 系統の baseline に対して何を比較したいのかが明確になるよう整理してほしい。
- 結果を解釈するときは、数値の良し悪しだけでなく、論文化しやすさと説明の単純さも評価軸に含めてよい。
