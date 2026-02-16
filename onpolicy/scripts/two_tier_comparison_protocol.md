# Two-Tier Comparison Protocol (rIPPO Baseline)

## Goal
- Identify methods that can outperform recurrent IPPO (`ippo`) under stall-heavy QoE.
- Prioritize `stall_penalty`; break ties with `QoE` then `temporal_jitter_penalty`.

## Tier-1 (Immediate)
- Prime candidates:
  - `hatrpo`, `happo`, `rmappo`, `ippo`, `idqn`
- Environments:
  - `eq-div-qp`, `non-relay-qp`, `maxmin-qp`, `non-tile-split`
- Script:
  - `onpolicy/scripts/train_uav_phase1_qponly_compare.sh`
- Seeds:
  - `1..3`

## Tier-2 (Extended)
- Prime candidates:
  - `iqn`, `cvar_dqn`, `lagppo`
- Environments:
  - `eq-div-qp`, `non-relay-qp`, `maxmin-qp`, `non-tile-split`
- Script:
  - `onpolicy/scripts/train_uav_phase2_qponly_extended.sh`
- Seeds:
  - `1..3`

## Future Joint-Learning Tier
- Candidate family:
  - `happo/hatrpo` (primary), `qmix/wqmix` (future extension)
- Current repository status:
  - `qmix/wqmix` not implemented yet; keep as roadmap baseline.

## Required Metrics
- `stats/stall_penalty`
- `stats/QoE`
- `stats/temporal_jitter_penalty`
- `stats/sent_completion_count`
- `stats/transmission_rate`

## Ranking Rule
1. Lower `stall_penalty` is better.
2. If within 2% relative gap, higher `QoE` wins.
3. If still tied, lower `temporal_jitter_penalty` wins.
4. Use completion count and throughput as supporting evidence only.
