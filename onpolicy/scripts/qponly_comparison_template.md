# QP-Only Comparison Template (HATRPO vs HAPPO)

## Scope
- Experiments: `eq-div-qp`, `non-relay-qp`, `maxmin-qp`, `non-tile-split`
- Algorithms: `hatrpo`, `happo`
- Priority: stall avoidance first, then QoE/smoothness.

## Required Metrics
- `stats/stall_penalty`
- `stats/QoE`
- `stats/temporal_jitter_penalty`
- `stats/sent_completion_count`
- `stats/transmission_rate`

## Aggregation
- Use same seed set for both algorithms.
- For each `(experiment, algorithm)`, report:
  - mean across seeds
  - std across seeds
  - best seed value

## Ranking Rule
1. Lower `stall_penalty` is always better.
2. If `stall_penalty` is within 2% relative gap, compare `QoE` (higher better).
3. If still tied, compare `temporal_jitter_penalty` (lower better).
4. Use `sent_completion_count` and `transmission_rate` as supporting evidence.

## Report Format
- Table 1: per-experiment summary (HATRPO vs HAPPO).
- Table 2: overall rank count (wins / ties / losses by experiment).
- Notes:
  - Mark unstable runs (NaN loss, diverged reward).
  - Call out cases where low stall came from overly conservative low-quality QP.
