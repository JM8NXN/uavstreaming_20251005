#!/usr/bin/env python3
"""Summarize the fixed five-seed JSAS Proposed-versus-DDPG comparison."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats


SEEDS = (1, 2, 3, 4, 5)
METHODS = ("proposed", "ddpg")
METRICS = (
    "eval_stats/QoE",
    "eval_stats/bitrate_reward",
    "eval_stats/temporal_jitter_penalty",
    "eval_stats/spatial_jitter_penalty",
    "eval_stats/stall_penalty",
)


def _load(input_dir: Path) -> dict[str, dict[int, dict]]:
    results: dict[str, dict[int, dict]] = {method: {} for method in METHODS}
    for method in METHODS:
        for seed in SEEDS:
            path = input_dir / method / f"seed{seed}" / "evaluation_summary.json"
            if not path.is_file():
                raise FileNotFoundError(f"Missing evaluation summary: {path}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            expected = {
                "seed": seed,
                "eval_seed_base": seed * 50000,
                "eval_episodes": 128,
                "method": method,
            }
            for key, value in expected.items():
                if payload.get(key) != value:
                    raise ValueError(
                        f"{path}: expected {key}={value!r}, got {payload.get(key)!r}"
                    )
            missing = [metric for metric in METRICS if metric not in payload]
            if missing:
                raise ValueError(f"{path}: missing metrics {missing}")
            for metric in METRICS:
                if not math.isfinite(float(payload[metric])):
                    raise ValueError(f"{path}: non-finite metric {metric}")
            results[method][seed] = payload
    return results


def _descriptive(values: np.ndarray) -> dict:
    return {
        "mean": float(np.mean(values)),
        "sample_std": float(np.std(values, ddof=1)),
        "n": int(values.size),
    }


def _sign_flip_pvalue(differences: np.ndarray) -> float:
    observed = abs(float(np.mean(differences)))
    means = [
        abs(float(np.mean(differences * np.asarray(signs, dtype=np.float64))))
        for signs in itertools.product((-1.0, 1.0), repeat=differences.size)
    ]
    return float(np.mean(np.asarray(means) >= observed - 1e-15))


def _paired(differences: np.ndarray) -> dict:
    n = differences.size
    mean = float(np.mean(differences))
    sample_std = float(np.std(differences, ddof=1))
    standard_error = sample_std / math.sqrt(n)
    half_width = float(stats.t.ppf(0.975, df=n - 1) * standard_error)
    return {
        "direction": "ddpg_minus_proposed",
        "mean_difference": mean,
        "sample_std_difference": sample_std,
        "confidence_interval_95_t": [mean - half_width, mean + half_width],
        "paired_effect_size_cohen_dz": (
            mean / sample_std if sample_std > 0.0 else None
        ),
        "two_sided_exact_sign_flip_pvalue": _sign_flip_pvalue(differences),
        "wins": int(np.count_nonzero(differences > 0.0)),
        "ties": int(np.count_nonzero(differences == 0.0)),
        "losses": int(np.count_nonzero(differences < 0.0)),
        "confirmatory_significance_claim": False,
    }


def summarize(input_dir: Path) -> dict:
    results = _load(input_dir)
    metrics = {}
    for metric in METRICS:
        proposed = np.asarray(
            [results["proposed"][seed][metric] for seed in SEEDS], dtype=np.float64
        )
        ddpg = np.asarray(
            [results["ddpg"][seed][metric] for seed in SEEDS], dtype=np.float64
        )
        differences = ddpg - proposed
        metrics[metric] = {
            "proposed": _descriptive(proposed),
            "ddpg": _descriptive(ddpg),
            "paired": _paired(differences),
            "by_seed": {
                str(seed): {
                    "proposed": float(proposed[index]),
                    "ddpg": float(ddpg[index]),
                    "ddpg_minus_proposed": float(differences[index]),
                }
                for index, seed in enumerate(SEEDS)
            },
        }
    return {
        "schema_version": 1,
        "comparison": "PPO with DDPG-based resource allocation versus Proposed",
        "seeds": list(SEEDS),
        "paired_eval_episodes_per_seed": 128,
        "metrics": metrics,
        "interpretation_boundary": (
            "Five seeds support descriptive paired evidence only; no confirmatory "
            "significance claim is authorized."
        ),
    }


def _write_csv(path: Path, summary: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("metric", "seed", "proposed", "ddpg", "ddpg_minus_proposed"))
        for metric in METRICS:
            for seed in SEEDS:
                row = summary["metrics"][metric]["by_seed"][str(seed)]
                writer.writerow((metric, seed, row["proposed"], row["ddpg"], row["ddpg_minus_proposed"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.output_json, args.output_csv):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite report: {path}")
    summary = summarize(args.input_dir)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_csv(args.output_csv, summary)
    print(json.dumps(summary["metrics"]["eval_stats/QoE"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
