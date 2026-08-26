#!/usr/bin/env python3
"""Run the fixed paired 128-episode Proposed/DDPG evaluation from a bound contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

try:
    from onpolicy.scripts.summarize_jsas_ddpg_baseline import _write_csv, summarize
except ImportError:  # Direct execution from onpolicy/scripts.
    from summarize_jsas_ddpg_baseline import _write_csv, summarize


SEEDS = (1, 2, 3, 4, 5)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _checkpoint_manifest(model_dir: Path, algorithm: str) -> dict:
    model_dir = model_dir.expanduser().resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Missing checkpoint directory: {model_dir}")
    required = [
        *(f"actor_agent{agent_id}.pt" for agent_id in range(21)),
        *(f"critic_agent{agent_id}.pt" for agent_id in range(21)),
    ]
    if algorithm == "rmappo_ddpg_alloc":
        required.append("allocator_ddpg.pt")
    missing = [name for name in required if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{model_dir}: missing required checkpoints {missing}")
    files = {
        path.name: {"sha256": _sha256(path), "size": path.stat().st_size}
        for path in sorted(model_dir.glob("*.pt"))
        if path.is_file()
    }
    return {"model_dir": str(model_dir), "algorithm_name": algorithm, "files": files}


def _ddpg_model_dir(binding: dict, seed: int) -> tuple[Path, dict]:
    marker_path = Path(binding["terminal_marker"]).expanduser().resolve()
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    expected = {"status": "completed", "seed": seed, "environment_steps": 10_000_000}
    for key, value in expected.items():
        if marker.get(key) != value:
            raise ValueError(
                f"{marker_path}: expected {key}={value!r}, got {marker.get(key)!r}"
            )
    model = Path(marker["model_path"]).expanduser().resolve()
    if _sha256(model) != marker.get("model_sha256"):
        raise ValueError(f"DDPG terminal model hash mismatch: {model}")
    return model.parent, marker


def _common_args(seed: int, results_root: Path, summary_path: Path, model_dir: Path) -> list[str]:
    return [
        "--use_wandb",
        "--env_name", "uavstream_journal",
        "--movement_mode", "ts",
        "--bitrate_profile", "scene3",
        "--time_allocation_mode", "dirichlet",
        "--relay_mode", "on",
        "--tile_split_mode", "split",
        "--link_selection_mode", "rl_score",
        "--num_agents", "10",
        "--seed", str(seed),
        "--n_training_threads", "1",
        "--n_rollout_threads", "1",
        "--episode_length", "200",
        "--num_env_steps", "10000000",
        "--gain", "0.05",
        "--use_feature_normalization",
        "--hidden_size", "128",
        "--lr", "0.00015",
        "--critic_lr", "0.0001",
        "--ppo_epoch", "4",
        "--num_mini_batch", "4",
        "--clip_param", "0.2",
        "--max_grad_norm", "5.0",
        "--entropy_coef", "0.01",
        "--actor_layer_N", "2",
        "--critic_layer_N", "2",
        "--use_centralized_V",
        "--gae_lambda", "0.97",
        "--weight_temp_jit", "0.4",
        "--weight_space_jit", "1.0",
        "--stall_penalty", "15.0",
        "--uav_speed_mps", "5.0",
        "--total_bandwidth", "20000000.0",
        "--uav_tx_psd_mw_per_mhz", "5.0",
        "--eval_only",
        "--eval_episodes", "128",
        "--n_eval_rollout_threads", "8",
        "--eval_seed_base", str(seed * 50000),
        "--eval_summary_json_path", str(summary_path),
        "--model_dir", str(model_dir),
        "--results_root", str(results_root),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--train-entrypoint",
        type=Path,
        default=Path(__file__).resolve().parent / "train" / "train.py",
    )
    args = parser.parse_args()
    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    if contract.get("schema_version") != 1 or contract.get("seeds") != list(SEEDS):
        raise ValueError("Evaluation contract must bind schema_version=1 and seeds 1-5.")
    output_root = args.output_root.expanduser().resolve()
    paired_summary_path = output_root / "paired_summary.json"
    paired_csv_path = output_root / "paired_seed_metrics.csv"
    evaluation_manifest_path = output_root / "evaluation_manifest.json"
    for path in (paired_summary_path, paired_csv_path, evaluation_manifest_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite evaluation artifact: {path}")

    for method, algorithm in (("proposed", "rmappo"), ("ddpg", "rmappo_ddpg_alloc")):
        for seed in SEEDS:
            binding = contract[method][str(seed)]
            terminal_marker = None
            if method == "ddpg":
                model_dir, terminal_marker = _ddpg_model_dir(binding, seed)
            else:
                model_dir = Path(binding["model_dir"]).expanduser().resolve()
            manifest = _checkpoint_manifest(model_dir, algorithm)
            method_root = output_root / method / f"seed{seed}"
            summary_path = method_root / "evaluation_summary.json"
            manifest_path = method_root / "checkpoint_manifest.json"
            command_path = method_root / "effective_command.json"
            for path in (summary_path, manifest_path, command_path):
                if path.exists():
                    raise FileExistsError(f"Refusing to overwrite evaluation artifact: {path}")
            _atomic_json(manifest_path, manifest)
            command = [
                args.python,
                str(args.train_entrypoint.resolve()),
                "--algorithm_name", algorithm,
                "--experiment_name", f"jsas-{method}-paired-reeval",
                *_common_args(
                    seed,
                    method_root / "runner-output",
                    summary_path,
                    model_dir,
                ),
            ]
            if method == "ddpg":
                command.extend(
                    [
                        "--ddpg_actor_lr", "0.0003",
                        "--ddpg_critic_lr", "0.0003",
                        "--ddpg_buffer_size", "200000",
                        "--ddpg_batch_size", "256",
                        "--ddpg_learning_starts", "10000",
                        "--ddpg_train_interval", "1",
                        "--ddpg_gradient_steps", "1",
                        "--ddpg_tau", "0.005",
                        "--ddpg_exploration_noise", "0.1",
                    ]
                )
            _atomic_json(command_path, {"argv": command})
            subprocess.run(command, check=True)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary.update(
                {
                    "method": method,
                    "checkpoint_manifest_path": str(manifest_path),
                    "checkpoint_manifest_sha256": _sha256(manifest_path),
                    "source_binding": binding,
                    "terminal_marker": terminal_marker,
                }
            )
            _atomic_json(summary_path, summary)

    paired_summary = summarize(output_root)
    _atomic_json(paired_summary_path, paired_summary)
    _write_csv(paired_csv_path, paired_summary)
    evaluation_summaries = {
        f"{method}_seed{seed}": {
            "path": str(output_root / method / f"seed{seed}" / "evaluation_summary.json"),
            "sha256": _sha256(
                output_root / method / f"seed{seed}" / "evaluation_summary.json"
            ),
        }
        for method in ("proposed", "ddpg")
        for seed in SEEDS
    }
    _atomic_json(
        evaluation_manifest_path,
        {
            "schema_version": 1,
            "status": "completed",
            "contract_path": str(args.contract.resolve()),
            "contract_sha256": _sha256(args.contract.resolve()),
            "paired_summary": {
                "path": str(paired_summary_path),
                "sha256": _sha256(paired_summary_path),
            },
            "paired_seed_metrics": {
                "path": str(paired_csv_path),
                "sha256": _sha256(paired_csv_path),
            },
            "evaluation_summaries": evaluation_summaries,
        },
    )


if __name__ == "__main__":
    main()
