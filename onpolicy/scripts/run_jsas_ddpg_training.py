#!/usr/bin/env python3
"""Run one bound JSAS DDPG seed and emit a deterministic terminal marker."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

for candidate in Path(__file__).resolve().parents:
    if (candidate / "onpolicy" / "__init__.py").exists():
        sys.path.insert(0, str(candidate))
        break

from onpolicy.scripts.train import train


def _argument_value(argv, name):
    try:
        return argv[argv.index(name) + 1]
    except (ValueError, IndexError) as exc:
        raise ValueError(f"required forwarded argument is missing: {name}") from exc


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--completion_marker", required=True)
    known, forwarded = parser.parse_known_args(argv)
    if _argument_value(forwarded, "--algorithm_name") != "rmappo_ddpg_alloc":
        raise ValueError("JSAS DDPG wrapper accepts only --algorithm_name rmappo_ddpg_alloc")
    seed = int(_argument_value(forwarded, "--seed"))
    steps = int(_argument_value(forwarded, "--num_env_steps").replace("_", ""))
    results_root = Path(_argument_value(forwarded, "--results_root")).resolve()
    experiment_name = _argument_value(forwarded, "--experiment_name")
    train.main(forwarded)
    candidates = sorted(
        (path for path in results_root.rglob("allocator_ddpg.pt") if experiment_name in str(path)),
        key=lambda path: path.stat().st_mtime_ns,
    )
    if not candidates:
        raise RuntimeError("training returned without a discoverable allocator_ddpg.pt")
    model = candidates[-1].resolve()
    marker = Path(known.completion_marker).resolve()
    marker.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1, "status": "completed", "algorithm_name": "rmappo_ddpg_alloc",
        "seed": seed, "environment_steps": steps, "experiment_name": experiment_name,
        "model_path": str(model), "model_sha256": _sha256(model),
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    temporary = marker.with_name(f".{marker.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, marker)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
