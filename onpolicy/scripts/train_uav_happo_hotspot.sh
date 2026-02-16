#!/bin/sh
# Entry script for HAPPO hotspot training (QP-only setup).

set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
exec "${SCRIPT_DIR}/train_uav_happo_hotspot_qponly.sh" "$@"
