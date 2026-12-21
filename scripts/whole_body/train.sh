#!/usr/bin/env bash
# Usage: ISAAC_PY=/absolute/python bash scripts/whole_body/train.sh train --epochs 3
set -euo pipefail
cd "$(dirname "$0")/../.."
D="$PWD/artifacts/m25-linux"
mode=${1:-check}
if (($#)); then shift; fi
case "$mode" in
    deploy) exec bash scripts/whole_body/deploy.sh ;;
    run) bash scripts/whole_body/deploy.sh; mode=train ;;
    train|check|native) ;;
    *) echo "Use deploy, check, native, train or run" >&2; exit 2 ;;
esac
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPC_PY=${MPC_PY:-"$D/venv/bin/python"}
export MPC_PATH="${M25_DEPS:-$D/ipc:$D/MPCHive}:${M25_SRC:-$PWD/src}:$PWD/examples"
[[ -x "$MPC_PY" ]] || { echo "Run deploy first" >&2; exit 2; }
if (( $(ulimit -Sn) < 8192 )); then ulimit -Sn 8192; fi
PYTHONPATH="$MPC_PATH" "$MPC_PY" -c 'from whole_body_m25 import initializers; print("G4 payloads", sorted(initializers()[2]))'
if [[ "$mode" = native ]]; then exit 0; fi
: "${ISAAC_PY:?Set ISAAC_PY to the executable in your Isaac Lab 4.5-compatible environment}"
[[ -x "$ISAAC_PY" ]]
PYTHONPATH="$PWD/src:${PYTHONPATH:-}" "$ISAAC_PY" -c 'from isaaclab.app import AppLauncher; import torch, scipy; print("Isaac imports OK")'
if [[ "$mode" = check ]]; then exit 0; fi
exec "$MPC_PY" scripts/whole_body/launch.py "$@"
