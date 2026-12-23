#!/usr/bin/env bash
# Use the isolated, locally built CPU runtime. No server, container or global packages.
set -euo pipefail
ulimit -c 0
D=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$D/../.." && pwd)
C="$ROOT/.cache"
mkdir -p "$ROOT/artifacts"
OUT=$(mktemp -d "$ROOT/artifacts/a1_run_XXXXXXXX")
A=$(mktemp -d /dev/shm/go2_horizon_XXXXXXXX)
trap 'rm -rf -- "$A"' EXIT
echo "$OUT"
tar xzf "$C/a1/runtime.tgz" -C "$A"
tar xzf "$C/a1/py310.tgz" -C "$A"
if [[ ${GO2_LOCAL_NUMPY:-1} == 1 ]]; then
    mkdir -p "$A/np"
    if [[ -f "$C/a1/go2_numpy.tar" ]]; then
        tar xf "$C/a1/go2_numpy.tar" -C "$A/np"
    else
        cp -r "$C/go2/numpy" "$C/go2/numpy.libs" "$A/np/"
    fi
fi
export PYTHONMALLOC=${PYTHONMALLOC:-malloc} PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TMPDIR="$A"
export PATH="$A/python/cpython-3.10.21-linux-x86_64-gnu/bin:$PATH"
export LD_LIBRARY_PATH="$A/kd/casadi_kin_dyn:$A/prefix/usr/lib/x86_64-linux-gnu:$A/prefix/lib:$C/go2cs/casadi"
export PYTHONPATH="$A/np:$D:$C/a1/mj:$A/AugMPC:$C/a1/urdf:$A/kd:$C/a1/utils:$C/go2:$C/go2cs:$A/horizon:$C/a1/py:$A/prefix/lib/python3/dist-packages:$A/MPCHive"
cd "$A"
mkdir run
python3 -c 'from model import generate, Path; import sys; generate(Path("run"), Path(sys.argv[1]))' "$C/src/KyonRLStepping/kyonrlstepping/controllers/horizon_based/cfgs/kyon_rhc_no_wheels.yaml"
if [[ ${GO2_INDEX_COMPAT:-0} == 1 ]]; then
    python3 "$D/index_compat.py" "$A/horizon/horizon"
fi
if [[ ${1:-suite} == rlworld || ${1:-suite} == hub || ${1:-suite} == mj24 || ${1:-suite} == replay24 ]]; then
    # CPU NumPy server. Only edit this per-run extraction, not the installed sources.
    server="$A/MPCHive/mpc_hive/cluster_server/control_cluster_server.py"
    sed -i '1i from __future__ import annotations' "$server"
    sed -i '/^import torch$/d;s/torch.device("cpu"/("cpu"/' "$server"
    if ! command -v clang >/dev/null; then
        mkdir -p "$A/bin"
        ln -s "$(command -v gcc)" "$A/bin/clang"
        export PATH="$A/bin:$PATH"
    fi
fi
case "${1:-suite}" in
    suite)
        for mode in stand single walk trot; do
            python3 -u "$D/closed.py" "$A/run" --ticks 340 --modes "$mode"
            cp "$A/run/"*.json "$OUT/"
        done
        python3 -u "$D/closed.py" "$A/run" --ticks 340 --speed 0.3 --modes walk
        ;;
    rlworld|hub|replay24|mj24|a2|stress|study|worker|bench|closed|native)
        name=$1
        shift
        python3 -u "$D/$name.py" "$A/run" "$@"
        ;;
    *) exit 2 ;;
esac 2>&1 | tee "$OUT/run.log"
find "$A/run" -maxdepth 1 -type f -exec cp {} "$OUT/" \;
echo "$OUT"
