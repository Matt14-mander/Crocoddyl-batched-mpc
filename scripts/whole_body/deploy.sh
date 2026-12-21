#!/usr/bin/env bash
# Private Python environment only. Never install into the Isaac Lab environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
D="$PWD/artifacts/m25-linux"
mkdir -p "$D"
for cmd in git g++ python3.11; do command -v "$cmd" >/dev/null; done
test -d /usr/include/eigen3 && test -d /usr/include/boost || {
    echo "Install libeigen3-dev and libboost-dev first" >&2
    exit 1
}
export MPC_PY="$D/venv/bin/python"
if [[ ! -x "$MPC_PY" ]]; then python3.11 -m venv "$D/venv"; fi
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
"$MPC_PY" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.2.2+cpu'
"$MPC_PY" -m pip install 'numpy==1.26.4' 'scipy==1.15.2' 'crocoddyl==3.2.1' 'libcrocoddyl==3.2.1' \
    'pin==4.0.0' 'libpinocchio==4.0.0' 'coal==3.0.3' 'cmeel-boost==1.90.0' \
    'multiprocess==0.70.16' 'dill==0.3.8' 'psutil==5.9.8' tensorboard
"$MPC_PY" -m pip check
fetch_pinned() {
    local repo="$1" rev="$2" dest="$D/$1"
    if [[ ! -d "$dest/.git" ]]; then
        git init -q "$dest"
        git -C "$dest" remote add origin "https://github.com/AndrePatri/$repo.git"
    fi
    if [[ "$(git -C "$dest" rev-parse --verify HEAD 2>/dev/null || true)" != "$rev" ]]; then
        git -C "$dest" fetch --depth=1 origin "$rev"
        git -C "$dest" checkout --detach "$rev"
    fi
    test "$(git -C "$dest" rev-parse HEAD)" = "$rev"
    test -z "$(git -C "$dest" status --porcelain --untracked-files=no)"
}
fetch_pinned MPCHive 9791f8b6215dbb044431cceaa95c4745aa2aadb9
fetch_pinned EigenIPC 7c1c3ecd08716e61ed164a6e0bb788aa716705ca
export C="$D" L="$D" W="$D/ipc" EIPC="$D/EigenIPC"
bash examples/build_m21_eigenipc.sh
"$MPC_PY" -m pip freeze > "$D/installed.txt"
bash scripts/whole_body/train.sh check
