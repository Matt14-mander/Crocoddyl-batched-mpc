#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
rl=${RL_ROOT:-"$HOME/workspace/Deep-Reinforcement-Learning-for-Guiding-Model-Predictive-Control-in-Legged-Manipulation"}
export PYTHONPATH="$PWD/src:$rl/scripts:$rl/source/RL_Bezier_MPC:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
git cat-file -e 'fe3f65a^{commit}'
test -f "$rl/source/RL_Bezier_MPC/RL_Bezier_MPC/envs/go2_augmpc_env.py" || {
    echo "Set RL_ROOT to the RL_Bezier_MPC integration checkout" >&2
    exit 1
}
out=artifacts/n8/run_$(date +%Y%m%d_%H%M%S)
mkdir -p artifacts/n8
mkdir "$out"
echo "$PWD/$out"
run() {
    local name=$1
    shift
    python -u examples/train_go2_rolling.py --headless --device cuda:0 --seed 37 \
        --seconds 6 --scale "${SCALE:-.2}" --speed "${SPEED:-.1}" \
        --out "$out/$name.json" "$@" 2>&1 | tee "$out/$name.log"
    test -s "$out/$name.json"
}
run train --count 512 --steps 200
python examples/audit_go2_rolling.py "$out/train.pt" | tee "$out/audit.log"
run random --mode random --count 128 --steps 24
run eval --mode eval --resume "$out/train.pt" --count 128 --steps 24
python - "$out" <<'PY'
import json, sys
from pathlib import Path
for name in ("train", "random", "eval"):
    data = json.loads((Path(sys.argv[1]) / (name + ".json")).read_text())
    assert data["transitions"] == (102400 if name == "train" else 3072)
    print(name, {k: data[k] for k in ("progress", "velocity_error", "terminated", "usable", "transitions_s")})
PY
