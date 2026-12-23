#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${GPU:-0}" OMP_NUM_THREADS=1
rl=${RL_ROOT:-"$HOME/workspace/Deep-Reinforcement-Learning-for-Guiding-Model-Predictive-Control-in-Legged-Manipulation"}
export PYTHONPATH="$PWD/src:$rl/scripts:$rl/source/RL_Bezier_MPC:${PYTHONPATH:-}"
git cat-file -e 'fe3f65a5fdf506178d0662b57395a2063a64d3fb^{commit}'
mkdir -p artifacts/n11
out=$(mktemp -d "$PWD/artifacts/n11/check_XXXXXX")
echo "$out"
run() {
    local name=$1
    shift
    python -u examples/train_go2_rolling.py --device cuda:0 --headless --free_contact \
      --speed .5 --out "$out/$name.json" "$@" 2>&1 | tee "$out/$name.log"
    test -s "$out/$name.json"
}
run motion --mode rule --planned --probe motion --count 5 --steps 24 --seconds 6
if [[ ${1:-} != motion ]]; then
    n10=${1:-$(cat artifacts/n10/current)}
    test -s "$n10/eval_1000000.json"
    trace=(--probe trace --mode eval --resume "$n10/policy_1000000.pt" --seed 137 --count 128 --seconds 12.8 --steps 52)
    run original "${trace[@]}"
    run planned "${trace[@]}" --planned
    python examples/go2_n11.py "$out" "$n10"
else
    python examples/go2_n11.py "$out"
fi
