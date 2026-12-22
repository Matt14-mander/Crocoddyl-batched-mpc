#!/usr/bin/env bash
# Run under the activated Isaac Lab environment. GPU is a physical device index.
set -euo pipefail
cd "$(dirname "$0")/.."
profile=n9
if [[ ${1:-} == --free-contact ]]; then profile=n10; shift; fi
base="$PWD/artifacts/$profile"
mkdir -p "$base"
mode=${1:-report}
case "$mode" in
  all|short)
    run=$(mktemp -d "$base/pilot_$(date +%Y%m%d_%H%M%S)_XXXX")
    ;;
  resume|report|verify)
    run=${2:-$(cat "$base/current")}
    test -d "$run"
    ;;
  *) echo "Usage: bash examples/n9.sh {all|short|resume|report|verify} [run-directory]" >&2; exit 2 ;;
esac
echo "$run"
if [[ "$mode" == report || "$mode" == verify ]]; then
    if [[ "$profile" == n10 ]]; then
        exec python examples/run_go2_n9.py "$mode" "$run" --free-contact
    fi
    exec python examples/run_go2_n9.py "$mode" "$run"
fi
export CUDA_VISIBLE_DEVICES="${GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export OMP_NUM_THREADS=1
export RL_ROOT="${RL_ROOT:-$HOME/workspace/Deep-Reinforcement-Learning-for-Guiding-Model-Predictive-Control-in-Legged-Manipulation}"
test -f "$RL_ROOT/source/RL_Bezier_MPC/RL_Bezier_MPC/envs/go2_augmpc_env.py" || {
    echo "Check RL_ROOT and the go2-torch-integration checkout" >&2
    exit 1
}
git cat-file -e 'fe3f65a5fdf506178d0662b57395a2063a64d3fb^{commit}'
python -c 'import torch, tensorboard; assert torch.cuda.device_count()==1; print(torch.__version__,torch.cuda.get_device_name())'
if [[ "$mode" == resume ]]; then mode=all; fi
printf '%s\n' "$run" > "$base/current"
nohup bash -c '
    opts=()
    if [[ "$3" == n10 ]]; then opts+=(--free-contact); fi
    python -u examples/run_go2_n9.py "$1" "$2" "${opts[@]}"
    rc=$?
    echo "${3^^}_EXIT_CODE=$rc"
    exit "$rc"
' _ "$mode" "$run" "$profile" >> "$run/train.log" 2>&1 </dev/null &
echo "PID=$!"
echo "tail -f '$run/train.log'"
