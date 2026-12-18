#!/usr/bin/env bash
# WSL2 cgroup v1. Run via sudo from the repository root with H1's environment.
set -euo pipefail
: "${SUDO_UID:?run through sudo from a non-root account}"
: "${SUDO_GID:?missing original group}"
: "${H1_PYTHONPATH:?pass the frozen H1 PYTHONPATH}"
: "${H1_LIBS:?pass H1 library paths}"
test "$SUDO_UID" != 0
test "$(cat /sys/devices/system/cpu/cpu6/topology/thread_siblings_list)" = 6-7
cg=/sys/fs/cgroup/cpuset/go2-h2
mkdir "$cg"
trap 'rmdir "$cg"' EXIT
echo 0 > "$cg/cpuset.mems"
echo 6-7 > "$cg/cpuset.cpus"
echo 1 > "$cg/cpuset.cpu_exclusive"
(
    echo "$BASHPID" > "$cg/tasks"
    ulimit -c 0
    exec setpriv --reuid="$SUDO_UID" --regid="$SUDO_GID" --init-groups --reset-env env \
        PYTHONPATH="$H1_PYTHONPATH" LD_LIBRARY_PATH="$H1_LIBS" \
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        PYTHONDONTWRITEBYTECODE=1 TMPDIR=/dev/shm PYTHONFAULTHANDLER=1 \
        taskset -c 6 .cache/b-env/bin/python -u examples/go2_z1_b92f2h2c.py "${1:?new output directory}"
)
