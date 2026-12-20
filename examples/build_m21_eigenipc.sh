#!/usr/bin/env bash
# Isolated Python extension for the pinned EigenIPC checkout under WSL.
set -euo pipefail
: "${EIPC:?EigenIPC repository root}" "${C:?phase B cache}" "${L:?Linux libs root}" "${W:?absolute private dependency directory}"
B=$(mktemp -d "$L/eipc.XXXXXX")
mkdir -p "$W/EigenIPC/PyEigenIPCExt"
cp -r "$EIPC/EigenIPC/." "$B/"
P=$B/bindings/PyEigenIPC
cp -r "$P/wrappers" "$W/EigenIPC/PyEigenIPCExt/"
cp "$P/__init__.py" "$W/EigenIPC/"
cd "$B"
printf '%s\n' src/{Client,Server,CondVar,Producer,Consumer,StringTensor}.cpp "$P"/src/*.cpp "$P/PyEigenIPC.cpp" |
    xargs -d '\n' -n 1 -P 3 nice -n 10 g++ -std=c++17 -fPIC -O1 -DWITH_PYTHON -DIS_RELEASE=1 -DLIBRARY_NAME=EigenIPC \
    -Iinclude -Isrc -I"$P" -I"$P/include" -I"$P/src" -I"$L/lib/torch/include" -I/usr/include/eigen3 \
    -I"$C/pyb/cpython-3.11-linux-x86_64-gnu/include/python3.11" -c
g++ -shared ./*.o -pthread -lrt -o "$W/EigenIPC/PyEigenIPC.so"
PYTHONPATH="$W:${PYTHONPATH:-}" "$C/b-env/bin/python" -c 'from EigenIPC.PyEigenIPC import Producer; print(Producer)'
