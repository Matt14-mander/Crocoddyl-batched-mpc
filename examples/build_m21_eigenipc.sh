#!/usr/bin/env bash
# Isolated Python extension for the pinned EigenIPC checkout under WSL.
set -euo pipefail
: "${EIPC:?EigenIPC repository root}" "${C:?phase B cache}" "${L:?Linux libs root}" "${W:?absolute private dependency directory}"
B=$(mktemp -d "$L/eipc.XXXXXX")
PY=${MPC_PY:-"$C/b-env/bin/python"}
HEADERS=$("$PY" -c 'import sysconfig; print(sysconfig.get_path("include"))')
TORCH_HEADERS=$("$PY" -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent/"include")')
mkdir -p "$W/EigenIPC/PyEigenIPCExt"
cp -r "$EIPC/EigenIPC/." "$B/"
P=$B/bindings/PyEigenIPC
cp -r "$P/wrappers" "$W/EigenIPC/PyEigenIPCExt/"
cp "$P/__init__.py" "$W/EigenIPC/"
cd "$B"
printf '%s\n' src/{Client,Server,CondVar,Producer,Consumer,StringTensor}.cpp "$P"/src/*.cpp "$P/PyEigenIPC.cpp" |
    xargs -d '\n' -n 1 -P 3 nice -n 10 g++ -std=c++17 -fPIC -O1 -DWITH_PYTHON -DIS_RELEASE=1 -DLIBRARY_NAME=EigenIPC \
    -Iinclude -Isrc -I"$P" -I"$P/include" -I"$P/src" -I"$TORCH_HEADERS" -I/usr/include/eigen3 \
    -I"$HEADERS" -c
g++ -shared ./*.o -pthread -lrt -o "$W/EigenIPC/PyEigenIPC.so"
PYTHONPATH="$W:${PYTHONPATH:-}" "$PY" -c 'from EigenIPC.PyEigenIPC import Producer; print(Producer)'
