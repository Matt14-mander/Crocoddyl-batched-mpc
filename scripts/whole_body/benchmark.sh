#!/usr/bin/env bash
# Sequential pilot; callers opt into every larger lane count explicitly.
set -euo pipefail
cd "$(dirname "$0")/../.."
if (( $# == 0 )); then set -- 4; fi
base="artifacts/m25/bench-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$base"
for lanes in "$@"; do
    [[ "$lanes" =~ ^[1-9][0-9]*$ ]] || exit 2
    name="$base/n$lanes"
    bash scripts/whole_body/train.sh train --out "$name" --lanes "$lanes" --benchmark \
        --epochs 2 --level 2 --seed 37
    python3 scripts/whole_body/monitor.py "$name"
done
