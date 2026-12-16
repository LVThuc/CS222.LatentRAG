#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'if [[ -n ${pid:-} ]]; then kill "$pid" 2>/dev/null || true; fi; rm -rf "$tmp"' EXIT
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvcc -arch=native demo/smoke.cu -o "$tmp/score"
"$tmp/score"
python3 -m http.server 8081 --directory visualizer --bind 127.0.0.1 >"$tmp/http.log" 2>&1 &
pid=$!
sleep 1
kill -0 "$pid"
curl -fsS http://127.0.0.1:8081/ | cmp - visualizer/index.html
echo 'Visualizer HTTP check passed'
