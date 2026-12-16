#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
source demo/env.sh
gcc -O3 -march=native -fopenmp -fPIC -shared demo/scan.c -lm -o demo/scan.next.so
mv demo/scan.next.so demo/scan.so
if [ ! -s models/wiki/wiki18_100w.offsets ]; then python demo/index.py; fi
exec python -m uvicorn demo.server:app --host 127.0.0.1 --port 8081
