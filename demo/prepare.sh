#!/usr/bin/env bash
# Run from a fresh checkout on the rental, with uv, curl, unzip, and gcc installed.
set -euo pipefail
cd "$(dirname "$0")/.."
bash demo/setup.sh
python3 demo/models.py &
models_pid=$!
WIKI_ONLY=1 python3 demo/models.py
wait "$models_pid"
unzip -n models/wiki/retrieval-corpus/wiki18_100w.zip -d models/wiki
bash demo/start.sh
