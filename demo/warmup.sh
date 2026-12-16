#!/usr/bin/env bash
# Run once after the service starts, before taking live questions.
set -euo pipefail
cd "$(dirname "$0")/.."
source demo/env.sh
python demo/check.py
python - <<'PY'
import time
from demo.index import Index
index = Index()
start = time.monotonic()
# Read one byte per page to repopulate the OS page cache after model loading.
for shard in index.shards:
    shard.view('u1').ravel()[::4096].sum()
print(f'Warmed {len(index.shards)} shards in {time.monotonic()-start:.1f} s')
PY
