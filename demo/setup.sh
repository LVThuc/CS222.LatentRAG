#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x demo-env/bin/python ]]; then
    uv venv --python 3.11 demo-env
fi
uv pip install --python demo-env/bin/python -r demo/requirements.lock
demo-env/bin/python -c 'import torch; print(torch.cuda.get_device_name(), torch.ones(1,device="cuda").item())'
if [[ ${1:-} == --models ]]; then
    demo-env/bin/python demo/models.py
fi
