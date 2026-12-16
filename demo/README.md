# Rental smoke test
From the repository root on a Linux NVIDIA CUDA development image with uv, curl and Python 3:
- Run `bash demo/smoke.sh` to check CUDA dot products and serve the simulator briefly on loopback port 8081.
- Run `bash demo/setup.sh` to install the starter environment. Append `--models` to fetch about 50 GB of pinned model files. Repeat to resume interrupted downloads. WORKERS defaults to 12.
- Run `python3 -m http.server 8081 --bind 127.0.0.1 --directory visualizer` and forward port 8081 over SSH to view the simulation.

The training config is an upstream reference. Its original data paths need overrides. No corpus is fetched. Model integration, inference, and full installation remain untested. The browser trace is scripted.
