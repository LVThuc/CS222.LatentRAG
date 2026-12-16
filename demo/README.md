# Live demo on a single GPU

Run `bash demo/prepare.sh` from the repo root on a Linux x86-64 CUDA rental with uv, curl, unzip, gcc, OpenMP, F16C, FMA and AVX2. Budget 180 GiB disk, 24 GiB VRAM, and at least 64 GiB RAM. This fetches roughly 103 GB including the Qwen checkpoints, adapters, FlashRAG Wiki18 archive, the authors' 211 Qwen3-Embedding shards, and packages. Restart the same command to resume. For existing data and packages, use `bash demo/start.sh`.

The app listens on remote loopback only. Forward local port 8081 to remote 127.0.0.1:8081 over SSH. Keep the tunnel private. The separate static page in visualizer remains a standalone simulation when served without the API.

Search-R1 uses greedy Hugging Face decoding and the upstream question prompt. LatentRAG uses the upstream model with SDPA, the trained projector, and retriever LoRA. Both return top-three passages by exact cosine search against memory-mapped FP16 vectors, with JSONL byte offsets. The single GPU runs comparisons sequentially. The timer excludes model loading but includes retrieval and any disk page faults. These are live demo timings, not a reproduction of the paper's hardware benchmark.

Run `bash demo/smoke.sh` before startup for a CUDA and static HTTP smoke test. The standalone training config is a reference. The live app reads the downloaded checkpoint config and overrides paths.

Use `python3 demo/check.py` once the server is listening to test both models with the same question. The test requires two retrieval traces and checks for the Seine in both answers. The first request loads weights from disk. On subsequent mode changes the inactive checkpoint moves into host RAM.

For a private tunnel run `ssh -N -L 8081:127.0.0.1:8081 -p PORT root@HOST` on the presentation computer, then visit http://127.0.0.1:8081. If already connected through a tunnel using that port, use the existing tunnel.
