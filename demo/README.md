# Live demo on a single GPU

Run `bash demo/prepare.sh` from the repo root on a Linux x86-64 CUDA rental with uv, curl, unzip, gcc, OpenMP, F16C, FMA and AVX2. Budget 180 GiB disk, 24 GiB VRAM, and at least 64 GiB RAM. This fetches roughly 103 GB including the Qwen checkpoints, adapters, FlashRAG Wiki18 archive, the authors' 211 Qwen3-Embedding shards, and packages. Restart the same command to resume. For existing data and packages, use `bash demo/start.sh`.

The app listens on remote loopback only. Forward local port 8081 to remote 127.0.0.1:8081 over SSH. Keep the tunnel private. The separate static page in visualizer remains a standalone simulation when served without the API.

Search-R1 uses greedy Hugging Face decoding and the upstream question prompt. LatentRAG uses the upstream model with SDPA, the trained projector, and retriever LoRA. Both use IVF routing and exact cosine scoring on shortlisted FP16 vectors, with JSONL byte offsets. The overall retrieval is approximate. The single GPU runs comparisons sequentially. The timer excludes model loading but includes retrieval and any disk page faults. These are live demo timings, not a reproduction of the paper's hardware benchmark.

Run `bash demo/smoke.sh` before startup for a CUDA and static HTTP smoke test. The standalone training config is a reference. The live app reads the downloaded checkpoint config and overrides paths.

Use `python3 demo/check.py` once the server is listening to test both models with the same question. The test requires two retrieval traces and checks for the Seine in both answers. The first request loads weights from disk. On subsequent mode changes the inactive checkpoint moves into host RAM.

For a private tunnel run `ssh -N -L 8081:127.0.0.1:8081 -p PORT root@HOST` on the presentation computer, then visit http://127.0.0.1:8081. If already connected through a tunnel using that port, use the existing tunnel.

## Retrieval

The GPU builder trains 16,384 spherical clusters on a deterministic sample of one in forty documents, assigns each vector to one list and writes centers, offsets, document IDs and shard lengths to `models/wiki/ivf.npz`. It reuses the original FP16 vectors. Rebuild after changing the corpus, embeddings or shard ordering. On an existing installation, run `bash demo/setup.sh` and `demo-env/bin/python demo/build_ivf.py` before starting the service. Allow about 6 GiB free GPU memory during the build.

FAISS selects 128 clusters per query by inner product. A multithreaded CPU kernel computes FP32 cosine scores over the original rows in those clusters. All results include the time to read the matching JSONL passages. On a cold machine, page faults may slow down the first requests.

Set `IVF_PROBES=0 bash demo/start.sh` for exhaustive retrieval. Missing IVF data also selects exhaustive search. Set a positive probe count up to 16384 to tune the speed and recall tradeoff. The server needs to be restarted after changing the index or probe count.

Run `source demo/env.sh && python -m demo.bench_ivf` from the repository root after compiling the scanner with the startup script. This compares warm retrieval with exhaustive search for 16 English and Vietnamese text queries. It excludes encoding and does not measure latent query recall or answer accuracy.

Before presenting, run `bash demo/warmup.sh` once on the rental while the service is idle. It exercises both models with the check question and reads one byte per vector data page to restore the OS file cache after model loading. This takes extra time up front and does not lock pages in memory.
