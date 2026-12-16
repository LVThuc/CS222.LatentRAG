# LatentRAG — Live Demo, Real-Dataset Benchmark & Slide Seminar (CS222)

Repository gọn nhẹ phục vụ thuyết trình seminar **Agentic RAG & LatentRAG** dựa trên paper NeurIPS 2026:
**[LatentRAG: Latent Reasoning and Retrieval for Efficient Agentic RAG](https://arxiv.org/abs/2605.06285)** (*Yijia Zheng & Marcel Worring, University of Amsterdam*).

Repository đã được tinh gọn để chỉ giữ lại đúng các thành phần cần thiết cho:
1. **Live Demo** so sánh trực tiếp **Search-R1 (7B)** vs. **LatentRAG (7B)** trên toàn bộ **Wikipedia 2018** (21M đoạn văn) chỉ với **1 GPU 24 GiB**.
2. **Real-Dataset Experiment** đo **Exact Match (EM)**, **F1**, **Retrieval Success** và **Latency (Avg / P50 / P95)** của Search-R1 vs. LatentRAG trên các bộ benchmark thật trong paper (FlashRAG: Bamboogle, HotpotQA, 2WikiMultiHopQA, MuSiQue, NQ, TriviaQA, PopQA).
3. **Slide thuyết trình & Kịch bản** (LaTeX Beamer, giao diện UIT, 20 slides).

<p align="center">
  <img src="assets/framework.png" width="95%" alt="LatentRAG Framework" />
</p>

---

## 1. Cấu trúc thư mục

```text
latentrag/
├── demo/                     # Backend live demo & benchmark trên 1 GPU
│   ├── prepare.sh            # Setup trọn gói từ đầu (venv + tải weights/Wiki18 + build IVF + start)
│   ├── setup.sh              # Tạo uv venv (demo-env) và cài packages
│   ├── start.sh              # Compile scan.so + build offsets + chạy FastAPI server (port 8081)
│   ├── warmup.sh             # Warmup model & OS page cache trước khi thuyết trình
│   ├── smoke.sh / smoke.cu   # Smoke test CUDA và static HTTP
│   ├── models.py             # Tải pinned checkpoints & Wiki18 shards (có resume + SHA-256)
│   ├── manifest.json         # Danh sách weights: Qwen2.5-7B, LatentRAG adapter, Search-R1, Qwen3-Emb-0.6B
│   ├── wiki.json             # Danh sách 211 FP16 embedding shards + Wiki18 corpus
│   ├── index.py / build_ivf.py / scan.c / bench_ivf.py   # IVF routing + FP32 cosine rerank
│   ├── engine.py             # Inference engine chạy chung Search-R1 & LatentRAG trên 1 GPU
│   ├── server.py             # FastAPI NDJSON streaming server (127.0.0.1:8081)
│   ├── check.py              # Kiểm tra nhanh cả 2 model qua API
│   └── eval_benchmark.py     # Chạy experiment đo EM / F1 / Retrieval Success / Latency trên dataset thật
├── visualizer/
│   └── index.html            # Giao diện Web UI (live với server.py hoặc simulation độc lập)
├── src/                      # Chỉ giữ đúng 6 module lõi từ repo gốc (LatentRAG, Encoder, EM/F1 utils)
├── latentrag-slides/         # Slide Beamer hoàn chỉnh (20 slides) + PDF + file ZIP cho Overleaf
└── assets/                   # Hình gốc từ paper
```

---

## 2. Yêu cầu hệ thống

Chạy trên máy Linux `x86_64` có CUDA (ví dụ máy thuê GPU):

- **GPU:** 1× GPU tối thiểu **24 GiB VRAM** (RTX 3090 / 4090 / A5000 / L4 / A100 / H100).
- **RAM:** tối thiểu **64 GiB** (để giữ checkpoint inactive trên host RAM khi chuyển mode và cache các shard Wiki18).
- **Ổ cứng trống:** tối thiểu **180 GiB** (~103 GB dữ liệu tải về gồm weights Qwen2.5-7B, Search-R1-7B, LatentRAG adapter, Qwen3-Embedding-0.6B, corpus Wiki18 và 211 embedding shards).
- **Công cụ hệ thống:** `uv`, `curl`, `unzip`, `gcc` (hỗ trợ OpenMP, AVX2, FMA, F16C).

---

## 3. Setup môi trường & Dữ liệu

### Cách nhanh (1 lệnh trọn gói từ máy trắng)

Chạy từ thư mục gốc của repo:

```bash
bash demo/prepare.sh
```

Lệnh này tự động thực hiện tuần tự:
1. Tạo môi trường ảo `demo-env` (Python 3.11) bằng `uv` và cài đúng phiên bản gói trong `demo/requirements.lock`.
2. Tải song song toàn bộ checkpoints (`manifest.json`) và corpus + 211 shards Wiki18 (`wiki.json`) có kiểm tra SHA-256. Nếu đứt mạng giữa chừng, chỉ cần **chạy lại đúng lệnh trên để resume**.
3. Giải nén `models/wiki/retrieval-corpus/wiki18_100w.zip`.
4. Build chỉ mục IVF (`models/wiki/ivf.npz`, 16.384 cụm cầu) bằng GPU (~6 GiB VRAM).
5. Compile C scanner (`demo/scan.so`), build byte offsets (`models/wiki/wiki18_100w.offsets`) và khởi động server demo.

### Chạy từng bước riêng (nếu muốn kiểm soát hoặc cập nhật trên máy đã có dữ liệu)

```bash
# Bước 1: Kiểm tra nhanh CUDA và static HTTP (tùy chọn)
bash demo/smoke.sh

# Bước 2: Tạo venv và cài dependencies
bash demo/setup.sh

# Bước 3: Tải weights (Search-R1, Qwen2.5-7B, LatentRAG adapter, Qwen3-Emb-0.6B)
python3 demo/models.py

# Bước 4: Tải Wiki18 corpus + 211 FP16 embedding shards và giải nén
WIKI_ONLY=1 python3 demo/models.py
unzip -n models/wiki/retrieval-corpus/wiki18_100w.zip -d models/wiki

# Bước 5: Build IVF index cho truy xuất nhanh trên CPU + FP32 cosine rerank
demo-env/bin/python demo/build_ivf.py
```

---

## 4. Chạy Live Demo

### 4.1. Khởi động backend trên máy GPU

```bash
bash demo/start.sh
```

Server lắng nghe tại `http://127.0.0.1:8081` (chỉ bind loopback để bảo mật).

### 4.2. Kiểm tra & Warmup trước giờ thuyết trình

Mở một terminal khác trên máy GPU và chạy:

```bash
# Kiểm tra nhanh cả 2 pipeline (Search-R1 & LatentRAG) với cùng 1 câu multi-hop
python3 demo/check.py

# Warmup model + đọc trước 1 byte/page để nạp OS page cache cho toàn bộ 211 shards
bash demo/warmup.sh
```

> **Mẹo:** Chạy `bash demo/warmup.sh` một lần trước khi lên thuyết trình để tránh độ trễ disk page-fault ở câu hỏi đầu tiên.

### 4.3. Mở giao diện Demo trên laptop thuyết trình (SSH Tunnel)

Trên máy tính cá nhân của bạn, mở SSH tunnel tới máy GPU:

```bash
ssh -N -L 8081:127.0.0.1:8081 -p <SSH_PORT> root@<HOST>
```

Sau đó mở trình duyệt và truy cập: **`http://127.0.0.1:8081`** (chọn chế độ `CoT RAG` = Search-R1, `LatentRAG`, hoặc `Compare` để so sánh trực tiếp).

### 4.4. Tùy chỉnh Retrieval (IVF vs. Exact Search)

- Mặc định: `IVF_PROBES=128` (FAISS chọn 128/16.384 cluster gần nhất, sau đó `demo/scan.so` tính FP32 cosine chính xác trên các vector ứng viên).
- Muốn chạy **exact search toàn bộ 21M vector** (không xấp xỉ IVF):
  ```bash
  IVF_PROBES=0 bash demo/start.sh
  ```
- Muốn benchmark riêng tốc độ/recall của IVF so với exact search:
  ```bash
  source demo/env.sh && python -m demo.bench_ivf
  ```
- Chế độ **Simulation tĩnh** (không cần GPU, chỉ dùng khi không có máy GPU):
  ```bash
  python3 -m http.server 8765 --directory visualizer
  ```

---

## 5. Chạy Experiment của Paper trên Dataset thật (Search-R1 vs. LatentRAG)

Script [`demo/eval_benchmark.py`](demo/eval_benchmark.py) dùng đúng 2 model (`Search-R1-7B` và `LatentRAG-7B`) cùng kho **Wikipedia 2018** của demo để chạy đánh giá định lượng trên các bộ dữ liệu thật từ **FlashRAG** (7 benchmarks dùng trong paper):

| Dataset | Loại | Split | Số câu gốc | Gợi ý chạy |
| :--- | :--- | :--- | ---: | :--- |
| `bamboogle` | Multi-hop QA | `test` | 125 | **Khuyên dùng** — chạy full 125 câu rất nhanh |
| `hotpotqa` | Multi-hop QA | `dev` | 7.405 | `--limit 100` hoặc `200` |
| `2wikimultihopqa` | Multi-hop QA | `dev` | 12.576 | `--limit 100` |
| `musique` | Multi-hop QA | `dev` | 2.417 | `--limit 100` |
| `nq` | Single-hop QA | `test` | 3.610 | `--limit 100` |
| `triviaqa` | Single-hop QA | `test` | 11.313 | `--limit 100` |
| `popqa` | Single-hop QA | `test` | 14.267 | `--limit 100` |

### Bước 1: Tải trước dataset thật (tùy chọn — script cũng tự tải nếu chưa có)

```bash
source demo/env.sh
python demo/eval_benchmark.py --dataset bamboogle --download-only
python demo/eval_benchmark.py --dataset hotpotqa --download-only
```

Dataset được lưu tại `data/qa_data/<dataset>/<split>.jsonl`.

### Bước 2: Chạy đo Accuracy & Latency

> **Lưu ý:** Nếu `demo/start.sh` đang chạy trên GPU 24 GiB, hãy **dừng server demo trước** (`Ctrl+C`) để tránh hết VRAM khi chạy benchmark.

```bash
source demo/env.sh

# 1. Chạy FULL Bamboogle (125 câu Multi-hop thật) với IVF nhanh (probes=128)
python demo/eval_benchmark.py --dataset bamboogle --limit 0 --probes 128

# 2. Chạy mẫu 100 câu HotpotQA (Multi-hop)
python demo/eval_benchmark.py --dataset hotpotqa --limit 100 --seed 42 --probes 128

# 3. Chạy với Exact Retrieval toàn bộ 21M docs (giống thiết lập paper, chậm hơn ở bước retrieval)
python demo/eval_benchmark.py --dataset bamboogle --limit 50 --probes 0
```

### Các metric được đo & Xuất kết quả

Sau khi chạy xong, script in bảng Markdown trực tiếp lên terminal và lưu toàn bộ log từng câu hỏi + thống kê vào `results/eval_<dataset>_<tag>_p<probes>.json`:

- **EM (%):** Exact Match chuẩn MRQA (`src/utils.py::calculate_em_score`).
- **F1 (%):** Token-level F1 (`src/utils.py::calculate_f1_score`).
- **Ret.Succ (%):** Retrieval Success — tỷ lệ câu có đoạn văn truy xuất chứa đáp án chuẩn (`src/utils.py::calculate_search_success_score`).
- **Avg / P50 / P95 Latency (ms):** Độ trễ đầu-cuối mỗi câu hỏi (tách riêng **Retrieval ms** và **Generation ms**, đã loại trừ thời gian load model và có 1 câu warmup trước mỗi model).
- **Turns & Speedup:** Số lượt retrieve trung bình và hệ số tăng tốc của LatentRAG so với Search-R1.

### Số liệu tham chiếu từ Paper (Qwen2.5-7B + Qwen3-Embedding-0.6B, 1× H100)

| Benchmark | Search-R1 EM (%) | Search-R1 Lat. (ms) | LatentRAG$^\diamond$ EM (%) | LatentRAG$^\diamond$ Lat. (ms) | Giảm Latency |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Bamboogle** | 38,40 | 4.904 | **40,00** | **623** | −87,3% |
| **HotpotQA** | 43,05 | 6.589 | **46,73** | **626** | −90,5% |
| **2Wiki** | 43,27 | 6.925 | **44,89** | **704** | −89,8% |
| **MuSiQue** | 19,61 | 6.846 | **19,82** | **730** | −89,3% |
| **Average (7 bộ)** | 42,47 | 5.372 | **43,46** | **593** | **−89,0%** |

> *Ghi chú:* Trên GPU 24 GiB + CPU FP32 rerank (`demo/index.py`), thời gian tuyệt đối (ms) sẽ khác với H100 94 GB trong paper, nhưng **tỷ lệ giảm latency (~80–90%)** và **mức EM tương đương giữa LatentRAG và Search-R1** sẽ tái hiện rất rõ.

---

## 6. Slide thuyết trình & Kịch bản

Toàn bộ source LaTeX Beamer (20 slides) và file PDF đã biên dịch nằm trong thư mục [`latentrag-slides/`](latentrag-slides/):

- **Slide PDF:** [`latentrag-slides/LatentRAG_Seminar.pdf`](latentrag-slides/LatentRAG_Seminar.pdf)
- **Kịch bản nói PDF:** [`latentrag-slides/LatentRAG_KichBan.pdf`](latentrag-slides/LatentRAG_KichBan.pdf)
- **Gói nén cho Overleaf (chọn compiler `XeLaTeX`):** [`latentrag-slides/LatentRAG_Seminar_LaTeX.zip`](latentrag-slides/LatentRAG_Seminar_LaTeX.zip)

Nếu cần biên dịch lại trên máy local (yêu cầu `xelatex`):

```bash
cd latentrag-slides
# Biên dịch slide (chạy 2 lần để khớp tọa độ TikZ overlay)
xelatex -jobname=LatentRAG_Seminar main.tex
xelatex -jobname=LatentRAG_Seminar main.tex

# Biên dịch file kịch bản nói (speaker notes)
xelatex -jobname=LatentRAG_KichBan "\def\NOTESONLY{1}\input{main}"
xelatex -jobname=LatentRAG_KichBan "\def\NOTESONLY{1}\input{main}"
```

---

## Trích dẫn

```bibtex
@inproceedings{zheng2026latentrag,
  title={LatentRAG: Latent Reasoning and Retrieval for Efficient Agentic RAG},
  author={Yijia Zheng and Marcel Worring},
  booktitle={NeurIPS},
  year={2026}
}
```
