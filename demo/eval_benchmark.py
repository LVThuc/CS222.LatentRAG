"""Benchmark Search-R1 vs. LatentRAG on real FlashRAG QA datasets (single GPU).

Reuses the exact live demo models (`demo/engine.py`) and Wikipedia 2018 index
(`demo/index.py`) so latency and accuracy can be reproduced directly on a single
24 GiB GPU rental without needing the multi-H100 upstream cluster.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASETS: dict[str, str] = {
    "bamboogle": "test",
    "hotpotqa": "dev",
    "2wikimultihopqa": "dev",
    "musique": "dev",
    "nq": "test",
    "triviaqa": "test",
    "popqa": "test",
}

HF_BASE = "https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets/resolve/main"
WARMUP_QUESTION = "Which river flows through the capital of France?"


def ensure_dataset(name: str, data_dir: Path) -> Path:
    split = DATASETS[name]
    dest = data_dir / name / f"{split}.jsonl"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{HF_BASE}/{name}/{split}.jsonl"
    print(f"[download] Fetching {url} -> {dest}", flush=True)
    tmp = dest.with_suffix(".jsonl.tmp")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def load_samples(path: Path, limit: int, seed: int, shuffle: bool) -> list[dict]:
    samples = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            golds = row.get("golden_answers", [])
            if isinstance(golds, str):
                golds = [golds]
            samples.append(
                {
                    "id": str(row.get("id", idx)),
                    "question": row["question"].strip(),
                    "golden_answers": golds,
                }
            )
    if limit > 0 and limit < len(samples):
        if shuffle:
            rng = random.Random(seed)
            samples = rng.sample(samples, limit)
        else:
            samples = samples[:limit]
    return samples


def ensure_runtime_artifacts() -> None:
    scan_so = ROOT / "demo" / "scan.so"
    if not scan_so.exists():
        print("[setup] Compiling demo/scan.so ...", flush=True)
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-march=native",
                "-fopenmp",
                "-fPIC",
                "-shared",
                str(ROOT / "demo" / "scan.c"),
                "-lm",
                "-o",
                str(scan_so),
            ],
            check=True,
        )
    offsets = ROOT / "models" / "wiki" / "wiki18_100w.offsets"
    if not offsets.exists() or offsets.stat().st_size == 0:
        print("[setup] Building models/wiki/wiki18_100w.offsets ...", flush=True)
        from demo.index import build_offsets

        build_offsets()


def run_one(engine, mode: str, question: str) -> dict:
    answer = ""
    error = None
    total_s = 0.0
    search_start: float | None = None
    retrieval_s = 0.0
    turns = 0
    passages: list[str] = []

    def callback(label: str, value, elapsed: float) -> None:
        nonlocal answer, error, total_s, search_start, retrieval_s, turns
        if label == "Tokens":
            return
        if label == "Searching":
            search_start = elapsed
            turns += 1
        elif label == "Results":
            if search_start is not None:
                retrieval_s += max(0.0, elapsed - search_start)
                search_start = None
            passages.extend(value)
        elif label == "Answer":
            answer = str(value).strip()
            total_s = elapsed
        elif label == "Error":
            error = str(value)
            total_s = elapsed

    engine.run(mode, question, callback)
    return {
        "answer": answer,
        "error": error,
        "latency_ms": total_s * 1000.0,
        "retrieval_ms": retrieval_s * 1000.0,
        "generation_ms": max(0.0, (total_s - retrieval_s) * 1000.0),
        "turns": turns,
        "passages": passages,
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return float(xs[lo])
    return float(xs[lo] + (xs[hi] - xs[lo]) * (k - lo))


def summarize(records: list[dict]) -> dict:
    n = max(len(records), 1)
    lat = [float(r["latency_ms"]) for r in records]
    ret = [float(r["retrieval_ms"]) for r in records]
    gen = [float(r["generation_ms"]) for r in records]
    turns = [float(r["turns"]) for r in records]
    em = [float(r["em"]) for r in records]
    f1 = [float(r["f1"]) for r in records]
    succ = [1.0 if r["retrieval_success"] else 0.0 for r in records]
    errors = sum(1 for r in records if r["error"] is not None)
    return {
        "count": len(records),
        "errors": errors,
        "em_pct": sum(em) / n * 100.0,
        "f1_pct": sum(f1) / n * 100.0,
        "retrieval_success_pct": sum(succ) / n * 100.0,
        "avg_latency_ms": sum(lat) / n,
        "p50_latency_ms": percentile(lat, 50),
        "p95_latency_ms": percentile(lat, 95),
        "avg_retrieval_ms": sum(ret) / n,
        "avg_generation_ms": sum(gen) / n,
        "avg_turns": sum(turns) / n,
    }


def print_summary_table(dataset: str, summaries: dict[str, dict]) -> None:
    print(f"\n=== Benchmark Summary: {dataset} ===")
    header = (
        f"| {'Method':<12} | {'N':>4} | {'EM (%)':>7} | {'F1 (%)':>7} | "
        f"{'Ret.Succ (%)':>12} | {'Avg (ms)':>9} | {'P50 (ms)':>9} | "
        f"{'P95 (ms)':>9} | {'Ret (ms)':>8} | {'Gen (ms)':>8} | {'Turns':>5} |"
    )
    sep = "|" + "|".join("-" * len(c) for c in header.strip("|").split("|")) + "|"
    print(header)
    print(sep)
    labels = {"search": "Search-R1", "latent": "LatentRAG"}
    for mode, s in summaries.items():
        print(
            f"| {labels.get(mode, mode):<12} | {s['count']:>4d} | "
            f"{s['em_pct']:>7.2f} | {s['f1_pct']:>7.2f} | "
            f"{s['retrieval_success_pct']:>12.2f} | {s['avg_latency_ms']:>9.1f} | "
            f"{s['p50_latency_ms']:>9.1f} | {s['p95_latency_ms']:>9.1f} | "
            f"{s['avg_retrieval_ms']:>8.1f} | {s['avg_generation_ms']:>8.1f} | "
            f"{s['avg_turns']:>5.2f} |"
        )
    if "search" in summaries and "latent" in summaries:
        sr = summaries["search"]
        lr = summaries["latent"]
        speedup = sr["avg_latency_ms"] / max(lr["avg_latency_ms"], 1e-6)
        reduction = (1.0 - lr["avg_latency_ms"] / max(sr["avg_latency_ms"], 1e-6)) * 100.0
        delta_em = lr["em_pct"] - sr["em_pct"]
        print(
            f"\n=> LatentRAG vs. Search-R1: "
            f"EM {delta_em:+.2f} pts | Latency {-reduction:+.1f}% ({speedup:.2f}x faster)"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark Search-R1 vs. LatentRAG on FlashRAG datasets.")
    p.add_argument(
        "--dataset",
        choices=sorted(DATASETS),
        default="bamboogle",
        help="FlashRAG benchmark dataset (default: bamboogle, 125 multi-hop questions).",
    )
    p.add_argument("--data-file", type=Path, default=None, help="Optional local JSONL file override.")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "qa_data")
    p.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Number of questions to evaluate (0 = full split; default: 50).",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed when subsampling.")
    p.add_argument("--no-shuffle", action="store_true", help="Take the first N questions without shuffling.")
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["search", "latent"],
        default=["search", "latent"],
        help="Models to evaluate (default: search latent).",
    )
    p.add_argument(
        "--probes",
        type=int,
        default=None,
        help="Override IVF_PROBES (128 = fast IVF like live demo, 0 = exact exhaustive search).",
    )
    p.add_argument("--warmup", type=int, default=1, help="Warmup queries per model before timing.")
    p.add_argument("--download-only", action="store_true", help="Only download and verify the dataset JSONL.")
    p.add_argument("--output", type=Path, default=None, help="Output JSON report path.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(ROOT)

    data_path = args.data_file if args.data_file is not None else ensure_dataset(args.dataset, args.data_dir)
    samples = load_samples(data_path, args.limit, args.seed, shuffle=not args.no_shuffle)
    print(f"[data] Loaded {len(samples)} questions from {data_path}", flush=True)
    if args.download_only:
        print(f"[data] Example: {samples[0]}")
        return

    if args.probes is not None:
        os.environ["IVF_PROBES"] = str(args.probes)

    ensure_runtime_artifacts()
    from demo.engine import Engine
    from utils import (
        calculate_em_score,
        calculate_f1_score,
        calculate_search_success_score,
    )

    engine = Engine()
    summaries: dict[str, dict] = {}
    details: dict[str, list[dict]] = {}

    for mode in args.modes:
        label = "Search-R1" if mode == "search" else "LatentRAG"
        print(f"\n--- Running {label} ({len(samples)} questions, IVF_PROBES={os.getenv('IVF_PROBES', '128')}) ---", flush=True)
        for _ in range(args.warmup):
            _ = run_one(engine, mode, WARMUP_QUESTION)

        mode_records = []
        for idx, sample in enumerate(samples, 1):
            out = run_one(engine, mode, sample["question"])
            em = float(calculate_em_score(sample["golden_answers"], out["answer"]))
            f1 = float(calculate_f1_score(sample["golden_answers"], out["answer"]))
            ret_ok = bool(calculate_search_success_score(sample["golden_answers"], out["passages"]))
            rec = {
                "id": sample["id"],
                "question": sample["question"],
                "golden_answers": sample["golden_answers"],
                "prediction": out["answer"],
                "error": out["error"],
                "em": em,
                "f1": f1,
                "retrieval_success": ret_ok,
                "latency_ms": round(out["latency_ms"], 1),
                "retrieval_ms": round(out["retrieval_ms"], 1),
                "generation_ms": round(out["generation_ms"], 1),
                "turns": out["turns"],
            }
            mode_records.append(rec)
            print(
                f"[{label} {idx:03d}/{len(samples):03d}] "
                f"EM={int(em)} Ret={int(ret_ok)} "
                f"Lat={out['latency_ms']:6.0f}ms (Ret={out['retrieval_ms']:4.0f}ms, Gen={out['generation_ms']:5.0f}ms, T={out['turns']}) "
                f"Pred={out['answer']!r} | Gold={sample['golden_answers'][:2]}",
                flush=True,
            )

        details[mode] = mode_records
        summaries[mode] = summarize(mode_records)

    print_summary_table(args.dataset, summaries)

    tag = "full" if args.limit == 0 else f"n{len(samples)}"
    probes_tag = f"p{os.getenv('IVF_PROBES', '128')}"
    out_path = args.output or (ROOT / "results" / f"eval_{args.dataset}_{tag}_{probes_tag}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": args.dataset,
        "data_path": str(data_path),
        "limit": args.limit,
        "seed": args.seed,
        "ivf_probes": int(os.getenv("IVF_PROBES", "128")),
        "summary": summaries,
        "records": details,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[saved] Detailed report written to {out_path}")


if __name__ == "__main__":
    main()
