"""Reduced benchmark for a quick reproduction check (a few minutes at most).

Same protocol as the notebook sweep, on fewer configurations: 5 warm-up requests,
then 30 timed end-to-end requests per (device, batch size), GPU synchronised before
each clock read. Input images are random uint8 arrays with a fixed seed: latency
does not depend on pixel values, and this keeps the script independent of the dataset.

The full study (6 batch sizes, two scopes, two sweeps) remains the notebook.

Usage: python scripts/benchmark_quick.py [--model small_cnn] [--batch-sizes 1 8 32]
Output: results/quick_benchmark.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from p01.pipeline import InferencePipeline, default_checkpoint_path

WARMUP_RUNS = 5
TIMED_RUNS = 30


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="small_cnn")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--output", type=Path, default=Path("results/quick_benchmark.csv"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def measure(pipeline: InferencePipeline, raw_images: np.ndarray) -> dict:
    for _ in range(WARMUP_RUNS):
        pipeline.predict(raw_images)
    latencies_ms = np.array([pipeline.predict(raw_images).total_ms for _ in range(TIMED_RUNS)])
    batch_size = len(raw_images)
    return {
        "runs": TIMED_RUNS,
        "p50_ms": float(np.percentile(latencies_ms, 50)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "mean_ms": float(latencies_ms.mean()),
        "throughput_img_s": batch_size / (latencies_ms.mean() / 1e3),
    }


def main() -> None:
    arguments = parse_arguments()
    weights_path = arguments.weights or default_checkpoint_path(arguments.model)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    generator = np.random.default_rng(arguments.seed)
    images = generator.integers(0, 256, size=(max(arguments.batch_sizes), 32, 32, 3), dtype=np.uint8)

    rows = []
    for device in devices:
        pipeline = InferencePipeline.from_checkpoint(arguments.model, weights_path, device)
        for batch_size in arguments.batch_sizes:
            row = {"model": arguments.model, "device": device, "batch_size": batch_size}
            row.update(measure(pipeline, images[:batch_size]))
            rows.append(row)
            print(f"{device:4s} batch {batch_size:4d} | p50 {row['p50_ms']:8.2f} ms | p95 {row['p95_ms']:8.2f} ms")

    results = pd.DataFrame(rows)
    if "cuda" in devices:
        cpu_mean = results[results["device"] == "cpu"].set_index("batch_size")["mean_ms"]
        results["speedup_vs_cpu"] = results.apply(lambda row: cpu_mean[row["batch_size"]] / row["mean_ms"], axis=1)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(arguments.output, index=False)
    print(f"Résultats écrits dans {arguments.output}")


if __name__ == "__main__":
    main()
