"""G5 monitoring scenario: serve requests one image at a time, log them, raise alerts.

Phases (each on different CIFAR-10 test images, small_cnn on CPU, batch 1):
    reference       clean images, defines the reference distribution
    nominal         clean images, must raise no alert
    drift_simulated darkened and noisy images (simulated sensor drift)
    cpu_contention  clean images while other processes saturate the CPU
    invalid_inputs  clean images mixed with malformed requests

Outputs:
    results/monitoring_log.csv      one line per request
    results/monitoring_summary.csv  indicators, alerts and proposed action per phase
    results/figures/monitoring.png  latency and confidence over time

Usage: python scripts/monitor.py [--requests-per-phase 500]
"""

import argparse
import multiprocessing
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torchvision

from p01.errors import InvalidInputError
from p01.monitoring import (
    MonitoringThresholds,
    burn_cpu,
    class_distribution,
    simulate_sensor_drift,
    summarize_window,
    total_variation_distance,
)
from p01.pipeline import InferencePipeline, default_checkpoint_path

PHASES = ("reference", "nominal", "drift_simulated", "cpu_contention", "invalid_inputs")
INVALID_REQUEST_SHARE = 0.05
DRIFT_BRIGHTNESS = 0.4
DRIFT_NOISE_STD = 25.0


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="small_cnn")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--requests-per-phase", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def serve(pipeline: InferencePipeline, phase: str, images: np.ndarray, invalid_mask: np.ndarray) -> list[dict]:
    """Sends each image as its own request and records what a production log would keep."""
    records = []
    for request_id, (image, is_invalid) in enumerate(zip(images, invalid_mask)):
        # A malformed request: a truncated image, as a broken camera frame would produce.
        payload = image[:16] if is_invalid else image
        started = time.perf_counter()
        record = {"timestamp": datetime.now(timezone.utc).isoformat(), "phase": phase, "request_id": request_id}
        try:
            result = pipeline.predict_one(payload)
            prediction = result.predictions[0]
            record.update(status="ok", class_index=prediction.class_index, confidence=prediction.confidence)
        except InvalidInputError as error:
            record.update(status="invalid_input", class_index=np.nan, confidence=np.nan, error=str(error))
        record["latency_ms"] = (time.perf_counter() - started) * 1e3
        records.append(record)
    return records


def run_phase(pipeline: InferencePipeline, phase: str, images: np.ndarray, seed: int) -> list[dict]:
    no_invalid = np.zeros(len(images), dtype=bool)
    if phase == "drift_simulated":
        return serve(pipeline, phase, simulate_sensor_drift(images, DRIFT_BRIGHTNESS, DRIFT_NOISE_STD, seed), no_invalid)
    if phase == "invalid_inputs":
        invalid_mask = np.random.default_rng(seed).random(len(images)) < INVALID_REQUEST_SHARE
        return serve(pipeline, phase, images, invalid_mask)
    if phase == "cpu_contention":
        worker_count = os.cpu_count() or 1
        # Generous deadline: the workers must outlive the phase, then they stop by themselves.
        stop_at = time.perf_counter() + 120.0
        workers = [multiprocessing.Process(target=burn_cpu, args=(stop_at,)) for _ in range(worker_count)]
        for worker in workers:
            worker.start()
        try:
            return serve(pipeline, phase, images, no_invalid)
        finally:
            for worker in workers:
                worker.terminate()
                worker.join()
    return serve(pipeline, phase, images, no_invalid)


def rolling_class_shift(log: pd.DataFrame, reference: pd.DataFrame, window: int) -> pd.Series:
    """Total variation distance between the last `window` predictions and the reference window."""
    reference_distribution = class_distribution(reference["class_index"])
    predicted = log["class_index"]
    shifts = [
        total_variation_distance(reference_distribution, class_distribution(predicted.iloc[end - window : end].dropna()))
        if end >= window
        else np.nan
        for end in range(1, len(log) + 1)
    ]
    return pd.Series(shifts, index=log.index)


def plot_log(log: pd.DataFrame, thresholds: MonitoringThresholds, output_path: Path) -> None:
    log = log.reset_index(drop=True)
    succeeded = log[log["status"] == "ok"]
    reference = succeeded[succeeded["phase"] == "reference"]
    window = 100

    figure, (latency_axis, shift_axis) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    latency_axis.plot(succeeded.index, succeeded["latency_ms"], linewidth=0.6)
    latency_axis.axhline(thresholds.latency_p95_warning_ms, color="orange", linestyle="--", label="Avertissement (5 ms)")
    latency_axis.axhline(thresholds.latency_p95_alert_ms, color="red", linestyle="--", label="Alerte (50 ms)")
    latency_axis.set_yscale("log")
    latency_axis.set_ylabel("Latence par requête (ms)")
    latency_axis.legend(loc="upper left")

    shift_axis.plot(log.index, rolling_class_shift(log, reference, window))
    shift_axis.axhline(thresholds.class_shift_alert, color="red", linestyle="--", label="Seuil d'alerte")
    shift_axis.set_ylabel(f"Déplacement des classes\n(TVD, fenêtre {window})")
    shift_axis.set_xlabel("Requête")
    shift_axis.legend(loc="center left")
    for axis in (latency_axis, shift_axis):
        for phase, rows in log.groupby("phase", sort=False):
            axis.axvline(rows.index.min(), color="grey", linewidth=0.5)
            if axis is shift_axis:
                axis.text(rows.index.min() + 5, axis.get_ylim()[1], phase, fontsize=8, va="top")
    figure.suptitle("Scénario de monitoring : small_cnn sur CPU, une image par requête")
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def main() -> None:
    arguments = parse_arguments()
    weights_path = arguments.weights or default_checkpoint_path(arguments.model)
    pipeline = InferencePipeline.from_checkpoint(arguments.model, weights_path, "cpu")
    thresholds = MonitoringThresholds()

    test_set = torchvision.datasets.CIFAR10(root=str(arguments.data_dir), train=False, download=True)
    request_count = arguments.requests_per_phase
    if request_count * len(PHASES) > len(test_set.data):
        raise SystemExit("Not enough test images for this number of requests per phase.")

    # Warm-up, not logged.
    for image in test_set.data[:20]:
        pipeline.predict_one(image)

    records = []
    for phase_index, phase in enumerate(PHASES):
        images = test_set.data[phase_index * request_count : (phase_index + 1) * request_count]
        records.extend(run_phase(pipeline, phase, images, arguments.seed + phase_index))
        print(f"phase {phase:16s} terminée ({len(images)} requêtes)")

    log = pd.DataFrame(records)
    reference = log[log["phase"] == "reference"]
    summary = pd.DataFrame(
        [dict(phase=phase, **summarize_window(log[log["phase"] == phase], reference, thresholds)) for phase in PHASES]
    )

    arguments.results_dir.joinpath("figures").mkdir(parents=True, exist_ok=True)
    log.to_csv(arguments.results_dir / "monitoring_log.csv", index=False)
    summary.to_csv(arguments.results_dir / "monitoring_summary.csv", index=False)
    plot_log(log, thresholds, arguments.results_dir / "figures" / "monitoring.png")

    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(summary.drop(columns="proposed_action").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
