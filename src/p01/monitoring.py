"""Monitoring indicators, thresholds and the controlled anomalies of the G5 scenario.

Thresholds come from the reference run (README, section Monitoring): they are
proposals for the retained architecture (small_cnn on CPU, batch 1), to be tuned
in operation.
"""

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from p01.preprocessing import CIFAR10_CLASSES


@dataclass(frozen=True)
class MonitoringThresholds:
    # 50 ms is the specification limit; 5 ms warns long before it is violated.
    latency_p95_warning_ms: float = 5.0
    latency_p95_alert_ms: float = 50.0
    # Specification target on failed requests.
    error_rate_alert: float = 0.01
    # Absolute drop of the mean top-1 confidence compared with the reference window.
    confidence_drop_alert: float = 0.10
    # Total variation distance between predicted-class distributions (0 = identical, 1 = disjoint).
    class_shift_alert: float = 0.15


PROPOSED_ACTIONS = {
    "latency_p95_alert": "Contrainte de 50 ms violée : délester ou basculer le flux sur le GPU en traitement par lots, vérifier la charge de la machine.",
    "latency_p95_warning": "Dégradation de latence : identifier le processus concurrent ou le bridage thermique avant que la contrainte soit violée.",
    "error_rate_alert": "Taux d'erreurs > 1 % : rejeter et journaliser les entrées invalides, vérifier la source (caméra, format d'image).",
    "confidence_drop_alert": "Baisse de confiance : dérive probable des entrées ; collecter et annoter un échantillon, réévaluer l'accuracy, réentraîner si besoin.",
    "class_shift_alert": "Distribution des classes prédites déplacée : vérifier la scène et la caméra, comparer à un échantillon annoté.",
}


def class_distribution(class_indices: pd.Series) -> np.ndarray:
    """Share of each CIFAR-10 class among the predictions (vector of length 10)."""
    counts = np.bincount(class_indices.astype(int), minlength=len(CIFAR10_CLASSES))
    return counts / max(counts.sum(), 1)


def total_variation_distance(distribution_a: np.ndarray, distribution_b: np.ndarray) -> float:
    return float(0.5 * np.abs(distribution_a - distribution_b).sum())


def summarize_window(window: pd.DataFrame, reference: pd.DataFrame, thresholds: MonitoringThresholds) -> dict:
    """Computes every indicator of one window of requests and compares it with the reference window."""
    succeeded = window[window["status"] == "ok"]
    reference_ok = reference[reference["status"] == "ok"]
    latency_p95 = float(np.percentile(succeeded["latency_ms"], 95)) if len(succeeded) else float("nan")
    error_rate = float((window["status"] != "ok").mean())
    confidence_drop = float(reference_ok["confidence"].mean() - succeeded["confidence"].mean())
    class_shift = total_variation_distance(
        class_distribution(reference_ok["class_index"]), class_distribution(succeeded["class_index"])
    )
    alerts = {
        "latency_p95_alert": latency_p95 > thresholds.latency_p95_alert_ms,
        "latency_p95_warning": thresholds.latency_p95_warning_ms < latency_p95 <= thresholds.latency_p95_alert_ms,
        "error_rate_alert": error_rate > thresholds.error_rate_alert,
        "confidence_drop_alert": confidence_drop > thresholds.confidence_drop_alert,
        "class_shift_alert": class_shift > thresholds.class_shift_alert,
    }
    raised = [name for name, is_raised in alerts.items() if is_raised]
    return {
        "requests": len(window),
        "latency_p50_ms": float(np.percentile(succeeded["latency_ms"], 50)) if len(succeeded) else float("nan"),
        "latency_p95_ms": latency_p95,
        "throughput_img_s": len(succeeded) / (window["latency_ms"].sum() / 1e3) if len(succeeded) else 0.0,
        "error_rate": error_rate,
        "mean_confidence": float(succeeded["confidence"].mean()),
        "confidence_drop": confidence_drop,
        "class_shift_tvd": class_shift,
        "alerts": ";".join(raised) or "none",
        "proposed_action": " | ".join(PROPOSED_ACTIONS[name] for name in raised) or "Aucune",
    }


def simulate_sensor_drift(raw_images: np.ndarray, brightness: float, noise_std: float, seed: int) -> np.ndarray:
    """Darkens the images and adds Gaussian noise, as a dirty lens or low light would.

    This is a simulated drift: the images stay CIFAR-10 test images, only degraded.
    """
    generator = np.random.default_rng(seed)
    degraded = raw_images.astype(np.float32) * brightness + generator.normal(0.0, noise_std, raw_images.shape)
    return np.clip(degraded, 0, 255).astype(np.uint8)


def burn_cpu(stop_at: float) -> None:
    """Busy loop used in worker processes to create a competing CPU load."""
    value = 0
    while time.perf_counter() < stop_at:
        value = (value * 31 + 7) % 1_000_003
