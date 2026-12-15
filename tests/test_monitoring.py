"""Monitoring indicators and alert rules (gate G5)."""

import numpy as np
import pandas as pd
import pytest

from p01.monitoring import MonitoringThresholds, simulate_sensor_drift, summarize_window, total_variation_distance


def make_window(latency_ms: float, confidence: float, class_index: int, size: int = 100, errors: int = 0) -> pd.DataFrame:
    statuses = ["invalid_input"] * errors + ["ok"] * (size - errors)
    return pd.DataFrame(
        {
            "status": statuses,
            "latency_ms": latency_ms,
            "confidence": [np.nan] * errors + [confidence] * (size - errors),
            "class_index": [np.nan] * errors + [class_index] * (size - errors),
        }
    )


def test_identical_window_raises_no_alert():
    reference = make_window(1.0, 0.8, 3)
    summary = summarize_window(reference, reference, MonitoringThresholds())
    assert summary["alerts"] == "none"
    assert summary["class_shift_tvd"] == 0.0


@pytest.mark.parametrize(
    ("window", "expected_alert"),
    [
        (make_window(60.0, 0.8, 3), "latency_p95_alert"),
        (make_window(10.0, 0.8, 3), "latency_p95_warning"),
        (make_window(1.0, 0.8, 3, errors=5), "error_rate_alert"),
        (make_window(1.0, 0.5, 3), "confidence_drop_alert"),
        (make_window(1.0, 0.8, 7), "class_shift_alert"),
    ],
)
def test_each_anomaly_raises_its_alert(window, expected_alert):
    summary = summarize_window(window, make_window(1.0, 0.8, 3), MonitoringThresholds())
    assert expected_alert in summary["alerts"].split(";")
    assert summary["proposed_action"] != "Aucune"


def test_total_variation_distance_bounds():
    uniform = np.full(10, 0.1)
    one_hot = np.eye(10)[0]
    assert total_variation_distance(uniform, uniform) == 0.0
    assert total_variation_distance(np.eye(10)[0], np.eye(10)[1]) == 1.0
    assert 0 < total_variation_distance(uniform, one_hot) < 1


def test_simulated_drift_keeps_shape_and_type():
    images = np.full((4, 32, 32, 3), 200, dtype=np.uint8)
    drifted = simulate_sensor_drift(images, brightness=0.4, noise_std=25.0, seed=0)
    assert drifted.shape == images.shape
    assert drifted.dtype == np.uint8
    assert drifted.mean() < images.mean()
