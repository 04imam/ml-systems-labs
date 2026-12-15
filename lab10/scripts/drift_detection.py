
import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp
from torchvision.datasets import FashionMNIST

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

THRESHOLD = 0.01
SAMPLE_SIZE = 1000


def detect_drift(reference, current, name):
    statistic, p_value = ks_2samp(reference, current)

    drift = bool(p_value < THRESHOLD)

    result = {
        "test": name,
        "ks_statistic": float(statistic),
        "p_value": float(p_value),
        "threshold": THRESHOLD,
        "drift_detected": drift,
        "status": "ALERT" if drift else "NORMAL"
    }

    print(f"\nTest: {name}")
    print(f"KS statistic: {statistic:.6f}")
    print(f"P-value: {p_value:.6e}")
    print(f"Status: {result['status']}")

    return result


def main():
    dataset = FashionMNIST(
        root=str(ROOT.parent / "data"),
        train=False,
        download=True
    )

    images = dataset.data.numpy().astype(np.float32) / 255.0

    rng = np.random.default_rng(42)
    indices = rng.permutation(len(images))

    reference = images[indices[:SAMPLE_SIZE]]
    normal = images[indices[SAMPLE_SIZE:2 * SAMPLE_SIZE]]

    shifted = np.clip(normal + 0.30, 0.0, 1.0)

    reference_means = reference.mean(axis=(1, 2))
    normal_means = normal.mean(axis=(1, 2))
    shifted_means = shifted.mean(axis=(1, 2))

    results = [
        detect_drift(
            reference_means,
            normal_means,
            "Normal distribution"
        ),
        detect_drift(
            reference_means,
            shifted_means,
            "Artificially shifted distribution"
        )
    ]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output = RESULTS_DIR / "drift_detection.json"

    with output.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    main()
