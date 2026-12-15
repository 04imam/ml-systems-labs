import hashlib
import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs"
LOG_FILE = LOG_DIR / "predictions.jsonl"

LOCK = threading.Lock()
LOGGER = logging.getLogger(__name__)


def log_prediction(image, result):
    pixels = np.asarray(image, dtype="<f4")

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "input_hash": hashlib.sha256(
            pixels.tobytes()
        ).hexdigest(),
        "prediction": result["prediction"],
        "class_name": result["class_name"],
        "confidence": result["confidence"],
        "latency_ms": result["latency_ms"],
        "input_mean": float(pixels.mean()),
        "input_std": float(pixels.std()),
        "model_version": "teacher_fp32"
    }

    try:
        with LOCK:
            LOG_DIR.mkdir(parents=True, exist_ok=True)

            with LOG_FILE.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")
    except OSError:
        LOGGER.exception("Prediction logging failed")
