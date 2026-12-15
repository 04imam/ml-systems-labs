from pathlib import Path
from locust import HttpUser, task, constant

ROOT = Path(__file__).resolve().parent

PAYLOAD = (
    ROOT / "results" / "load_test_payload.json"
).read_text(encoding="utf-8")


class PredictionUser(HttpUser):

    wait_time = constant(0)

    @task
    def predict_image(self):
        self.client.post(
            "/predict",
            data=PAYLOAD,
            headers={"Content-Type": "application/json"},
            name="/predict"
        )
