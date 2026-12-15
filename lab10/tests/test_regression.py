from pathlib import Path
import numpy as np
from torchvision import datasets, transforms

from app.inference import InferenceEngine
from app.preprocessing import preprocess

ROOT = Path(__file__).resolve().parents[1]

LAB8_ACCURACY = 0.9275
ACCURACY_THRESHOLD = LAB8_ACCURACY - 0.02
SAMPLE_COUNT = 1000
SEED = 42


def test_model_accuracy():
    existing_data = ROOT.parent / "lab09" / "data"

    data_path = (
        existing_data
        if existing_data.exists()
        else ROOT / "data"
    )

    dataset = datasets.FashionMNIST(
        root=str(data_path),
        train=False,
        download=True,
        transform=transforms.ToTensor()
    )

    rng = np.random.default_rng(SEED)

    indices = rng.choice(
        len(dataset),
        size=SAMPLE_COUNT,
        replace=False
    )

    engine = InferenceEngine()
    correct = 0

    for index in indices:
        image, label = dataset[int(index)]
        tensor = preprocess(image.squeeze(0).numpy())
        result = engine.predict(tensor)

        correct += int(result["prediction"] == label)

    accuracy = correct / SAMPLE_COUNT

    print(f"\nRegression samples: {SAMPLE_COUNT}")
    print(f"Correct predictions: {correct}")
    print(f"Measured accuracy: {accuracy:.2%}")
    print(f"Required threshold: {ACCURACY_THRESHOLD:.2%}")

    assert accuracy >= ACCURACY_THRESHOLD, (
        f"Accuracy {accuracy:.2%} is below "
        f"threshold {ACCURACY_THRESHOLD:.2%}"
    )
