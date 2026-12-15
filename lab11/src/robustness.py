
import sys
from pathlib import Path

import torch
import pandas as pd
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torchvision.transforms.functional import gaussian_blur

ROOT = Path(__file__).resolve().parents[1]
LAB09 = ROOT.parent / "lab09"

sys.path.insert(0, str(LAB09 / "src"))
from model import FashionCNN

torch.manual_seed(42)
torch.set_num_threads(4)

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

model = FashionCNN()
model.load_state_dict(
    torch.load(
        LAB09 / "results" / "fashion_cnn.pth",
        map_location="cpu",
        weights_only=True
    )
)
model.eval()

dataset = datasets.FashionMNIST(
    root=str(ROOT.parent / "data"),
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

images = dataset.data.float().unsqueeze(1) / 255.0
labels = dataset.targets

noise = torch.randn_like(images)


def evaluate(kind, severity):
    correct = 0

    with torch.inference_mode():
        for start in range(0, len(images), 256):
            x = images[start:start + 256]
            y = labels[start:start + 256]

            if kind == "Gaussian noise":
                x = (x + severity *
                     noise[start:start + 256]).clamp(0, 1)

            elif kind == "Blur" and severity > 0:
                x = gaussian_blur(
                    x,
                    kernel_size=2 * int(severity) + 1,
                    sigma=float(severity)
                )

            elif kind == "Brightness":
                x = (x * severity).clamp(0, 1)

            predictions = model(x).argmax(dim=1)
            correct += (predictions == y).sum().item()

    accuracy = 100 * correct / len(images)

    print(
        f"{kind}: {severity} | Accuracy: {accuracy:.2f}%",
        flush=True
    )

    return {
        "corruption": kind,
        "severity": severity,
        "accuracy_percent": accuracy,
        "test_samples": len(images)
    }


experiments = {
    "Gaussian noise": [0, 0.05, 0.1, 0.2],
    "Blur": [0, 1, 2],
    "Brightness": [0.5, 0.75, 1.0, 1.25, 1.5]
}

results = []

for kind, severities in experiments.items():
    for severity in severities:
        results.append(evaluate(kind, severity))

df = pd.DataFrame(results)
df.to_csv(RESULTS / "robustness_results.csv", index=False)

for kind in experiments:
    subset = df[df["corruption"] == kind]

    plt.figure(figsize=(8, 5))
    plt.plot(
        subset["severity"],
        subset["accuracy_percent"],
        marker="o",
        linewidth=2
    )
    plt.title(f"Model Robustness - {kind}")
    plt.xlabel("Corruption severity")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    filename = kind.lower().replace(" ", "_")
    plt.savefig(RESULTS / f"{filename}.png", dpi=150)
    plt.close()

print("\nTask 1 completed.")
print("Results and plots saved:", RESULTS)

import sys
from pathlib import Path

import torch
import pandas as pd
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torchvision.transforms.functional import gaussian_blur

ROOT = Path(__file__).resolve().parents[1]
LAB09 = ROOT.parent / "lab09"

sys.path.insert(0, str(LAB09 / "src"))
from model import FashionCNN

torch.manual_seed(42)
torch.set_num_threads(4)

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

model = FashionCNN()
model.load_state_dict(
    torch.load(
        LAB09 / "results" / "fashion_cnn.pth",
        map_location="cpu",
        weights_only=True
    )
)
model.eval()

dataset = datasets.FashionMNIST(
    root=str(ROOT.parent / "data"),
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

images = dataset.data.float().unsqueeze(1) / 255.0
labels = dataset.targets

noise = torch.randn_like(images)


def evaluate(kind, severity):
    correct = 0

    with torch.inference_mode():
        for start in range(0, len(images), 256):
            x = images[start:start + 256]
            y = labels[start:start + 256]

            if kind == "Gaussian noise":
                x = (x + severity *
                     noise[start:start + 256]).clamp(0, 1)

            elif kind == "Blur" and severity > 0:
                x = gaussian_blur(
                    x,
                    kernel_size=2 * int(severity) + 1,
                    sigma=float(severity)
                )

            elif kind == "Brightness":
                x = (x * severity).clamp(0, 1)

            predictions = model(x).argmax(dim=1)
            correct += (predictions == y).sum().item()

    accuracy = 100 * correct / len(images)

    print(
        f"{kind}: {severity} | Accuracy: {accuracy:.2f}%",
        flush=True
    )

    return {
        "corruption": kind,
        "severity": severity,
        "accuracy_percent": accuracy,
        "test_samples": len(images)
    }


experiments = {
    "Gaussian noise": [0, 0.05, 0.1, 0.2],
    "Blur": [0, 1, 2],
    "Brightness": [0.5, 0.75, 1.0, 1.25, 1.5]
}

results = []

for kind, severities in experiments.items():
    for severity in severities:
        results.append(evaluate(kind, severity))

df = pd.DataFrame(results)
df.to_csv(RESULTS / "robustness_results.csv", index=False)

for kind in experiments:
    subset = df[df["corruption"] == kind]

    plt.figure(figsize=(8, 5))
    plt.plot(
        subset["severity"],
        subset["accuracy_percent"],
        marker="o",
        linewidth=2
    )
    plt.title(f"Model Robustness - {kind}")
    plt.xlabel("Corruption severity")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    filename = kind.lower().replace(" ", "_")
    plt.savefig(RESULTS / f"{filename}.png", dpi=150)
    plt.close()

print("\nTask 1 completed.")
print("Results and plots saved:", RESULTS)
