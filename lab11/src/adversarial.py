
import sys
import copy
from pathlib import Path

import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import FashionMNIST

ROOT = Path(__file__).resolve().parents[1]
LAB09 = ROOT.parent / "lab09"

sys.path.insert(0, str(LAB09 / "src"))
from model import FashionCNN

torch.manual_seed(42)
torch.set_num_threads(4)

RESULTS = ROOT / "results"
MODELS = ROOT / "models"

RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

EPSILONS = [0, 0.01, 0.02, 0.05, 0.1]
TRAIN_EPSILON = 0.03
EPOCHS = 1

criterion = nn.CrossEntropyLoss()

baseline = FashionCNN()

baseline.load_state_dict(
    torch.load(
        LAB09 / "results" / "fashion_cnn.pth",
        map_location="cpu",
        weights_only=True
    )
)

data_root = str(ROOT.parent / "data")

train_data = FashionMNIST(
    root=data_root,
    train=True,
    download=True
)

test_data = FashionMNIST(
    root=data_root,
    train=False,
    download=True
)


def make_loader(dataset, shuffle):
    images = dataset.data.float().unsqueeze(1) / 255.0

    return DataLoader(
        TensorDataset(images, dataset.targets),
        batch_size=128,
        shuffle=shuffle,
        num_workers=0
    )


train_loader = make_loader(train_data, True)
test_loader = make_loader(test_data, False)


def gradient_sign(model, images, labels):
    x = images.detach().clone().requires_grad_(True)

    loss = criterion(model(x), labels)

    gradient = torch.autograd.grad(loss, x)[0]

    return gradient.detach().sign()


def fgsm(model, images, labels, epsilon):
    gradient = gradient_sign(model, images, labels)

    return (
        images + epsilon * gradient
    ).clamp(0, 1).detach()


def evaluate(model, name):
    model.eval()

    correct = {epsilon: 0 for epsilon in EPSILONS}
    total = 0

    for images, labels in test_loader:
        direction = gradient_sign(model, images, labels)

        with torch.no_grad():
            for epsilon in EPSILONS:
                attacked = (
                    images + epsilon * direction
                ).clamp(0, 1)

                predictions = model(attacked).argmax(dim=1)

                correct[epsilon] += (
                    predictions == labels
                ).sum().item()

        total += len(labels)

    rows = []

    for epsilon in EPSILONS:
        accuracy = 100 * correct[epsilon] / total

        print(
            f"{name} | Epsilon={epsilon} | "
            f"Accuracy={accuracy:.2f}%",
            flush=True
        )

        rows.append({
            "model": name,
            "epsilon": epsilon,
            "accuracy_percent": accuracy,
            "test_samples": total
        })

    return rows


print("\nEvaluating original model...", flush=True)

results = evaluate(baseline, "Original")

defended = copy.deepcopy(baseline)

optimizer = torch.optim.Adam(
    defended.parameters(),
    lr=0.0005
)

print("\nStarting adversarial training...", flush=True)

for epoch in range(EPOCHS):
    total_loss = 0

    for step, (images, labels) in enumerate(train_loader):
        half = len(images) // 2

        clean_images = images[:half]
        clean_labels = labels[:half]

        defended.eval()

        adversarial_images = fgsm(
            defended,
            images[half:],
            labels[half:],
            TRAIN_EPSILON
        )

        mixed_images = torch.cat([
            clean_images,
            adversarial_images
        ])

        mixed_labels = torch.cat([
            clean_labels,
            labels[half:]
        ])

        defended.train()
        optimizer.zero_grad()

        loss = criterion(
            defended(mixed_images),
            mixed_labels
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if (step + 1) % 50 == 0:
            print(
                f"Batch {step + 1}/{len(train_loader)} "
                f"| Loss={loss.item():.4f}",
                flush=True
            )

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Mean loss={total_loss / len(train_loader):.4f}",
        flush=True
    )

torch.save(
    defended.state_dict(),
    MODELS / "adversarial_cnn.pth"
)

print("\nEvaluating defended model...", flush=True)

results.extend(
    evaluate(defended, "Adversarially trained")
)

df = pd.DataFrame(results)

df.to_csv(
    RESULTS / "fgsm_results.csv",
    index=False
)

plt.figure(figsize=(9, 5))

for name, group in df.groupby("model"):
    plt.plot(
        group["epsilon"],
        group["accuracy_percent"],
        marker="o",
        linewidth=2,
        label=name
    )

plt.xlabel("FGSM epsilon")
plt.ylabel("Accuracy (%)")
plt.title("FGSM Attack and Adversarial Defence")
plt.ylim(0, 100)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS / "fgsm_tradeoff.png",
    dpi=150
)

plt.close()

comparison = df.pivot(
    index="epsilon",
    columns="model",
    values="accuracy_percent"
)

print("\nAccuracy comparison:")
print(comparison.to_string())

print("\nTask 2 completed.")
print("Results saved:", RESULTS)
