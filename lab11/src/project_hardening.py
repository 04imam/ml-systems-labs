
import ast
import copy
import os
import sys
import importlib
from pathlib import Path

import yaml
import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from torchvision.models import resnet18
from torchvision.transforms import Normalize
from torchvision.transforms.functional import gaussian_blur

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent / "lab08" / "project"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

torch.manual_seed(42)
torch.set_num_threads(4)

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "src"))
os.chdir(PROJECT)

cfg = yaml.safe_load(
    (PROJECT / "config.yaml").read_text(
        encoding="utf-8-sig"
    )
)

# Import the original dataset loader without
# executing the original training script.

tree = ast.parse(
    (PROJECT / "train_baseline.py").read_text(
        encoding="utf-8-sig"
    )
)

build_loaders = None

for node in ast.walk(tree):
    if isinstance(node, ast.ImportFrom):
        for alias in node.names:
            if (alias.asname or alias.name) == "build_loaders":
                module = importlib.import_module(node.module)
                build_loaders = getattr(module, alias.name)

if build_loaders is None:
    raise RuntimeError("Original build_loaders import not found.")

train, val, test, weights, transform = build_loaders(cfg)

print("Original preprocessing:", transform, flush=True)

checkpoint = PROJECT / "checkpoints" / "baseline_best.pt"

if not checkpoint.exists():
    matches = list(PROJECT.rglob("baseline_best.pt"))

    if not matches:
        raise FileNotFoundError("baseline_best.pt not found")

    checkpoint = matches[0]

print("Checkpoint:", checkpoint, flush=True)

baseline = resnet18(weights=None)
baseline.fc = nn.Linear(baseline.fc.in_features, 43)

state = torch.load(
    checkpoint,
    map_location="cpu",
    weights_only=True
)

for key in ["model", "model_state_dict", "state_dict"]:
    if key in state:
        state = state[key]
        break

baseline.load_state_dict(state)
baseline.eval()


def find_normalize(transform):
    if isinstance(transform, Normalize):
        return transform

    for item in getattr(transform, "transforms", []):
        result = find_normalize(item)

        if result is not None:
            return result

    return None


norm = find_normalize(transform)

if norm is not None:
    mean = torch.tensor(norm.mean).view(1, -1, 1, 1)
    std = torch.tensor(norm.std).view(1, -1, 1, 1)
else:
    mean = torch.zeros(1, 3, 1, 1)
    std = torch.ones(1, 3, 1, 1)


def subset_loader(loader, limit):
    dataset = loader.dataset

    generator = torch.Generator().manual_seed(42)

    indices = torch.randperm(
        len(dataset),
        generator=generator
    )[:min(limit, len(dataset))].tolist()

    return DataLoader(
        Subset(dataset, indices),
        batch_size=32,
        shuffle=False,
        num_workers=0
    )


train_loader = subset_loader(train, 2048)
val_loader = subset_loader(val, 1200)
test_loader = subset_loader(test, 2400)

print(
    "Samples:",
    len(train_loader.dataset),
    len(val_loader.dataset),
    len(test_loader.dataset),
    flush=True
)

CONDITIONS = [
    ("Clean", 0),
    ("Noise", 0.05),
    ("Noise", 0.1),
    ("Noise", 0.2),
    ("Blur", 1),
    ("Blur", 2),
    ("Brightness", 0.5),
    ("Brightness", 0.75),
    ("Brightness", 1.25),
    ("Brightness", 1.5)
]


def corrupt(x, kind, severity, generator):
    if kind == "Clean":
        return x

    raw = x * std + mean

    if raw.min() < -0.01 or raw.max() > 1.01:
        raise ValueError(
            "Unexpected pixel range. Check normalization."
        )

    raw = raw.clamp(0, 1)

    if kind == "Noise":
        noise = torch.randn(
            raw.shape,
            generator=generator
        )
        raw = raw + severity * noise

    elif kind == "Blur":
        raw = gaussian_blur(
            raw,
            kernel_size=2 * int(severity) + 1,
            sigma=float(severity)
        )

    elif kind == "Brightness":
        raw = raw * severity

    raw = raw.clamp(0, 1)

    return (raw - mean) / std


def evaluate(model, loader, conditions, name):
    model.eval()

    summary = []
    slices = []

    for kind, severity in conditions:
        generator = torch.Generator().manual_seed(42)

        total = torch.zeros(43, dtype=torch.long)
        correct = torch.zeros(43, dtype=torch.long)

        with torch.inference_mode():
            for x, y in loader:

                x = corrupt(
                    x, kind, severity, generator
                )

                predictions = model(x).argmax(dim=1)

                total += torch.bincount(
                    y, minlength=43
                )

                correct += torch.bincount(
                    y[predictions == y],
                    minlength=43
                )

        accuracy = (
            100 * correct.sum().item()
            / total.sum().item()
        )

        summary.append({
            "model": name,
            "corruption": kind,
            "severity": severity,
            "accuracy_percent": accuracy,
            "samples": total.sum().item()
        })

        for class_id in range(43):
            count = total[class_id].item()

            if count > 0:
                hits = correct[class_id].item()

                slices.append({
                    "model": name,
                    "corruption": kind,
                    "severity": severity,
                    "class_id": class_id,
                    "samples": count,
                    "errors": count - hits,
                    "accuracy_percent": 100 * hits / count
                })

        print(
            f"{name} | {kind} {severity} | "
            f"{accuracy:.2f}%",
            flush=True
        )

    return pd.DataFrame(summary), pd.DataFrame(slices)


print("\nValidation corruption experiments", flush=True)

validation, _ = evaluate(
    baseline,
    val_loader,
    CONDITIONS,
    "Original"
)

weakest = validation[
    validation["corruption"] != "Clean"
].sort_values("accuracy_percent").iloc[0]

kind = weakest["corruption"]
severity = float(weakest["severity"])

print(
    f"\nWeakest validation condition: {kind} {severity}",
    flush=True
)

# Fine-tune the final residual block and classifier.
# Earlier layers remain frozen to reduce CPU cost.

hardened = copy.deepcopy(baseline)

for parameter in hardened.parameters():
    parameter.requires_grad = False

for layer in [hardened.layer4, hardened.fc]:
    for parameter in layer.parameters():
        parameter.requires_grad = True

optimizer = torch.optim.AdamW(
    filter(
        lambda p: p.requires_grad,
        hardened.parameters()
    ),
    lr=0.0001
)

criterion = nn.CrossEntropyLoss(
    weight=torch.as_tensor(weights, dtype=torch.float32)
)

generator = torch.Generator().manual_seed(42)

hardened.eval()
hardened.layer4.train()
hardened.fc.train()

print("\nHardening model...", flush=True)

for step, (x, y) in enumerate(train_loader, 1):

    half = len(x) // 2

    mixed = torch.cat([
        x[:half],
        corrupt(x[half:], kind, severity, generator)
    ])

    optimizer.zero_grad()

    loss = criterion(hardened(mixed), y)

    loss.backward()
    optimizer.step()

    if step % 10 == 0:
        print(
            f"Batch {step}/{len(train_loader)} "
            f"| Loss={loss.item():.4f}",
            flush=True
        )

torch.save(
    hardened.state_dict(),
    MODELS / "gtsrb_hardened.pth"
)

check_conditions = [
    ("Clean", 0),
    (kind, severity)
]

hardened_validation, _ = evaluate(
    hardened,
    val_loader,
    check_conditions,
    "Hardened"
)

pd.concat([
    validation,
    hardened_validation
]).to_csv(
    RESULTS / "project_validation.csv",
    index=False
)

print("\nFinal held-out test evaluation", flush=True)

before, slices_before = evaluate(
    baseline,
    test_loader,
    CONDITIONS,
    "Original"
)

after, slices_after = evaluate(
    hardened,
    test_loader,
    CONDITIONS,
    "Hardened"
)

results = pd.concat([before, after])

results.to_csv(
    RESULTS / "project_robustness.csv",
    index=False
)

slices = pd.concat([
    slices_before,
    slices_after
])

slices.to_csv(
    RESULTS / "project_error_slices.csv",
    index=False
)

comparison = results.pivot(
    index=["corruption", "severity"],
    columns="model",
    values="accuracy_percent"
)

comparison["improvement_pp"] = (
    comparison["Hardened"]
    - comparison["Original"]
)

comparison.to_csv(
    RESULTS / "project_comparison.csv"
)

for corruption in ["Noise", "Blur", "Brightness"]:

    plt.figure(figsize=(8, 5))

    for name in ["Original", "Hardened"]:

        group = results[
            (results["model"] == name) &
            (results["corruption"] == corruption)
        ].sort_values("severity")

        plt.plot(
            group["severity"],
            group["accuracy_percent"],
            marker="o",
            label=name
        )

    plt.title(f"GTSRB Robustness - {corruption}")
    plt.xlabel("Severity")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / f"project_{corruption.lower()}.png",
        dpi=150
    )

    plt.close()

print("\nBEFORE AND AFTER COMPARISON")
print(comparison.round(2).to_string())

worst_classes = slices[
    (slices["model"] == "Original") &
    (slices["corruption"] == kind) &
    (slices["severity"] == severity)
].sort_values("accuracy_percent").head(10)

print("\nMOST VULNERABLE CLASSES")
print(worst_classes.round(2).to_string(index=False))

print("\nTask 5 experiments completed.")
print("Results saved:", RESULTS)
