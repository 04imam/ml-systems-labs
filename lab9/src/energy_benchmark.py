import json
import time
import torch
import numpy as np
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from codecarbon import EmissionsTracker
from model import FashionCNN

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(4)

transform = transforms.ToTensor()

train_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=False,
    transform=transform
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=False,
    transform=transform
)

# Use smaller subsets so the measurement finishes in reasonable time
train_subset = Subset(train_data, range(2048))
test_subset = Subset(test_data, range(1000))

train_loader = DataLoader(train_subset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_subset, batch_size=1, shuffle=False)

# -----------------------------
# Training energy measurement
# -----------------------------
train_model = FashionCNN()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(train_model.parameters(), lr=0.001)

train_tracker = EmissionsTracker(
    project_name="lab9_training",
    output_dir="results",
    output_file="codecarbon_training.csv",
    log_level="error",
    save_to_file=True
)

train_tracker.start()
train_start = time.perf_counter()

train_model.train()
total_loss = 0.0

for images, labels in train_loader:
    optimizer.zero_grad()
    outputs = train_model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()
    total_loss += loss.item()

train_time = time.perf_counter() - train_start
train_emissions = train_tracker.stop()

mean_train_loss = total_loss / len(train_loader)

# -----------------------------
# Inference energy measurement
# -----------------------------
infer_model = FashionCNN()
infer_model.load_state_dict(
    torch.load(
        "results/fashion_cnn.pth",
        map_location="cpu",
        weights_only=True
    )
)
infer_model.eval()

infer_tracker = EmissionsTracker(
    project_name="lab9_inference",
    output_dir="results",
    output_file="codecarbon_inference.csv",
    log_level="error",
    save_to_file=True
)

infer_tracker.start()
infer_start = time.perf_counter()

correct = 0
total = 0

with torch.inference_mode():
    for images, labels in test_loader:
        outputs = infer_model(images)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

infer_time = time.perf_counter() - infer_start
infer_emissions = infer_tracker.stop()

accuracy = 100 * correct / total

results = {
    "threads": 4,
    "training_subset_samples": len(train_subset),
    "inference_subset_samples": len(test_subset),
    "training_time_seconds": train_time,
    "training_mean_loss": mean_train_loss,
    "training_emissions_kg_co2eq": train_emissions,
    "inference_time_seconds": infer_time,
    "inference_accuracy_percent": accuracy,
    "inference_emissions_kg_co2eq": infer_emissions,
    "notes": [
        "CodeCarbon provides software-based estimates, not direct meter measurements.",
        "Results depend on regional electricity carbon intensity, hardware detection, and background system activity.",
        "A reduced dataset subset was used to keep runtime practical for the lab."
    ]
}

with open("results/energy_results.json", "w") as f:
    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4))
print("Energy benchmark completed successfully")
