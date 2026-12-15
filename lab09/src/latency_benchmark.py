import time
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from model import FashionCNN

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(4)

model = FashionCNN()
model.load_state_dict(
    torch.load(
        "results/fashion_cnn.pth",
        map_location="cpu",
        weights_only=True
    )
)
model.eval()

dataset = datasets.FashionMNIST(
    root="data",
    train=False,
    download=False,
    transform=transforms.ToTensor()
)

x = dataset[0][0].unsqueeze(0)

warmup = 10
repetitions = 100
latencies = []

with torch.inference_mode():

    start = time.perf_counter()
    model(x)
    cold_start = (time.perf_counter() - start) * 1000

    for _ in range(warmup):
        model(x)

    for _ in range(repetitions):
        start = time.perf_counter()
        model(x)
        elapsed = (time.perf_counter() - start) * 1000
        latencies.append(elapsed)

latencies = np.array(latencies)

results = {
    "device": "CPU",
    "threads": 4,
    "seed": 42,
    "warmup": warmup,
    "repetitions": repetitions,
    "cold_start_ms": float(cold_start),
    "mean_ms": float(np.mean(latencies)),
    "p50_ms": float(np.percentile(latencies, 50)),
    "p95_ms": float(np.percentile(latencies, 95)),
    "p99_ms": float(np.percentile(latencies, 99)),
    "std_ms": float(np.std(latencies)),
    "throughput_samples_per_second": float(
        1000 / np.mean(latencies)
    ),
    "cold_start_ratio": float(
        cold_start / np.median(latencies)
    )
}

with open("results/latency_results.json", "w") as f:
    json.dump(results, f, indent=4)

pd.DataFrame({
    "iteration": range(1, repetitions + 1),
    "latency_ms": latencies
}).to_csv("results/latency_measurements.csv", index=False)

plt.figure(figsize=(10, 6))

plt.hist(
    latencies,
    bins=20,
    color="steelblue",
    edgecolor="black",
    alpha=0.8
)

for percentile, color in [(50, "green"), (95, "orange"), (99, "red")]:
    value = np.percentile(latencies, percentile)
    plt.axvline(
        value,
        color=color,
        linestyle="--",
        label=f"p{percentile}: {value:.3f} ms"
    )

plt.xlabel("Inference latency (ms)")
plt.ylabel("Frequency")
plt.title("Fashion-MNIST CNN - CPU Latency Distribution")
plt.legend()
plt.tight_layout()
plt.savefig("results/latency_histogram.png", dpi=300)
plt.close()

print(json.dumps(results, indent=4))
print("Latency benchmark completed successfully")
