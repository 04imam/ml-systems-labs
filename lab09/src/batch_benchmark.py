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

batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]
warmup = 10
repetitions = 100
results = []
raw_results = []

with torch.inference_mode():

    for batch_size in batch_sizes:

        x = torch.stack([
            dataset[i][0] for i in range(batch_size)
        ])

        for _ in range(warmup):
            model(x)

        latencies = []

        for iteration in range(repetitions):
            start = time.perf_counter()
            model(x)
            elapsed = time.perf_counter() - start
            latencies.append(elapsed)

            raw_results.append({
                "batch_size": batch_size,
                "iteration": iteration + 1,
                "latency_ms": elapsed * 1000
            })

        mean_time = np.mean(latencies)
        throughput = batch_size / mean_time

        row = {
            "batch_size": batch_size,
            "mean_batch_latency_ms": float(mean_time * 1000),
            "p50_ms": float(np.percentile(latencies, 50) * 1000),
            "p95_ms": float(np.percentile(latencies, 95) * 1000),
            "p99_ms": float(np.percentile(latencies, 99) * 1000),
            "throughput_samples_per_second": float(throughput),
            "mean_latency_per_sample_ms": float(
                mean_time * 1000 / batch_size
            )
        }

        results.append(row)

        print(
            f"Batch {batch_size:3d} | "
            f"Latency: {mean_time * 1000:.3f} ms | "
            f"Throughput: {throughput:.2f} samples/s",
            flush=True
        )

df = pd.DataFrame(results)

df["throughput_gain_percent"] = (
    df["throughput_samples_per_second"].pct_change() * 100
)

df.to_csv("results/batch_scaling.csv", index=False)

pd.DataFrame(raw_results).to_csv(
    "results/batch_measurements.csv", index=False
)

best = max(
    results,
    key=lambda row: row["throughput_samples_per_second"]
)

summary = {
    "threads": 4,
    "warmup": warmup,
    "repetitions": repetitions,
    "best_batch_size": best["batch_size"],
    "maximum_throughput": best["throughput_samples_per_second"],
    "measurements": results
}

with open("results/batch_scaling.json", "w") as f:
    json.dump(summary, f, indent=4)

plt.figure(figsize=(10, 6))

plt.plot(
    df["batch_size"],
    df["throughput_samples_per_second"],
    marker="o",
    linewidth=2,
    color="steelblue"
)

plt.xscale("log", base=2)
plt.xticks(batch_sizes, batch_sizes)
plt.xlabel("Batch size")
plt.ylabel("Throughput (samples/second)")
plt.title("Fashion-MNIST CNN - Batch Throughput Scaling")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/batch_throughput.png", dpi=300)
plt.close()

print("\nBest batch size:", best["batch_size"])
print(
    f"Maximum throughput: "
    f"{best['throughput_samples_per_second']:.2f} samples/s"
)
print("Batch scaling benchmark completed successfully")
