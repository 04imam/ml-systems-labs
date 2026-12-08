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
torch.set_num_interop_threads(1)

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

thread_counts = [1, 2, 4, 8, 20]
warmup = 10
repetitions = 100

results = []
raw_results = []
baseline = None

with torch.inference_mode():

    for threads in thread_counts:

        torch.set_num_threads(threads)

        for _ in range(warmup):
            model(x)

        latencies = []

        for iteration in range(repetitions):
            start = time.perf_counter()
            model(x)
            elapsed = time.perf_counter() - start
            latencies.append(elapsed)

            raw_results.append({
                "threads": threads,
                "iteration": iteration + 1,
                "latency_ms": elapsed * 1000
            })

        mean_time = float(np.mean(latencies))

        if baseline is None:
            baseline = mean_time

        speedup = baseline / mean_time
        efficiency = speedup / threads * 100

        row = {
            "threads": threads,
            "mean_latency_ms": mean_time * 1000,
            "p50_ms": float(np.percentile(latencies, 50) * 1000),
            "p95_ms": float(np.percentile(latencies, 95) * 1000),
            "p99_ms": float(np.percentile(latencies, 99) * 1000),
            "throughput_samples_per_second": 1 / mean_time,
            "actual_speedup": speedup,
            "ideal_speedup": threads,
            "efficiency_percent": efficiency
        }

        results.append(row)

        print(
            f"Threads: {threads:2d} | "
            f"Latency: {mean_time * 1000:.3f} ms | "
            f"Speedup: {speedup:.3f}x | "
            f"Efficiency: {efficiency:.2f}%",
            flush=True
        )

df = pd.DataFrame(results)

df.to_csv("results/thread_scaling.csv", index=False)

pd.DataFrame(raw_results).to_csv(
    "results/thread_measurements.csv", index=False
)

best = min(results, key=lambda row: row["mean_latency_ms"])

summary = {
    "cpu": "Intel Core i7-13700H",
    "physical_cores": 14,
    "logical_processors": 20,
    "batch_size": 1,
    "warmup": warmup,
    "repetitions": repetitions,
    "best_thread_count": best["threads"],
    "measurements": results
}

with open("results/thread_scaling.json", "w") as f:
    json.dump(summary, f, indent=4)

plt.figure(figsize=(10, 6))

plt.plot(
    df["threads"],
    df["actual_speedup"],
    marker="o",
    linewidth=2,
    label="Measured speedup"
)

plt.plot(
    df["threads"],
    df["ideal_speedup"],
    linestyle="--",
    marker="s",
    label="Ideal linear speedup"
)

plt.xticks(thread_counts)
plt.xlabel("CPU threads")
plt.ylabel("Speedup relative to one thread")
plt.title("Fashion-MNIST CNN - CPU Thread Scaling")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("results/thread_speedup.png", dpi=300)
plt.close()

plt.figure(figsize=(10, 6))
plt.plot(
    df["threads"],
    df["mean_latency_ms"],
    marker="o"
)
plt.xticks(thread_counts)
plt.xlabel("CPU threads")
plt.ylabel("Mean inference latency (ms)")
plt.title("Inference Latency vs CPU Threads")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/thread_latency.png", dpi=300)
plt.close()

print("\nBest thread count:", best["threads"])
print(f"Best latency: {best['mean_latency_ms']:.3f} ms")
print("Thread scaling benchmark completed successfully")
