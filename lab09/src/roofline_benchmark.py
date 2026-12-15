import time
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(4)

warmup = 10
repetitions = 100

sizes = [128, 256, 512, 1024, 2048]
results = []
raw_results = []

theoretical_peak = 4 * 5.0 * 32

print("Starting matrix multiplication benchmark")
print("CPU threads:", torch.get_num_threads())

with torch.inference_mode():

    for n in sizes:

        a = torch.randn(n, n, dtype=torch.float32)
        b = torch.randn(n, n, dtype=torch.float32)
        c = torch.empty_like(a)

        for _ in range(warmup):
            torch.mm(a, b, out=c)

        times = []

        for iteration in range(repetitions):
            start = time.perf_counter()
            torch.mm(a, b, out=c)
            elapsed = time.perf_counter() - start
            times.append(elapsed)

            raw_results.append({
                "workload": f"matmul_{n}",
                "iteration": iteration + 1,
                "time_seconds": elapsed
            })

        mean_time = float(np.mean(times))

        flops = 2 * n ** 3
        bytes_accessed = 3 * 4 * n ** 2

        gflops = flops / mean_time / 1e9
        intensity = flops / bytes_accessed

        results.append({
            "workload": f"matmul_{n}",
            "matrix_size": n,
            "mean_time_ms": mean_time * 1000,
            "gflops": gflops,
            "arithmetic_intensity": intensity
        })

        print(
            f"Matrix {n}x{n} | "
            f"Time: {mean_time * 1000:.4f} ms | "
            f"Performance: {gflops:.2f} GFLOP/s | "
            f"Intensity: {intensity:.2f} FLOP/byte",
            flush=True
        )

    print("\nStarting memory bandwidth benchmark")

    N = 16_000_000

    a = torch.randn(N, dtype=torch.float32)
    b = torch.randn(N, dtype=torch.float32)
    c = torch.empty_like(a)

    for _ in range(warmup):
        torch.add(a, b, out=c)

    times = []

    for iteration in range(repetitions):
        start = time.perf_counter()
        torch.add(a, b, out=c)
        elapsed = time.perf_counter() - start
        times.append(elapsed)

        raw_results.append({
            "workload": "elementwise_add",
            "iteration": iteration + 1,
            "time_seconds": elapsed
        })

    mean_time = float(np.mean(times))

    bandwidth = (3 * 4 * N) / mean_time / 1e9
    add_gflops = N / mean_time / 1e9
    add_intensity = 1 / 12

    print(f"Memory bandwidth: {bandwidth:.2f} GB/s")
    print(f"Element-wise add: {add_gflops:.2f} GFLOP/s")

measured_peak = max(row["gflops"] for row in results)

ridge_point = measured_peak / bandwidth
theoretical_ridge = theoretical_peak / bandwidth

results.append({
    "workload": "elementwise_add",
    "matrix_size": 0,
    "mean_time_ms": mean_time * 1000,
    "gflops": add_gflops,
    "arithmetic_intensity": add_intensity
})

for row in results:

    ai = row["arithmetic_intensity"]

    row["classification"] = (
        "Memory-bound region"
        if ai < ridge_point
        else "Compute-bound region"
    )

    row["empirical_roof_gflops"] = min(
        measured_peak, bandwidth * ai
    )

    row["theoretical_peak_percent"] = (
        row["gflops"] / theoretical_peak * 100
    )

df = pd.DataFrame(results)

df.to_csv("results/roofline_results.csv", index=False)

pd.DataFrame(raw_results).to_csv(
    "results/roofline_measurements.csv", index=False
)

summary = {
    "cpu": "Intel Core i7-13700H",
    "threads": 4,
    "dtype": "FP32",
    "warmup": warmup,
    "repetitions": repetitions,
    "elementwise_elements": N,
    "memory_bandwidth_gbs": bandwidth,
    "theoretical_peak_gflops": theoretical_peak,
    "measured_peak_gflops": measured_peak,
    "empirical_ridge_point": ridge_point,
    "theoretical_ridge_point": theoretical_ridge,
    "peak_assumptions": "Four P-cores at 5 GHz, 32 FP32 FLOPs per cycle",
    "classification_method": "Arithmetic intensity relative to empirical ridge point",
    "source": "https://www.intel.com/content/www/us/en/products/sku/232128/intel-core-i713700h-processor-24m-cache-up-to-5-00-ghz/specifications.html",
    "measurements": results
}

with open("results/roofline_results.json", "w") as f:
    json.dump(summary, f, indent=4)

intensities = np.logspace(-2, 3, 500)

empirical_roof = np.minimum(
    measured_peak, bandwidth * intensities
)

theoretical_roof = np.minimum(
    theoretical_peak, bandwidth * intensities
)

plt.figure(figsize=(12, 7))

plt.loglog(
    intensities,
    empirical_roof,
    linewidth=2,
    label="Empirical roofline"
)

plt.loglog(
    intensities,
    theoretical_roof,
    linestyle="--",
    label="Estimated theoretical roofline"
)

plt.axvline(
    ridge_point,
    linestyle=":",
    color="gray",
    label=f"Empirical ridge: {ridge_point:.2f}"
)

for row in results:

    x = row["arithmetic_intensity"]
    y = row["gflops"]

    plt.scatter(x, y, s=70)

    plt.annotate(
        row["workload"],
        (x, y),
        xytext=(5, -12),
        textcoords="offset points",
        fontsize=8
    )

plt.xlabel("Arithmetic intensity (FLOP/byte)")
plt.ylabel("Achieved performance (GFLOP/s)")
plt.title("Roofline Analysis - Intel Core i7-13700H")
plt.grid(True, which="both", alpha=0.25)
plt.legend()
plt.tight_layout()
plt.savefig("results/roofline_plot.png", dpi=300)
plt.close()

print("\nMeasured compute peak:", measured_peak, "GFLOP/s")
print("Estimated theoretical peak:", theoretical_peak, "GFLOP/s")
print("Measured memory bandwidth:", bandwidth, "GB/s")
print("Empirical ridge point:", ridge_point, "FLOP/byte")

print("\nWorkload classification:")
print(df[[
    "workload",
    "gflops",
    "arithmetic_intensity",
    "classification"
]].to_string(index=False))

print("\nRoofline benchmark completed successfully")
