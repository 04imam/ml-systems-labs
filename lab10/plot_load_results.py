from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

results = Path("results")

files = {
    1: "load_1user_stats.csv",
    10: "load_10users_stats.csv",
    50: "load_50users_stats.csv",
    100: "load_100users_stats.csv"
}

records = []

for users, filename in files.items():
    df = pd.read_csv(results / filename)
    row = df[df["Name"] == "Aggregated"].iloc[0]

    records.append({
        "Users": users,
        "Requests": row["Request Count"],
        "Failures": row["Failure Count"],
        "Average_ms": row["Average Response Time"],
        "P50_ms": row["50%"],
        "P95_ms": row["95%"],
        "P99_ms": row["99%"],
        "Throughput_RPS": row["Requests/s"],
        "Error_Rate_pct": (
            100 * row["Failure Count"] / row["Request Count"]
        )
    })

summary = pd.DataFrame(records)
summary.to_csv(results / "load_test_summary.csv", index=False)

print("\nLOAD TEST SUMMARY\n")
print(summary.to_string(index=False))

plt.figure(figsize=(9, 6))

for metric in ["Average_ms", "P50_ms", "P95_ms", "P99_ms"]:
    plt.plot(summary["Users"], summary[metric],
             marker="o", label=metric)

plt.xlabel("Concurrent Users")
plt.ylabel("Response Time (ms)")
plt.title("API Latency vs Concurrent Users")
plt.xticks(summary["Users"])
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(results / "load_test_latency.png", dpi=300)
plt.close()

plt.figure(figsize=(9, 6))
plt.plot(summary["Users"], summary["Throughput_RPS"],
         marker="o", color="green")
plt.xlabel("Concurrent Users")
plt.ylabel("Requests per Second")
plt.title("API Throughput vs Concurrent Users")
plt.xticks(summary["Users"])
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(results / "load_test_throughput.png", dpi=300)
plt.close()

plt.figure(figsize=(9, 6))
plt.bar(summary["Users"].astype(str),
        summary["Error_Rate_pct"], color="red")
plt.xlabel("Concurrent Users")
plt.ylabel("Error Rate (%)")
plt.title("API Error Rate vs Concurrent Users")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig(results / "load_test_error_rate.png", dpi=300)
plt.close()

print("\nAll performance graphs generated successfully.")
