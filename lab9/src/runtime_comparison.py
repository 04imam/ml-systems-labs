import json
import time
import torch
import numpy as np
import pandas as pd
import onnxruntime as ort
from torchvision import datasets, transforms
from model import FashionCNN

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(4)

dataset = datasets.FashionMNIST(
    root="data",
    train=False,
    download=False,
    transform=transforms.ToTensor()
)

x_torch = dataset[0][0].unsqueeze(0)
x_numpy = x_torch.numpy()

warmup = 10
repetitions = 100

# -----------------------------
# PyTorch benchmark
# -----------------------------
torch_model = FashionCNN()
torch_model.load_state_dict(
    torch.load(
        "results/fashion_cnn.pth",
        map_location="cpu",
        weights_only=True
    )
)
torch_model.eval()

torch_latencies = []

with torch.inference_mode():
    for _ in range(warmup):
        torch_model(x_torch)

    for _ in range(repetitions):
        start = time.perf_counter()
        torch_model(x_torch)
        torch_latencies.append((time.perf_counter() - start) * 1000)

# -----------------------------
# ONNX Runtime benchmark
# -----------------------------
session_options = ort.SessionOptions()
session_options.intra_op_num_threads = 4
session_options.inter_op_num_threads = 1

ort_session = ort.InferenceSession(
    "results/fashion_cnn.onnx",
    sess_options=session_options,
    providers=["CPUExecutionProvider"]
)

onnx_latencies = []

for _ in range(warmup):
    ort_session.run(None, {"input": x_numpy})

for _ in range(repetitions):
    start = time.perf_counter()
    ort_session.run(None, {"input": x_numpy})
    onnx_latencies.append((time.perf_counter() - start) * 1000)

results = {
    "protocol": {
        "device": "CPU",
        "threads": 4,
        "warmup": warmup,
        "repetitions": repetitions,
        "seed": 42
    },
    "pytorch": {
        "mean_ms": float(np.mean(torch_latencies)),
        "p50_ms": float(np.percentile(torch_latencies, 50)),
        "p95_ms": float(np.percentile(torch_latencies, 95)),
        "p99_ms": float(np.percentile(torch_latencies, 99)),
        "std_ms": float(np.std(torch_latencies))
    },
    "onnxruntime": {
        "mean_ms": float(np.mean(onnx_latencies)),
        "p50_ms": float(np.percentile(onnx_latencies, 50)),
        "p95_ms": float(np.percentile(onnx_latencies, 95)),
        "p99_ms": float(np.percentile(onnx_latencies, 99)),
        "std_ms": float(np.std(onnx_latencies))
    }
}

results["difference_mean_ms"] = (
    results["pytorch"]["mean_ms"] - results["onnxruntime"]["mean_ms"]
)
results["speedup_onnx_vs_pytorch"] = (
    results["pytorch"]["mean_ms"] / results["onnxruntime"]["mean_ms"]
)

results["within_run_to_run_variation"] = (
    abs(results["difference_mean_ms"]) <
    max(results["pytorch"]["std_ms"], results["onnxruntime"]["std_ms"])
)

with open("results/runtime_comparison.json", "w") as f:
    json.dump(results, f, indent=4)

rows = []
for i in range(repetitions):
    rows.append({
        "iteration": i + 1,
        "pytorch_ms": torch_latencies[i],
        "onnxruntime_ms": onnx_latencies[i]
    })

pd.DataFrame(rows).to_csv(
    "results/runtime_comparison_measurements.csv",
    index=False
)

print(json.dumps(results, indent=4))
print("Runtime comparison completed successfully")
