# Lab 9 - Benchmarking and Acceleration Concepts

## Student Information
- Name: Imam Hossain
- Student ID: 73947
- Course: Machine Learning Systems
- Date: 8 December 2026

## 1. Experimental Environment

- CPU: Intel Core i7-13700H
- Physical cores: 14
- Logical processors: 20
- Operating system: Windows
- Python: 3.11.8
- Frameworks: PyTorch and ONNX Runtime
- Dataset: Fashion-MNIST
- Random seed: 42
- Warm-up iterations: 10
- Measured repetitions: 100
- Baseline CPU threads: 4
- Precision: FP32

The benchmark protocol is documented separately in
benchmark_protocol.md.

## 2. Model Training

The Fashion-MNIST CNN was trained for three epochs.

| Epoch | Training Loss |
|---|---:|
| 1 | 0.4683 |
| 2 | 0.2960 |
| 3 | 0.2503 |

Final test accuracy: 89.23%.

## 3. Single-Sample Latency

| Metric | Result |
|---|---:|
| Mean latency | 0.452 ms |
| p50 | 0.326 ms |
| p95 | 0.613 ms |
| p99 | 1.016 ms |
| Cold-start latency | 1.299 ms |
| Throughput | 2211.89 samples/s |

The first inference was approximately 3.99 times slower
than the median steady-state inference.

![Latency histogram](results/latency_histogram.png)

## 4. Batch Size Scaling

| Batch Size | Throughput (samples/s) |
|---:|---:|
| 1 | 945.43 |
| 2 | 902.42 |
| 4 | 1249.45 |
| 8 | 1574.25 |
| 16 | 1835.85 |
| 32 | 1955.73 |
| 64 | 1844.44 |
| 128 | 1271.22 |

The best measured batch size was 32.
Throughput stopped improving beyond this point.

Possible causes include cache pressure and memory overhead.
These causes were not directly measured.

![Batch scaling](results/batch_throughput.png)

## 5. CPU Thread Scaling

| Threads | Latency (ms) | Speedup | Efficiency |
|---:|---:|---:|---:|
| 1 | 1.806 | 1.000 | 100.00% |
| 2 | 1.636 | 1.104 | 55.22% |
| 4 | 1.088 | 1.660 | 41.50% |
| 8 | 1.175 | 1.538 | 19.22% |
| 20 | 1.783 | 1.013 | 5.07% |

Four threads provided the lowest measured latency.
Additional threads introduced diminishing returns,
potentially due to synchronization and scheduling overhead.

![Thread speedup](results/thread_speedup.png)

![Thread latency](results/thread_latency.png)

## 6. Roofline Analysis

- Measured compute peak: 71.50 GFLOP/s
- Estimated theoretical peak: 640 GFLOP/s
- Measured memory bandwidth: 15.20 GB/s
- Empirical ridge point: 4.71 FLOP/byte

| Workload | GFLOP/s | FLOP/byte | Region |
|---|---:|---:|---|
| Matmul 128 | 44.24 | 21.33 | Compute-bound |
| Matmul 256 | 57.14 | 42.67 | Compute-bound |
| Matmul 512 | 59.31 | 85.33 | Compute-bound |
| Matmul 1024 | 70.73 | 170.67 | Compute-bound |
| Matmul 2048 | 71.50 | 341.33 | Compute-bound |
| Element-wise add | 1.27 | 0.083 | Memory-bound |

Matrix multiplication performance was calculated
using 2*n^3 divided by execution time.

Memory bandwidth was calculated using 3*4*N
divided by execution time.

The theoretical ceiling assumes four performance cores,
5 GHz frequency and 32 FP32 FLOPs per cycle.

This ceiling is an analytical estimate, not an officially
published Intel FP32 throughput measurement.

The classifications describe empirical roofline regions
rather than definitive hardware bottlenecks.

![Roofline analysis](results/roofline_plot.png)

## 7. Energy and Carbon Estimation

CodeCarbon was used to estimate energy consumption
and carbon emissions.

| Metric | Training | Inference |
|---|---:|---:|
| Samples | 2048 | 1000 |
| Workload duration (s) | 2.648 | 2.434 |
| Tracker duration (s) | 3.731 | 3.751 |
| Energy (kWh) | 0.0000120477 | 0.0000119532 |
| Emissions (kg CO2eq) | 0.0000070913 | 0.0000070357 |

The energy experiment used reduced dataset subsets.

Training and inference had similar estimated total energy,
but processed different numbers of samples.

CodeCarbon values are software-based estimates affected
by hardware detection, regional electricity carbon
intensity, tracking overhead and background activity.

The latest rows from the CodeCarbon CSV files were used.

## 8. PyTorch vs ONNX Runtime

Five independent benchmark runs were performed under
the same nominal CPU thread count, model weights,
input, warm-up and repetition settings.

| Run | PyTorch (ms) | ONNX (ms) | Speedup |
|---:|---:|---:|---:|
| 1 | 1.1523 | 0.4885 | 2.359 |
| 2 | 1.0770 | 0.3447 | 3.124 |
| 3 | 1.1241 | 0.3492 | 3.219 |
| 4 | 1.3392 | 0.3568 | 3.753 |
| 5 | 1.5611 | 0.3749 | 4.164 |

Mean PyTorch latency: 1.2508 ms.
Mean ONNX Runtime latency: 0.3828 ms.

Overall speedup: 3.267x.
Mean latency reduction: 69.39%.

Between-run standard deviations:
- PyTorch: 0.2001 ms
- ONNX Runtime: 0.0602 ms

Mean paired latency difference: 0.8679 ms.
Standard deviation of paired differences: 0.2140 ms.

ONNX Runtime was faster in all five runs.

The observed advantage exceeded the measured
between-run variation.

The original single-run comparison script uses
within-run standard deviation, despite its field name.
The independent runs provide the between-run evidence.

## 9. Limitations

- CPU temperature and frequency may vary.
- Background applications may affect performance.
- CPU thread scheduling was not directly controlled.
- Separate experiments showed different baseline latencies.
- Theoretical peak performance is an approximation.
- CodeCarbon measurements are estimated.
- Runtime tests always executed PyTorch before ONNX.
- Numerical equivalence of runtime outputs was not
  independently verified by the benchmark.
- Results apply to this hardware and workload.

## 10. Conclusion

The experiments demonstrated latency benchmarking,
batch scaling, CPU parallelization, roofline analysis,
energy estimation and runtime acceleration.

The optimal measured batch size was 32, while four
threads provided the best single-sample latency in
the thread-scaling experiment.

ONNX Runtime achieved an overall 3.27x speedup
over PyTorch across five independent runs.

## References

1. Lab 9 Manual - Benchmarking and Acceleration Concepts.
2. Reddi, Machine Learning Systems, Chapters 11, 12 and 18.
3. https://www.intel.com/
4. https://pytorch.org/
5. https://onnxruntime.ai/
6. https://codecarbon.io/
