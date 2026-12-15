# Lab 9 - Benchmark Protocol

Student: Imam Hossain
Student ID: 73947

## Workload
Fashion-MNIST Convolutional Neural Network (CNN).

## Benchmark Configuration
- Device: CPU
- Random seed: 42
- Warm-up iterations: 10
- Measured repetitions: 100
- Model mode: Evaluation
- Gradient computation: Disabled
- Data type: FP32

## Metrics
- p50 latency
- p95 latency
- p99 latency
- Throughput in samples per second
- CPU thread speedup
- Achieved FLOP/s
- Memory bandwidth
- Energy consumption
- Carbon emissions

## Controlled Conditions
- Laptop connected to power
- Unnecessary applications closed
- Same model weights and inputs
- Same benchmark settings for both runtimes
- Exclude model loading from steady-state measurements
- Record cold-start latency separately

## Experimental Configuration
Batch sizes: 1, 2, 4, 8, 16, 32, 64, 128
CPU threads: 1, 2, 4, 8, maximum supported
Matrix sizes: 128, 256, 512, 1024, 2048

## Runtime Comparison
Compare PyTorch and ONNX Runtime under identical
benchmark conditions using repeated measurements.

## Energy Measurement
Use CodeCarbon to estimate training and inference
energy consumption and carbon emissions.

## Limitations
Measurements may be affected by CPU temperature,
background processes, hardware power management,
and limitations of software-based energy estimation.
