
# Lab 11 - Individual Project Hardening

Student: Imam Hossain
Student ID: 73947

## Project Title

Real-Time Traffic Sign Recognition for
Driver-Assistance on a CPU-Only Edge Device

## 1. Baseline Model

- Architecture: ResNet-18 FP32
- Dataset: GTSRB
- Number of classes: 43
- Input resolution: 48x48 RGB
- Device: CPU
- Existing checkpoint: baseline_best.pt

## 2. Experimental Methodology

Reproducible dataset subsets:

- Training: 2048 images
- Validation: 1200 images
- Testing: 2400 images
- Random seed: 42

Corruption experiments included Gaussian noise,
Gaussian blur and brightness changes.

Validation data was used to identify the weakest
condition. Held-out test data was used for the
final before-and-after comparison.

## 3. Identified Weakness

Gaussian noise with sigma 0.2 was the most
serious weakness.

Validation accuracy decreased from 97.08%
on clean images to 31.08% under severe noise.

## 4. Error-Slice Analysis

The baseline model achieved 0% accuracy under
severe noise for several traffic sign classes.

| Class ID | Samples | Errors |
|---|---:|---:|
| 0 | 10 | 10 |
| 6 | 30 | 30 |
| 8 | 97 | 97 |
| 31 | 46 | 46 |
| 24 | 20 | 20 |
| 20 | 20 | 20 |
| 22 | 18 | 18 |
| 21 | 11 | 11 |
| 30 | 25 | 25 |
| 32 | 10 | 10 |

Class 8 was particularly concerning because
all 97 evaluated samples were misclassified.

Complete per-class results for both models
are available in project_error_slices.csv.

## 5. Hardening Strategy

The existing ResNet-18 model was fine-tuned
using Gaussian noise augmentation.

- 50% clean images.
- 50% corrupted images.
- Gaussian noise sigma: 0.2.
- Optimizer: AdamW.
- Learning rate: 0.0001.
- Training batches: 64.
- Earlier model layers frozen.
- Final residual block and classifier fine-tuned.

The original checkpoint was preserved.

## 6. Validation Results

| Condition | Original | Hardened |
|---|---:|---:|
| Clean | 97.08% | 97.83% |
| Noise 0.2 | 31.08% | 55.25% |

## 7. Held-Out Test Results

| Condition | Original | Hardened | Change (pp) |
|---|---:|---:|---:|
| Clean | 96.67% | 96.50% | -0.17 |
| Noise 0.05 | 82.67% | 88.08% | +5.42 |
| Noise 0.10 | 62.17% | 73.88% | +11.71 |
| Noise 0.20 | 34.29% | 53.12% | +18.83 |
| Blur 1 | 95.46% | 95.38% | -0.08 |
| Blur 2 | 89.04% | 87.25% | -1.79 |
| Brightness 0.50 | 92.75% | 93.58% | +0.83 |
| Brightness 0.75 | 95.54% | 95.67% | +0.12 |
| Brightness 1.25 | 95.92% | 96.08% | +0.17 |
| Brightness 1.50 | 94.83% | 94.54% | -0.29 |

## 8. Trade-Off and Limitations

The hardened model improved severe-noise accuracy
by 18.83 percentage points while reducing clean
accuracy by only 0.17 percentage points.

Blur robustness decreased slightly, demonstrating
that targeted hardening does not necessarily
improve every corruption condition.

The experiments used dataset subsets rather than
the complete GTSRB dataset.

Severe noise remains a significant limitation.
Additional testing under real driving conditions
and CPU latency benchmarking are required.

The model is not validated for safety-critical
autonomous driving deployment.

## 9. Conclusion

Targeted noise augmentation successfully reduced
the most serious identified weakness while
preserving most of the original clean accuracy.

## 10. Generated Evidence

- results/project_validation.csv
- results/project_robustness.csv
- results/project_error_slices.csv
- results/project_comparison.csv
- results/project_noise.png
- results/project_blur.png
- results/project_brightness.png
- models/gtsrb_hardened.pth
