# Model Input and Output Schema

## Selected Model

- Model: Lab 8 teacher_fp32.onnx
- Runtime: ONNX Runtime
- Device: CPU
- Precision: FP32
- Lab 8 accuracy: 92.75%
- Regression threshold: 90.75%

## Input

- JSON field: image
- Dimensions: 28 x 28
- Channels: 1 (grayscale)
- Pixel values: 0 to 1
- Tensor type: float32
- Internal tensor shape: 1 x 1 x 28 x 28
- Normalization mean: 0.2860
- Normalization standard deviation: 0.3530

## Output

- prediction: integer class ID from 0 to 9
- class_name: predicted clothing category
- confidence: predicted class probability
- probabilities: 10 class probabilities
- latency_ms: preprocessing and inference latency

## Endpoints

- GET /health
- POST /predict
- GET /docs

Invalid input returns HTTP 400.

The model is loaded once during application startup.
