
# Lab 10 – Monitoring and Retraining Policy

Student: Imam Hossain
Student ID: 73947

## 1. Prediction Monitoring

The API records timestamps, SHA-256 input hashes,
predictions, confidence, latency, input statistics
and model version in logs/predictions.jsonl.

## 2. Drift Detection

The Kolmogorov-Smirnov test compares reference
and current input distributions.

An alert is generated when the p-value is below 0.01.

Experimental results:

- Normal data: KS = 0.046, p = 0.240682.
  Status: NORMAL.
- Artificially shifted data: KS = 0.767,
  p = 1.078246e-289.
  Status: ALERT.

## 3. Retraining Policy

Retraining should be triggered when:

- Drift alerts occur for three consecutive days.
- Model accuracy decreases by more than 5%
  relative to the reference accuracy.

Retraining procedure:

1. Collect and validate newly labelled data.
2. Retrain the model.
3. Evaluate accuracy and inference latency.
4. Export the candidate model to ONNX.
5. Run automated regression tests.
6. Deploy only if all acceptance checks pass.
7. Retain the previous model for rollback.

## 4. Hidden Technical Debt

### Preprocessing Dependencies

Changes to image normalization or input dimensions
can silently reduce prediction accuracy.

Mitigation: Version preprocessing configurations
and maintain automated input validation tests.

### Data Distribution Changes

Changes in image brightness, quality or class
distribution can reduce model performance without
causing application errors.

Mitigation: Monitor input distributions, perform
regular drift tests and validate model accuracy.

## 5. Current Limitations

Drift detection has been demonstrated using normal
and artificially shifted Fashion-MNIST data.
Continuous scheduled monitoring and automatic
retraining are proposed production extensions.
