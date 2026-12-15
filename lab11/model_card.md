
# Lab 11 - Model Card

Student: Imam Hossain
Student ID: 73947

## 1. Model Overview and Intended Use

The FashionCNN model is a PyTorch convolutional neural
network for classifying Fashion-MNIST images into 10
clothing categories.

The Adult income classifier is a logistic regression
model used to investigate group-level fairness.

Both models are intended for educational and research
purposes, not high-stakes production decisions.

## 2. Dataset

Fashion-MNIST:
- 60,000 training images.
- 10,000 test images.
- 28x28 grayscale images.
- 10 clothing categories.

Adult:
- 48,842 records.
- 70% training and 30% testing split.
- Binary income classification.
- Sex and race excluded from prediction features.
- Sensitive attributes used for fairness evaluation
  and training-sample reweighting.

## 3. Robustness Metrics

Original clean accuracy: 89.23%.

| Corruption | Severity | Accuracy |
|---|---|---|
| Gaussian noise | 0.20 | 64.66% |
| Gaussian blur | Radius 2 | 71.33% |
| Brightness | Factor 0.5 | 86.49% |

Gaussian noise produced the largest accuracy reduction.

## 4. Adversarial Robustness

Adversarial training used epsilon 0.03 with
50% clean and 50% adversarial samples in each batch.

| Epsilon | Original | Defended |
|---|---|---|
| 0.00 | 89.23% | 89.89% |
| 0.01 | 81.55% | 86.64% |
| 0.02 | 72.06% | 83.10% |
| 0.05 | 41.21% | 69.94% |
| 0.10 | 16.58% | 43.24% |

Adversarial training improved both clean accuracy
and FGSM robustness in this experiment.

The defence does not guarantee robustness against
stronger or different adversarial attacks.

## 5. Fairness Evaluation

| Metric | Baseline | Reweighted |
|---|---|---|
| Overall accuracy | 85.39% | 84.42% |
| Sex DP difference | 0.1684 | 0.0773 |
| Race DP difference | 0.1640 | 0.1329 |
| Sex EO difference | 0.0837 | 0.1480 |
| Race EO difference | 0.2401 | 0.2177 |

Reweighting improved demographic parity for sex
and race, but worsened equalized odds for sex.

Overall accuracy decreased by 0.97 percentage points.

## 6. Limitations

- Sensitivity to Gaussian noise and image blur.
- Vulnerability to adversarial perturbations.
- Limited generalization beyond training datasets.
- Small demographic groups may produce unstable metrics.
- Removing sensitive attributes does not eliminate bias.
- FGSM testing does not establish certified robustness.
- Additional fine-tuning may partly explain the observed
  clean accuracy improvement.

## 7. Ethical Considerations

- Protect personal and sensitive information.
- Avoid discriminatory automated decisions.
- Evaluate performance across demographic groups.
- Communicate limitations transparently.
- Require human oversight in high-stakes applications.

The Adult model should not be used for employment,
lending or other consequential decisions.

## 8. Reproducibility

Random seed: 42.

Experiments:
- src/robustness.py
- src/adversarial.py
- src/fairness.py

Experimental evidence is stored in results/.
