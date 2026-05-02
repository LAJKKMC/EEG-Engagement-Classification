# EEG Cognitive Engagement Classification

This project aims to predict cognitive engagement using EEG and wearable sensor data.

## Methods
- Decision Tree
- MLP (Neural Network)
- Naive Bayes

## Experimental Setup
- Cross-subject evaluation (A1-A8 → train, A9-A10 → test)
- Comparison:
  - EEG only
  - EEG + wearable (HR, EDA)

## Results

| Model | Modality | Accuracy | F1 |
|------|--------|--------|-----|
| Decision Tree | EEG | 0.4056 | 0.4699 |
| Decision Tree | EEG+Wearable | 0.4673 | 0.4298 |
| MLP | EEG | 0.5634 | 0.5338 |
| MLP | EEG+Wearable | 0.5389 | 0.5150 |
| Naive Bayes | EEG | 0.5279 | 0.5188 |
| Naive Bayes | EEG+Wearable | 0.5021 | 0.5105 |

## Key Findings
- MLP performs best
- Wearable signals did not improve performance
- Cross-subject generalization is challenging

## How to Run

```bash
python src/train_mlp.py
python src/train_cross_subject.py