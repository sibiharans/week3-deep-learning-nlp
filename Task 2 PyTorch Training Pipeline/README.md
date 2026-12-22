# Task 2 – PyTorch Training Pipeline

## Overview

This task implements a complete PyTorch training pipeline using the Breast Cancer Wisconsin dataset. It covers custom dataset creation, DataLoaders, neural network development, model training, validation, saving and loading model weights, and comparison with a Scikit-learn Logistic Regression baseline.

## Dataset

- **Dataset:** Breast Cancer Wisconsin
- **Source:** Scikit-learn
- **Total samples:** 569
- **Input features:** 30
- **Classes:** 2
- **Training samples:** 455
- **Validation samples:** 114

The dataset was scaled and saved as `breast_cancer.csv`.

## Requirements Completed

### Requirement 1 – Custom Dataset

Implemented a custom `CsvDataset` class by extending PyTorch's `Dataset`.

Implemented:
- `__init__()` to load the CSV data.
- `__len__()` to return the dataset size.
- `__getitem__()` to return individual feature and label tensors.

Verified:
- Dataset size: 569
- Feature tensor shape: `[30]`

### Requirement 2 – DataLoader

Created training and validation DataLoaders using `random_split()`.

Configuration:
- Training samples: 455
- Validation samples: 114
- Batch size: 32
- Training DataLoader: shuffle enabled
- Validation DataLoader: shuffle disabled

Verified batch shapes:
- Features: `[32, 30]`
- Labels: `[32]`

### Requirement 3 – MLP Model

Implemented a Multi-Layer Perceptron using PyTorch.

Architecture:

```text
Input Layer: 30 features
       |
Linear(30, 64)
       |
BatchNorm1d(64)
       |
ReLU
       |
Dropout(0.3)
       |
Linear(64, 32)
       |
BatchNorm1d(32)
       |
ReLU
       |
Dropout(0.3)
       |
Linear(32, 2)
       |
Output: 2 classes
```

**Total trainable parameters:** 4,322

### Requirement 4 – Model Training

Trained the MLP using:

- Optimizer: Adam
- Learning rate: 0.001
- Loss function: CrossEntropyLoss
- Maximum epochs: 40
- Early stopping patience: 5

The training pipeline tracks training loss and validation accuracy. It also saves and restores the best-performing model weights.

An earlier training run achieved 97.37% validation accuracy at epoch 4 and stopped early at epoch 9.

### Requirement 5 – Save, Load and Compare Models

Saved the trained PyTorch model weights in:

```text
mlp_model.pth
```

Created a new MLP instance and loaded the saved weights using `load_state_dict()`.

The loaded model was evaluated on the same validation DataLoader.

**Model persistence verification:**

| Model | Validation Accuracy |
|---|---:|
| Original PyTorch MLP | 96.49% |
| Loaded PyTorch MLP | 96.49% |

Both models produced the same validation accuracy, confirming that the saved weights were loaded successfully.

#### Logistic Regression Baseline

Implemented a Scikit-learn Logistic Regression model using the same training and validation data.

Configuration:

```python
LogisticRegression(max_iter=1000)
```

Validation accuracy: **97.37%**

Classification report:

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| 0 | 1.00 | 0.93 | 0.96 | 41 |
| 1 | 0.96 | 1.00 | 0.98 | 73 |
| **Macro Average** | **0.98** | **0.96** | **0.97** | **114** |
| **Weighted Average** | **0.97** | **0.97** | **0.97** | **114** |

#### Final Model Comparison

| Model | Validation Accuracy |
|---|---:|
| PyTorch MLP (loaded model) | 96.49% |
| Logistic Regression | 97.37% |

**Observation:** Logistic Regression achieved slightly higher validation accuracy than the PyTorch MLP in this experiment. The difference was 0.88 percentage points.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- PyTorch
- Google Colab

## Files

```text
Task 2 PyTorch Training Pipeline/
│
├── README.md
├── breast_cancer.csv
└── mlp_model.pth
```

## Conclusion

Successfully implemented a complete PyTorch training pipeline, including custom datasets, DataLoaders, an MLP model, training with early stopping, model persistence, and evaluation.

Compared the trained neural network against Logistic Regression. Both models achieved strong validation accuracy, with Logistic Regression performing slightly better in the final comparison.