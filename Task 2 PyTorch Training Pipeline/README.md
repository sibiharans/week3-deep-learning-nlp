# Task 2 – PyTorch Training Pipeline

## Objective
Build a complete PyTorch training pipeline using the Breast Cancer Wisconsin dataset. Implement a custom Dataset, DataLoaders, an MLP model, a training loop with early stopping, and model evaluation.

## Dataset
- Dataset: Breast Cancer Wisconsin (Scikit-learn)
- Total samples: 569
- Input features: 30
- Output classes: 2
- Preprocessing: StandardScaler
- CSV file: `breast_cancer.csv`

## Requirements Completed

### Requirement 1 – Custom Dataset
- Created a custom `CsvDataset` class by extending `torch.utils.data.Dataset`.
- Implemented `__init__()`, `__len__()`, and `__getitem__()`.
- Loaded the dataset from a CSV file.
- Converted features and labels into PyTorch tensors.

### Requirement 2 – DataLoaders
- Split the dataset into training and validation sets.
- Training samples: 455
- Validation samples: 114
- Batch size: 32
- Training DataLoader uses `shuffle=True`.
- Validation DataLoader uses `shuffle=False`.

### Requirement 3 – MLP Model
Built an MLP using `nn.Module` with:
- Linear layers
- BatchNorm1d
- ReLU activation
- Dropout (0.3)

**Model Architecture:**

`30 → 64 → 32 → 2`

| Metric | Result |
|---|---:|
| Total Parameters | 4,322 |
| Trainable Parameters | 4,322 |

Verified model input and output tensor shapes.

### Requirement 4 – Training Loop
- Optimizer: Adam
- Learning rate: 0.001
- Loss function: CrossEntropyLoss
- Maximum epochs: 40
- Early stopping patience: 5

**Training Results:**

| Metric | Result |
|---|---:|
| Epochs Completed | 9 |
| Best Epoch | 4 |
| Best Validation Accuracy | 97.37% |
| Final Training Loss | 0.1534 |

Early stopping automatically stopped training after five consecutive epochs without validation accuracy improvement. The best model weights were restored.

### Requirement 5 – Save, Load and Model Comparison
Planned implementation:
- Save the trained model using `torch.save(model.state_dict(), ...)`.
- Load the saved weights into a new MLP instance.
- Set the loaded model to evaluation mode.
- Verify that the loaded model produces identical validation accuracy.
- Train a Scikit-learn Logistic Regression model and compare its accuracy with the PyTorch MLP.

**Note:** Complete and record the actual Requirement 5 results before marking this section complete.

## Technologies Used
- Python
- PyTorch
- Scikit-learn
- Pandas
- NumPy
- Google Colab / VS Code

## Conclusion
This task covers the complete PyTorch training workflow, from dataset preparation and batching to neural network construction, model training, early stopping, model saving, and comparison with a traditional machine learning model.
