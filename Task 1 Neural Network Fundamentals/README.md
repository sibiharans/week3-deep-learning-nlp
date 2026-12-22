# Task 1 – Neural Network Fundamentals

## Objective
Understand neural network fundamentals by implementing activation functions, loss functions, backpropagation, gradient calculation, and learning rate experiments using NumPy and PyTorch.

## Requirements Completed

### 1. XOR Neural Network
- Implemented a 2-4-1 neural network using NumPy.
- Used ReLU, Sigmoid, Binary Cross Entropy, and backpropagation.
- Trained for 5,000 epochs with a learning rate of 0.5.
- Achieved 100% accuracy on XOR predictions.

### 2. Activation and Loss Functions
- Implemented ReLU, Sigmoid, and Softmax.
- Implemented Mean Squared Error (MSE) and Cross Entropy.
- Tested Softmax with `[2.0, 1.0, 0.1]`.
- Verified that Softmax probabilities sum to 1.

### 3. Manual Gradient and PyTorch Autograd
- Calculated gradients manually using the chain rule.
- Verified gradients using PyTorch Autograd.

| Result | Value |
|---|---:|
| Loss | 64 |
| Gradient w.r.t. w | -32 |
| Gradient w.r.t. b | -16 |

### 4. Loss Curve and Learning Rate Experiments
Compared three learning rates over 5,000 epochs.

| Learning Rate | Final Loss |
|---|---:|
| 0.01 | 0.335042 |
| 0.5 | 0.000732 |
| 5 | 0.693147 |

Learning rate 0.5 achieved the best convergence among the tested values.

### 5. Neural Network Techniques
Briefly studied:
- **Dropout:** Prevents overfitting by randomly disabling neurons during training.
- **BatchNorm:** Normalizes layer activations to improve training stability.
- **Early Stopping:** Stops training when validation performance stops improving.

## Technologies Used
- Python
- NumPy
- PyTorch
- Matplotlib
- Google Colab

## Conclusion
Successfully completed all five requirements and gained practical understanding of neural network architecture, activation functions, loss calculations, gradient descent, backpropagation, and training optimization techniques.