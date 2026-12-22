# Deep Learning and NLP Assessment

## Overview

This repository contains practical implementations of Deep Learning and Natural Language Processing concepts using Python, NumPy, PyTorch, Scikit-learn, Hugging Face Transformers, and FastAPI.

The assessment is divided into four tasks, covering neural network fundamentals, PyTorch training pipelines, classical NLP techniques, transformer models, fine-tuning, and model deployment.

## Project Structure

```text
Deep Learning and NLP/
│
├── Task 1 Neural Network Fundamentals/
│   └── README.md
│
├── Task 2 PyTorch Training Pipeline/
│   ├── README.md
│   ├── breast_cancer.csv
│   └── mlp_model.pth
│
├── Task 3 Classical NLP Baseline and Embeddings/
│   └── README.md
│
├── Task 4 Transformers Pipelines, Fine-tuning and Serving/
│   ├── README.md
│   └── saved_distilbert_model/
│
└── README.md
```

## Task 1 – Neural Network Fundamentals

### Topics Covered

- Implemented a neural network from scratch using NumPy.
- Built a 2-4-1 neural network to solve the XOR problem.
- Implemented ReLU, Sigmoid, and Softmax activation functions.
- Implemented Mean Squared Error and Cross-Entropy loss.
- Performed manual backpropagation and gradient calculations.
- Verified gradients using PyTorch Autograd.
- Compared different learning rates.
- Studied Dropout, Batch Normalization, and Early Stopping.

### Key Results

| Experiment | Result |
|---|---:|
| XOR training accuracy | 100% |
| XOR final loss | 0.000732 |
| Softmax probability sum | 1.0 |
| Learning rate 0.01 final loss | 0.335042 |
| Learning rate 0.5 final loss | 0.000732 |
| Learning rate 5 final loss | 0.693147 |

## Task 2 – PyTorch Training Pipeline

### Topics Covered

- Created a custom PyTorch Dataset.
- Implemented DataLoaders.
- Built a Multi-Layer Perceptron.
- Used Batch Normalization, ReLU, and Dropout.
- Trained the model using Adam and CrossEntropyLoss.
- Implemented early stopping.
- Saved and loaded model weights.
- Compared PyTorch MLP with Logistic Regression.

### Dataset

- Breast Cancer Wisconsin dataset
- 569 samples
- 30 input features
- 2 classes
- 455 training samples
- 114 validation samples

### Final Results

| Model | Validation Accuracy |
|---|---:|
| PyTorch MLP (loaded model) | 96.49% |
| Logistic Regression | 97.37% |

The original and loaded PyTorch models both achieved 96.49% validation accuracy in the save/load verification.

Logistic Regression achieved 97.37%, performing 0.88 percentage points better than the loaded MLP in the final comparison.

## Task 3 – Classical NLP Baseline and Embeddings

### Topics Covered

- Text preprocessing and cleaning.
- TF-IDF vectorization.
- Logistic Regression for text classification.
- Extracting important words for each category.
- GloVe word embeddings.
- Finding similar words using word vectors.
- Word analogy experiments.
- Creating sentence embeddings by averaging word vectors.
- Comparing TF-IDF and GloVe-based classification.

### Dataset

- 400 support tickets
- 4 categories: Account, Billing, General, Technical
- 100 samples per category

### Key Results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 100% | 1.00 |
| Average GloVe Embeddings + Logistic Regression | 100% | 1.00 |

**Important limitation:** The dataset contains repeated ticket templates. This can cause similar or identical examples to appear in training and testing sets, resulting in inflated evaluation scores. A larger dataset with more varied ticket descriptions is needed to measure real-world generalisation.

## Task 4 – Transformers, Fine-tuning and Serving

### Topics Covered

- Loaded and explored BERT and GPT model architectures.
- Used Hugging Face tokenizers.
- Used fill-mask, text-generation, sentiment analysis, and NER pipelines.
- Fine-tuned DistilBERT for support ticket classification.
- Compared TF-IDF and DistilBERT.
- Built a FastAPI prediction service.
- Saved and loaded the fine-tuned model.
- Tested API validation and prediction responses.
- Compared BERT encoder and GPT decoder architectures.

### Dataset

- 400 support tickets
- 320 training samples
- 80 testing samples
- 4 categories: Account, Billing, General, Technical

### Model Comparison

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 100% | 1.00 |
| Fine-tuned DistilBERT | 100% | 1.00 |

### Inference Performance

| Model | Inference Time for 80 Tickets |
|---|---:|
| TF-IDF | 0.011101 seconds |
| DistilBERT | 0.1241 seconds |

TF-IDF was approximately 11.2 times faster in this experiment.

### FastAPI Deployment

Created a FastAPI application with:

- `GET /` – API health/root endpoint.
- `POST /predict` – predicts the category of a support ticket.

Example request:

```json
{
  "text": "My payment was deducted twice"
}
```

Example prediction:

```text
Predicted Category: Billing
Confidence: 0.4844
```

An empty text input was also tested and correctly returned HTTP 422 validation error.

### BERT vs GPT

- BERT uses an encoder-only architecture and bidirectional context.
- GPT uses a decoder-only architecture and autoregressive text generation.
- BERT is suitable for understanding and classification tasks.
- GPT is suitable for text generation and drafting replies.
- BERT was selected for support ticket classification.

**Important limitation:** The support-ticket dataset contains repeated templates, so the perfect classification scores should not be treated as proof of production-level performance.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical operations and neural networks |
| Pandas | Dataset handling |
| Scikit-learn | Machine learning and evaluation |
| PyTorch | Neural network implementation and training |
| Gensim | GloVe word embeddings |
| Hugging Face Transformers | BERT, GPT and DistilBERT |
| FastAPI | Model serving and API development |
| Google Colab | Model training and experimentation |
| Git and GitHub | Version control |

## Learning Outcomes

Through these four tasks, I gained practical experience in:

1. Understanding neural network fundamentals and backpropagation.
2. Building and training neural networks using PyTorch.
3. Working with datasets, DataLoaders, and model evaluation.
4. Applying classical NLP techniques such as TF-IDF and word embeddings.
5. Understanding transformer architectures and tokenization.
6. Fine-tuning DistilBERT for text classification.
7. Comparing classical ML models with transformer models.
8. Saving, loading, and deploying machine learning models.
9. Building prediction APIs using FastAPI.

## Conclusion

This assessment provided hands-on experience across the Deep Learning and NLP workflow, from implementing neural networks and training PyTorch models to classical text classification, transformer fine-tuning, and API deployment.

Each task helped develop practical knowledge of machine learning, deep learning, NLP, model evaluation, and deployment.
