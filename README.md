# Deep Learning Assessment

## Overview

This repository contains my Deep Learning and Natural Language Processing (NLP) training assessment. It covers neural network fundamentals, PyTorch model development, classical NLP techniques, word embeddings, Transformer models, and model deployment using FastAPI.

The assessment is divided into four major tasks.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- PyTorch
- NLTK / NLP preprocessing
- Gensim
- Hugging Face Transformers
- DistilBERT
- TF-IDF
- Logistic Regression
- FastAPI
- Uvicorn
- Google Colab

---

# Task 1 – Neural Network Fundamentals

## Objective

Understand the fundamental concepts of neural networks by implementing forward propagation, activation functions, loss functions, backpropagation, and learning-rate experiments.

### Requirement 1: Implement a Neural Network Using NumPy

- Implemented a neural network from scratch using NumPy.
- Architecture: 2 input neurons, 4 hidden neurons, and 1 output neuron.
- Used ReLU activation in the hidden layer.
- Used Sigmoid activation in the output layer.
- Implemented binary cross-entropy loss.
- Implemented forward propagation and backpropagation manually.
- Trained the network using the XOR dataset.

**Results:**

- Epochs: 5000
- Learning rate: 0.5
- Final loss: 0.000732
- Predictions: `[0, 1, 1, 0]`
- Accuracy: 100%

### Requirement 2: Activation Functions and Loss Functions

Implemented the following functions using NumPy:

**Activation functions**
- ReLU
- Sigmoid
- Softmax

**Loss functions**
- Mean Squared Error (MSE)
- Cross-Entropy Loss

Tested Softmax using the input `[2.0, 1.0, 0.1]`.

**Softmax output:**
```text
[0.659, 0.242, 0.099]
```

Probability sum: `1.0`

Cross-Entropy Loss: `0.3635480396729776`

### Requirement 3: Manual Backpropagation vs PyTorch Autograd

- Calculated gradients manually using differentiation.
- Implemented the same calculation using PyTorch Autograd.
- Compared the gradients from both approaches.

**Results:**

| Parameter | Manual Gradient | PyTorch Gradient |
|---|---:|---:|
| Weight (dw) | -32 | -32 |
| Bias (db) | -16 | -16 |

Both approaches produced matching gradients.

### Requirement 4: Learning Rate Experiments

Trained the neural network using different learning rates and compared the final loss.

| Learning Rate | Final Loss |
|---|---:|
| 0.01 | 0.335042 |
| 0.5 | 0.000732 |
| 5.0 | 0.693147 |

The experiment demonstrated that the learning rate has a significant impact on training performance.

### Requirement 5: Deep Learning Concepts

Studied and documented:

- **Dropout:** A regularization technique that randomly disables neurons during training to reduce overfitting.
- **Batch Normalization:** Normalizes layer activations to help stabilize and speed up training.
- **Early Stopping:** Stops training when validation performance stops improving.

---

# Task 2 – PyTorch Training Pipeline

## Objective

Build a complete machine learning pipeline using PyTorch, including dataset preparation, DataLoaders, neural network architecture, model training, and model evaluation.

### Dataset

Used the Breast Cancer Wisconsin dataset from Scikit-learn.

| Property | Value |
|---|---|
| Total samples | 569 |
| Input features | 30 |
| Classes | 2 |
| Dataset format | CSV |
| Target | Breast cancer classification |

The dataset was prepared and saved as `breast_cancer.csv`.

### Requirement 1: Custom Dataset Class

- Created a custom dataset class by inheriting from `torch.utils.data.Dataset`.
- Implemented `__init__()`, `__len__()`, and `__getitem__()`.
- Loaded the dataset from CSV.
- Converted features and labels into PyTorch tensors.

**Results:**
- Total samples: 569
- Feature shape: `[30]`

### Requirement 2: DataLoader

- Used `random_split()` to divide the dataset.
- Created training and validation DataLoaders.
- Set batch size to 32.
- Enabled shuffling for training data.

**Results:**

| Dataset | Samples |
|---|---:|
| Training | 455 |
| Validation | 114 |

- Training batches: 15
- Validation batches: 4
- Batch feature shape: `[32, 30]`

### Requirement 3: Build a Neural Network

Implemented a Multi-Layer Perceptron (MLP) using PyTorch.

**Architecture:**

```text
Input Layer: 30 neurons
       |
Linear: 30 → 64
       |
Batch Normalization
       |
ReLU
       |
Dropout (0.3)
       |
Linear: 64 → 32
       |
Batch Normalization
       |
ReLU
       |
Dropout (0.3)
       |
Linear: 32 → 2
       |
Output Layer
```

Total trainable parameters: 4,322.

### Requirement 4: Train and Evaluate the Model

- Loss function: CrossEntropyLoss
- Optimizer: Adam
- Learning rate: 0.001
- Maximum epochs: 40
- Early stopping patience: 5
- Saved and restored the best model weights based on validation performance.

**Results:**

- Best validation accuracy: 97.37%
- Best epoch: 4
- Training stopped early when validation performance did not improve.

### Requirement 5: Model Saving, Loading, and Comparison

The model persistence and comparison stage covers:

- Saving model parameters using `state_dict()`.
- Creating a new model instance and loading saved parameters.
- Switching the loaded model to evaluation mode using `eval()`.
- Comparing predictions from the saved model with the original model.
- Comparing neural network performance with Scikit-learn Logistic Regression.

*Add the final save/load verification and comparison metrics here once that requirement has been executed and verified.*

---

# Task 3 – Classical NLP Baseline and Word Embeddings

## Objective

Understand text preprocessing, classical NLP classification, TF-IDF, important words, GloVe word embeddings, and sentence-level representations.

### Dataset

Created a custom ticket classification dataset.

| Property | Value |
|---|---|
| Total samples | 400 |
| Categories | 4 |
| Samples per category | 100 |
| Dataset file | `cleaned_tickets.csv` |

**Categories:**
- Account
- Billing
- General
- Technical

### Requirement 1: Dataset Creation and Text Preprocessing

- Created a labelled text dataset containing 400 support tickets.
- Cleaned text by converting it to lowercase.
- Removed punctuation and unnecessary characters.
- Tokenized the text.
- Created a `cleaned_text` column.
- Saved the processed dataset as `cleaned_tickets.csv`.

### Requirement 2: TF-IDF and Logistic Regression

- Converted text into numerical features using `TfidfVectorizer`.
- Trained a Logistic Regression classifier.
- Used an 80/20 stratified train-test split.
- Evaluated the model using accuracy, macro F1-score, and a confusion matrix.

**Results:**

| Metric | Score |
|---|---:|
| Accuracy | 100% |
| Macro F1-score | 1.00 |
| Training samples | 320 |
| Testing samples | 80 |

Tested predictions for Billing, Technical, Account, and General ticket examples.

### Requirement 3: Identify Important Words

Extracted the top 10 important words for each category using TF-IDF feature importance.

**Examples:**

| Category | Important Words |
|---|---|
| Account | account, profile, username, password, reset |
| Billing | payment, invoice, receipt, amount, refund |
| General | support, service, question, general, information |
| Technical | error, documents, upload, application, connection |

This helped identify which words were most useful for distinguishing ticket categories.

### Requirement 4: GloVe Word Embeddings

- Used GloVe 50-dimensional pretrained word embeddings.
- Loaded the `glove-wiki-gigaword-50` model using Gensim.
- Explored word similarity using cosine similarity.
- Tested word relationships using vector arithmetic.

**Results:**

- Vocabulary size: 400,000
- Vector dimensions: 50

Example: `king - man + woman`

Top results included:
- queen
- throne
- prince
- daughter
- elizabeth

### Requirement 5: Sentence Vector Comparison

Compared sentence representations using:

1. Averaged GloVe word embeddings.
2. TF-IDF sentence vectors.

Trained Logistic Regression classifiers using both representations.

**Results:**

| Method | Accuracy | Macro F1 |
|---|---:|---:|
| GloVe Sentence Vectors | 100% | 1.00 |
| TF-IDF | 100% | 1.00 |

Both approaches achieved the same scores on the test split.

---

# Task 4 – Transformers, Fine-Tuning and Model Serving

## Objective

Understand Transformer tokenization, Hugging Face pipelines, DistilBERT fine-tuning, model comparison, FastAPI deployment, and BERT versus GPT architectures.

### Dataset

Used the same custom ticket classification dataset from Task 3.

| Property | Value |
|---|---|
| Total samples | 400 |
| Training samples | 320 |
| Testing samples | 80 |
| Number of classes | 4 |
| Pretrained model | `distilbert-base-uncased` |

### Requirement 1: Tokenizer and Hugging Face Pipelines

Loaded the DistilBERT tokenizer and explored tokenization.

Studied:
- Input IDs
- Attention masks
- Special tokens `[CLS]` and `[SEP]`
- WordPiece tokenization

Used Hugging Face pipelines for:

**Sentiment Analysis**
- Positive sentiment
- Negative sentiment

**Named Entity Recognition (NER)**
- Person
- Organization
- Location

### Requirement 2: Fine-Tune DistilBERT Using Trainer API

- Loaded `distilbert-base-uncased`.
- Created a custom PyTorch ticket dataset.
- Tokenized ticket text using the DistilBERT tokenizer.
- Encoded four ticket categories into numerical labels.
- Fine-tuned the model using Hugging Face `Trainer`.
- Evaluated the model using accuracy and macro F1-score.

**Training configuration:**

| Parameter | Value |
|---|---|
| Model | DistilBERT |
| Epochs | 3 |
| Batch size | 16 |
| Learning rate | 0.00002 |
| Weight decay | 0.01 |
| Maximum sequence length | 128 |

**Results:**

| Metric | Score |
|---|---:|
| Accuracy | 100% |
| Macro F1-score | 1.00 |
| Training samples | 320 |
| Testing samples | 80 |

### Requirement 3: TF-IDF vs DistilBERT Comparison

Compared classical NLP classification with Transformer-based classification.

**Results:**

| Metric | TF-IDF + Logistic Regression | DistilBERT |
|---|---:|---:|
| Accuracy | 100% | 100% |
| Macro F1-score | 1.00 | 1.00 |
| Inference time for 80 samples | 0.0111 sec | 0.1241 sec |
| Average inference time per ticket | 0.000139 sec | 0.001551 sec |

TF-IDF inference was approximately 11.2 times faster in this experiment.

DistilBERT training time was not recorded.

### Requirement 4: FastAPI Model Serving

Saved the fine-tuned DistilBERT model and tokenizer.

Developed a FastAPI application to expose the model through an API endpoint.

**API Endpoints:**

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Health check |
| POST | `/predict` | Predict ticket category |

**Example Request:**

```json
{
  "text": "My payment was deducted twice"
}
```

**Example Response:**

```json
{
  "label": "Billing",
  "confidence": 0.4844
}
```

**API Testing:**

- Health check returned HTTP 200.
- Valid prediction request returned HTTP 200.
- Empty text returned HTTP 422 through Pydantic validation.

The API loads the model and tokenizer when the application starts, rather than loading them for every prediction request.

### Requirement 5: BERT vs GPT

Studied the differences between BERT and GPT.

| Feature | BERT | GPT |
|---|---|---|
| Architecture | Encoder-only | Decoder-only |
| Attention | Bidirectional | Causal |
| Main purpose | Understand text | Generate text |
| Best for | Classification, NER, sentiment analysis | Text generation, summarization, answering |
| Example | Ticket classification | Drafting ticket replies |

**Model Selection:**

BERT/DistilBERT is suitable for ticket classification because it understands the input text and predicts a predefined category.

GPT is suitable for generating responses, drafting messages, and conversational applications.

---

# Key Learnings

Through these four tasks, I gained practical experience in:

- Implementing neural networks from scratch using NumPy.
- Understanding activation functions and loss functions.
- Performing manual backpropagation and using PyTorch Autograd.
- Building neural networks using PyTorch.
- Creating custom datasets and DataLoaders.
- Training, validating, and evaluating deep learning models.
- Understanding text preprocessing and TF-IDF.
- Using Logistic Regression for text classification.
- Working with pretrained GloVe word embeddings.
- Creating sentence vectors.
- Understanding Transformer tokenization and attention masks.
- Using Hugging Face pipelines.
- Fine-tuning DistilBERT using the Trainer API.
- Comparing classical NLP and Transformer models.
- Deploying a trained model using FastAPI.

# Important Note About Dataset Evaluation

The custom ticket dataset contains repeated text templates. Therefore, similar or duplicate examples may appear in both the training and testing sets.

The 100% accuracy and F1 scores reported in Tasks 3 and 4 reflect performance on this particular split. They should not be interpreted as proof of 100% accuracy on unseen real-world customer tickets.

A larger dataset with more diverse and independently collected examples would be needed for a reliable generalization evaluation.

---

# Project Structure

```text
Deep Learning Assessment/
│
├── Task 1 - Neural Network Fundamentals/
│   ├── Requirement 1 - NumPy Neural Network/
│   ├── Requirement 2 - Activation and Loss Functions/
│   ├── Requirement 3 - Backpropagation and Autograd/
│   ├── Requirement 4 - Learning Rate Experiments/
│   ├── Requirement 5 - Deep Learning Concepts/
│   └── README.md
│
├── Task 2 - PyTorch Training Pipeline/
│   ├── Requirement 1 - Custom Dataset/
│   ├── Requirement 2 - DataLoader/
│   ├── Requirement 3 - Neural Network/
│   ├── Requirement 4 - Model Training/
│   ├── Requirement 5 - Save and Load Model/
│   └── README.md
│
├── Task 3 - Classical NLP Baseline and Embeddings/
│   ├── Requirement 1 - Dataset Preparation/
│   ├── Requirement 2 - TF-IDF Classification/
│   ├── Requirement 3 - Important Words/
│   ├── Requirement 4 - GloVe Embeddings/
│   ├── Requirement 5 - Sentence Vector Comparison/
│   ├── cleaned_tickets.csv
│   └── README.md
│
├── Task 4 - Transformers/
│   ├── Requirement 1 - Tokenizer and Pipelines/
│   ├── Requirement 2 - DistilBERT Fine-Tuning/
│   ├── Requirement 3 - Model Comparison/
│   ├── Requirement 4 - FastAPI Model Serving/
│   │   ├── app.py
│   │   └── saved_distilbert_model/
│   ├── Requirement 5 - BERT vs GPT/
│   └── README.md
│
└── README.md
```

*Note: Update the folder and notebook names in this structure to match the actual files in your repository.*

---

## Conclusion

This assessment provided hands-on experience across the deep learning and NLP workflow, starting from fundamental neural network implementation and progressing to PyTorch training, classical NLP, Transformer fine-tuning, and API deployment.

The four tasks helped build a practical foundation for developing and deploying Deep Learning and NLP applications.
