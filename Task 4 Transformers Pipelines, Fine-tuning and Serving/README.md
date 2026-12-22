# Task 4 – Transformers: Pipelines, Fine-tuning and Serving

## Overview

The objective of this task is to understand and implement transformer-based NLP applications using Hugging Face Transformers, fine-tune DistilBERT for ticket classification, compare it with a classical NLP baseline, and deploy the model using FastAPI.

### Technologies Used

- Python
- Google Colab
- Hugging Face Transformers
- DistilBERT
- PyTorch
- Scikit-learn
- FastAPI
- Uvicorn
- Pandas
- NumPy

---

# Requirement 1 – Tokenizer and Pipelines

## Objective

Explore the DistilBERT tokenizer and use Hugging Face pipelines for sentiment analysis and Named Entity Recognition (NER).

### 1. DistilBERT Tokenizer

Loaded the pretrained tokenizer:

`distilbert-base-uncased`

Tested two sentences.

**Sentence 1:**

`I love learning artificial intelligence.`

Tokens:
```text
[CLS], i, love, learning, artificial, intelligence, ., [SEP]
```

Input IDs:
```text
[101, 1045, 2293, 4083, 7976, 4454, 1012, 102]
```

Attention Mask:
```text
[1, 1, 1, 1, 1, 1, 1, 1]
```

**Sentence 2:**

`Transformers are powerful NLP models.`

Tokens:
```text
[CLS], transformers, are, powerful, nl, ##p, models, ., [SEP]
```

Input IDs:
```text
[101, 19081, 2024, 3928, 17953, 2361, 4275, 1012, 102]
```

Attention Mask:
```text
[1, 1, 1, 1, 1, 1, 1, 1, 1]
```

### Tokenizer Concepts

- `[CLS]`: Special classification token.
- `[SEP]`: Marks the end of a sentence.
- `[PAD]`: Adds padding to make sequences equal in length.
- `##`: Indicates a continuation of a WordPiece token.
- Input IDs: Numerical representations of tokens.
- Attention Mask: Identifies actual tokens and padding tokens.

### 2. Sentiment Analysis Pipeline

Used the Hugging Face sentiment-analysis pipeline.

| Input Sentence | Predicted Sentiment | Confidence |
|---|---|---:|
| I absolutely love this new technology! | POSITIVE | 99.99% |
| The customer service was terrible and disappointing. | NEGATIVE | 99.98% |
| The product arrived yesterday. | POSITIVE | 98.14% |

### 3. Named Entity Recognition (NER)

Used the Hugging Face NER pipeline to identify entities.

| Sentence | Detected Entities |
|---|---|
| Sundar Pichai is the CEO of Google. | Sundar Pichai – PER, Google – ORG |
| Apple launched a new product in Chennai, India. | Apple – ORG, Chennai – LOC, India – LOC |
| Elon Musk founded SpaceX in the United States. | Elon Musk – PER, SpaceX – ORG, United States – LOC |

Note: The default NER pipeline selected a BERT-based model, `dbmdz/bert-large-cased-finetuned-conll03-english`, rather than DistilBERT.

### Conclusion

Successfully explored DistilBERT tokenization and implemented sentiment analysis and named entity recognition using Hugging Face pipelines.

---

# Requirement 2 – Fine-tuning DistilBERT using Trainer API

## Objective

Fine-tune `distilbert-base-uncased` using the Hugging Face Trainer API for multi-class ticket classification.

### Dataset

Used the previously created `cleaned_tickets.csv` dataset.

| Details | Value |
|---|---:|
| Total Samples | 400 |
| Training Samples | 320 |
| Testing Samples | 80 |
| Number of Classes | 4 |
| Classes | Account, Billing, General, Technical |

### Label Encoding

| Category | Label |
|---|---:|
| Account | 0 |
| Billing | 1 |
| General | 2 |
| Technical | 3 |

### Model Configuration

- Pretrained Model: `distilbert-base-uncased`
- Architecture: DistilBERT Sequence Classification
- Number of Labels: 4
- Maximum Sequence Length: 128
- GPU: NVIDIA Tesla T4

### Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 3 |
| Training Batch Size | 16 |
| Evaluation Batch Size | 16 |
| Learning Rate | 0.00002 |
| Weight Decay | 0.01 |
| Evaluation Strategy | Every Epoch |
| Best Model Metric | Macro F1 |

### Evaluation Metrics

Implemented:
- Accuracy
- Macro F1 Score

### Training Results

| Metric | Result |
|---|---:|
| Training Loss | 0.605514 |
| Validation Loss | 0.646858 |
| Accuracy | 1.0000 |
| Macro F1 | 1.0000 |

### Conclusion

Successfully fine-tuned DistilBERT using the Hugging Face Trainer API. The model achieved 100% accuracy and 100% Macro F1 on the evaluation dataset.

---

# Requirement 3 – TF-IDF vs DistilBERT Comparison

## Objective

Compare the classical NLP baseline, TF-IDF with Logistic Regression, against the fine-tuned DistilBERT model.

### Comparison Results

| Metric | TF-IDF + Logistic Regression | DistilBERT |
|---|---:|---:|
| Accuracy | 100% | 100% |
| Macro F1 | 1.0000 | 1.0000 |
| Training Time | 0.143079 seconds | Not recorded |
| Inference Time (80 Samples) | 0.011101 seconds | 0.1241 seconds |
| Inference Time per Sample | 0.000139 seconds | 0.001551 seconds |

### Observations

1. Both models achieved 100% accuracy and Macro F1 on the evaluation dataset.
2. TF-IDF completed inference in approximately 0.0111 seconds.
3. DistilBERT completed inference in approximately 0.1241 seconds.
4. TF-IDF inference was approximately 11.2 times faster than DistilBERT.
5. TF-IDF requires fewer computational resources compared to transformer-based models.

### Conclusion

Both models performed equally well on the current dataset. TF-IDF was significantly faster during inference and is a lightweight solution for this ticket classification task.

Note: DistilBERT training time was not recorded during the original training run.

---

# Requirement 4 – FastAPI Model Serving

## Objective

Deploy the fine-tuned DistilBERT model using FastAPI and create a REST API for ticket classification.

### Model Saving

Saved the fine-tuned model and tokenizer using:

```python
trainer.save_model("./saved_distilbert_model")
tokenizer.save_pretrained("./saved_distilbert_model")
```

### API Implementation

Created `app.py` using:
- FastAPI
- Uvicorn
- PyTorch
- Hugging Face Transformers
- Pydantic

The model and tokenizer are loaded once when the application module is imported, rather than reloaded for every prediction.

### API Endpoint

**POST /predict**

Accepts ticket descriptions as JSON input.

#### Request

```json
{
    "text": "My payment was deducted twice"
}
```

#### Response

```json
{
    "label": "Billing",
    "confidence": 0.4844
}
```

### Prediction Process

1. Receives ticket text through the POST endpoint.
2. Tokenizes the incoming text.
3. Passes input IDs and attention masks to DistilBERT.
4. Generates classification logits.
5. Applies Softmax to calculate probabilities.
6. Selects the predicted category.
7. Returns the category and confidence score.

### Input Validation

Configured Pydantic validation:

```python
class PredictionRequest(BaseModel):
    text: str = Field(min_length=1)
```

Empty text is rejected with HTTP 422.

### API Testing Results

| Test Case | Expected Status | Actual Status | Result |
|---|---:|---:|---|
| Home endpoint | 200 | 200 | Passed |
| Valid prediction | 200 | 200 | Passed |
| Empty text | 422 | 422 | Passed |

### Conclusion

Successfully deployed the fine-tuned DistilBERT model using FastAPI. The API returns the predicted ticket category and confidence score and correctly rejects empty text with HTTP 422.

---

# Requirement 5 – BERT (Encoder) vs GPT (Decoder)

## Comparison

| Feature | BERT | GPT |
|---|---|---|
| Architecture | Encoder-only | Decoder-only |
| Attention | Bidirectional | Causal (left-to-right) |
| Main Purpose | Understand text | Generate text |
| Best For | Classification, NER, sentiment analysis | Text generation, chatbots, summarization |
| Example Models | BERT, DistilBERT | GPT-2, GPT models |

### Five-Line Explanation

1. BERT is an encoder-only transformer that reads text bidirectionally, understanding context from both left and right.
2. GPT is a decoder-only transformer that generates text one token at a time using previous tokens.
3. BERT is best suited for understanding tasks such as text classification, sentiment analysis, and named entity recognition.
4. GPT is best suited for text generation tasks such as drafting emails, answering questions, and writing summaries.
5. For this ticket classification task, I would choose BERT (DistilBERT) because it understands ticket context and efficiently predicts predefined categories like Billing, Technical, Account, and General.

---

# Overall Conclusion

Successfully completed the Transformers task by exploring tokenization, implementing NLP pipelines, fine-tuning DistilBERT, comparing transformer-based and classical NLP models, and deploying the trained model using FastAPI.

The experiments demonstrated how transformer models can be applied to practical NLP classification problems and served through REST APIs.

## Important Evaluation Note

The ticket dataset contains repeated text templates. Similar examples may appear in both training and testing sets, which can lead to overly optimistic evaluation scores.

The reported 100% accuracy and Macro F1 should therefore not be interpreted as guaranteed real-world performance. Testing with genuinely unseen ticket descriptions or a template-separated test set is recommended.

---

**Task Status: Completed**
