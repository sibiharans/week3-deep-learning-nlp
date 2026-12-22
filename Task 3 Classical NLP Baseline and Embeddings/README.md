# Task 3 – Classical NLP Baseline and Embeddings

## Objective

Build a text classification system using classical NLP techniques and pre-trained word embeddings. Explore TF-IDF, Logistic Regression, GloVe embeddings, word similarity, word analogy, and sentence vector classification.

## Technologies Used

- Python
- Google Colab
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Gensim
- GloVe (`glove-wiki-gigaword-50`)

---

# Requirement 1 – Dataset Preparation and Cleaning

### Objective
Create a labelled text dataset and perform basic text preprocessing.

### Implementation

- Created a dataset containing 400 text samples.
- Used four categories:
  - Billing
  - Technical
  - Account
  - General
- Created 100 samples per category.
- Converted text into lowercase.
- Removed punctuation and special characters.
- Tokenized text into individual words.
- Created a cleaned text column.
- Saved the processed dataset as `cleaned_tickets.csv`.

### Dataset Information

| Description | Value |
|---|---:|
| Total samples | 400 |
| Categories | 4 |
| Samples per category | 100 |
| Total columns | 4 |

### Output

```text
Dataset shape: (400, 4)
CSV saved successfully: cleaned_tickets.csv
```

---

# Requirement 2 – TF-IDF and Logistic Regression

### Objective
Convert text into TF-IDF numerical features and train a Logistic Regression classifier.

### Implementation

- Loaded the cleaned dataset.
- Split the dataset into 80% training and 20% testing.
- Applied `TfidfVectorizer`.
- Trained Logistic Regression with `max_iter=1000`.
- Evaluated the classifier using accuracy, macro F1, confusion matrix, and classification report.
- Tested predictions using new sentences.

### Evaluation Results

| Metric | Result |
|---|---:|
| Training samples | 320 |
| Testing samples | 80 |
| Accuracy | 100% |
| Macro F1 | 1.00 |

### Sample Predictions

| Input Sentence | Predicted Category |
|---|---|
| My payment was deducted twice | Billing |
| The application keeps crashing | Technical |
| I cannot reset my account password | Account |
| I need information about your services | General |

---

# Requirement 3 – Top 10 Important Words per Class

### Objective
Identify the ten most important words for each category using Logistic Regression coefficients.

### Implementation

- Extracted feature names from the trained TF-IDF vectorizer.
- Retrieved Logistic Regression coefficients.
- Identified the top ten positive coefficient words for each category.
- Displayed the words in descending order of importance.

### Results

**Account**
```text
account, my, profile, forgot, username,
to, password, reset, email, address
```

**Billing**
```text
payment, invoice, was, receipt, amount,
plan, billing, cancel, incorrect, refund
```

**General**
```text
your, can, support, about, you,
more, service, have, question, general
```

**Technical**
```text
the, error, documents, upload, is,
not, page, application, working, connection
```

### Key Learning

Logistic Regression coefficients help identify which words contribute positively to predicting each category.

---

# Requirement 4 – GloVe Word Embeddings

### Objective
Load pre-trained GloVe word embeddings, find similar words, and perform word analogy using vector arithmetic.

### Implementation

- Installed Gensim.
- Loaded `glove-wiki-gigaword-50`.
- Explored word similarity using `most_similar()`.
- Performed word analogy using vector arithmetic.

### Model Information

| Description | Value |
|---|---:|
| Total vocabulary | 400,000 |
| Vector dimensions | 50 |
| Embedding model | GloVe 50D |

### Five Words Similar to "king"

| Word | Similarity |
|---|---:|
| prince | 0.8236 |
| queen | 0.7839 |
| ii | 0.7746 |
| emperor | 0.7736 |
| son | 0.7667 |

### Five Words Similar to "computer"

| Word | Similarity |
|---|---:|
| computers | 0.9165 |
| software | 0.8815 |
| technology | 0.8526 |
| electronic | 0.8126 |
| internet | 0.8060 |

### Word Analogy

Operation:

```text
king - man + woman
```

Results:

| Word | Similarity |
|---|---:|
| queen | 0.8524 |
| throne | 0.7664 |
| prince | 0.7592 |
| daughter | 0.7474 |
| elizabeth | 0.7460 |

The top result was `queen`, demonstrating how word embeddings can capture certain semantic relationships.

---

# Requirement 5 – Sentence Vectors: GloVe vs TF-IDF

### Objective
Create sentence vectors by averaging word vectors and compare their classification accuracy with TF-IDF features.

### Implementation

**Step 1: Create Sentence Vectors**

- Retrieved GloVe vectors for individual words.
- Calculated the average of the word vectors.
- Created a 50-dimensional vector for each sentence.

Output:

```text
Sentence vector shape: (400, 50)
```

**Step 2: Train GloVe Classifier**

- Split the dataset into 80% training and 20% testing.
- Used averaged GloVe vectors as input features.
- Trained Logistic Regression.
- Evaluated accuracy and macro F1.

GloVe results:

| Metric | Result |
|---|---:|
| Accuracy | 100% |
| Macro F1 | 1.00 |

**Step 3: Compare TF-IDF and GloVe**

Both methods were evaluated using Logistic Regression and the same train-test split.

### Final Comparison

| Evaluation Metric | TF-IDF | Average GloVe |
|---|---:|---:|
| Accuracy | 100% | 100% |
| Macro F1 | 1.00 | 1.00 |
| Correct Predictions | 80/80 | 80/80 |
| Feature Representation | TF-IDF vocabulary | 50-dimensional vectors |

### Key Observations

**TF-IDF**
- Represents text using word importance.
- Produces sparse feature vectors.
- Focuses on word frequency and importance.

**Average GloVe**
- Uses pre-trained word embeddings.
- Produces dense sentence vectors.
- Captures some semantic relationships between words.

Both methods achieved identical evaluation results on the current dataset.

---

# Important Note About Evaluation

The dataset contains repeated text templates. Similar or identical sentences may appear in both training and testing sets.

This can cause data leakage and inflate evaluation scores.

The 100% accuracy results should therefore not be treated as proof of real-world performance. Testing with diverse, independently collected sentences would provide a more reliable evaluation.

---

# Overall Learning Outcomes

Through this task, I learned:

1. Text preprocessing and tokenization.
2. TF-IDF feature extraction.
3. Text classification using Logistic Regression.
4. Classification evaluation using accuracy and macro F1.
5. Identifying important words using model coefficients.
6. Loading pre-trained GloVe embeddings using Gensim.
7. Finding semantically similar words.
8. Performing word analogy using vector arithmetic.
9. Creating sentence embeddings by averaging word vectors.
10. Comparing TF-IDF and GloVe representations.

# Conclusion

Successfully completed the Classical NLP Baseline and Embeddings task.

Implemented text preprocessing, TF-IDF classification, important word extraction, GloVe word embeddings, word similarity, word analogy, and sentence vector classification.

Both TF-IDF and average GloVe achieved 100% accuracy and 1.00 macro F1 on the prepared dataset. The task provided practical experience with traditional NLP feature extraction techniques and pre-trained word embeddings.