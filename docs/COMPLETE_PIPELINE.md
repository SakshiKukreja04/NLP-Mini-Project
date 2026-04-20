# Complete NLP Pipeline Implementation Guide

## Overview

Your NLP dashboard now includes the **complete pipeline from your Jupyter notebook**, with all 10+ major components:

1. ✅ Data Loading (Kaggle airline dataset)
2. ✅ Text Preprocessing (cleaning, tokenization, lemmatization)
3. ✅ N-gram Analysis (unigram, bigram, trigram)
4. ✅ POS Tagging
5. ✅ Word Frequency & Wordcloud
6. ✅ Named Entity Recognition (spaCy)
7. ✅ Text Categorization (rule-based + ML)
8. ✅ **Sentiment Analysis (4 Models)**:
   - Naive Bayes with TF-IDF ✅
   - Logistic Regression with TF-IDF ✅
   - **LSTM Deep Learning** ✅ NEW
   - **BERT Fine-tuning** ✅ NEW
   - Pre-trained Transformers ✅
9. ✅ Text Summarization (extractive)
10. ✅ Model Evaluation & Comparison

---

## Sentiment Analysis: The Complete Implementation

### 1. **Traditional ML Models** (Logistic Regression + Naive Bayes)

**Location:** `utils/sentiment.py` → `SentimentAnalyzer.train_traditional_models()`

```python
# What it does:
- Vectorizes text using TF-IDF
- Trains Naive Bayes classifier
- Trains Logistic Regression classifier
- Returns accuracy scores and predictions

# Training:
results, X_test_vec, y_test_encoded = analyzer.train_traditional_models(
    X_train, X_test, y_train, y_test
)
# Returns: {'Naive Bayes': {'accuracy': 0.78, 'predictions': [...]},
#           'Logistic Regression': {'accuracy': 0.82, 'predictions': [...]}}
```

### 2. **LSTM Deep Learning** (NEW - Implemented from Notebook)

**Location:** `utils/sentiment.py` → `SentimentAnalyzer.train_lstm_model()`

```python
# Architecture:
Embedding (128 dims) → LSTM (64 units) → Dense (32) → Softmax Output

# Features:
- Tokenization with Keras Tokenizer
- Sequence padding (max_length=100)
- Dropout layers (0.2) for regularization
- 3-class sentiment classification (positive/negative/neutral)

# Training:
history, y_pred_lstm, lstm_acc = analyzer.train_lstm_model(
    X_train, X_test, y_train, y_test,
    vocab_size=5000,
    max_length=100,
    epochs=5,  # Configurable
    batch_size=32
)
# Returns: Training history + predictions + accuracy

# Single Prediction:
label, confidence = analyzer.predict_lstm_sentiment(text, max_length=100)
```

**Why LSTM?**
- Captures sequential word relationships
- Better context understanding than TF-IDF
- Typically 2-5% more accurate than traditional ML
- Suitable for moderate-size datasets

---

### 3. **BERT Fine-Tuning** (NEW - Complete Implementation)

**Location:** `utils/bert_finetuning.py` → Complete `BertFineTuner` class

#### Complete Pipeline:

```python
from utils.bert_finetuning import BertFineTuner

# Step 1: Initialize
bert = BertFineTuner(model_name='bert-base-uncased', num_labels=3)

# Step 2: Prepare datasets (tokenization + formatting)
train_dataset, test_dataset, encoder = bert.prepare_datasets(
    texts=X_train,
    labels=y_train,
    test_size=0.0,  # Use all for training
    random_state=42
)
# What it does:
# - LabelEncoder: "positive" → 0, "negative" → 1, "neutral" → 2
# - BertTokenizer: "I love this" → [101, 1045, 2572, 2054, 102, 0, ...]
# - Padding: Ensures all sequences are 128 tokens
# - PyTorch formatting: Converts to torch tensors

# Step 3: Setup model
bert.setup_model()
# Loads: bert-base-uncased with 3 classification heads

# Step 4: Fine-tune
bert.train(
    train_dataset, 
    test_dataset,
    epochs=2,           # Number of training passes
    batch_size=8,       # Smaller for GPU memory
    learning_rate=2e-5, # Standard BERT learning rate
    output_dir='./bert_results'
)
# Training details:
# - Uses AdamW optimizer
# - Computes accuracy metrics per epoch
# - Saves best model automatically
# - Logs validation accuracy

# Step 5: Evaluate
results = bert.evaluate(test_dataset)
# Returns: {'eval_accuracy': 0.85, ...}

# Step 6: Predict on new text
label, confidence = bert.predict_single("Great service!")
# Returns: ("positive", 0.94)

# Step 7: Save/Load
bert.save_model('./my_bert_model')
bert.load_model('./my_bert_model')
```

#### Why BERT is Powerful:

| Aspect | TF-IDF/NB | LSTM | BERT |
|--------|-----------|------|------|
| Context | None | Partial | Full (Bidirectional) |
| Typical Accuracy | 75-80% | 80-85% | 85-92% |
| Training Time | <1s | 60-120s | 300-600s |
| GPU Memory | Minimal | High | Very High |
| Best For | Quick baselines | Moderate tasks | High-accuracy production |

---

### 4. **Pre-trained Transformers**

**Location:** `utils/sentiment.py` → `SentimentAnalyzer.get_transformer_sentiment()`

```python
# Uses HuggingFace pipeline (pre-trained on massive dataset)
result = analyzer.get_transformer_sentiment("I love this product!")
# Returns: {'label': 'POSITIVE', 'score': 0.9856}

# Advantages:
# - No training needed (zero-shot)
# - Extremely fast inference
# - Already domain-tuned on billions of texts
```

---

## Dashboard Integration

### Sentiment Analysis Page Features

**📍 Location:** [Sentiment Analysis Page in Dashboard](../../app.py#L320)

#### Feature 1: Single Text Prediction
```
User enters text → Select models (LR, LSTM, Transformer, BERT)
→ All selected models run predictions
→ Results displayed side-by-side with confidence scores
```

#### Feature 2: Model Training
```
Selection: "Which models to train?"
┌─ Naive Bayes + LR (fast, <5 seconds)
├─ LSTM (medium, 1-2 minutes)
└─ Fine-tune BERT (slow, 5-10 minutes)

↓ Click "Train Selected Models"

↓ Training progress spinner

↓ Accuracy Comparison Chart
│  Model              │ Accuracy │
│ ─────────────────── │ ────────│
│ Logistic Regression │  82.1%  │
│ LSTM                │  84.5%  │
│ BERT                │  87.2%  │
│ Pre-trained HF      │  86.8%  │

↓ Confusion Matrices for Each Model

↓ LSTM Training History (Accuracy + Loss graphs)
```

#### Caching Strategy:
```python
@st.cache_resource
def create_sentiment_analyzer():
    # Loaded once per app restart
    return SentimentAnalyzer()

# LSTM + BERT stored in session state:
st.session_state.lstm_trained = True
st.session_state.bert_model = trained_bert
# Reused across page reloads (no retraining)
```

---

## Code Examples: How to Use

### Example 1: Train All Models and Compare

```python
from utils.sentiment import SentimentAnalyzer

analyzer = SentimentAnalyzer()

# Prepare data
X_train, X_test = [...], [...]
y_train, y_test = [...], [...]

# 1. Traditional ML
ml_results, _, y_test_enc = analyzer.train_traditional_models(
    X_train, X_test, y_train, y_test
)
print(f"LR Accuracy: {ml_results['Logistic Regression']['accuracy']:.2%}")

# 2. LSTM
history, lstm_preds, lstm_acc = analyzer.train_lstm_model(
    X_train, X_test, y_train, y_test, epochs=3
)
print(f"LSTM Accuracy: {lstm_acc:.2%}")

# 3. BERT Fine-tuning
results = analyzer.fine_tune_bert(X_train, X_test, y_train, y_test, epochs=2)
print(f"BERT Accuracy: {results['eval_accuracy']:.2%}")

# 4. Compare all on single text
text = "The service was excellent!"
comparison = analyzer.compare_all_models(text)
for model, prediction in comparison.items():
    print(f"{model}: {prediction['sentiment']} ({prediction['confidence']:.2%})")
```

### Example 2: Use Fine-tuned BERT for Inference

```python
from utils.bert_finetuning import BertFineTuner

# Load saved model
bert = BertFineTuner()
bert.load_model('./saved_bert_model')

# Predict on new texts
texts = [
    "Worst experience ever",
    "Great service",
    "It was okay"
]

for text in texts:
    sentiment, confidence = bert.predict_single(text)
    print(f"{text} → {sentiment} ({confidence:.1%})")
```

### Example 3: LSTM Training and Evaluation

```python
analyzer = SentimentAnalyzer()

# Train LSTM
history, predictions, accuracy = analyzer.train_lstm_model(
    X_train, X_test, y_train, y_test,
    vocab_size=5000,
    max_length=100,
    epochs=5,
    batch_size=32
)

# Access training history
import matplotlib.pyplot as plt
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Val')
plt.show()

# Make predictions on new text
label, conf = analyzer.predict_lstm_sentiment("Amazing flight!")
print(f"Prediction: {label} ({conf:.2%})")
```

---

## Performance Characteristics

### Training Time (on typical laptop)

| Model | Dataset Size | Training Time | Memory |
|-------|--------------|---------------|---------|
| Naive Bayes | 10K texts | ~2s | ~50MB |
| Logistic Regression | 10K texts | ~3s | ~50MB |
| LSTM | 10K texts | 60-120s | 1-2GB |
| BERT Fine-tune | 10K texts | 300-600s | 4-8GB |
| Pre-trained Transformer | Any | ~100ms | 2-3GB |

### Accuracy Comparisons (Airline Dataset)

```
Typical Accuracy on Airline Sentiment:
┌────────────────────────────┬──────────┐
│ Model                      │ Accuracy │
├────────────────────────────┼──────────┤
│ Naive Bayes (Baseline)     │ 75-78%   │
│ Logistic Regression        │ 78-82%   │
│ LSTM                       │ 80-85%   │
│ Pre-trained Transformer    │ 82-86%   │
│ Fine-tuned BERT            │ 85-90%   │
└────────────────────────────┴──────────┘
```

---

## Troubleshooting

### LSTM Training Issues

**Problem:** "CUDA out of memory" or "Memory error during training"
```python
# Solution: Reduce batch size
analyzer.train_lstm_model(
    ...,
    batch_size=8  # Reduce from 32
)

# Or reduce vocab size
..., vocab_size=2000  # Reduce from 5000
```

**Problem:** LSTM predictions are poor
```python
# Solution: Increase training epochs or data
history, preds, acc = analyzer.train_lstm_model(
    ...,
    epochs=10  # Increase from 5
)
```

---

### BERT Training Issues

**Problem:** "CUDA out of memory" during BERT fine-tuning
```python
# Solution: Reduce batch size
bert.train(
    train_dataset, 
    test_dataset,
    batch_size=4  # Reduce from 8
)
```

**Problem:** BERT training very slow
```python
# Solution: Use fewer epochs for testing
bert.train(
    train_dataset, 
    test_dataset,
    epochs=1  # Quick validation
)

# Or use fewer training samples:
small_train = train_dataset.select(range(1000))
bert.train(small_train, test_dataset, epochs=2)
```

**Problem:** "No module named 'transformers'" or similar
```bash
# Run pip install in your environment
python -m pip install --upgrade transformers torch datasets
```

---

## File Structure

```
NLP-miniproject/
├── app.py                          # Main Streamlit dashboard (700+ lines)
├── utils/
│   ├── sentiment.py               # Sentiment analysis (LSTM + BERT integration)
│   ├── bert_finetuning.py        # NEW: Complete BERT fine-tuning module
│   ├── preprocessing.py           # Text cleaning, tokenization, n-grams
│   ├── ner.py                     # Named Entity Recognition
│   ├── categorization.py          # Text categorization
│   ├── summarization.py           # Text summarization
│   └── data.py                    # Data loading utilities
├── requirements.txt               # All dependencies (updated)
└── docs/
    ├── COMPLETE_PIPELINE.md       # This file
    ├── README.md                  # Project overview
    └── CACHING_GUIDE.md          # Caching implementation details
```

---

## Next Steps

### 1. **Test the Setup**
```bash
# Install dependencies (if not already done)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Run dashboard
python -m streamlit run app.py

# Test Sentiment Analysis page → Train All Models
```

### 2. **Train on Your Own Data**
```python
# Load your CSV
df = pd.read_csv('your_data.csv')

# Ensure columns: 'text' and 'sentiment'
analyzer = SentimentAnalyzer()
history, pred, acc = analyzer.train_lstm_model(
    X_train=df['text'][:100],
    X_test=df['text'][100:],
    y_train=df['sentiment'][:100],
    y_test=df['sentiment'][100:]
)
```

### 3. **Deploy BERT Model**
```python
# After training, save it
bert.save_model('./airline_sentiment_bert')

# Load in production
bert_prod = BertFineTuner()
bert_prod.load_model('./airline_sentiment_bert')

# Use for predictions
label, conf = bert_prod.predict_single("User input text")
```

---

## Summary: What's New

| Feature | Before | After |
|---------|--------|-------|
| Sentiment Models | 2 (NB, LR) | 5 (NB, LR, LSTM, BERT, Pre-trained) |
| LSTM Support | ❌ None | ✅ Full implementation |
| BERT Fine-tuning | ❌ None | ✅ Complete pipeline |
| Single Text Prediction | ✅ LR only | ✅ All models configurable |
| Model Comparison | ✅ Basic | ✅ With confusion matrices + training history |
| Training Visualization | ❌ None | ✅ LSTM history graphs |
| Caching | ✅ Basic | ✅ Enhanced for LSTM/BERT |

---

## References

- **BERT Paper:** "BERT: Pre-training of Deep Bidirectional Transformers" (Devlin et al., 2018)
- **LSTM Reference:** "Understanding LSTM Networks" (Colah's Blog)
- **Transformers Library:** https://huggingface.co/transformers/
- **TensorFlow/Keras:** https://www.tensorflow.org/guide/keras

---

**Last Updated:** 2024  
**Status:** ✅ Complete - All notebook components implemented in production dashboard
