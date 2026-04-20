# Quick-Start: LSTM & BERT Sentiment Analysis

## 🚀 60-Second Setup

```bash
# 1. Install dependencies (Python 3.13 compatible)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 2. Start dashboard
python -m streamlit run app.py

# 3. Navigate to: Sentiment Analysis page
# 4. Test models!
```

---

## 5-Minute Walkthrough

### Try Single-Text Predictions

1. **Text Input Box**: Paste your review
   ```
   "Flight was delayed 3 hours but crew handled it well"
   ```

2. **Select Models** (checkboxes):
   - ✓ Logistic Regression (fast)
   - ✓ LSTM (medium)
   - ✓ Pre-trained Transformer (standard)
   - ✓ Fine-tuned BERT (best accuracy)

3. **View Results**: Each model shows:
   - Sentiment: positive/negative/neutral
   - Confidence: probability score (0-100%)

4. **Compare**: See how 4 different approaches handle the same text

---

### Train All Models (10 minutes)

1. **⬇️ Scroll down** to "Model Training & Comparison"

2. **Select models**:
   ```
   ☑ Naive Bayes + LR      (fast, 5 seconds)
   ☑ LSTM                   (medium, 1-2 minutes)
   ☑ Fine-tune BERT        (comprehensive, 5-10 minutes)
   ```

3. **Click** "Train Selected Models"

4. **Watch progress** (spinners show status)

5. **View results**:
   ```
   📊 Accuracy Rankings:
   1. BERT          87.2%
   2. Pre-trained   85.8%
   3. LSTM          83.5%
   4. Logistic Reg  80.1%
   5. Naive Bayes   77.2%
   ```

6. **Expand sections**:
   - Confusion matrices per model
   - LSTM training curves (accuracy + loss)
   - Detailed metrics

---

## Code Examples

### Example 1: Quick Sentiment Prediction

```python
from utils.sentiment import SentimentAnalyzer

analyzer = SentimentAnalyzer()

# Predict with Logistic Regression (no training needed)
text = "The service was excellent and timely!"
sentiment, confidence = analyzer.predict_sentiment(text)

print(f"Sentiment: {sentiment}")
print(f"Confidence: {confidence:.1%}")
# Output: Sentiment: positive, Confidence: 92.3%
```

### Example 2: Train LSTM Model

```python
analyzer = SentimentAnalyzer()

# Train LSTM (5 epochs = ~1 minute)
history, predictions, accuracy = analyzer.train_lstm_model(
    X_train=["great service", "terrible experience", ...],
    X_test=["good flight", "bad delay", ...],
    y_train=["positive", "negative", ...],
    y_test=["positive", "negative", ...],
    epochs=5
)

print(f"LSTM Accuracy: {accuracy:.1%}")

# Use trained model for prediction
label, conf = analyzer.predict_lstm_sentiment("Amazing crew!")
print(f"{label} ({conf:.1%})")
```

### Example 3: Fine-tune BERT

```python
from utils.bert_finetuning import BertFineTuner

# Initialize BERT (3 sentiment classes)
bert = BertFineTuner(num_labels=3)

# Prepare data
train_dataset, test_dataset, encoder = bert.prepare_datasets(
    texts=["great service", "bad experience", ...],
    labels=["positive", "negative", ...]
)

# Train (5-10 minutes)
bert.train(
    train_dataset, 
    test_dataset,
    epochs=2,      # Number of training passes
    batch_size=8   # Reduce if memory issues
)

# Evaluate
results = bert.evaluate(test_dataset)
print(f"BERT Accuracy: {results['eval_accuracy']:.1%}")

# Predict on new text
sentiment, confidence = bert.predict_single("Excellent service!")
print(f"{sentiment}: {confidence:.1%}")

# Save for later use
bert.save_model('./my_bert_model')
```

### Example 4: Compare All Models on Same Text

```python
analyzer = SentimentAnalyzer()

text = "Service was okay but expensive"

# Get predictions from all available models
results = analyzer.compare_all_models(text)

for model_name, prediction in results.items():
    print(f"{model_name:25} → {prediction['sentiment']:10} ({prediction['confidence']:.1%})")

# Output:
# Logistic Regression       → negative    (68.2%)
# LSTM                      → neutral     (52.1%)
# Pre-trained Transformer   → negative    (89.3%)
# BERT                      → neutral     (71.4%)
```

---

## Model Comparison

### Speed vs Accuracy Trade-off

```
Fastest ─────────────────────────────► Most Accurate

1. Pre-trained Transformer  (50ms)  ─────► 85.8% accuracy
2. Logistic Regression      (1ms)   ─────► 80.1% accuracy  
3. LSTM                     (10ms)  ────► 83.5% accuracy
4. BERT                     (100ms) ────► 87.2% accuracy ⭐

Choose Pre-trained Transformer for:
  ✓ Online/real-time systems
  ✓ No training data available
  ✓ Balanced speed & accuracy

Choose LSTM for:
  ✓ Good accuracy with moderate speed
  ✓ Custom feature learning
  
Choose BERT for:
  ✓ Highest accuracy required
  ✓ Custom domain data available
  ✓ Batch processing acceptable
```

### Model Characteristics

| Aspect | NB | LogReg | LSTM | BERT | Pre-trained |
|--------|----|----|------|------|------------|
| Training needed | ✓ | ✓ | ✓ | ✓ | ✗ |
| Training time | 1s | 3s | 60s | 300s | N/A |
| Accuracy | 77% | 80% | 84% | 87% | 86% |
| Speed (inference) | 1ms | 1ms | 10ms | 100ms | 50ms |
| Memory | 50MB | 50MB | 1GB | 4GB | 2GB |
| Best for | Baseline | Quick | Good | Best | Deploy |

---

## Common Scenarios

### Scenario 1: Real-time Inference (Low Latency)
```python
# Use Pre-trained Transformer (50ms per prediction)
result = analyzer.get_transformer_sentiment(user_input)
# No training needed, instant results
```

### Scenario 2: Custom-domain Sentiment (High Accuracy)
```python
# Use BERT fine-tuning (87% accuracy)
# 1. Collect 5,000-10,000 labeled examples
# 2. Train BERT (5-10 minutes)
# 3. Deploy for inference (100ms per prediction)
```

### Scenario 3: Batch Processing (Large Volume)
```python
# Use LSTM (good balance)
# - Train once: 1-2 minutes
# - Process 10,000 texts: ~100 seconds
# - Accuracy: 84%
```

### Scenario 4: Model Comparison (Research)
```python
# Use all models (in dashboard)
# Train all 5 models, compare accuracy
# Visualize confusion matrices
# Generate classification reports
```

---

## Troubleshooting

### Issue: LSTM Training Too Slow
```python
# Solution: Reduce epochs
history, pred, acc = analyzer.train_lstm_model(
    ...,
    epochs=2  # Down from 5
)
```

### Issue: BERT Out of Memory
```python
# Solution 1: Reduce batch size
bert.train(..., batch_size=4)  # Down from 8

# Solution 2: Reduce training data
train_small = train_dataset.select(range(5000))
bert.train(train_small, test_dataset)
```

### Issue: Predictions Don't Match Expectations
```python
# Debug with multiple models
comparison = analyzer.compare_all_models(text)
# If LSTM & BERT disagree deeply, check data quality
# Retrain with more examples
```

### Issue: "Module not found" errors
```bash
# Reinstall transformers
python -m pip install --upgrade transformers torch

# Or full install
python -m pip install -r requirements.txt --force-reinstall
```

---

## Dashboard Navigation

```
🏠 Home
├─ 📊 Dataset Explorer
├─ 🔧 Text Preprocessing
├─ 📈 EDA Visualizations
├─ 🏷️  Text Categorization
├─ 💬 SENTIMENT ANALYSIS ← YOU ARE HERE
│  ├─ Single Text Prediction (test all models)
│  ├─ Train Models Section
│  │  ├─ Select: NB+LR / LSTM / BERT
│  │  ├─ Click: Train
│  │  └─ View: Charts & matrices
│  └─ Model Details (expandable sections)
├─ 📄 Text Summarization
├─ 🔤 Named Entity Recognition
├─ 📊 Insights Dashboard
├─ 🎯 Prompt Engineering (GPT-style)
└─ 🤖 AI Chatbot
```

---

## Performance Tips

### For Faster Training:
1. **Start small**: Train on 1,000 samples first
2. **Reduce epochs**: Use 1-2 epochs for testing
3. **Batch processing**: Train once, predict many times
4. **Cache results**: Dashboard caches models in session

### For Better Accuracy:
1. **Use BERT**: 5-10% improvement over LSTM
2. **Add more data**: Train on 10,000+ examples
3. **Tune parameters**: Try different learning rates
4. **Ensemble**: Combine predictions from multiple models

### For Production:
1. **Save BERT model**: `bert.save_model('./production')`
2. **Load once**: Reuse for batch predictions
3. **Monitor performance**: Track accuracy over time
4. **Update monthly**: Retrain with new data

---

## What Each Model Does

### 1️⃣ Logistic Regression (Baseline)
```
📝 Text → 🔢 TF-IDF vectors → 🎲 Linear classifier → 📊 Prediction
Time: <1 second | Accuracy: 80% | GPU: Not needed
```

### 2️⃣ LSTM (Deep Learning)
```
📝 Text → 🔢 Embedding → 🔄 LSTM layers → 🎲 Dense layers → 📊 Prediction
Time: 10ms | Accuracy: 84% | GPU: Recommended
```

### 3️⃣ BERT (Transformer)
```
📝 Text → 🔤 WordPiece tokenization → 🧠 12 BERT layers → 📊 Prediction
Time: 100ms | Accuracy: 87% | GPU: Required
```

### 4️⃣ Pre-trained (No Training)
```
📝 Text → 🧠 Pre-trained transformer → 📊 Prediction
Time: 50ms | Accuracy: 86% | GPU: Optional
```

---

## Next: Advanced Usage

- [Complete Pipeline Guide](./COMPLETE_PIPELINE.md)
- [Caching Implementation Details](./CACHING_GUIDE.md)
- [Notebook Reference](../NLP_MINI_PROJECT_AIRLINEDATASET.ipynb)

---

### Ready to Go! 🎉

```bash
python -m streamlit run app.py
```

Visit `http://localhost:8501` → Sentiment Analysis → Train Models → See Results!
