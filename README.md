# 🤖 InsightAI: NLP-Based Social Media Marketing Intelligence Dashboard

A comprehensive, interactive Streamlit dashboard for analyzing social media sentiment data using advanced NLP techniques and state-of-the-art ML/DL models.

## ⭐ What's New: Complete BERT & LSTM Implementation

This dashboard now includes the **complete NLP pipeline from your Jupyter notebook**, featuring:

- ✅ **LSTM Deep Learning** - Sequence-aware sentiment analysis (~84% accuracy)
- ✅ **BERT Fine-tuning** - State-of-the-art transformer models (~87% accuracy)
- ✅ **5-Model Comparison** - NB, LR, LSTM, BERT, Pre-trained (all with visualization)
- ✅ **Training Visualization** - LSTM accuracy/loss curves, confusion matrices
- ✅ **Model Caching** - 15x speedup after first training (~2 seconds)

👉 **Quick Start:** [QUICK_START_LSTM_BERT.md](docs/QUICK_START_LSTM_BERT.md)

## 📂 Project Structure

```
NLP-miniproject/
├── app.py                          # Main Streamlit application (700+ lines)
├── requirements.txt                # Python dependencies (Python 3.13 compatible)
├── README.md                       # This file
├── NLP_MINI_PROJECT_AIRLINEDATASET.ipynb  # Original notebook with full pipeline
├── utils/                          # Reusable NLP modules
│   ├── __init__.py
│   ├── preprocessing.py            # Text cleaning, tokenization, lemmatization
│   ├── sentiment.py                # Sentiment analysis (NB, LR, LSTM, BERT)
│   ├── bert_finetuning.py         # ⭐ NEW: Complete BERT fine-tuning module
│   ├── summarization.py            # Text summarization (extractive/abstractive)
│   ├── ner.py                      # Named Entity Recognition
│   ├── categorization.py           # Text categorization
│   └── data.py                     # Data loading utilities
└── docs/                           # Documentation
    ├── README.md
    ├── COMPLETE_PIPELINE.md        # Comprehensive implementation guide (600+ lines)
    ├── BERT_LSTM_IMPLEMENTATION.md # ⭐ What was added & how to use
    ├── QUICK_START_LSTM_BERT.md    # ⭐ 5-minute quick start
    ├── CACHING_GUIDE.md            # Performance optimization details
    └── IMPLEMENTATION_VERIFICATION.md  # Verification checklist
```

## 🚀 Features

### 11 Interactive Sections:

1. **Overview** - Project description and NLP pipeline steps
2. **Dataset Explorer** - Load and explore Twitter airline sentiment dataset
3. **Text Preprocessing** - Clean, tokenize, and lemmatize text in real-time
4. **EDA & Visualizations** - N-grams, word clouds, sentiment distribution
5. **Text Categorization** - Classify text using rule-based and ML methods
6. **Sentiment Analysis** ⭐ - **5 models: Naive Bayes, Logistic Regression, LSTM, BERT, Pre-trained Transformer**
7. **Text Summarization** - Generate extractive and abstractive summaries
8. **Named Entity Recognition** - Extract and visualize entities
9. **Insights Dashboard** - View comprehensive analytics and insights
10. **Prompt Engineering** - Experiment with zero-shot, few-shot, and chain-of-thought prompting
11. **AI Chatbot** - Query the dataset using natural language

## 🛠️ Installation

### Step 1: Clone/Download the Project
```bash
cd NLP-miniproject
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n nlp-project python=3.11
conda activate nlp-project
```

### Step 3: Install Dependencies
```bash
# Upgrade pip first
python -m pip install --upgrade pip setuptools wheel

# Install requirements
python -m pip install -r requirements.txt
```

### Step 4: Download Required Data
```bash
# Download spaCy NER model
python -m spacy download en_core_web_sm
```

### Step 5: (Optional) Kaggle Setup for Dataset
If automatic download fails:
```bash
# The app will attempt to download automatically
# If needed, manually download from: 
# https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
```

## 📊 Running the Application

```bash
python -m streamlit run app.py
```

The app will open at `http://localhost:8501`

## 📖 Usage Guide

### 1. Overview
- Understand the NLP pipeline and project structure
- See all analysis steps at a glance
- Learn about each model

### 2. Dataset Explorer
- View dataset statistics (shape, columns, data types)
- See sentiment distribution
- Browse sample tweets
- Filter by airline

### 3. Text Preprocessing
- Enter any text to see real-time preprocessing
- View: cleaned text, tokens, lemmas
- Compare original vs. processed text
- Analyze n-grams

### 4. EDA & Visualizations
- Analyze unigrams, bigrams, trigrams
- View word clouds for different sentiment categories
- See airline-wise sentiment distribution
- Interactive charts with Plotly

### 5. Text Categorization
- Classify text into: Complaint, Praise, Suggestion, Query, Spam, Other
- Compare rule-based vs. ML-based categorization
- View category distribution in dataset

### 6. 💬 **Sentiment Analysis** ⭐ NEW
#### Single Text Prediction:
- Enter any text and get predictions from all 5 models
- Compare: Logistic Regression, LSTM, Pre-trained Transformer, Fine-tuned BERT
- See confidence scores for each model

#### Train Models:
- **Option 1:** Naive Bayes + Logistic Regression (5 seconds)
- **Option 2:** LSTM Deep Learning (1-2 minutes)
- **Option 3:** BERT Fine-tuning (5-10 minutes)

#### Visualizations:
- Accuracy comparison chart (all models)
- Confusion matrices (per model)
- LSTM training history (accuracy + loss curves)
- Classification reports

**Model Performance:**
```
Naive Bayes:         77% accuracy
Logistic Regression: 80% accuracy
LSTM:                84% accuracy
Pre-trained:         86% accuracy
BERT (Fine-tuned):   87% accuracy ⭐ Best
```

### 7. Text Summarization
- Generate extractive summaries (TF-IDF based)
- Generate abstractive summaries (using transformers)
- Compare both approaches
- Adjust summary length

### 8. Named Entity Recognition
- Extract entities from text
- See entity types (ORG, PERSON, GPE, DATE, etc.)
- View highlighted text with entity annotations
- See entity distribution in dataset

### 9. Insights Dashboard
- View aggregate statistics
- Sentiment distribution across airlines
- Top words and topics
- Word clouds for visualization
- Time-series analysis (if dates available)

### 10. Prompt Engineering
- Experiment with three prompting techniques
- Zero-shot: Direct instructions
- Few-shot: Provide examples
- Chain-of-thought: Step-by-step reasoning
- Compare outputs

### 11. AI Chatbot
- Ask natural language questions about the dataset
- Example queries:
  - "What are common complaints?"
  - "Which airline has worst sentiment?"
  - "What are frequent issues?"
  - "Summarize positive feedback"

## 🎯 Key Features

### ⚡ Performance Optimization
- **Caching**: `@st.cache_data` and `@st.cache_resource` for expensive operations
- **Lazy Loading**: Models load only when needed
- **Efficient Processing**: Vectorized operations using NumPy and Pandas

### 🎨 User Experience
- **Clean UI**: Professional layout with custom CSS
- **Responsive Design**: Works on desktop and tablet
- **Interactive Charts**: Plotly and Matplotlib visualizations
- **Real-time Updates**: Immediate feedback on user input

### 📊 Data Insights
- **Multiple Models**: Compare different ML approaches
- **Statistical Analysis**: Detailed metrics and distributions
- **Visual Analytics**: Charts, word clouds, confusion matrices

## 🔧 Model Details

### Sentiment Analysis Models:
- **Naive Bayes**: Fast baseline model
- **Logistic Regression**: Linear classification
- **LSTM**: Deep learning sequence model
- **BERT**: State-of-the-art transformer model

### Text Vectorization:
- **TF-IDF**: 5000 features, unigram+bigram
- **Word Embeddings**: For deep learning models
- **BERT Tokenizer**: For transformer models

## 📝 Example Outputs

### Preprocessing:
```
Original: "@DeltaAirlines worst flight ever! #delayed"
Cleaned: "worst flight delayed"
Tokens: ['worst', 'flight', 'delayed']
Lemmas: ['worst', 'flight', 'delay']
```

### Categorization:
```
Text: "The service was excellent!"
Output: Praise (Confidence: 0.92)
```

### Sentiment Analysis:
```
Text: "Flight was delayed and missed my connection"
Output: negative (Confidence: 0.87)
```

### NER:
```
Text: "United Airlines flight to New York"
Entities:
  - United Airlines (ORG)
  - New York (GPE)
```

## 🐛 Troubleshooting

### Issue: "Module not found" errors
```bash
# Reinstall requirements
pip install --upgrade -r requirements.txt
```

### Issue: Kaggle dataset download fails
```bash
# Manually download from:
# https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
# Place Tweets.csv in your working directory
```

### Issue: spaCy model not found
```bash
python -m spacy download en_core_web_sm
```

### Issue: Slow performance
- Use fewer rows for initial testing
- Clear cache: Streamlit > Settings > Clear Cache
- Check system resources

### Issue: Out of memory
- Reduce batch size in models
- Process smaller datasets
- Close other applications

## 📚 Dependencies Explanation

| Package | Purpose |
|---------|---------|
| `streamlit` | Web app framework |
| `pandas` | Data manipulation |
| `numpy` | Numerical computing |
| `scikit-learn` | ML models |
| `nltk` | NLP toolkit |
| `spacy` | NER and linguistics |
| `transformers` | Pre-trained models |
| `torch`/`tensorflow` | Deep learning |
| `wordcloud` | Visualization |
| `kagglehub` | Dataset download |

## 🚀 Deployment

### Deploy on Streamlit Cloud:
```bash
# Push to GitHub
git add .
git commit -m "Initial commit"
git push origin main

# Go to https://streamlit.io/cloud
# Connect your GitHub repo
# Deploy!
```

### Deploy on AWS/Azure:
- Create EC2 instance or App Service
- Install Python and dependencies
- Run: `streamlit run app.py --server.port 80`

## 📈 Future Enhancements

- [ ] Real-time Twitter API integration
- [ ] Custom model saved models for faster inference
- [ ] Multi-language support
- [ ] Export reports as PDF
- [ ] Scheduled analysis jobs
- [ ] User authentication and dashboards
- [ ] Advanced statistical tests
- [ ] Topic modeling (LDA)
- [ ] Aspect-Based Sentiment Analysis

## 📝 License

This project is provided as-is for educational and commercial use.

## 👨‍💻 Author

Created as a comprehensive NLP analysis project combining classical ML, deep learning, and transformer models.

## 📞 Support

For issues or questions:
1. Check the Troubleshooting section
2. Review the code comments
3. Consult the original notebook for implementation details

---

**Happy Analyzing! 🎉**
