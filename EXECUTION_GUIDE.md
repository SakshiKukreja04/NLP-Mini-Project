# 🎯 InsightAI Dashboard - Execution & Setup Guide

## ✅ What Was Built

A complete, production-ready **Streamlit-based NLP dashboard** with 11 interactive sections, reusable utility modules, and professional deployment setup.

### 📦 Files Created (16 Total)

#### Core Application Files
1. **app.py** - Main Streamlit dashboard (700+ lines, 11 sections)
2. **config.py** - Configuration and constants (200+ lines)
3. **setup.py** - Automated setup script
4. **requirements.txt** - All dependencies

#### Launcher Scripts
5. **run.bat** - Windows launcher (automatic setup + run)
6. **run.sh** - Linux/Mac launcher (automatic setup + run)

#### Deployment Configuration
7. **Dockerfile** - Docker image definition
8. **docker-compose.yml** - Docker Compose config
9. **.streamlit/config.toml** - Streamlit configuration

#### Documentation
10. **README.md** - Comprehensive guide (500+ lines)
11. **QUICKSTART.md** - 5-minute setup guide
12. **PROJECT_SUMMARY.md** - Project overview

#### Utility Modules (6 files)
13. **utils/__init__.py** - Package initialization
14. **utils/preprocessing.py** - Text preprocessing (150+ lines)
15. **utils/sentiment.py** - Sentiment analysis (200+ lines)
16. **utils/summarization.py** - Text summarization (150+ lines)
17. **utils/ner.py** - Named Entity Recognition (200+ lines)
18. **utils/categorization.py** - Text categorization (180+ lines)
19. **utils/data.py** - Data utilities (200+ lines)

#### Additional Files
20. **.gitignore** - Git ignore patterns
21. **This file** - Setup guide

## 🚀 Getting Started

### Option 1: Windows (Fastest)
```
1. Open Command Prompt: Win + R → cmd → Enter
2. Navigate to project: cd C:\Users\saksh\Desktop\NLP-miniproject
3. Run: run.bat
4. Wait for setup (first time takes 2-3 minutes)
5. Browser opens automatically at http://localhost:8501
```

### Option 2: Mac/Linux (Fast)
```bash
cd ~/Desktop/NLP-miniproject
chmod +x run.sh
./run.sh
# Browser opens at http://localhost:8501
```

### Option 3: Manual Setup
```bash
# Step 1: Navigate to project
cd C:\Users\saksh\Desktop\NLP-miniproject

# Step 2: Create virtual environment (optional but recommended)
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

# Step 3: Install dependencies
pip install -r requirements.txt

# Step 4: Download spaCy model
python -m spacy download en_core_web_sm

# Step 5: Run the app
streamlit run app.py
```

### Option 4: Docker (If installed)
```bash
cd C:\Users\saksh\Desktop\NLP-miniproject
docker-compose up
# Access at http://localhost:8501
```

## 🎯 First Time Setup Checklist

- [ ] Run one of the startup methods above
- [ ] Wait for "All checks passed!" message
- [ ] Browser opens to http://localhost:8501
- [ ] Click through the sidebar navigation
- [ ] Try the Overview section first
- [ ] Then explore other sections

## 📊 Dashboard Sections (11 Total)

### 1️⃣ Overview
- Project introduction
- NLP pipeline visualization
- Feature highlights

**Try:** Read through to understand the workflow

### 2️⃣ Dataset Explorer
- Load Twitter airline sentiment data
- View dataset statistics
- See sentiment distribution

**Try:** Click "Load Dataset" → Explore charts

### 3️⃣ Text Preprocessing
- Clean text in real-time
- View tokens and lemmas
- See before/after comparison

**Try:** Paste a tweet with @mentions, #hashtags, URLs

### 4️⃣ EDA & Visualizations
- N-gram analysis (unigrams, bigrams, trigrams)
- Word clouds
- Sentiment distribution by airline

**Try:** Switch between n-gram types and view charts

### 5️⃣ Text Categorization
- Classify text into categories
- Rule-based and ML-based methods
- View category distribution

**Try:** Try both rule-based and ML methods

### 6️⃣ Sentiment Analysis
- Predict sentiment for any text
- See confidence scores
- Compare multiple models
- Model training and evaluation

**Try:** Enter text → get sentiment → train models → see comparison

### 7️⃣ Text Summarization
- Generate extractive summaries
- Generate abstractive summaries
- Adjust summary length

**Try:** Paste multi-sentence text → see both summaries

### 8️⃣ Named Entity Recognition
- Extract entities from text
- See highlighted text with labeled entities
- View entity distribution

**Try:** Paste text with names and locations

### 9️⃣ Insights Dashboard
- Aggregate statistics
- Sentiment trends
- Top words and topics
- Word clouds

**Try:** Browse through all visualizations

### 🔟 Prompt Engineering
- Zero-shot prompting
- Few-shot prompting
- Chain-of-thought reasoning
- Compare approaches

**Try:** Switch between strategies and see prompt differences

### 1️⃣1️⃣ AI Chatbot
- Ask questions about dataset
- Dataset-aware responses
- Natural language interface

**Try:** Ask "What are common complaints?"

## 🔧 Customization Options

### Configuration (config.py)
```python
# Change project settings
PROJECT_NAME = "Your Project Name"
PROJECT_SUBTITLE = "Your Subtitle"

# Adjust model parameters
LSTM_EPOCHS = 3  # Change to train longer
TF_IDF_MAX_FEATURES = 5000  # More features = better but slower

# Modify categories
CATEGORIES = {
    "Your Category": ["keyword1", "keyword2"]
}
```

### UI Styling (app.py)
```python
# Customize colors and fonts
COLORS = {
    'primary': '#667eea',  # Change color
    'secondary': '#764ba2'
}
```

## 📈 Performance Tips

### First Run
- ✅ Models download on first use (2-3 minutes)
- ✅ Results cache for speed on subsequent runs
- ✅ Clear cache only if needed: Settings → Clear Cache

### Optimization
- ✅ Use smaller dataset samples first
- ✅ Close other applications
- ✅ Ensure 4GB+ RAM available
- ✅ Use modern browser (Chrome, Firefox, Edge)

### Speed Up
```python
# In config.py, reduce these to speed up:
TF_IDF_MAX_FEATURES = 2000  # Default 5000
WORDCLOUD_WIDTH = 400  # Default 800
```

## 🐛 Troubleshooting

### "Module not found"
```bash
pip install -r requirements.txt
```

### "spaCy model not found"
```bash
python -m spacy download en_core_web_sm
```

### "Port 8501 already in use"
```bash
streamlit run app.py --server.port 8502
```

### "Out of memory"
- Close other applications
- Reduce dataset size
- Clear browser cache

### "Dataset won't download"
- Check internet connection
- Set up Kaggle API credentials
- Or download manually from Kaggle

## 📚 File Descriptions

### Application Files

**app.py** (700+ lines)
- Main Streamlit application
- Navigation and layout
- All 11 sections
- Session state management
- Caching configuration

**config.py** (200+ lines)
- Central configuration
- Model parameters
- UI settings
- Sample texts
- Color schemes

### Utility Modules

**preprocessing.py** (150+ lines)
```
Functions:
- clean_text(text) → cleaned text
- get_tokens(text) → token list
- get_lemmas(tokens) → lemma list
- get_ngrams(texts, n) → ngram dataframe
- get_word_frequency(text) → word frequency dict
```

**sentiment.py** (200+ lines)
```
Classes:
- SentimentAnalyzer: Train and predict sentiment

Methods:
- train_traditional_models(X_train, y_train) → results
- predict_sentiment(text) → (prediction, confidence)
- get_transformer_sentiment(text) → transformer result
```

**summarization.py** (150+ lines)
```
Functions:
- extractive_summarization(text, num_sentences) → summary
- abstractive_summarization(text) → summary
- get_summary_both(text) → {extractive, abstractive}
- summarize_document(text, method) → summary
```

**ner.py** (200+ lines)
```
Functions:
- extract_entities(text) → entity list
- extract_entities_batch(texts) → dataframe
- highlight_entities_html(text) → HTML with highlights
- get_entity_statistics(texts) → entity count dict
- get_key_entities(texts, type, top_k) → top entities
```

**categorization.py** (180+ lines)
```
Functions:
- categorize_text_rule_based(text) → category

Classes:
- TextCategorizer: ML-based categorization
  - train(X_train, y_train, X_test, y_test) → results
  - predict(text) → (prediction, confidence)
  - predict_batch(texts) → predictions list

Other:
- categorize_dataframe(df, column) → categories
- get_category_statistics(categories) → stats dict
```

**data.py** (200+ lines)
```
Functions:
- load_kaggle_dataset() → dataframe
- load_local_dataset(filepath) → dataframe
- validate_dataset(df) → validation results
- get_dataset_summary(df) → summary statistics
- sample_stratified(df, column) → sample
- clean_dataset(df) → cleaned dataframe
- export_dataset(df, format) → bool
- get_column_statistics(df, column) → stats
```

## 🚀 Deployment

### Streamlit Cloud (Free)
1. Push project to GitHub
2. Go to streamlit.io/cloud
3. Connect GitHub repo
4. Select branch and file (app.py)
5. Deploy!

### Docker (Any Server)
```bash
docker build -t insightai .
docker run -p 8501:8501 insightai
```

### AWS EC2 / Azure
1. Create instance
2. Install Python 3.8+
3. Git clone project
4. Run `streamlit run app.py --server.port 80`

## 📊 Architecture

```
User Interface (Streamlit)
        ↓
    app.py (11 Sections)
        ↓
    Utility Modules
    ├── preprocessing.py (Text cleaning)
    ├── sentiment.py (ML/DL models)
    ├── summarization.py (Summary generation)
    ├── ner.py (Entity extraction)
    ├── categorization.py (Text classification)
    └── data.py (Data loading)
        ↓
    External Libraries
    ├── Scikit-learn (ML models)
    ├── NLTK (Text processing)
    ├── spaCy (NER)
    ├── Transformers (BERT, BART)
    └── Datasets (Online data)
```

## 💡 Pro Tips

### Keyboard Shortcuts
- **R** - Rerun app
- **C** - Clear cache
- **Ctrl+C** - Stop server

### Best Practices
- Use sample data for testing
- Train models on subset first
- Clear cache if strange behavior
- Check terminal for errors
- Use Chrome for best experience

### Customization Ideas
1. Add your own dataset
2. Train custom sentiment models
3. Add new NER entity types
4. Integrate with live APIs
5. Add export functionality

## 🎓 Learning Path

```
1. Run the app
2. Read Overview section
3. Explore Dataset
4. Process text in Preprocessing
5. View visualizations in EDA
6. Try Sentiment Analysis
7. Experiment with Summarization
8. Play with NER
9. Test Prompt Engineering
10. Ask questions with Chatbot
11. Deploy online
```

## 📞 Getting Help

### If Something Breaks
1. Check terminal output for errors
2. Clear Streamlit cache: Settings → Clear Cache
3. Restart the app
4. Check README.md Troubleshooting
5. Review code comments

### Learning Resources
- **README.md** - Full documentation
- **QUICKSTART.md** - Quick setup
- **Code comments** - Implementation details
- **Original notebook** - Algorithm details
- **Streamlit docs** - Framework help

## 🎉 You're All Set!

Everything is ready to use. Start with:

```bash
# Windows
run.bat

# Mac/Linux
./run.sh

# Docker
docker-compose up
```

**Next steps:**
1. Start the app
2. Explore the Overview section
3. Load dataset and explore
4. Try text preprocessing
5. Train sentiment models
6. Deploy when ready!

---

**Happy analyzing! 🚀**

For detailed help: See README.md, QUICKSTART.md, and PROJECT_SUMMARY.md
