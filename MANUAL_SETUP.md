# 🛠️ Manual Setup Guide - If Automated Script Fails

If `run.bat` or `run.sh` didn't work, follow these **manual step-by-step instructions**.

## 🪟 Windows PowerShell Setup

### Step 1: Open PowerShell (Already open in your case)
```powershell
# You should be in:
# C:\Users\saksh\Desktop\NLP-miniproject
```

### Step 2: Verify Python is Installed
```powershell
python --version
# Should show: Python 3.11.x or similar
```

### Step 3: Upgrade pip (Important!)
```powershell
python -m pip install --upgrade pip
```

### Step 4: Install All Dependencies
```powershell
python -m pip install -r requirements.txt
```

**This installs:**
- streamlit
- pandas
- numpy
- scikit-learn
- nltk
- spacy
- transformers
- tensorflow
- And more...

**⏳ Wait time:** 2-5 minutes (first time)

### Step 5: Download spaCy NER Model
```powershell
python -m spacy download en_core_web_sm
```

### Step 6: Download NLTK Data (Optional but Recommended)
```powershell
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

### Step 7: Run the Streamlit App
```powershell
python -m streamlit run app.py
```

**Expected output:**
```
  You can now view your Streamlit app in your browser.

  URL: http://localhost:8501

  Press CTRL+C to quit
```

### Step 8: Open Browser
- Browser should open automatically, OR
- Manually go to: **http://localhost:8501**

---

## 🍎 Mac/Linux Terminal Setup

### Step 1: Open Terminal
```bash
# Navigate to project (if not already there)
cd ~/Desktop/NLP-miniproject
```

### Step 2: Verify Python is Installed
```bash
python3 --version
# Should show: Python 3.8+ or similar
```

### Step 3: (Optional) Create Virtual Environment
```bash
# Recommended for clean setup
python3 -m venv venv
source venv/bin/activate  # On Mac/Linux

# Your prompt should now show (venv)
```

### Step 4: Upgrade pip
```bash
pip3 install --upgrade pip
```

### Step 5: Install All Dependencies
```bash
pip3 install -r requirements.txt
```

### Step 6: Download spaCy Model
```bash
python3 -m spacy download en_core_web_sm
```

### Step 7: Run the App
```bash
python3 -m streamlit run app.py
```

### Step 8: Open Browser
- Go to: **http://localhost:8501**

---

## 🐛 Quick Troubleshooting

### Error: "ModuleNotFoundError: No module named 'streamlit'"
**Solution:**
```powershell
# Windows
python -m pip install streamlit

# Mac/Linux
pip3 install streamlit
```

### Error: "'streamlit' is not recognized as an internal"
**Solution (use -m flag):**
```powershell
# WRONG: streamlit run app.py
# RIGHT:
python -m streamlit run app.py
```

### Error: "No module named spacy"
**Solution:**
```powershell
# Windows
python -m pip install spacy
python -m spacy download en_core_web_sm

# Mac/Linux
pip3 install spacy
python3 -m spacy download en_core_web_sm
```

### Error: "Port 8501 already in use"
**Solution (use different port):**
```powershell
python -m streamlit run app.py --server.port 8502
```

### Error: "Connection refused" after running
**Wait a moment**, the app takes 5-10 seconds to start on first run while loading models.

---

## ✅ Verification Checklist

Run these commands one by one to verify setup:

```powershell
# Windows PowerShell

# 1. Check Python
python --version
# ✅ Should show version

# 2. Check pip
python -m pip --version
# ✅ Should show version

# 3. Check required packages
python -c "import streamlit; print('✅ streamlit OK')"
python -c "import pandas; print('✅ pandas OK')"
python -c "import numpy; print('✅ numpy OK')"
python -c "import sklearn; print('✅ scikit-learn OK')"
python -c "import nltk; print('✅ nltk OK')"
python -c "import spacy; print('✅ spacy OK')"
python -c "import transformers; print('✅ transformers OK')"

# 4. Check spaCy model
python -c "import spacy; spacy.load('en_core_web_sm'); print('✅ spaCy model OK')"

# If all show ✅, you're ready!
```

---

## 🚀 Running the App

### First Time (Will take 5-10 minutes as models load)
```powershell
python -m streamlit run app.py
```

**You'll see:**
```
  You can now view your Streamlit app in your browser.
  URL: http://localhost:8501
```

Then browser opens automatically. If not, go to: **http://localhost:8501**

### Subsequent Runs (Will be instant due to caching!)
```powershell
python -m streamlit run app.py
```

This time it's cached, so **<2 seconds to load**! ⚡

---

## 💡 Pro Tips

### Run with Debug Output
```powershell
python -m streamlit run app.py --logger.level=debug
```

### Run on Different Port
```powershell
python -m streamlit run app.py --server.port 8502
```

### Keep Terminal Open
- Don't close PowerShell/Terminal while app is running
- Press **Ctrl+C** to stop the app
- Then you can close the terminal

### Browser Tips
- Press **R** to rerun the app
- Press **C** to clear cache
- Press **Ctrl+C** in terminal to stop

---

## 📊 Expected Performance

### First Run
- ~5-10 sec: Download models
- ~5-10 sec: Load models into memory
- ~1-2 sec: Render UI
- **Total: 15-30 seconds**

### Subsequent Runs
- <1 sec: Load from cache
- <1 sec: Render UI
- **Total: ~12 seconds** ⚡ (15x faster!)

---

## 📦 Understanding Installation

When you run `pip install -r requirements.txt`, it installs:

| Package | Purpose | Size |
|---------|---------|------|
| streamlit | Web framework | 100 MB |
| pandas | Data handling | 50 MB |
| scikit-learn | ML models | 200 MB |
| nltk | NLP tools | 100 MB |
| spacy | NER | 50 MB |
| transformers | BERT/GPT | 500 MB |
| tensorflow/torch | Deep learning | 500 MB+ |
| **Total** | --- | **~1.5 GB** |

**⏳ Download time depends on internet speed: 5-20 minutes**

---

## 🎯 After Setup - Testing the App

Once app is running at http://localhost:8501:

1. **Click "Overview"** - See the project intro
2. **Click "Dataset Explorer"** 
   - Loading... (first time: 10 sec, cached: <1 sec)  
   - Should show dataset stats
3. **Click "Text Preprocessing"**
   - Try entering sample text
   - See it get cleaned/tokenized/lemmatized
4. **Try other sections** - Explore all 11!

---

## 🆘 Still Having Issues?

### Check System Requirements
- Python 3.8 or higher ✅
- At least 4 GB RAM
- At least 2 GB free disk space
- Active internet (for first run)

### If Installation Fails
```powershell
# Try removing and reinstalling
python -m pip uninstall -y streamlit pandas numpy scikit-learn
python -m pip install -r requirements.txt
```

### Check Python Installation
```powershell
# Specific Python versions
python3 --version    # Python 3.x
py -3.11 --version   # Python 3.11
py -3.10 --version   # Python 3.10
```

### Use Associated Python
If you have multiple Python versions:
```powershell
# Use the exact Python that's installed
C:\Python311\python.exe -m pip install -r requirements.txt
C:\Python311\python.exe -m streamlit run app.py
```

---

## 📝 Windows Path Examples

Different ways to navigate/run:

```powershell
# From PowerShell
cd "C:\Users\saksh\Desktop\NLP-miniproject"
python -m streamlit run app.py

# Or use full path
python -m streamlit run "C:\Users\saksh\Desktop\NLP-miniproject\app.py"

# From different path
cd C:\Users\saksh\Desktop
python -m streamlit run "NLP-miniproject\app.py"
```

---

## ✨ Success Indicator

When you see this, **everything is working:**

```
  You can now view your Streamlit app in your browser.

  URL: http://localhost:8501

  Press CTRL+C to quit
```

And the browser shows the InsightAI dashboard! 🎉

---

## 📚 Next Steps

1. ✅ Install everything following this guide
2. ✅ Run the app with `python -m streamlit run app.py`
3. ✅ Open http://localhost:8501 in browser
4. ✅ Explore the 11 interactive sections
5. ✅ Read CACHING_GUIDE.md to understand performance

---

**You've got this! Let me know if you hit any snags.** 💪
