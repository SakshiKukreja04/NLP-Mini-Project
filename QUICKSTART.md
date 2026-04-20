# 🚀 Quick Start Guide - InsightAI Dashboard

Get the InsightAI NLP dashboard running in 5 minutes!

## Windows Users

### Option 1: Batch Script (Easiest)
1. Open Command Prompt in the project folder
2. Run: `run.bat`
3. Wait for setup to complete
4. Browser will open automatically at `http://localhost:8501`

### Option 2: Manual Steps
```bash
# Step 1: Install dependencies
pip install -r requirements.txt

# Step 2: Download spaCy model
python -m spacy download en_core_web_sm

# Step 3: Run the app
streamlit run app.py
```

## Mac / Linux Users

### Option 1: Bash Script (Easiest)
```bash
chmod +x run.sh
./run.sh
```

### Option 2: Manual Steps
```bash
# Step 1: Install dependencies
pip3 install -r requirements.txt

# Step 2: Download spaCy model
python3 -m spacy download en_core_web_sm

# Step 3: Run the app
streamlit run app.py
```

## Docker (Any OS)

### Prerequisites
- Install Docker: https://www.docker.com/

### Run with Docker
```bash
# Build and run
docker-compose up

# Or manually
docker build -t insightai .
docker run -p 8501:8501 insightai
```

Browser: `http://localhost:8501`

## First Run Tips

1. **First time is slow** - Models are being downloaded
2. **Look at Overview** - Understand the pipeline first
3. **Load Dataset** - Go to "Dataset Explorer" to see data
4. **Try Examples** - Each section has sample inputs
5. **Check Console** - Watch terminal for progress

## Verify Installation

```bash
python -c "
import streamlit
import pandas
import nltk
import spacy
print('✅ All packages installed!')
"
```

## Common Issues & Solutions

### "ModuleNotFoundError: No module named 'streamlit'"
```bash
pip install -r requirements.txt
```

### "Can't find spacy model"
```bash
python -m spacy download en_core_web_sm
```

### "Port 8501 already in use"
```bash
streamlit run app.py --server.port 8502
```

### "Out of memory"
- Close other applications
- Use smaller dataset
- Reduce chart resolution

### Slow performance
- Clear cache: Settings → Clear Cache
- Restart browser
- Check available RAM

## Next Steps

1. **Explore Sections** - Navigate through all 11 sections
2. **Process Your Text** - Use Text Preprocessing section
3. **Analyze Data** - Check EDA & Visualizations
4. **Train Models** - Go to Sentiment Analysis
5. **Deploy** - See README.md for deployment options

## File Structure

```
NLP-miniproject/
├── app.py                    ← Main application
├── config.py                 ← Configuration settings
├── requirements.txt          ← Dependencies
├── setup.py                  ← Setup script
├── run.bat                   ← Windows launcher
├── run.sh                    ← Mac/Linux launcher
├── Dockerfile                ← For Docker
├── docker-compose.yml        ← Docker Compose config
├── README.md                 ← Full documentation
├── QUICKSTART.md             ← This file
└── utils/
    ├── preprocessing.py      ← Text cleaning
    ├── sentiment.py          ← Sentiment models
    ├── summarization.py      ← Text summarization
    ├── ner.py                ← Entity recognition
    └── categorization.py     ← Text categories
```

## Getting Help

1. Check README.md for detailed documentation
2. Review code comments in each module
3. See original notebook for implementation details
4. Check Streamlit docs: https://docs.streamlit.io/

## System Requirements

- **Python**: 3.8 or higher
- **RAM**: 4 GB minimum (8 GB recommended)
- **Disk**: 2 GB free space
- **Internet**: Required for first run (model downloads)

## Performance Tips

1. **First run**: Models cache after first download
2. **Use tabs**: Switch between sections for speed
3. **Smaller batches**: Process fewer tweets at once
4. **Clear cache**: Settings → Clear Cache occasionally
5. **Close background apps**: Free up system memory

## After Installation

### Customize the Dashboard
- Edit `config.py` to change settings
- Modify `app.py` to add new sections
- Update utils for custom functions

### Add Your Data
- Place CSV in project folder
- Update data loading in `app.py`
- Run the app with your data

### Deploy Online
- Push to GitHub
- Deploy with Streamlit Cloud (free)
- Use Docker for production

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `R` | Rerun app |
| `C` | Clear cache |
| `Ctrl+C` | Stop server |

## Support

- 📖 Documentation: README.md
- 🐛 Issues: Check GitHub
- 📚 Examples: Check original notebook
- 💬 Discussion: Streamlit Community

---

**Happy Analyzing! 🎉**

Need help? Check README.md for comprehensive documentation.
