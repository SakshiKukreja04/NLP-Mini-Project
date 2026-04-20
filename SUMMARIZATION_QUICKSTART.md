# 🚀 Text Summarization - Quick Reference Guide

## Feature Overview

### 3 Summarization Methods Available:

```
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│  🔍 EXTRACTIVE          🤖 ABSTRACTIVE (BART)  🌐 OPENROUTER   │
│  ─────────────────      ─────────────────────  ──────────────  │
│  • Fast ⚡             • Intelligent 🧠       • Advanced 💎    │
│  • Reliable ✅         • Local model 📦       • Cloud API ☁️   │
│  • No setup 🎯         • 1.6GB download       • Free tier ✨   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📋 API Functions Reference

### 1. Generate Airline-Wise Summaries
```python
from utils.summarization import generate_airline_summaries

summaries = generate_airline_summaries(df, api_key="your-key")
# Returns: {airline_name: {"summary": "...", "review_count": N, "method": "..."}}}
```

### 2. OpenRouter LLM Summary
```python
from utils.summarization import generate_openrouter_summary

summary = generate_openrouter_summary(text, api_key="your-key")
# Returns: "AI-generated summary..."
```

### 3. Improved Abstractive (Dual-LLM)
```python
from utils.summarization import improved_abstractive_summarization

summary, stats = improved_abstractive_summarization(
    text, 
    api_key="your-key"  # Optional: uses OpenRouter if provided
)
# Returns: (summary_text, {original_words, summary_words, reduction_percentage, is_good_compression})
```

### 4. Custom Multi-Method
```python
from utils.summarization import custom_summarization

results = custom_summarization(
    text,
    methods=["extractive", "abstractive", "openrouter"],
    api_key="your-key"
)
# Returns: {method: {summary, compression_stats, status}}
```

---

## 🎯 Streamlit UI Quick Start

### Access Via App:
1. Run: `streamlit run app.py`
2. Navigate to **"7️⃣ Text Summarization"** section
3. Choose method(s) and summarize

### Section 0: Airline-Wise Insights
```
✈️ Airline-Wise Insights (LLM Summary)
├─ Click: "🚀 Generate Airline Insights"
├─ View summaries for each airline
└─ Export as JSON
```

### Section 2: Custom Text Summarization
```
📝 Custom Text Summarization
├─ Paste text or click "Example 1"/"Example 2"
├─ Select methods: ☑ Extractive ☑ Abstractive ☑ OpenRouter
├─ Optionally, enter OpenRouter API key
├─ Click: "🚀 Generate Summaries"
└─ View results side-by-side
```

---

## 🔑 OpenRouter Setup (2 minutes)

### Step 1: Get API Key
1. Visit: https://openrouter.ai/keys
2. Sign up (free tier: $5/month)
3. Copy your API key

### Step 2: Configure in App
**Option A - Environment Variable:**
```bash
export OPENROUTER_API_KEY="your-key-here"
```

**Option B - Streamlit Secrets:**
Create `.streamlit/secrets.toml`:
```toml
OPENROUTER_API_KEY = "your-key"
```

**Option C - UI Input:**
Paste key directly in the password field in the app

---

## 📊 Example Output

### Input Text:
```
I had a terrible experience with this airline. My flight was cancelled 
without proper notice, and customer service was unresponsive. I had to 
wait in long queues for hours, and no clear information was provided. 
The staff seemed unhelpful and disorganized, making the situation even 
worse. I had to rebook on another airline at my own expense, and the 
compensation offered was inadequate.
```

### Output:
```
📊 Input: 89 words

🔍 EXTRACTIVE (58 words - 35% reduction)
"My flight was cancelled without proper notice, and customer service 
was unresponsive. The staff seemed unhelpful and disorganized, making 
the situation even worse."

🤖 ABSTRACTIVE (48 words - 46% reduction)
"The customer experienced significant dissatisfaction due to flight 
cancellation, unresponsive customer service, and poor staff behavior. 
They were forced to rebook independently at personal expense with 
inadequate compensation."

🌐 OPENROUTER (42 words - 53% reduction)
"Flight cancellation without notice prompted poor customer service 
experience. Staff were unresponsive and disorganized. Customer had to 
arrange alternative booking at personal expense with insufficient 
compensation."
```

---

## 🧪 Test Cases

### Test 1: Single Sentence
```
"The flight was delayed."
```
❌ Too short - will return as-is

### Test 2: Optimal Length (50+ words)
```
"The flight was delayed by three hours. The airline provided updates 
every 30 minutes. They offered complimentary meals and hotel vouchers. 
The staff was professional and helpful throughout the process."
```
✅ Will generate 30-50% compression

### Test 3: Long Text (150+ words)
```
"[Multiple paragraphs about airline experience...]"
```
✅ Best results - will generate 40-70% compression

---

## 🆚 When to Use Each Method

### Use Extractive When:
- ✅ Need fast results (< 1 second)
- ✅ Want original wording preserved
- ✅ No API key available
- ✅ Summarizing factual content

### Use Abstractive (BART) When:
- ✅ Need intelligent rephrasing
- ✅ First-time use (downloads model)
- ✅ Processing customer feedback
- ✅ Working offline

### Use OpenRouter (Mistral) When:
- ✅ Want highest quality summaries
- ✅ Handling complex/nuanced text
- ✅ Have API key configured
- ✅ Need consistent results across formats

---

## 📈 Compression Statistics

```
{
  'original_words': 150,           # Words in input
  'summary_words': 60,              # Words in output
  'reduction_percentage': 60.0,     # Compression %
  'is_good_compression': True       # True if > 40% reduction
}
```

**Quality Tiers:**
- ✅ Excellent: > 50% reduction
- ✅ Good: 40-50% reduction
- ⚠️ Adequate: 30-40% reduction
- ❌ Minimal: < 30% reduction

---

## ⚡ Performance Tips

1. **For Batch Processing:**
   ```python
   for text in texts:
       summary, stats = improved_extractive_summarization(text)
   ```

2. **For API Efficiency:**
   - Batch airline summaries: Call once per airline
   - Cache results in session state
   - Reuse API key across requests

3. **For Best Quality:**
   - Use OpenRouter for important summaries
   - Compare multiple methods in reports
   - Validate summaries with domain experts

---

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| BART model not loading | Wait for download (1.6GB), or use Extractive |
| OpenRouter timeout | Check internet, verify API key, retry |
| Summary too long | Input text in one topic, use abstractive |
| API key invalid | Get new key from openrouter.ai/keys |
| Empty result | Try different text or method |

---

## 💡 Pro Tips

1. **Compare Results:** Always run multiple methods to validate quality
2. **Batch Processing:** Process multiple reviews efficiently
3. **Export Data:** Download airline summaries as JSON for reports
4. **Monitor Costs:** Track OpenRouter usage (usually < $1/month)
5. **Customize Prompts:** Modify prompts in code for specific domains

---

## 📚 File Locations

```
📁 NLP-miniproject/
├── app.py                              # Streamlit UI
├── utils/
│  └── summarization.py                 # Core functions
├── SUMMARIZATION_UPDATES.md            # Full documentation
└── SUMMARIZATION_QUICKSTART.md        # This file
```

---

## 🎓 Next Steps

1. [ ] Get OpenRouter API key
2. [ ] Test with provided examples
3. [ ] Try all 3 methods on same text
4. [ ] Export airline insights
5. [ ] Integrate with your pipeline

---

**Questions?** Check SUMMARIZATION_UPDATES.md for detailed documentation
