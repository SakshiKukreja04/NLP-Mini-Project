# 🔧 Gemini API Key - Troubleshooting Guide

## ❌ Problem: "Invalid Gemini API Key" Error

If you're seeing `❌ Invalid Gemini API key` errors, follow this guide to fix it.

---

## ✅ Quick Fix (3 Steps)

### Step 1: Verify Your API Key Format
Your Gemini API key should:
- ✅ Be at least 20 characters long
- ✅ Start with `AIza` or similar prefix
- ✅ Contain no spaces or special characters
- ✅ Be freshly generated from the official Google page

### Step 2: Regenerate Your API Key (Recommended)
1. Go to: **https://makersuite.google.com/app/apikey**
2. Sign in with your Google account (create one if needed - FREE)
3. Click **"Create API Key"**
4. Copy the ENTIRE key (don't truncate it)
5. Paste it fresh into Streamlit app

### Step 3: Test Your API Key
Before using the full app, test your key first:

```bash
# Option A: Interactive test
python test_gemini_key.py

# Option B: Test with your key directly
python test_gemini_key.py "AIza_YOUR_KEY_HERE"
```

If the test script says ✅ **SUCCESS**, your key is valid. Then proceed to Step 4.

---

## 🚀 Step 4: Use in Streamlit App

```bash
streamlit run app.py
```

1. Go to **"Text Summarization"** section
2. Paste your API key in the **"Google Gemini API Key"** field
3. Click any airline button
4. Wait 3-5 seconds for the summary

---

## 🐛 Common Issues & Solutions

### Issue 1: "❌ Invalid Gemini API key" (After entering fresh key)

**Cause:** Key format validation issue or API connectivity problem

**Solutions:**
1. Copy the ENTIRE key - don't trim spaces
2. Make sure there are NO extra spaces or tabs
3. Try regenerating a new key: https://makersuite.google.com/app/apikey
4. Check your internet connection
5. Run `python test_gemini_key.py` to diagnose

### Issue 2: "⚠️ API quota exceeded"

**Cause:** You've made too many API calls today

**Solution:**
- Wait 1-2 hours for quota to reset
- Gemini free tier has rate limits but they reset automatically
- Premium tier (if needed) has higher limits

### Issue 3: "❌ Unknown error"

**Cause:** Miscellaneous API error

**Solutions:**
1. Check your internet connection
2. Try a fresh API key: https://makersuite.google.com/app/apikey
3. Close and reopen the Streamlit app
4. Run `python test_gemini_key.py` to get more details

### Issue 4: App crashes (Exit Code 1)

**Cause:** Possible import error

**Solutions:**
```bash
# Verify all modules are installed
pip install google-generativeai streamlit pandas nltk

# Verify syntax is correct
python -m py_compile utils/summarization_gemini.py app.py

# Then try again
streamlit run app.py
```

---

## 🔍 Diagnostic Steps

### Step 1: Test API Key Directly
```bash
python test_gemini_key.py
# You'll see:
# ✅ PASS: API key format looks valid
# ✅ PASS: Successfully configured Gemini
# ✅ PASS: Retrieved X available models
# ✅ PASS: API call successful!
```

### Step 2: Check Python Environment
```bash
python -c "import google.generativeai; print('✅ google-generativeai installed')"
python -c "from utils.summarization_gemini import generate_airline_summary_gemini; print('✅ Gemini module imports OK')"
```

### Step 3: Check Streamlit is Working
```bash
streamlit hello  # Test basic Streamlit
```

---

## 📋 Checklist for Fresh Setup

- [ ] Visit https://makersuite.google.com/app/apikey in browser
- [ ] Signed in with Google account
- [ ] Clicked "Create API Key" button
- [ ] Copied the ENTIRE API key (40-50 chars)
- [ ] Ran `python test_gemini_key.py` successfully
- [ ] Pasted API key into Streamlit app
- [ ] Clicked airline button and got summary

---

## 🎯 How to Get Your API Key (Step-by-Step)

1. **Open Browser:**
   ```
   https://makersuite.google.com/app/apikey
   ```

2. **Sign In:**
   - Click "Sign in with Google"
   - Use your Google account (Gmail recommended)
   - If you don't have one, create free at https://accounts.google.com

3. **Create Key:**
   - Click button: "Create API Key"
   - A popup appears with your key
   - Click "Copy" to copy the entire key

4. **Use In App:**
   - Open Streamlit app (`streamlit run app.py`)
   - Scroll to "Text Summarization" section
   - Paste key in "Google Gemini API Key" field
   - Click airline button

5. **Done!** ✅

---

## 📞 Need Help?

If you still have issues:

1. **Run the test script:**
   ```bash
   python test_gemini_key.py
   ```
   This gives detailed error messages

2. **Share the output** from the test script (it's safe - doesn't expose your key)

3. **Check the logs:**
   - Terminal output from `streamlit run app.py`
   - Error messages in Streamlit app

---

## 🌐 Links

- **Get Gemini API Key:** https://makersuite.google.com/app/apikey
- **Google AI Documentation:** https://ai.google.dev/
- **Troubleshooting:** https://ai.google.dev/docs

---

## ✨ Success Signs

When everything is working correctly, you should see:

- ✅ No errors when you click airline button
- ✅ Summaries generate in 3-5 seconds
- ✅ Text contains "🤖 AI Generated" badge (NOT "📄 Extractive")
- ✅ Both positive and negative summaries appear
- ✅ Clicking same airline again shows instant cached results

---

**Last Updated:** April 15, 2026
**Gemini Module Version:** 1.1 (with improved error handling)
