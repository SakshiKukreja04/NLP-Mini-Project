"""
Text Summarization Module - IMPROVED VERSION
Handles extractive and abstractive summarization with intelligent compression
"""

import heapq
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from collections import Counter
import re
import pandas as pd
import math
import requests
import json
import time

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

# Try importing transformer
try:
    from transformers import pipeline
    HAS_SUMMARIZER = True
except ImportError:
    HAS_SUMMARIZER = False


# ==================== TEXT CLEANING FOR SUMMARIES ====================

def clean_summary_text(text):
    """
    Clean social media text for summarization
    
    Removes:
    - URLs (http...)
    - Mentions (@username)
    - Hashtags (#tag)
    - Special characters
    - Extra whitespace
    
    Args:
        text (str): Raw social media text
    
    Returns:
        str: Cleaned text
    """
    try:
        # Remove URLs
        text = re.sub(r"http\S+|www\S+", "", text)
        
        # Remove mentions (@username)
        text = re.sub(r"@\w+", "", text)
        
        # Remove hashtags (#tag)
        text = re.sub(r"#\w+", "", text)
        
        # Remove special characters (keep only letters, numbers, and basic punctuation)
        text = re.sub(r"[^\w\s.!?,-]", "", text)
        
        # Remove extra whitespace
        text = " ".join(text.split())
        
        return text.lower().strip()
    except:
        return ""


# ==================== OPENROUTER LLM INTEGRATION ====================

def classify_sentiment_simple(text):
    """
    Simple sentiment classification based on keywords
    
    Returns: 'positive', 'negative', or 'neutral'
    """
    text_lower = text.lower()
    
    # Positive indicators
    positive_words = {'good', 'great', 'excellent', 'amazing', 'wonderful', 'perfect', 
                     'helpful', 'friendly', 'professional', 'smooth', 'quick', 'efficient',
                     'appreciate', 'satisfied', 'happy', 'impressed', 'love', 'best', 'awesome'}
    
    # Negative indicators
    negative_words = {'bad', 'terrible', 'horrible', 'awful', 'poor', 'worst', 'hate',
                     'delay', 'cancelled', 'cancel', 'rude', 'unhelpful', 'slow', 'long wait',
                     'disappointed', 'frustrated', 'waste', 'avoid', 'never again', 'worst',
                     'problem', 'issue', 'complaint', 'broken', 'damaged', 'missing', 'lost'}
    
    pos_count = sum(1 for word in positive_words if word in text_lower)
    neg_count = sum(1 for word in negative_words if word in text_lower)
    
    if pos_count > neg_count:
        return 'positive'
    elif neg_count > pos_count:
        return 'negative'
    else:
        return 'neutral'


def generate_openrouter_summary_by_type(text, summary_type="combined", api_key=None, base_url="https://openrouter.ai/api/v1"):
    """
    Generate summary using OpenRouter API with multiple fallback models
    
    Tries multiple free models in order. If all fail, returns fallback message.
    
    Args:
        text (str): Combined review text
        summary_type (str): 'positive', 'negative', or 'combined'
        api_key (str): OpenRouter API key
        base_url (str): OpenRouter API base URL (default: https://openrouter.ai/api/v1)
    
    Returns:
        str: Generated summary or fallback message
    """
    if not api_key or api_key.strip() == "":
        return "Error: OpenRouter API key not provided"
    
    # Limit text length first
    word_limit = 3000
    words = text.split()
    if len(words) > word_limit:
        text = " ".join(words[:word_limit])
    
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "nlp-summarizer",
        "X-Title": "NLP Airline Feedback Analyzer"
    }
    
    # Sentiment-specific prompts
    if summary_type == "positive":
        focus_text = "POSITIVE FEEDBACK ONLY: What do customers appreciate and like about this airline?"
    elif summary_type == "negative":
        focus_text = "NEGATIVE FEEDBACK ONLY: What are the main complaints and problems customers face?"
    else:
        focus_text = "OVERALL: Combine both positive and negative aspects"
    
    prompt = f"""You are a data analyst specializing in airline customer feedback.

Analyze the following customer reviews and generate a professional business summary.

FOCUS: {focus_text}

CRITICAL RULES:
- Do NOT repeat or quote individual reviews
- Do NOT include usernames, mentions, or links
- Combine information into actionable insights
- Write ONLY 2-3 sentences
- Focus on BUSINESS VALUE

Customer Reviews:
{text}

Provide ONLY the summary (2-3 sentences), no additional text or formatting."""
    
    # Try PRIMARY model with RETRY logic for rate limiting
    # OpenRouter free tier: ~2-3 requests per minute (very restrictive)
    # Use exponential backoff and retry strategy
    primary_model = "google/gemma-4-26b-a4b-it:free"
    
    max_retries = 3
    retry_delay = 5  # Start with 5 seconds
    
    for attempt in range(max_retries):
        try:
            # Add delay before each request (except first)
            if attempt > 0:
                wait_time = retry_delay * (2 ** (attempt - 1))  # Exponential backoff
                print(f"⏳ Rate limit: waiting {wait_time}s before retry {attempt}/{max_retries}...")
                time.sleep(wait_time)
            
            data = {
                "model": primary_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.6,
                "max_tokens": 250
            }
            
            response = requests.post(url, headers=headers, json=data, timeout=45)
            
            if response.status_code == 200:
                result = response.json()
                if 'choices' in result and len(result['choices']) > 0:
                    summary_text = result['choices'][0]['message']['content'].strip()
                    print(f"✅ OpenRouter Summary (attempt {attempt + 1}) - Model: {primary_model}")
                    return summary_text
            
            elif response.status_code == 402:
                # Payment required - early exit
                print(f"❌ Payment Required (402) - Stopping")
                return f"Error: Payment Required (402) - OpenRouter account has insufficient credits. Please add payment method at https://openrouter.ai/account/billing/limits"
            
            elif response.status_code in [401, 403]:
                # Unauthorized - early exit
                print(f"❌ Authentication failed ({response.status_code})")
                return f"Error: Authentication failed (HTTP {response.status_code}) - Invalid or expired API key"
            
            elif response.status_code == 429:
                # Rate limited - retry with backoff
                print(f"⚠️  Rate limited (429, attempt {attempt + 1}/{max_retries})")
                if attempt == max_retries - 1:
                    print(f"❌ All retries exhausted - using extractive fallback")
                    break
                else:
                    continue
            
            else:
                # Other error
                print(f"⚠️  HTTP {response.status_code} (attempt {attempt + 1}/{max_retries})")
                if attempt == max_retries - 1:
                    print(f"❌ All retries exhausted - using extractive fallback")
                    break
                else:
                    continue
        
        except requests.exceptions.Timeout:
            print(f"⚠️  Timeout (attempt {attempt + 1}/{max_retries})")
            if attempt == max_retries - 1:
                print(f"❌ All retries exhausted - using extractive fallback")
                break
            continue
        
        except requests.exceptions.ConnectionError:
            print(f"⚠️  Connection error (attempt {attempt + 1}/{max_retries})")
            if attempt == max_retries - 1:
                print(f"❌ All retries exhausted - using extractive fallback")
                break
            continue
        
        except Exception as e:
            print(f"⚠️  Error: {e} (attempt {attempt + 1}/{max_retries})")
            if attempt == max_retries - 1:
                print(f"❌ All retries exhausted - using extractive fallback")
                break
            continue
    
    # FINAL FALLBACK: All OpenRouter attempts failed, use extractive
    print(f"⏳ Generating extractive summary...")
    try:
        extractive_summary, _ = improved_extractive_summarization(text, num_sentences=3)
        return f"[Extractive Summary - LLM unavailable] {extractive_summary}"
    except Exception as e:
        return "⚠️ Both LLM and extractive summarization unavailable. Please try again later."


def generate_openrouter_summary(text, api_key=None, base_url="https://openrouter.ai/api/v1"):
    """
    Wrapper function for backward compatibility - generates combined summary
    
    Args:
        text (str): Combined review text
        api_key (str): OpenRouter API key
        base_url (str): OpenRouter API base URL
    
    Returns:
        str: Generated summary
    """
    return generate_openrouter_summary_by_type(text, summary_type="combined", api_key=api_key, base_url=base_url)


def generate_airline_summaries(df, api_key=None, use_openrouter=True, base_url="https://openrouter.ai/api/v1"):
    """
    🎯 IMPROVED: Generate clean, insightful summaries for each airline
    
    Features:
    - Cleans all text (removes URLs, mentions, hashtags, special chars)
    - Samples 300-500 reviews per airline
    - Uses ONLY OpenRouter LLM for professional insights
    - Generates 3-4 sentence business summary
    - No raw tweet extraction - pure insights
    
    Args:
        df (pd.DataFrame): Dataset with 'airline' and 'text' columns
        api_key (str): OpenRouter API key (REQUIRED)
        use_openrouter (bool): Whether to use OpenRouter API
        base_url (str): OpenRouter API base URL
    
    Returns:
        dict: {airline_name: {"summary": text, "review_count": int, "cleaned_count": int}}
    """
    results = {}
    
    if 'airline' not in df.columns or 'text' not in df.columns:
        return {"error": "Dataset must have 'airline' and 'text' columns"}
    
    if not api_key:
        return {"error": "OpenRouter API key is REQUIRED for airline insights. Get one at https://openrouter.ai"}
    
    # Group by airline
    airlines = df['airline'].unique()
    
    for airline_idx, airline in enumerate(airlines):
        # Add delay between airlines to avoid rate limiting
        if airline_idx > 0:
            print(f"⏳ Rate limit: waiting 5s before next airline...")
            time.sleep(5)
        
        print(f"\n✈️  Processing {airline}...")
        airline_data = df[df['airline'] == airline]
        
        # ==================== SAMPLE REVIEWS (300-500) ====================
        sample_size = min(500, max(300, len(airline_data)))
        sampled_data = airline_data.sample(n=min(sample_size, len(airline_data)), random_state=42)
        
        # ==================== CLEAN EACH REVIEW ====================
        cleaned_reviews = []
        for review in sampled_data['text'].astype(str):
            cleaned = clean_summary_text(review)
            if len(cleaned.split()) > 2:  # Only include non-empty reviews
                cleaned_reviews.append(cleaned)
        
        if not cleaned_reviews:
            results[airline] = {
                "positive_summary": "No sufficient data to generate summary",
                "negative_summary": "No sufficient data to generate summary",
                "review_count": len(airline_data),
                "cleaned_count": 0,
                "positive_count": 0,
                "negative_count": 0,
                "method": "error"
            }
            continue
        
        # ==================== CLASSIFY REVIEWS BY SENTIMENT ====================
        positive_reviews = []
        negative_reviews = []
        neutral_reviews = []
        
        for review in cleaned_reviews:
            sentiment = classify_sentiment_simple(review)
            if sentiment == 'positive':
                positive_reviews.append(review)
            elif sentiment == 'negative':
                negative_reviews.append(review)
            else:
                neutral_reviews.append(review)
        
        # ==================== COMBINE REVIEWS BY SENTIMENT ====================
        positive_text = " ".join(positive_reviews) if positive_reviews else ""
        negative_text = " ".join(negative_reviews) if negative_reviews else ""
        
        # Count sentiments
        positive_count = len(positive_reviews)
        negative_count = len(negative_reviews)
        
        # Limit to 3000 words each
        words = positive_text.split()
        if len(words) > 3000:
            positive_text = " ".join(words[:3000])
        
        words = negative_text.split()
        if len(words) > 3000:
            negative_text = " ".join(words[:3000])
        
        # ==================== GENERATE COMBINED SUMMARY ====================
        # OPTIMIZATION: Generate ONE combined summary instead of separate pos/neg
        # This cuts API calls in HALF and reduces rate limiting issues!
        
        combined_text = " ".join(cleaned_reviews)
        
        # Limit to 3000 words
        words = combined_text.split()
        if len(words) > 3000:
            combined_text = " ".join(words[:3000])
        
        combined_summary = ""
        
        try:
            if len(combined_text.split()) > 5:
                print(f"📝 Generating combined summary for {airline}...")
                print(f"   ({positive_count} positive + {negative_count} negative + {len(neutral_reviews)} neutral reviews)")
                
                combined_summary = generate_openrouter_summary_by_type(
                    combined_text, 
                    summary_type="combined", 
                    api_key=api_key,
                    base_url=base_url
                )
                
                # Check if we got a payment error and stop early
                if "402" in combined_summary or "insufficient credits" in combined_summary.lower():
                    return {
                        "error": f"❌ OpenRouter Payment Issue: {combined_summary}\n\nTo fix this:\n1. Go to https://openrouter.ai/account/billing/limits\n2. Add a valid payment method\n3. Ensure sufficient account balance\n4. Try again"
                    }
                
                # Shorter delay between airlines (only ONE call per airline now!)
                print(f"⏳ Rate limit: waiting 10s before next airline...")
                time.sleep(10)
            else:
                combined_summary = "No sufficient data to generate summary."
            
            # Check for other API errors (but allow extractive fallback)
            if "Error:" in combined_summary and "402" not in combined_summary:
                if "Extractive Summary" not in combined_summary:
                    combined_summary = f"⚠️ {combined_summary}"
            
            # Store results with SINGLE combined summary
            results[airline] = {
                "summary": combined_summary,
                "positive_summary": combined_summary,      # Keep for backward compatibility
                "negative_summary": combined_summary,      # Keep for backward compatibility
                "review_count": len(airline_data),
                "cleaned_count": len(cleaned_reviews),
                "positive_count": positive_count,
                "negative_count": negative_count,
                "neutral_count": len(neutral_reviews),
                "method": "openrouter_combined"
            }
        
        except requests.exceptions.Timeout:
            results[airline] = {
                "summary": "Error: API request timed out",
                "positive_summary": "Error: API request timed out",
                "negative_summary": "Error: API request timed out",
                "review_count": len(airline_data),
                "cleaned_count": len(cleaned_reviews),
                "positive_count": positive_count,
                "negative_count": negative_count,
                "neutral_count": len(neutral_reviews),
                "method": "error"
            }
        except requests.exceptions.ConnectionError:
            results[airline] = {
                "summary": "Error: Failed to connect to OpenRouter API",
                "positive_summary": "Error: Failed to connect to OpenRouter API",
                "negative_summary": "Error: Failed to connect to OpenRouter API",
                "review_count": len(airline_data),
                "cleaned_count": len(cleaned_reviews),
                "positive_count": positive_count,
                "negative_count": negative_count,
                "neutral_count": len(neutral_reviews),
                "method": "error"
            }
        except Exception as e:
            results[airline] = {
                "summary": f"Error: {str(e)}",
                "positive_summary": f"Error: {str(e)}",
                "negative_summary": f"Error: {str(e)}",
                "review_count": len(airline_data),
                "cleaned_count": len(cleaned_reviews),
                "positive_count": positive_count,
                "negative_count": negative_count,
                "neutral_count": len(neutral_reviews),
                "method": "error"
            }
    
    return results


def _calculate_compression_stats(original_text, summary_text):
    """
    Calculate compression statistics
    
    Returns:
        dict: Contains word counts and reduction percentage
    """
    orig_words = len(original_text.split())
    summary_words = len(summary_text.split())
    reduction = ((orig_words - summary_words) / orig_words * 100) if orig_words > 0 else 0
    
    return {
        'original_words': orig_words,
        'summary_words': summary_words,
        'reduction_percentage': reduction,
        'is_good_compression': reduction >= 40  # Good compression > 40%
    }


def _remove_similar_sentences(sentences, similarity_threshold=0.7):
    """
    Remove duplicate or very similar sentences
    
    Args:
        sentences (list): List of sentences
        similarity_threshold (float): Threshold for similarity (0-1)
    
    Returns:
        list: Filtered sentences with reduced duplicates
    """
    if len(sentences) <= 1:
        return sentences
    
    def sentence_similarity(s1, s2):
        """Calculate simple bag-of-words similarity"""
        words1 = set(word_tokenize(s1.lower()))
        words2 = set(word_tokenize(s2.lower()))
        
        if len(words1) == 0 or len(words2) == 0:
            return 0
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        return intersection / union if union > 0 else 0
    
    # Keep first sentence, filter out similar ones
    filtered = [sentences[0]]
    for sent in sentences[1:]:
        is_similar = any(sentence_similarity(sent, fs) > similarity_threshold for fs in filtered)
        if not is_similar:
            filtered.append(sent)
    
    return filtered


def improved_extractive_summarization(text, num_sentences=2):
    """
    🎯 IMPROVED Extractive Summarization with intelligent selection
    
    Algorithm:
    1. Split into sentences
    2. Calculate word frequencies (remove stopwords)
    3. Normalize frequencies
    4. Score each sentence: score = sum(word_scores) / sqrt(length)
    5. Select TOP N sentences (not first N)
    6. Remove duplicates/similar sentences
    7. Preserve original order
    
    Args:
        text (str): Input text
        num_sentences (int): Target number of sentences (max 3)
    
    Returns:
        tuple: (summary_text, compression_stats)
    """
    try:
        sentences = sent_tokenize(text)
    except:
        return text[:150], _calculate_compression_stats(text, text[:150])
    
    # Ensure num_sentences is reasonable
    num_sentences = min(num_sentences, 3)
    
    if len(sentences) <= num_sentences:
        # If input already short, just return it
        return text, _calculate_compression_stats(text, text)
    
    # Force at least 60% compression
    num_sentences = min(num_sentences, max(1, len(sentences) // 2))
    
    # ==================== STEP 1-2: Word Frequency ==================== 
    word_freq = {}
    total_words = 0
    
    for word in word_tokenize(text.lower()):
        if word.isalnum() and word not in stop_words and len(word) > 2:
            word_freq[word] = word_freq.get(word, 0) + 1
            total_words += 1
    
    if total_words == 0:
        return sentences[0], _calculate_compression_stats(text, sentences[0])
    
    # ==================== STEP 3: Normalize Frequencies ====================
    for word in word_freq:
        word_freq[word] = word_freq[word] / total_words
    
    # ==================== STEP 4: Score Sentences ====================
    sentence_scores = {}
    
    for sent in sentences:
        word_score_sum = 0
        words_in_sent = word_tokenize(sent.lower())
        
        for word in words_in_sent:
            if word in word_freq:
                word_score_sum += word_freq[word]
        
        # Score = sum(word_scores) / sqrt(sentence_length)
        # Penalty for very long sentences (likely redundant)
        sent_length = len(words_in_sent)
        if sent_length > 0:
            sentence_scores[sent] = word_score_sum / math.sqrt(sent_length)
        else:
            sentence_scores[sent] = 0
    
    # ==================== STEP 5: Select TOP N (not first N) ====================
    if not sentence_scores:
        return sentences[0], _calculate_compression_stats(text, sentences[0])
    
    top_sentences = heapq.nlargest(num_sentences, sentence_scores, key=sentence_scores.get)
    
    # ==================== STEP 6: Remove Similar Sentences ====================
    diverse_sentences = _remove_similar_sentences(top_sentences, similarity_threshold=0.6)
    
    # If we removed too many, add back highest-scoring ones
    if len(diverse_sentences) < num_sentences:
        remaining = [s for s in top_sentences if s not in diverse_sentences]
        diverse_sentences.extend(remaining[:num_sentences - len(diverse_sentences)])
    
    # ==================== STEP 7: Preserve Original Order ====================
    summary_sentences = sorted(diverse_sentences, key=lambda s: sentences.index(s))
    summary = " ".join(summary_sentences)
    
    # ==================== Validate Compression ====================
    compression = _calculate_compression_stats(text, summary)
    
    # If not compressed enough, recurse with fewer sentences
    if compression['reduction_percentage'] < 40 and num_sentences > 1:
        return improved_extractive_summarization(text, max(1, num_sentences - 1))
    
    return summary, compression


def improved_abstractive_summarization(text, max_length=50, min_length=15, max_retries=2, api_key=None):
    """
    🎯 IMPROVED Abstractive Summarization with dual LLM support
    
    Features:
    - If api_key provided → uses OpenRouter (Mistral LLM)
    - If no api_key → falls back to BART transformer
    - Intelligent compression checking
    - Multiple fallback strategies
    
    Args:
        text (str): Input text
        max_length (int): Maximum tokens in summary
        min_length (int): Minimum tokens in summary
        max_retries (int): Max regeneration attempts
        api_key (str): OpenRouter API key (optional)
    
    Returns:
        tuple: (summary_text, compression_stats)
    """
    # ==================== INPUT VALIDATION ====================
    tokens = text.split()
    
    # If text is too short, return it as-is
    if len(tokens) < 30:
        return text, _calculate_compression_stats(text, text)
    
    # Truncate very long texts
    if len(tokens) > 1024:
        text = " ".join(tokens[:1024])
    
    # ==================== TRY OPENROUTER FIRST ====================
    if api_key:
        try:
            summary_text = generate_openrouter_summary(text, api_key)
            
            # Check if it's a valid summary (not an error)
            if not summary_text.startswith("Error"):
                compression = _calculate_compression_stats(text, summary_text)
                return summary_text, compression
        except Exception as openrouter_error:
            pass  # Fall through to BART
    
    # ==================== FALLBACK TO BART TRANSFORMER ====================
    if not HAS_SUMMARIZER:
        return improved_extractive_summarization(text, 2)
    
    try:
        # Load Summarizer
        try:
            summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        except Exception as model_load_error:
            return improved_extractive_summarization(text, 2)
        
        # ATTEMPT 1: Normal Summary
        try:
            summary_result = summarizer(
                text,
                max_length=max_length,
                min_length=min_length,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                num_beams=4
            )
            
            if not summary_result or len(summary_result) == 0:
                raise ValueError("Empty summarizer output")
            
            summary_text = summary_result[0]['summary_text']
            compression = _calculate_compression_stats(text, summary_text)
            
            # ==================== HARD CONSTRAINT: Check Compression ====================
            retry_count = 0
            
            while compression['reduction_percentage'] < 30 and retry_count < max_retries:
                retry_count += 1
                
                # First retry: use extractive as fallback
                if retry_count == 1:
                    extractive_summary, comp = improved_extractive_summarization(text, 2)
                    if comp['reduction_percentage'] >= 40:
                        return extractive_summary, comp
                
                # Second retry: try with more aggressive parameters
                try:
                    new_max = max(20, max_length - 10)
                    new_min = max(10, min_length - 5)
                    
                    summary_result = summarizer(
                        text,
                        max_length=new_max,
                        min_length=new_min,
                        do_sample=True,
                        temperature=0.5,
                        top_p=0.75,
                        num_beams=3
                    )
                    
                    if summary_result and len(summary_result) > 0:
                        summary_text = summary_result[0]['summary_text']
                        compression = _calculate_compression_stats(text, summary_text)
                    else:
                        break
                
                except Exception as retry_error:
                    break
            
            return summary_text, compression
        
        except Exception as summarizer_error:
            # If summarizer fails, fall back to extractive
            return improved_extractive_summarization(text, 2)
    
    except Exception as e:
        # Ultimate fallback to extractive
        return improved_extractive_summarization(text, 2)


def custom_summarization(text, methods=["extractive", "abstractive"], api_key=None):
    """
    Custom summarization supporting multiple methods simultaneously
    
    Args:
        text (str): User input text
        methods (list): List of methods to use ["extractive", "abstractive", "openrouter"]
        api_key (str): OpenRouter API key (optional)
    
    Returns:
        dict: Results from each method
    """
    results = {}
    
    # Validate input
    if not text or len(text.strip()) < 20:
        return {"error": "Text must be at least 20 characters"}
    
    # Extractive
    if "extractive" in methods:
        try:
            summary, stats = improved_extractive_summarization(text, 2)
            results["extractive"] = {
                "summary": summary,
                "compression_stats": stats,
                "status": "success"
            }
        except Exception as e:
            results["extractive"] = {"error": str(e), "status": "failed"}
    
    # Abstractive (BART)
    if "abstractive" in methods:
        try:
            summary, stats = improved_abstractive_summarization(text, 50, 15, api_key=api_key)
            results["abstractive"] = {
                "summary": summary,
                "compression_stats": stats,
                "status": "success"
            }
        except Exception as e:
            results["abstractive"] = {"error": str(e), "status": "failed"}
    
    # OpenRouter (if api_key provided)
    if "openrouter" in methods and api_key:
        try:
            summary = generate_openrouter_summary(text, api_key)
            if not summary.startswith("Error"):
                stats = _calculate_compression_stats(text, summary)
                results["openrouter"] = {
                    "summary": summary,
                    "compression_stats": stats,
                    "status": "success"
                }
            else:
                results["openrouter"] = {"error": summary, "status": "failed"}
        except Exception as e:
            results["openrouter"] = {"error": str(e), "status": "failed"}
    
    return results


def get_dataset_insights(df):
    """
    Extract key insights from dataset for LLM-based summary
    
    Args:
        df (pd.DataFrame): Dataset with 'text' and 'airline_sentiment' columns
    
    Returns:
        dict: Insights including sentiment distribution, top words, complaints
    """
    insights = {}
    
    # Sentiment distribution
    if 'airline_sentiment' in df.columns:
        sentiment_counts = df['airline_sentiment'].value_counts().to_dict()
        insights['sentiment_distribution'] = sentiment_counts
    else:
        insights['sentiment_distribution'] = {}
    
    # Combine all text
    all_text = ' '.join(df['text'].astype(str)).lower()
    
    # CLEAN text before tokenizing to remove @mentions, URLs, hashtags
    all_text = re.sub(r'http\S+|www\S+|https?\S+', '', all_text)  # Remove URLs
    all_text = re.sub(r'@\w+', '', all_text)  # Remove @mentions
    all_text = re.sub(r'#[\w\-]+', '', all_text)  # Remove hashtags
    
    # Get word frequencies (excluding stop words)
    words = [w for w in word_tokenize(all_text) if w.isalpha() and w not in stop_words and len(w) > 2]
    word_freq = Counter(words)
    
    insights['top_words'] = dict(word_freq.most_common(20))
    
    # Separate positive and negative feedback if sentiment column exists
    if 'airline_sentiment' in df.columns:
        # Negative words
        negative_texts = df[df['airline_sentiment'] == 'negative']['text'].astype(str)
        if len(negative_texts) > 0:
            negative_text = ' '.join(negative_texts).lower()
            # CLEAN text before tokenizing
            negative_text = re.sub(r'http\S+|www\S+|https?\S+', '', negative_text)  # Remove URLs
            negative_text = re.sub(r'@\w+', '', negative_text)  # Remove @mentions
            negative_text = re.sub(r'#[\w\-]+', '', negative_text)  # Remove hashtags
            neg_words = [w for w in word_tokenize(negative_text) if w.isalpha() and w not in stop_words and len(w) > 2]
            neg_freq = Counter(neg_words)
            insights['top_negative_words'] = dict(neg_freq.most_common(10))
        
        # Positive words
        positive_texts = df[df['airline_sentiment'] == 'positive']['text'].astype(str)
        if len(positive_texts) > 0:
            positive_text = ' '.join(positive_texts).lower()
            # CLEAN text before tokenizing
            positive_text = re.sub(r'http\S+|www\S+|https?\S+', '', positive_text)  # Remove URLs
            positive_text = re.sub(r'@\w+', '', positive_text)  # Remove @mentions
            positive_text = re.sub(r'#[\w\-]+', '', positive_text)  # Remove hashtags
            pos_words = [w for w in word_tokenize(positive_text) if w.isalpha() and w not in stop_words and len(w) > 2]
            pos_freq = Counter(pos_words)
            insights['top_positive_words'] = dict(pos_freq.most_common(10))
    
    return insights


def generate_dataset_summary(insights):
    """
    Generate LLM-based dataset summary using structured insights
    
    Args:
        insights (dict): Dataset insights from get_dataset_insights()
    
    Returns:
        str: Business insight summary
    """
    # Only use Gemini if API key available
    try:
        from utils.google_ai import GoogleAIClient
        
        # Build context
        sentiment_dist = insights.get('sentiment_distribution', {})
        total = sum(sentiment_dist.values()) if sentiment_dist else 0
        
        neg_words = ', '.join(list(insights.get('top_negative_words', {}).keys())[:5])
        pos_words = ', '.join(list(insights.get('top_positive_words', {}).keys())[:5])
        
        context = f"""
Airline Customer Feedback Dataset Analysis:

Total Reviews: {total}
Sentiment Breakdown:
- Positive: {sentiment_dist.get('positive', 0)} reviews ({sentiment_dist.get('positive', 0)*100//total if total else 0}%)
- Negative: {sentiment_dist.get('negative', 0)} reviews ({sentiment_dist.get('negative', 0)*100//total if total else 0}%)
- Neutral: {sentiment_dist.get('neutral', 0)} reviews ({sentiment_dist.get('neutral', 0)*100//total if total else 0}%)

Most Mentioned Issues: {neg_words}
Positive Aspects: {pos_words}
"""
        
        prompt = f"""You are a data analyst specializing in customer feedback.

Based on the dataset below, provide a concise business insight summary in 3-4 sentences.

Focus on:
1. Key problems customers face
2. Positive aspects appreciated by customers
3. Overall sentiment trend

Dataset Context:
{context}

Provide ONLY the summary, no additional text."""
        
        client = GoogleAIClient()
        response = client.generate_response(prompt)
        return response if response else _generate_fallback_summary(insights)
    
    except Exception as e:
        return _generate_fallback_summary(insights)


def _generate_fallback_summary(insights):
    """
    Generate fallback summary without LLM (in case API unavailable)
    
    Args:
        insights (dict): Dataset insights
    
    Returns:
        str: Fallback summary
    """
    sentiment_dist = insights.get('sentiment_distribution', {})
    total = sum(sentiment_dist.values()) if sentiment_dist else 1
    
    neg_pct = (sentiment_dist.get('negative', 0) * 100) // total
    pos_pct = (sentiment_dist.get('positive', 0) * 100) // total
    
    neg_words = list(insights.get('top_negative_words', {}).keys())[:3]
    pos_words = list(insights.get('top_positive_words', {}).keys())[:3]
    
    summary = f"""Customer feedback analysis reveals that {neg_pct}% of reviews are negative, primarily citing issues with {', '.join(neg_words)}. 
Positive feedback ({pos_pct}%) highlights {', '.join(pos_words)}.
Overall, the airline receives mixed reviews with significant room for improvement in customer service and operational efficiency."""
    
    return summary


def extractive_summarization(text, num_sentences=3):
    """
    Legacy extractive summarization (kept for compatibility)
    
    Args:
        text (str): Input text
        num_sentences (int): Number of sentences in summary
    
    Returns:
        str: Summarized text
    """
    summary, _ = improved_extractive_summarization(text, num_sentences)
    return summary


def abstractive_summarization(text, min_length=30, max_length=100):
    """
    Legacy abstractive summarization (kept for compatibility)
    
    Args:
        text (str): Input text
        min_length (int): Minimum summary length
        max_length (int): Maximum summary length
    
    Returns:
        str: Summarized text
    """
    summary, _ = improved_abstractive_summarization(text, max_length, min_length)
    return summary


def get_dataset_insights(df):
    """
    Extract key insights from dataset for LLM-based summary
    
    Args:
        df (pd.DataFrame): Dataset with 'text' and 'airline_sentiment' columns
    
    Returns:
        dict: Insights including sentiment distribution, top words, complaints
    """
    insights = {}
    
    # Sentiment distribution
    if 'airline_sentiment' in df.columns:
        sentiment_counts = df['airline_sentiment'].value_counts().to_dict()
        insights['sentiment_distribution'] = sentiment_counts
    else:
        insights['sentiment_distribution'] = {}
    
    # Combine all text
    all_text = ' '.join(df['text'].astype(str)).lower()
    
    # CLEAN text before tokenizing to remove @mentions, URLs, hashtags
    all_text = re.sub(r'http\S+|www\S+|https?\S+', '', all_text)  # Remove URLs
    all_text = re.sub(r'@\w+', '', all_text)  # Remove @mentions
    all_text = re.sub(r'#[\w\-]+', '', all_text)  # Remove hashtags
    
    # Get word frequencies (excluding stop words)
    words = [w for w in word_tokenize(all_text) if w.isalpha() and w not in stop_words and len(w) > 2]
    word_freq = Counter(words)
    
    insights['top_words'] = dict(word_freq.most_common(20))
    
    # Separate positive and negative feedback if sentiment column exists
    if 'airline_sentiment' in df.columns:
        # Negative words
        negative_texts = df[df['airline_sentiment'] == 'negative']['text'].astype(str)
        if len(negative_texts) > 0:
            negative_text = ' '.join(negative_texts).lower()
            # CLEAN text before tokenizing
            negative_text = re.sub(r'http\S+|www\S+|https?\S+', '', negative_text)  # Remove URLs
            negative_text = re.sub(r'@\w+', '', negative_text)  # Remove @mentions
            negative_text = re.sub(r'#[\w\-]+', '', negative_text)  # Remove hashtags
            neg_words = [w for w in word_tokenize(negative_text) if w.isalpha() and w not in stop_words and len(w) > 2]
            neg_freq = Counter(neg_words)
            insights['top_negative_words'] = dict(neg_freq.most_common(10))
        
        # Positive words
        positive_texts = df[df['airline_sentiment'] == 'positive']['text'].astype(str)
        if len(positive_texts) > 0:
            positive_text = ' '.join(positive_texts).lower()
            # CLEAN text before tokenizing
            positive_text = re.sub(r'http\S+|www\S+|https?\S+', '', positive_text)  # Remove URLs
            positive_text = re.sub(r'@\w+', '', positive_text)  # Remove @mentions
            positive_text = re.sub(r'#[\w\-]+', '', positive_text)  # Remove hashtags
            pos_words = [w for w in word_tokenize(positive_text) if w.isalpha() and w not in stop_words and len(w) > 2]
            pos_freq = Counter(pos_words)
            insights['top_positive_words'] = dict(pos_freq.most_common(10))
    
    return insights


def generate_dataset_summary(insights):
    """
    Generate LLM-based dataset summary using structured insights
    
    Args:
        insights (dict): Dataset insights from get_dataset_insights()
    
    Returns:
        str: Business insight summary
    """
    # Only use Gemini if API key available
    try:
        from utils.google_ai import GoogleAIClient
        
        # Build context
        sentiment_dist = insights.get('sentiment_distribution', {})
        total = sum(sentiment_dist.values()) if sentiment_dist else 0
        
        neg_words = ', '.join(list(insights.get('top_negative_words', {}).keys())[:5])
        pos_words = ', '.join(list(insights.get('top_positive_words', {}).keys())[:5])
        
        context = f"""
Airline Customer Feedback Dataset Analysis:

Total Reviews: {total}
Sentiment Breakdown:
- Positive: {sentiment_dist.get('positive', 0)} reviews ({sentiment_dist.get('positive', 0)*100//total if total else 0}%)
- Negative: {sentiment_dist.get('negative', 0)} reviews ({sentiment_dist.get('negative', 0)*100//total if total else 0}%)
- Neutral: {sentiment_dist.get('neutral', 0)} reviews ({sentiment_dist.get('neutral', 0)*100//total if total else 0}%)

Most Mentioned Issues: {neg_words}
Positive Aspects: {pos_words}
"""
        
        prompt = f"""You are a data analyst specializing in customer feedback.

Based on the dataset below, provide a concise business insight summary in 3-4 sentences.

Focus on:
1. Key problems customers face
2. Positive aspects appreciated by customers
3. Overall sentiment trend

Dataset Context:
{context}

Provide ONLY the summary, no additional text."""
        
        client = GoogleAIClient()
        response = client.generate_response(prompt)
        return response if response else _generate_fallback_summary(insights)
    
    except Exception as e:
        return _generate_fallback_summary(insights)


def _generate_fallback_summary(insights):
    """
    Generate fallback summary without LLM (in case API unavailable)
    
    Args:
        insights (dict): Dataset insights
    
    Returns:
        str: Fallback summary
    """
    sentiment_dist = insights.get('sentiment_distribution', {})
    total = sum(sentiment_dist.values()) if sentiment_dist else 1
    
    neg_pct = (sentiment_dist.get('negative', 0) * 100) // total
    pos_pct = (sentiment_dist.get('positive', 0) * 100) // total
    
    neg_words = list(insights.get('top_negative_words', {}).keys())[:3]
    pos_words = list(insights.get('top_positive_words', {}).keys())[:3]
    
    summary = f"""Customer feedback analysis reveals that {neg_pct}% of reviews are negative, primarily citing issues with {', '.join(neg_words)}. 
Positive feedback ({pos_pct}%) highlights {', '.join(pos_words)}.
Overall, the airline receives mixed reviews with significant room for improvement in customer service and operational efficiency."""
    
    return summary


def extractive_summarization(text, num_sentences=3):
    """
    Legacy extractive summarization (kept for compatibility)
    
    Args:
        text (str): Input text
        num_sentences (int): Number of sentences in summary
    
    Returns:
        str: Summarized text
    """
    return improved_extractive_summarization(text, num_sentences)


def abstractive_summarization(text, min_length=30, max_length=100):
    """
    Legacy abstractive summarization (kept for compatibility)
    
    Args:
        text (str): Input text
        min_length (int): Minimum summary length
        max_length (int): Maximum summary length
    
    Returns:
        str: Summarized text
    """
    return improved_abstractive_summarization(text, max_length, min_length)
