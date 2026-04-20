"""
Groq-Powered Summarization Module
Fast, reliable LLM-based text summarization using Groq API
No rate limits, excellent for production use
"""

from groq import Groq
import time

# ==================== GROQ CONFIGURATION ====================

def validate_groq_api_key(api_key):
    """
    Validate Groq API key format (lightweight check only - format validation)
    Actual auth validation happens during API calls
    
    Returns:
        tuple: (is_valid: bool, error_message: str)
    """
    if not api_key or api_key.strip() == "":
        return False, "❌ API key is empty"
    
    api_key = api_key.strip()
    
    # Minimal format check
    if len(api_key) < 20:
        return False, "❌ API key seems too short. Check at https://console.groq.com/keys"
    
    # Look valid, let API call do actual validation
    return True, None


def generate_airline_summary_groq(text, api_key, summary_type="combined", use_fallback=True):
    """
    🎯 Generate professional business summary using Groq API
    
    Features:
    - Ultra-fast responses (Groq is optimized for speed)
    - No rate limiting (unlike free tier APIs)
    - Fallback to extractive summarization on errors
    
    Args:
        text (str): Combined review text (limited to 3000 chars)
        api_key (str): Groq API key
        summary_type (str): 'positive', 'negative', or 'combined'
        use_fallback (bool): Use extractive fallback on errors
    
    Returns:
        str: Generated summary or error message
    """
    
    if not api_key or api_key.strip() == "":
        return "❌ Error: Groq API key not provided"
    
    # Validate API key (format check only)
    if len(api_key.strip()) < 20:
        return "❌ API key is too short. Check your Groq API key at https://console.groq.com/keys"
    
    # Limit text to 3000 characters
    text = text[:3000] if len(text) > 3000 else text
    
    # Sentiment-specific prompts
    if summary_type == "positive":
        focus_text = "POSITIVE FEEDBACK ONLY: What do customers appreciate about this airline?"
    elif summary_type == "negative":
        focus_text = "NEGATIVE FEEDBACK ONLY: What are the main complaints?"
    else:
        focus_text = "OVERALL: Combine positive feedback, main complaints, and suggestions"
    
    prompt = f"""You are an expert airline customer experience analyst.

Analyze the following customer reviews and generate a business insight summary.

FOCUS: {focus_text}

CRITICAL RULES:
- Do NOT copy or quote individual reviews
- Do NOT include @mentions, URLs, or hashtags
- Combine insights intelligently into actionable points
- Write ONLY 2-3 sentences
- Be professional and data-driven

Customer Reviews:
{text}

Generate ONLY the summary (2-3 sentences), no additional text."""
    
    # Available models in priority order
    # These are the models actually available on your Groq account
    # If you see "model not found" errors, check: python -c "from groq import Groq; print([m.id for m in Groq(api_key='YOUR_KEY').models.list().data])"
    models_to_try = [
        "llama-3.3-70b-versatile",   # Best: Powerful, latest Llama 3.3
        "llama-3.1-8b-instant",      # Fast: Lightweight but capable
        "qwen/qwen3-32b",            # Alternative: Good mid-sized model
        "openai/gpt-oss-120b",       # Backup: Most powerful
    ]
    
    last_error = None
    
    for model_name in models_to_try:
        try:
            # Initialize Groq client
            client = Groq(api_key=api_key.strip())
            
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.5,
                max_tokens=200,
                top_p=0.95,
                stream=False,
            )
            
            if response and response.choices[0].message.content:
                summary = response.choices[0].message.content.strip()
                print(f"✅ Groq Summary Generated ({model_name}) - Type: {summary_type}")
                return summary
            else:
                print(f"⚠️ Groq returned empty response")
                return _get_fallback_summary(text, summary_type, use_fallback)
        
        except Exception as e:
            error_str = str(e)
            error_lower = error_str.lower()
            last_error = e
            
            print(f"⚠️ Model {model_name}: {error_str[:100]}")
            
            # Model issues (not found, decommissioned, etc.) - try next
            if any(x in error_lower for x in ["model", "not found", "decommissioned", "deprecated", "unavailable"]):
                print(f"   → Model unavailable, trying next...")
                continue
            
            # Rate limit - use fallback
            if any(x in error_lower for x in ["quota", "rate_limit", "limit", "too_many"]):
                print(f"📄 Falling back to extractive summarization...")
                fallback_summary = _get_fallback_summary(text, summary_type, use_fallback)
                return f"{fallback_summary}\n\n💡 *Note: Groq API limit reached. Using extractive summary.*"
            
            # Authentication/API key error - stop trying
            if any(x in error_lower for x in ["invalid", "unauthorized", "authentication", "forbidden", "401", "403"]):
                print(f"❌ API Key Error - Groq rejected the key")
                return f"❌ Groq API Error: Invalid or expired API key\n\n🔗 Check/regenerate at: https://console.groq.com/keys\n\nDebug: {error_str[:150]}"
            
            # Other errors - try next model
            print(f"   → Trying next model...")
            continue
    
    # If all models failed
    print(f"❌ All Groq models failed")
    if use_fallback:
        print(f"📄 Falling back to extractive summarization...")
        return _get_fallback_summary(text, summary_type, True)
    else:
        return f"❌ Groq API Error: {str(last_error)[:150]}\n\nTry a different API key or check Groq status at https://status.groq.com"


def generate_airline_summary_dual_groq(text_positive, text_negative, api_key):
    """
    Generate separate positive and negative summaries using Groq
    
    Args:
        text_positive (str): Positive reviews
        text_negative (str): Negative reviews
        api_key (str): Groq API key
    
    Returns:
        dict: Contains both summaries
    """
    
    positive_summary = "No significant positive feedback"
    negative_summary = "No significant negative feedback"
    
    try:
        # Generate positive summary
        if text_positive and len(text_positive.split()) > 5:
            positive_summary = generate_airline_summary_groq(
                text_positive,
                api_key,
                summary_type="positive"
            )
            # Small delay between API calls
            time.sleep(0.5)
        
        # Generate negative summary
        if text_negative and len(text_negative.split()) > 5:
            negative_summary = generate_airline_summary_groq(
                text_negative,
                api_key,
                summary_type="negative"
            )
        
        return {
            "positive_summary": positive_summary,
            "negative_summary": negative_summary,
            "status": "success"
        }
    
    except Exception as e:
        print(f"❌ Error in dual summarization: {e}")
        return {
            "positive_summary": f"❌ Error: {str(e)[:100]}",
            "negative_summary": f"❌ Error: {str(e)[:100]}",
            "status": "error"
        }


def _get_fallback_summary(text, summary_type="combined", use_extractive=True):
    """
    Generate fallback summary using extractive method
    
    Only called when Groq is unavailable or hits limits
    """
    if not use_extractive:
        return "⚠️ Summary generation unavailable. Please try again later."
    
    try:
        from utils.summarization import improved_extractive_summarization
        
        summary, stats = improved_extractive_summarization(text, num_sentences=2)
        print(f"✅ Extractive Fallback Summary Generated")
        return f"📄 {summary}"
    except Exception as e:
        print(f"⚠️ Fallback failed: {e}")
        return "⚠️ Summary generation temporarily unavailable. Please try again later."


# ==================== BACKWARD COMPATIBILITY ====================

def generate_airline_summaries_groq(df, api_key=None):
    """
    Generate summaries for all airlines in dataset using Groq
    
    Args:
        df (pd.DataFrame): Dataset with airline data
        api_key (str): Groq API key
    
    Returns:
        dict: Summaries for each airline
    """
    if not api_key:
        return {"error": "Groq API key not provided", "status": "failed"}
    
    results = {}
    airlines = df['airline'].unique() if 'airline' in df.columns else []
    
    for airline in airlines:
        try:
            airline_data = df[df['airline'] == airline]
            combined_text = ' '.join(airline_data['text'].astype(str))
            
            summary = generate_airline_summary_groq(combined_text, api_key, "combined")
            results[airline] = {
                "summary": summary,
                "review_count": len(airline_data),
                "status": "success"
            }
            
            # Delay to avoid rate limiting
            time.sleep(0.5)
        except Exception as e:
            results[airline] = {"error": str(e), "status": "failed"}
    
    return results


# ==================== GROQ CHATBOT FUNCTION ====================

def query_dataset_groq(question, dataset_context, api_key):
    """
    Query the airline dataset using Groq API with context
    
    Args:
        question (str): User's question
        dataset_context (str): Background context about the dataset
        api_key (str): Groq API key
    
    Returns:
        str: Answer from Groq based on dataset context
    """
    
    if not api_key or api_key.strip() == "":
        return "❌ Groq API key not provided"
    
    # Validate API key
    is_valid, error_msg = validate_groq_api_key(api_key)
    if not is_valid:
        return error_msg
    
    # Build prompt
    prompt = f"""You are a helpful assistant answering questions about airline customer feedback dataset.

{dataset_context}

User Question: {question}

Based ONLY on the dataset context provided above, answer the user's question. 
If the information is not in the dataset, say "I don't have information about that in the dataset."
Keep answers concise and professional."""
    
    # Try available models
    models_to_try = [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "qwen/qwen3-32b",
        "openai/gpt-oss-120b",
    ]
    
    last_error = None
    
    for model_name in models_to_try:
        try:
            client = Groq(api_key=api_key.strip())
            
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.7,
                max_tokens=500,
                top_p=0.95,
                stream=False,
            )
            
            if response and response.choices[0].message.content:
                answer = response.choices[0].message.content.strip()
                print(f"✅ Groq Response Generated ({model_name})")
                return answer
            else:
                print(f"⚠️ Groq returned empty response")
                continue
        
        except Exception as e:
            error_str = str(e)
            error_lower = error_str.lower()
            last_error = e
            
            print(f"⚠️ Model {model_name}: {error_str[:80]}")
            
            # Model issues - try next
            if any(x in error_lower for x in ["model", "not found", "decommissioned", "deprecated"]):
                print(f"   → Trying next model...")
                continue
            
            # Authentication error - stop
            if any(x in error_lower for x in ["invalid", "unauthorized", "authentication", "forbidden", "401", "403"]):
                print(f"❌ API Key Error")
                return f"❌ Groq API Error: Invalid or expired API key. Check at https://console.groq.com/keys"
            
            # Other errors - try next
            print(f"   → Trying next model...")
            continue
    
    # All models failed
    print(f"❌ All Groq models failed")
    return f"❌ Error: Unable to generate response. {str(last_error)[:100]}"
