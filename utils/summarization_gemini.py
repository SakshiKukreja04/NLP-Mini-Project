"""
Gemini-Powered Summarization Module
High-quality, reliable LLM-based text summarization using Google Gemini API
With intelligent rate limit handling and fallback strategies
"""

import google.generativeai as genai
import time

# ==================== GEMINI CONFIGURATION ====================

# Global state to avoid reconfiguring multiple times
_configured_api_key = None

def _ensure_configured(api_key):
    """Configure Gemini only once per unique API key"""
    global _configured_api_key
    
    api_key_clean = api_key.strip()
    if _configured_api_key != api_key_clean:
        try:
            genai.configure(api_key=api_key_clean)
            _configured_api_key = api_key_clean
            return True
        except Exception as e:
            print(f"⚠️ Configuration error: {e}")
            _configured_api_key = None
            return False
    return True

def configure_gemini(api_key):
    """Configure Gemini API with provided key"""
    try:
        genai.configure(api_key=api_key.strip())
        return True
    except Exception as e:
        print(f"⚠️ Configure error: {e}")
        return False


def validate_gemini_api_key(api_key):
    """
    LIGHTWEIGHT validation - format check only (NO API calls)
    Prevents wasting quota on validation checks
    
    Returns:
        tuple: (is_valid: bool, error_message: str)
    """
    if not api_key or api_key.strip() == "":
        return False, "❌ API key is empty"
    
    api_key = api_key.strip()
    
    # Basic format check only - Gemini keys are typically 39+ chars (AIzaSy...)
    if len(api_key) < 30:
        return False, "❌ API key is too short (likely invalid). Get one at https://makersuite.google.com/app/apikey"
    
    # Format check: should start with AIzaSy or similar
    if not (api_key.startswith("AIzaSy") or api_key.startswith("AIzaA")):
        return False, "❌ API key format doesn't match Gemini keys. Check at https://makersuite.google.com/app/apikey"
    
    # If format looks OK, let actual API call validate it
    # Don't call genai.configure() here - wastes quota!
    return True, None


def generate_airline_summary_gemini(text, api_key, summary_type="combined", use_fallback=True, max_retries=1):
    """
    🎯 Generate professional business summary using Google Gemini
    
    Features:
    - Rate limit detection and handling
    - Automatic fallback to extractive summarization
    - Smart retry with exponential backoff
    
    Args:
        text (str): Combined review text (limited to 3000 chars)
        api_key (str): Google Gemini API key
        summary_type (str): 'positive', 'negative', or 'combined'
        use_fallback (bool): Use extractive fallback on rate limit
        max_retries (int): Number of retries on 429 error
    
    Returns:
        str: Generated summary or error message with fallback indi cator
    """
    
    if not api_key or api_key.strip() == "":
        return "❌ Error: Gemini API key not provided"
    
    # Validate API key first
    is_valid, error_msg = validate_gemini_api_key(api_key)
    if not is_valid:
        return error_msg
    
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
    
    retry_count = 0
    
    while retry_count <= max_retries:
        try:
            # Use cached configuration to avoid rate limiting
            if not _ensure_configured(api_key):
                return "❌ Error: Failed to configure Gemini API"
            
            # Use gemini-2.0-flash (faster) or fallback to gemini-1.5-flash
            try:
                model = genai.GenerativeModel("gemini-2.0-flash")
            except:
                model = genai.GenerativeModel("gemini-1.5-flash")
            
            response = model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.5,
                    max_output_tokens=200
                )
            )
            
            if response and response.text:
                print(f"✅ Gemini Summary Generated - Type: {summary_type}")
                return response.text.strip()
            else:
                print(f"⚠️  Gemini returned empty response")
                return _get_fallback_summary(text, summary_type, use_fallback)
        
        except Exception as e:
            error_str = str(e)
            error_msg_lower = error_str.lower()
            
            # ==================== RATE LIMIT DETECTION ====================
            if "429" in error_str or "quota" in error_msg_lower or "exceeded" in error_msg_lower:
                print(f"⚠️  RATE LIMITED (429): {error_str[:100]}")
                
                # Extract retry delay
                retry_delay = _extract_retry_delay(error_str)
                
                if retry_count < max_retries and retry_delay and retry_delay < 60:
                    print(f"⏳ Retrying in {retry_delay}s... (attempt {retry_count + 1}/{max_retries})")
                    time.sleep(retry_delay + 1)  # Wait slightly longer to be safe
                    retry_count += 1
                    continue  # Retry the request
                
                # If retries exhausted or delay too long, use fallback
                if use_fallback:
                    print(f"📄 Falling back to extractive summarization...")
                    fallback_summary = _get_fallback_summary(text, summary_type, True)
                    if retry_delay:
                        return f"{fallback_summary}\n\n💡 *Note: Gemini quota exceeded. Retry available in ~{retry_delay}s*"
                    else:
                        return f"{fallback_summary}\n\n💡 *Note: Gemini quota exceeded. Please try again in a few minutes.*"
                else:
                    return f"⚠️ Gemini API quota exceeded (rate limited). Please wait and try again in ~{retry_delay if retry_delay else 30}s. Or upgrade: https://ai.google.dev/pricing"
            
            # ==================== API KEY ERRORS ====================
            elif "api_key" in error_msg_lower or "invalid" in error_msg_lower or "unauthenticated" in error_msg_lower:
                print(f"❌ Invalid Gemini API key")
                return "❌ Invalid Gemini API key. Get one at https://makersuite.google.com/app/apikey"
            
            # ==================== RESOURCE EXHAUSTION ====================
            elif "resource_exhausted" in error_msg_lower:
                print(f"⚠️  Gemini resources exhausted: {e}")
                if use_fallback:
                    print(f"📄 Falling back to extractive summarization...")
                    return _get_fallback_summary(text, summary_type, True)
                else:
                    return "⚠️ Service temporarily unavailable (resources exhausted). Please try again soon."
            
            # ==================== OTHER ERRORS ====================
            else:
                print(f"❌ Gemini error: {e}")
                return f"❌ Error: {error_str[:100]}"
    
    # Fallback if loop completes without success
    return "⚠️ Could not generate summary. Please try again."



def _extract_retry_delay(error_str):
    """Extract retry delay from error message if available"""
    try:
        # Look for "Please retry in X.XXs"
        if "Please retry in" in error_str:
            parts = error_str.split("Please retry in")[1].split("s")[0].strip()
            delay = int(float(parts))
            return delay
        # Look for "seconds: X"
        if "seconds:" in error_str:
            parts = error_str.split("seconds:")[1].split("}")[0].strip()
            delay = int(parts)
            return delay
    except:
        pass
    return None


def _get_fallback_summary(text, summary_type="combined", use_extractive=True):
    """
    Generate fallback summary using extractive method
    
    Only called when Gemini is rate-limited or unavailable
    """
    if not use_extractive:
        return "⚠️ Summary generation unavailable. Please try again later."
    
    try:
        from utils.summarization import improved_extractive_summarization
        
        summary, stats = improved_extractive_summarization(text, num_sentences=2)
        print(f"✅ Extractive Fallback Summary Generated")
        return f"📄 {summary}"
    except Exception as e:
        print(f"⚠️  Fallback failed: {e}")
        return "⚠️ Summary generation temporarily unavailable. Please try again later."


def generate_airline_summary_dual_gemini(text_positive, text_negative, api_key):
    """
    Generate separate positive and negative summaries using Gemini
    
    Args:
        text_positive (str): Positive reviews
        text_negative (str): Negative reviews
        api_key (str): Gemini API key
    
    Returns:
        dict: Contains both summaries
    """
    
    positive_summary = "No significant positive feedback"
    negative_summary = "No significant negative feedback"
    
    try:
        # Generate positive summary
        if text_positive and len(text_positive.split()) > 5:
            positive_summary = generate_airline_summary_gemini(
                text_positive,
                api_key,
                summary_type="positive"
            )
            # Small delay between API calls
            time.sleep(1)
        
        # Generate negative summary
        if text_negative and len(text_negative.split()) > 5:
            negative_summary = generate_airline_summary_gemini(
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


# ==================== BACKWARD COMPATIBILITY ====================

def generate_openrouter_summary_by_type(text, summary_type="combined", api_key=None, base_url="https://openrouter.ai/api/v1"):
    """
    ⚠️  DEPRECATED: Use generate_airline_summary_gemini() instead
    
    This function now redirects to Gemini for compatibility
    """
    print("⚠️  OpenRouter deprecated. Using Gemini instead...")
    return generate_airline_summary_gemini(text, api_key, summary_type)


def generate_openrouter_summary(text, api_key=None, base_url="https://openrouter.ai/api/v1"):
    """
    ⚠️  DEPRECATED: Use generate_airline_summary_gemini() instead
    """
    print("⚠️  OpenRouter deprecated. Using Gemini instead...")
    return generate_airline_summary_gemini(text, api_key, "combined")


def generate_airline_summaries(df, api_key=None, use_openrouter=True, base_url="https://openrouter.ai/api/v1"):
    """
    ⚠️  DEPRECATED: This is now handled by the UI with button-based on-demand generation
    
    For batch processing, use the new Streamlit button-based interface
    """
    print("⚠️  Batch processing deprecated. Use button-based on-demand generation in Streamlit UI")
    return {"error": "Use new button-based Streamlit UI for airline summaries"}


def generate_airline_summary_dual_gemini(text_positive, text_negative, api_key):
    """
    Generate separate positive and negative summaries using Gemini
    
    Args:
        text_positive (str): Positive reviews
        text_negative (str): Negative reviews
        api_key (str): Gemini API key
    
    Returns:
        dict: Contains both summaries
    """
    
    positive_summary = "No significant positive feedback"
    negative_summary = "No significant negative feedback"
    
    try:
        # Generate positive summary
        if text_positive and len(text_positive.split()) > 5:
            positive_summary = generate_airline_summary_gemini(
                text_positive,
                api_key,
                summary_type="positive"
            )
            # Small delay between API calls
            time.sleep(1)
        
        # Generate negative summary
        if text_negative and len(text_negative.split()) > 5:
            negative_summary = generate_airline_summary_gemini(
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


# ==================== BACKWARD COMPATIBILITY ====================

def generate_openrouter_summary_by_type(text, summary_type="combined", api_key=None, base_url="https://openrouter.ai/api/v1"):
    """
    ⚠️  DEPRECATED: Use generate_airline_summary_gemini() instead
    
    This function now redirects to Gemini for compatibility
    """
    print("⚠️  OpenRouter deprecated. Using Gemini instead...")
    return generate_airline_summary_gemini(text, api_key, summary_type)


def generate_openrouter_summary(text, api_key=None, base_url="https://openrouter.ai/api/v1"):
    """
    ⚠️  DEPRECATED: Use generate_airline_summary_gemini() instead
    """
    print("⚠️  OpenRouter deprecated. Using Gemini instead...")
    return generate_airline_summary_gemini(text, api_key, "combined")


def generate_airline_summaries(df, api_key=None, use_openrouter=True, base_url="https://openrouter.ai/api/v1"):
    """
    ⚠️  DEPRECATED: This is now handled by the UI with button-based on-demand generation
    
    For batch processing, use the new Streamlit button-based interface
    """
    print("⚠️  Batch processing deprecated. Use button-based on-demand generation in Streamlit UI")
    return {"error": "Use new button-based Streamlit UI for airline summaries"}
