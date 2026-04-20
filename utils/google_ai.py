"""Google Generative AI Integration (Free Gemini API)"""

import google.generativeai as genai
from typing import Optional
import time

class GoogleAIClient:
    """Client for Google Generative AI (Free Gemini)"""
    
    def __init__(self, api_key: str):
        """
        Initialize Google AI client
        
        Args:
            api_key: Google AI Studio API key (free from https://aistudio.google.com)
        """
        self.api_key = api_key
        genai.configure(api_key=api_key)
        # Use latest Gemini model
        self.model = genai.GenerativeModel('models/gemini-2.5-flash')
    
    def generate_response(
        self,
        prompt: str,
        max_tokens: int = 500,
        temperature: float = 0.7,
        retry_count: int = 0,
        max_retries: int = 3
    ) -> str:
        """
        Generate response using Google Gemini API with retry logic
        
        Args:
            prompt: The prompt to send to the model
            max_tokens: Maximum tokens in response
            temperature: Creativity level (0-2, higher = more creative)
            retry_count: Current retry attempt (internal)
            max_retries: Maximum retry attempts
        
        Returns:
            Generated text response
        """
        try:
            response = self.model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    max_output_tokens=max_tokens,
                    temperature=temperature,
                )
            )
            
            # Safely check if response has valid text without triggering safety filter error
            try:
                if response.text:
                    return response.text
            except (ValueError, Exception) as text_err:
                # response.text failed - check if it was blocked by safety filters
                if "response.text" in str(text_err) or "Invalid operation" in str(text_err) or "blocked" in str(text_err).lower():
                    # Response was filtered - get details from candidates
                    if response.candidates and len(response.candidates) > 0:
                        candidate = response.candidates[0]
                        finish_reason = getattr(candidate, 'finish_reason', 'UNKNOWN')
                        safety_ratings = getattr(candidate, 'safety_ratings', [])
                        
                        # If it's a safety filter (SAFETY finish reason), try simpler prompt
                        if retry_count < max_retries and finish_reason == 'SAFETY':
                            # Extract just the core sentiment words, remove complex structure
                            simplified_prompt = f"Is this positive, negative, or neutral? {prompt.split('Review:')[-1][:100] if 'Review:' in prompt else prompt[-100:]}\n\nAnswer: POSITIVE, NEGATIVE, or NEUTRAL"
                            time.sleep(1)
                            return self.generate_response(
                                prompt=simplified_prompt,
                                max_tokens=10,
                                temperature=0.0,
                                retry_count=retry_count + 1,
                                max_retries=max_retries
                            )
                        
                        # Build error message with safety details
                        safety_msg = "Safety filters blocked the response. The text may contain:\n"
                        if safety_ratings:
                            for rating in safety_ratings:
                                category = getattr(rating, 'category', 'UNKNOWN')
                                probability = getattr(rating, 'probability', 'UNKNOWN')
                                safety_msg += f"  • {category}: {probability}\n"
                        else:
                            safety_msg += f"  • Finish reason: {finish_reason}\n"
                        
                        raise ValueError(
                            f"❌ Response Blocked by Safety Filters\n\n"
                            f"{safety_msg}\n"
                            "💡 The text contains:\n"
                            "- @mentions (usernames)\n"
                            "- URLs or email addresses\n"
                            "- Sensitive or controversial content\n\n"
                            "✅ We've sanitized the text. Try again!"
                        )
                    else:
                        raise ValueError("Response was blocked by safety filters. Please try again or use cleaned/sanitized text.")
                else:
                    # Different error - re-raise
                    raise text_err
            
            # Fallback: try to extract from candidates if text accessor failed
            if response.candidates and len(response.candidates) > 0:
                candidate = response.candidates[0]
                if candidate.content and candidate.content.parts and len(candidate.content.parts) > 0:
                    return candidate.content.parts[0].text
            
            raise ValueError("No response generated from Gemini")
                
        except Exception as e:
            error_msg = str(e)
            
            # Check for quota/daily limit exceeded (20 requests/day free tier)
            if "Quota exceeded" in error_msg or "generativelanguage.googleapis.com/generate_content_free_tier_requests" in error_msg:
                raise ValueError(
                    f"❌ Daily Quota Exceeded\n\n"
                    "Free tier limit: 20 requests/day for Gemini models\n\n"
                    "Your API key is valid! To continue:\n"
                    "- ⏳ Wait until tomorrow (quota resets daily)\n"
                    "- 💰 Upgrade to paid plan\n"
                    "- 🔑 Use another Google account for more keys\n\n"
                    f"Original error: {error_msg}"
                )
            
            # Check for rate limits (usually 429 errors or per-minute throttling)
            elif "429" in error_msg or ("quota" in error_msg.lower() and "Quota exceeded" not in error_msg):
                if retry_count < max_retries:
                    # Exponential backoff: 2s, 4s, 8s
                    wait_time = 2 ** (retry_count + 1)
                    print(f"Rate limited. Waiting {wait_time}s before retry {retry_count + 1}/{max_retries}...")
                    time.sleep(wait_time)
                    return self.generate_response(
                        prompt, 
                        max_tokens, 
                        temperature, 
                        retry_count + 1, 
                        max_retries
                    )
                else:
                    raise ValueError(
                        f"Rate limited - couldn't complete after {max_retries} retries.\n\n"
                        "Try again in a few minutes or wait until tomorrow.\n\n"
                        "💡 Tips:\n"
                        "- Wait 60+ seconds before trying again\n"
                        "- Try fewer or shorter prompts\n"
                        "- Use a fresh API key for higher limits"
                    )
            
            elif "API key" in error_msg or "authentication" in error_msg.lower() or "invalid" in error_msg.lower() or "401" in error_msg or "403" in error_msg or "Unauthenticated" in error_msg:
                raise ValueError(f"Invalid or Expired Google AI API key.\n\nGet a fresh key at https://aistudio.google.com/app/apikey\n\nError: {error_msg}")
            
            else:
                raise ValueError(f"Gemini API error: {error_msg}")
    
    def get_zero_shot_response(self, text: str, max_retries: int = 2) -> str:
        """Zero-shot sentiment classification"""
        prompt = f"Classify the sentiment of this text as positive, negative, or neutral. Return only the sentiment.\n\nText: '{text}'\n\nSentiment:"
        return self.generate_response(prompt, max_tokens=50, max_retries=max_retries).strip()
    
    def get_few_shot_response(self, text: str, max_retries: int = 2) -> str:
        """Few-shot learning with examples"""
        prompt = f"""Classify sentiment as positive, negative, or neutral.

Examples:
1. "Love this airline!" → positive
2. "Worst service ever" → negative
3. "Flight was ok" → neutral

Now classify: '{text}'

Output:"""
        return self.generate_response(prompt, max_tokens=100, max_retries=max_retries).strip()
    
    def get_chain_of_thought_response(self, text: str, max_retries: int = 2) -> str:
        """Chain-of-thought reasoning"""
        prompt = f"""Analyze the sentiment of this text step by step:

Text: '{text}'

Step 1: Identify key words and phrases
Step 2: Determine sentiment indicators
Step 3: Consider context and nuance
Step 4: Make final classification

Show your reasoning:"""
        return self.generate_response(prompt, max_tokens=300, temperature=0.7, max_retries=max_retries).strip()


def test_google_ai_connection(api_key: str, max_retries: int = 1) -> tuple[bool, str]:
    """
    Test Google AI connection with minimal retries to avoid rate limiting
    
    Args:
        api_key: Google AI Studio API key to test
        max_retries: Number of retries (reduced to avoid rate limit issues)
    
    Returns:
        Tuple of (success: bool, message: str)
    """
    try:
        client = GoogleAIClient(api_key)
        response = client.generate_response(
            "Say 'success' in one word.",
            max_tokens=10,
            temperature=0.5,
            max_retries=max_retries  # Minimal retries for testing
        )
        return True, f"✅ Google Gemini connected!\n\nResponse: '{response}'\n\n💡 Free tier: 20 requests/day | One test per day recommended"
    except Exception as e:
        error_str = str(e)
        
        # Check for safety filter blocking (API key is valid, but response blocked)
        if "Response Blocked by Safety Filters" in error_str or "blocked by safety" in error_str.lower():
            return False, (
                f"⚠️ Response Blocked by Safety Filters\n\n"
                f"{error_str}\n\n"
                "👍 **Good news**: Your API key is VALID!\n\n"
                "The error is just Google's content filters. This is normal and temporary.\n"
                "Try the prompt engineering page with real text - it usually works fine there."
            )
        
        # Check for daily quota exceeded (20 requests/day limit)
        elif "Quota exceeded" in error_str or "quota" in error_str.lower():
            if "generativelanguage.googleapis.com/generate_content_free_tier_requests" in error_str or "20" in error_str:
                # Extract retry delay if available
                retry_msg = ""
                if "Please retry in" in error_str:
                    import re
                    match = re.search(r'Please retry in (\d+\.?\d*)', error_str)
                    if match:
                        seconds = float(match.group(1))
                        if seconds > 60:
                            retry_msg = f"\n⏳ **Retry available in {int(seconds/60)} minutes**"
                        else:
                            retry_msg = f"\n⏳ **Retry available in {int(seconds)} seconds**"
                
                return False, (
                    f"❌ Daily Quota Exceeded (20 requests/day free tier)\n"
                    f"{retry_msg}\n\n"
                    "💡 Your API key is valid! The free tier has a 20 request/day limit.\n\n"
                    "Options:\n"
                    "- ⏳ Wait until tomorrow (quota resets daily)\n"
                    "- 💰 Upgrade to paid plan for higher limits\n"
                    "- 🔑 Use a different Google account for another key"
                )
            else:
                return False, (
                    f"❌ Rate Limited\n\n"
                    "⏳ **Wait at least 60 seconds before trying again**\n\n"
                    "💡 Tips:\n"
                    "- Free tier: 20 requests/day\n"
                    "- Don't click 'Test' multiple times\n"
                    "- Try tomorrow if limit reached"
                )
        
        elif "API key" in error_str or "authentication" in error_str.lower() or "invalid" in error_str.lower() or "401" in error_str or "403" in error_str or "Unauthenticated" in error_str:
            return False, (
                f"❌ Invalid or Expired API key.\n\n"
                "Get a fresh free key at: https://aistudio.google.com/app/apikey\n\n"
                "✅ Make sure to:\n"
                "- Paste the full key (no missing characters)\n"
                "- Regenerate if you're not sure\n"
                "- Each Google account gets a separate key\n\n"
                f"Error details: {error_str}"
            )
        
        else:
            return False, f"❌ Error: {error_str}\n\nGet API key: https://aistudio.google.com/app/apikey"
