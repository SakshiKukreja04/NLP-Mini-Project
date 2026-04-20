"""OpenRouter API Integration for Prompt Engineering"""

import requests
import os
from typing import Optional

"""OpenRouter API Integration for Prompt Engineering"""

import requests
import os
from typing import Optional

"""OpenRouter API Integration for Prompt Engineering"""

import requests
import os
from typing import Optional

# Verified working free OpenRouter models
AVAILABLE_MODELS = {
    "Mistral 7B (Recommended)": "mistralai/mistral-7b-instruct:free",
    "Llama 2 7B": "meta-llama/llama-2-7b-chat:free",
    "Google Gemma 7B": "google/gemma-7b-it:free",
}

# Fallback models if primary fails
FALLBACK_MODELS = [
    "mistralai/mistral-7b-instruct:free",
    "meta-llama/llama-2-7b-chat:free",
    "google/gemma-7b-it:free",
]

class OpenRouterClient:
    """Client for OpenRouter API (LLM inference)"""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize OpenRouter client
        
        Args:
            api_key: OpenRouter API key. If None, reads from OPENROUTER_API_KEY env var
        """
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.base_url = "https://openrouter.ai/api/v1"
        
        if not self.api_key:
            raise ValueError(
                "OpenRouter API key not provided. "
                "Set OPENROUTER_API_KEY environment variable or pass api_key parameter."
            )
    
    def generate_response(
        self,
        prompt: str,
        model: str = "mistralai/mistral-7b-instruct:free",
        max_tokens: int = 500,
        temperature: float = 0.7,
        use_fallback: bool = True
    ) -> str:
        """
        Generate response using OpenRouter API with fallback support
        
        Args:
            prompt: The prompt to send to the model
            model: Model identifier from OpenRouter (default: Mistral 7B)
            max_tokens: Maximum tokens in response
            temperature: Creativity level (0-2, higher = more creative)
            use_fallback: Try fallback models if primary fails
        
        Returns:
            Generated text response
        
        Raises:
            ValueError: If all models fail
        """
        models_to_try = [model]
        
        if use_fallback:
            # Add fallback models from list
            models_to_try.extend([m for m in FALLBACK_MODELS if m != model])
        
        last_error = None
        
        for current_model in models_to_try:
            try:
                return self._call_openrouter(prompt, current_model, max_tokens, temperature)
            except Exception as e:
                last_error = e
                # Try next model
                continue
        
        # All models failed
        raise ValueError(f"All models failed. Last error: {last_error}")
    
    def _call_openrouter(self, prompt: str, model: str, max_tokens: int, temperature: float) -> str:
        """Internal method to call OpenRouter API"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8501",  # Required by OpenRouter
            "X-Title": "NLP Mini Project"
        }
        
        data = {
            "model": model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=data,
                timeout=60
            )
            response.raise_for_status()
            
            result = response.json()
            if "choices" in result and len(result["choices"]) > 0:
                return result["choices"][0]["message"]["content"]
            else:
                raise ValueError("Unexpected response format from OpenRouter")
                
        except requests.exceptions.Timeout:
            raise TimeoutError("OpenRouter API request timed out. Try again.")
        except requests.exceptions.ConnectionError:
            raise ConnectionError("Failed to connect to OpenRouter. Check your internet connection.")
        except requests.exceptions.HTTPError as e:
            error_msg = e.response.text if hasattr(e, 'response') else str(e)
            if "404" in error_msg or "No endpoints found" in error_msg:
                raise ValueError(f"Model not found/unavailable: {error_msg}")
            elif "401" in error_msg or "Unauthorized" in error_msg or "invalid" in error_msg.lower():
                raise ValueError(f"Invalid API key or unauthorized: {error_msg}")
            elif "429" in error_msg or "rate limit" in error_msg.lower():
                raise ValueError(f"Rate limited or quota exceeded: {error_msg}")
            else:
                raise ValueError(f"OpenRouter API error: {error_msg}")
    
    def get_zero_shot_response(self, text: str, model: str = "mistralai/mistral-7b-instruct:free") -> str:
        """Zero-shot classification/analysis"""
        prompt = f"Classify the sentiment of this text as positive, negative, or neutral. Return only the sentiment.\n\nText: '{text}'\n\nSentiment:"
        return self.generate_response(prompt, model=model, max_tokens=50).strip()
    
    def get_few_shot_response(self, text: str, model: str = "mistralai/mistral-7b-instruct:free") -> str:
        """Few-shot learning with examples"""
        prompt = f"""Classify sentiment as positive, negative, or neutral.

Examples:
1. "Love this airline!" → positive
2. "Worst service ever" → negative
3. "Flight was ok" → neutral

Now classify: '{text}'

Output:"""
        return self.generate_response(prompt, model=model, max_tokens=100).strip()
    
    def get_chain_of_thought_response(self, text: str, model: str = "mistralai/mistral-7b-instruct:free") -> str:
        """Chain-of-thought reasoning"""
        prompt = f"""Analyze the sentiment of this text step by step:

Text: '{text}'

Step 1: Identify key words and phrases
Step 2: Determine sentiment indicators
Step 3: Consider context and nuance
Step 4: Make final classification

Show your reasoning:"""
        return self.generate_response(prompt, model=model, max_tokens=300, temperature=0.7).strip()


def test_openrouter_connection(api_key: str) -> tuple[bool, str]:
    """
    Test OpenRouter API connection with fallback models
    
    Args:
        api_key: OpenRouter API key to test
    
    Returns:
        Tuple of (success: bool, message: str)
    """
    try:
        client = OpenRouterClient(api_key)
        response = client.generate_response(
            "Say 'success' in one word.",
            model="mistralai/mistral-7b-instruct:free",
            max_tokens=10,
            temperature=0.5,
            use_fallback=True  # Try fallback models if Mistral fails
        )
        return True, f"✅ Connection successful!\n\nModel response: '{response}'"
    except Exception as e:
        error_str = str(e)
        if "401" in error_str or "Unauthorized" in error_str or "invalid" in error_str.lower():
            return False, f"❌ Invalid API key.\n\nMake sure your OpenRouter API key is correct.\nGet one at: https://openrouter.ai"
        elif "404" in error_str or "No endpoints" in error_str:
            return False, f"❌ All free models unavailable.\n\nThis might be a temporary issue. Try again in a few moments.\n\nCheck available models: https://openrouter.ai/models"
        elif "credit" in error_str.lower():
            return False, f"❌ Insufficient credits.\n\nVisit https://openrouter.ai/account to check your balance."
        else:
            return False, f"❌ Connection failed: {error_str}\n\nVisit https://openrouter.ai/models to check model availability."
