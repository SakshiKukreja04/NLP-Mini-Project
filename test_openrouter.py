"""
Test OpenRouter API connectivity and model availability
"""

import requests
import json

# API Key from user
API_KEY = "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"
BASE_URL = "https://openrouter.ai/api/v1"

# Models to test
MODELS_TO_TEST = [
    "meta-llama/llama-3-8b-instruct:free",
    "openchat/openchat-3.5-0106:free",
    "nousresearch/nous-capybara-7b:free",
    "meta-llama/llama-2-7b-chat:free"
]

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
    "HTTP-Referer": "nlp-summarizer",
    "X-Title": "NLP Airline Feedback Analyzer"
}

test_prompt = "Summarize this in one sentence: United Airlines flight was cancelled due to weather."

print("="*70)
print("🧪 OpenRouter API Test")
print("="*70)

# Test 1: Check API Key validity
print("\n[TEST 1] Checking API Key validity...")
print(f"API Key: {API_KEY[:20]}...{API_KEY[-10:]}")
print(f"Base URL: {BASE_URL}")

# Test 2: List available models
print("\n[TEST 2] Fetching available models...")
try:
    response = requests.get(f"{BASE_URL}/models", headers=headers, timeout=10)
    if response.status_code == 200:
        models_data = response.json()
        print(f"✅ Successfully fetched model list")
        print(f"   Total models available: {len(models_data.get('data', []))}")
        
        # Check for free models
        free_models = [m for m in models_data.get('data', []) if ':free' in m.get('id', '')]
        print(f"   Free models available: {len(free_models)}")
        
        # Check for our specific models
        our_models = ["llama-3-8b-instruct:free", "openchat-3.5-0106:free", "nous-capybara-7b:free"]
        for our_model in our_models:
            found = any(our_model in m.get('id', '') for m in models_data.get('data', []))
            status = "✅ FOUND" if found else "❌ NOT FOUND"
            print(f"   - {our_model}: {status}")
    else:
        print(f"❌ Failed to fetch models: HTTP {response.status_code}")
        print(f"   Response: {response.text[:200]}")
except Exception as e:
    print(f"❌ Error fetching models: {e}")

# Test 3: Test each model
print("\n[TEST 3] Testing individual models...")
print("-"*70)

for model in MODELS_TO_TEST:
    print(f"\n🔹 Testing: {model}")
    
    try:
        data = {
            "model": model,
            "messages": [{"role": "user", "content": test_prompt}],
            "temperature": 0.6,
            "max_tokens": 100
        }
        
        response = requests.post(
            f"{BASE_URL}/chat/completions",
            headers=headers,
            json=data,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            summary = result['choices'][0]['message']['content'].strip()
            print(f"   ✅ SUCCESS")
            print(f"   Response: {summary[:100]}...")
        
        elif response.status_code == 402:
            print(f"   ❌ PAYMENT REQUIRED (402)")
            print(f"   Reason: Insufficient credits")
            print(f"   Fix: Add payment method at https://openrouter.ai/account/billing/limits")
        
        elif response.status_code == 404:
            print(f"   ❌ MODEL NOT FOUND (404)")
            try:
                error_info = response.json()
                print(f"   Message: {error_info.get('error', {}).get('message', 'Unknown error')}")
            except:
                pass
        
        elif response.status_code == 429:
            print(f"   ❌ RATE LIMIT (429)")
            print(f"   Reason: Too many requests")
        
        elif response.status_code in [401, 403]:
            print(f"   ❌ AUTHENTICATION ERROR ({response.status_code})")
            print(f"   Reason: Invalid or expired API key")
        
        else:
            print(f"   ❌ ERROR: HTTP {response.status_code}")
            error_text = response.text[:200]
            print(f"   Response: {error_text}")
    
    except requests.exceptions.Timeout:
        print(f"   ❌ TIMEOUT: Request took too long (30s)")
    
    except Exception as e:
        print(f"   ❌ EXCEPTION: {e}")

print("\n" + "="*70)
print("Test Summary:")
print("="*70)
print("""
✅ If any model shows "SUCCESS", your API key works!
❌ If all show errors, check:
   1. API key is correct
   2. Payment method is added to OpenRouter account
   3. Account has sufficient credits
   4. Models are available in your region
""")
