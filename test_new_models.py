"""
Test the new working models
"""
import requests

API_KEY = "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"
BASE_URL = "https://openrouter.ai/api/v1"

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
    "HTTP-Referer": "nlp-summarizer",
    "X-Title": "NLP Airline Feedback Analyzer"
}

# Test with the new models
test_models = [
    "google/gemma-4-26b-a4b-it:free",
    "meta-llama/llama-3.3-70b-instruct:free",
]

test_text = """
Customer 1: Flight was cancelled without warning. Terrible communication. No update for 3 hours.
Customer 2: Just cancelled my flight. No compensation offered.
Customer 3: Worst experience ever. Cancelled flight and rebook not possible on their website.
"""

prompt = f"""You are a data analyst specializing in airline customer feedback.

Analyze the following customer reviews and generate a professional business summary.

FOCUS: NEGATIVE FEEDBACK ONLY: What are the main complaints and problems customers face?

CRITICAL RULES:
- Do NOT repeat or quote individual reviews
- Do NOT include usernames, mentions, or links
- Combine information into actionable insights
- Write ONLY 2-3 sentences
- Focus on BUSINESS VALUE

Customer Reviews:
{test_text}

Provide ONLY the summary (2-3 sentences), no additional text or formatting."""

print("Testing new models...\n")

for model in test_models:
    print(f"🔹 Testing: {model}")
    try:
        data = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.6,
            "max_tokens": 250
        }
        
        response = requests.post(
            f"{BASE_URL}/chat/completions",
            headers=headers,
            json=data,
            timeout=60
        )
        
        print(f"   HTTP Status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            summary = result['choices'][0]['message']['content'].strip()
            print(f"   ✅ SUCCESS!")
            print(f"   Response: {summary}\n")
        else:
            print(f"   ❌ FAILED")
            try:
                error = response.json()
                print(f"   Error: {error.get('error', {}).get('message', 'Unknown')}\n")
            except:
                print(f"   Response: {response.text[:200]}\n")
    
    except requests.exceptions.Timeout:
        print(f"   ❌ TIMEOUT\n")
    except Exception as e:
        print(f"   ❌ ERROR: {e}\n")

print("="*70)
print("If SUCCESS appears above, the models are working!")
print("="*70)
