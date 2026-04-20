"""Test script to debug Google AI API key"""

import sys
sys.path.insert(0, '/Users/saksh/Desktop/NLP-miniproject')

from utils.google_ai import GoogleAIClient

# Your API key
api_key = "AIzaSyD9JnJ9kyKZIu6ls_kYyi_B66kBSPsjfS4"

print("Testing Google API key using GoogleAIClient...")
print(f"API Key: {api_key[:20]}...")

try:
    print("\n1. Creating GoogleAIClient...")
    client = GoogleAIClient(api_key)
    print("   ✅ Client created successfully")
    
    print("\n2. Testing zero-shot sentiment analysis...")
    text = "I love this service! It was amazing."
    response = client.get_zero_shot_response(text, max_retries=1)
    print(f"   ✅ Response: {response}")
    
    print("\n3. Testing few-shot analysis...")
    response = client.get_few_shot_response(text, max_retries=1)
    print(f"   ✅ Response: {response}")
    
    print("\n✅ ALL TESTS PASSED - API Key is working!")
    
except Exception as e:
    print(f"\n❌ ERROR: {type(e).__name__}")
    print(f"   Message: {str(e)}")
    
    error_str = str(e).lower()
    
    if "invalid" in error_str or "authentication" in error_str or "auth" in error_str:
        print("\n   💡 Solution: Check your API key.")
        print("      1. Go to: https://aistudio.google.com/app/apikey")
        print("      2. Create a new API key")
        print("      3. Copy it exactly with no extra spaces")
    
    elif "rate" in error_str or "quota" in error_str:
        print("\n   💡 Solution: Rate limit hit.")
        print("      1. Wait 60+ seconds")
        print("      2. Try again")
    
    else:
        print("\n   💡 This might be a content filter issue.")
        print("      Try with a different/simpler text.")
