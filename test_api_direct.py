#!/usr/bin/env python3
"""
Direct test of current API key blocking issue
"""
import google.generativeai as genai
import time

# Your API key from terminal output
api_key = "AIzaSyB7r5w-tbEdwUMbLnHibhVeFKzR-QiUWMw"

print("=" * 70)
print("🔍 Testing API Key for Blocking Issues")
print("=" * 70)

# Test 1: Basic config
print("\n[TEST 1] Configuring with API key...")
try:
    genai.configure(api_key=api_key.strip())
    print("✅ Configuration successful")
except Exception as e:
    print(f"❌ Config failed: {e}")
    exit(1)

# Test 2: List models
print("\n[TEST 2] Listing available models...")
try:
    models = genai.list_models()
    print(f"✅ Retrieved {len(list(models))} models")
except Exception as e:
    print(f"❌ Failed: {e}")

# Test 3: Simple text generation (very short)
print("\n[TEST 3] Testing text generation (small request)...")
try:
    model = genai.GenerativeModel("gemini-2.0-flash")
    response = model.generate_content(
        "Say 'API works' in 5 words",
        generation_config=genai.types.GenerationConfig(
            temperature=0.5,
            max_output_tokens=50
        )
    )
    if response and response.text:
        print(f"✅ Generation successful: {response.text[:50]}")
    else:
        print("⚠️  Empty response")
except Exception as e:
    error_str = str(e)
    print(f"❌ Generation failed: {error_str[:200]}")
    
    # Parse the error
    if "429" in error_str or "quota" in error_str.lower():
        print("\n⚠️  QUOTA EXCEEDED (429)")
        if "Please retry in" in error_str:
            print("   → There IS still quota blocking")
            print("   → Wait for the reset time shown in error")
        else:
            print("   → Quota exhausted but retry delay unclear")
    elif "invalid" in error_str.lower() or "unauthenticated" in error_str.lower():
        print("\n❌ INVALID API KEY")
        print("   → Get new one at https://makersuite.google.com/app/apikey")
    else:
        print("\n❓ OTHER ERROR - check above details")

print("\n" + "=" * 70)
print("Done!")
print("=" * 70)
