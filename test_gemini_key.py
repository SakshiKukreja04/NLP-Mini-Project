#!/usr/bin/env python3
"""
🧪 Test Gemini API Key
Quick diagnostic tool to verify your Google Gemini API key works correctly
"""

import sys
import google.generativeai as genai

def test_gemini_api_key(api_key):
    """Test if a Gemini API key is valid and working"""
    
    print("=" * 70)
    print("🧪 Testing Google Gemini API Key")
    print("=" * 70)
    
    # Step 1: Validate format
    print("\n[STEP 1] Checking API key format...")
    if not api_key:
        print("❌ FAIL: API key is empty")
        return False
    
    if len(api_key.strip()) < 20:
        print(f"❌ FAIL: API key too short ({len(api_key)} chars, min 20 required)")
        return False
    
    print(f"✅ PASS: API key format looks valid ({len(api_key)} chars)")
    
    # Step 2: Configure Gemini
    print("\n[STEP 2] Configuring Gemini API...")
    try:
        genai.configure(api_key=api_key.strip())
        print("✅ PASS: Successfully configured Gemini")
    except Exception as e:
        print(f"❌ FAIL: Configuration error: {e}")
        return False
    
    # Step 3: List available models
    print("\n[STEP 3] Listing available models...")
    try:
        models = genai.list_models()
        model_list = [m.name for m in models]
        print(f"✅ PASS: Retrieved {len(model_list)} available models")
        
        # Check if gemini-2.0-flash is available
        if any("gemini-2" in m for m in model_list):
            print("   ✓ Found: gemini-2.0-flash (available)")
        else:
            print("   ⚠️  Warning: gemini-2.0-flash not explicitly listed")
            print(f"   Available models: {', '.join(model_list[:5])}...")
    except Exception as e:
        print(f"⚠️  Could not list models: {e}")
    
    # Step 4: Test API call
    print("\n[STEP 4] Making test API call...")
    try:
        model = genai.GenerativeModel("gemini-2.0-flash")
        response = model.generate_content(
            "Say 'OK' to confirm this API key works.",
            generation_config=genai.types.GenerationConfig(
                temperature=0.1,
                max_output_tokens=10
            )
        )
        
        if response and response.text:
            print(f"✅ PASS: API call successful!")
            print(f"   Response: {response.text.strip()}")
        else:
            print("❌ FAIL: API returned empty response")
            return False
    
    except Exception as e:
        error_str = str(e).lower()
        
        if "api_key" in error_str or "invalid" in error_str or "unauthenticated" in error_str:
            print(f"❌ FAIL: API key validation failed")
            print(f"   Error: {e}")
            return False
        elif "quota" in error_str or "rate" in error_str:
            print(f"⚠️  WARNING: API quota/rate limit hit")
            print(f"   Error: {e}")
            print("   (Your key might be valid, but you've hit usage limits)")
            return False
        else:
            print(f"❌ FAIL: API error")
            print(f"   Error: {e}")
            return False
    
    # Success!
    print("\n" + "=" * 70)
    print("✅ SUCCESS: Your Gemini API key is working correctly!")
    print("=" * 70)
    print("\n🚀 You can now use it in the Streamlit app:")
    print("   1. Run:  streamlit run app.py")
    print("   2. Paste your API key when prompted")
    print("   3. Click any airline to generate summaries")
    print()
    return True


if __name__ == "__main__":
    # Get API key from command line or environment
    api_key = None
    
    if len(sys.argv) > 1:
        # API key provided as argument
        api_key = sys.argv[1]
        print(f"Using API key from command line argument\n")
    else:
        # Try to get from input
        print("Google Gemini API Key Tester")
        print("-" * 70)
        api_key = input("Paste your Google Gemini API key: ").strip()
    
    if not api_key:
        print("❌ No API key provided")
        print("\nUsage:")
        print(f"  python {sys.argv[0]} YOUR_API_KEY")
        print(f"  or run interactively: python {sys.argv[0]}")
        sys.exit(1)
    
    # Test it
    success = test_gemini_api_key(api_key)
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)
