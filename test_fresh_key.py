"""Test fresh API key - see actual error"""
import google.generativeai as genai
import sys

api_key = input("Paste your fresh API key here: ").strip()

print(f"\n🔍 Testing API key: {api_key[:20]}...")
print()

try:
    print("Step 1: Configuring genai...")
    genai.configure(api_key=api_key)
    print("✅ Config successful")
    
    print("\nStep 2: Listing available models...")
    models = genai.list_models()
    flash_models = [m for m in models if 'flash' in m.name.lower()]
    pro_models = [m for m in models if 'pro' in m.name.lower()]
    
    print(f"Found {len(flash_models)} flash models:")
    for m in flash_models[:5]:
        print(f"  - {m.name}")
    
    if pro_models:
        print(f"\nFound {len(pro_models)} pro models:")
        for m in pro_models[:3]:
            print(f"  - {m.name}")
    
    print("\nStep 3: Testing with gemini-2.5-flash...")
    model = genai.GenerativeModel('models/gemini-2.5-flash')
    print("✅ Model created")
    
    print("\nStep 4: Generating content...")
    response = model.generate_content("Say hello in one word")
    print(f"✅ Response: {response.text}")
    
except Exception as e:
    print(f"\n❌ ERROR: {type(e).__name__}")
    print(f"📝 Message: {str(e)}")
    if hasattr(e, 'details'):
        print(f"📋 Details: {e.details}")
