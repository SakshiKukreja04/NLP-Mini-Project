"""Debug script to see exact API key error"""
import google.generativeai as genai

api_key = "AIzaSyD9JnJ9kyKZIu6ls_kYyi_B66kBSPsjfS4"

print(f"Testing API key: {api_key[:20]}...")
print()

try:
    print("Step 1: Configuring genai...")
    genai.configure(api_key=api_key)
    print("✅ Config successful")
    
    print("\nStep 2: Creating GenerativeModel...")
    model = genai.GenerativeModel('models/gemini-2.5-flash')
    print("✅ Model created")
    
    print("\nStep 3: Generating content...")
    response = model.generate_content("Say hello")
    print(f"✅ Response: {response.text}")
    
except Exception as e:
    print(f"❌ ERROR: {type(e).__name__}")
    print(f"📝 Message: {str(e)}")
    print(f"🔍 Full error:\n{repr(e)}")
