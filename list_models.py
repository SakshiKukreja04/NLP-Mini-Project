"""List available Google AI models"""

import google.generativeai as genai

api_key = "AIzaSyD9JnJ9kyKZIu6ls_kYyi_B66kBSPsjfS4"
genai.configure(api_key=api_key)

print("Available models for generateContent:\n")
for model in genai.list_models():
    if "generateContent" in model.supported_generation_methods:
        print(f"✅ {model.name}")
        print(f"   Display: {model.display_name}")
        print()
