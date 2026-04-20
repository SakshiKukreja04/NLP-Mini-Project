"""
List all available free models on OpenRouter
"""
import requests
import json

API_KEY = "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"
BASE_URL = "https://openrouter.ai/api/v1"

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

print("Fetching available free models...\n")

try:
    response = requests.get(f"{BASE_URL}/models", headers=headers, timeout=10)
    if response.status_code == 200:
        models_data = response.json()
        
        # Filter free models and exclude deprecated ones
        free_models = [m for m in models_data.get('data', []) 
                      if ':free' in m.get('id', '') and not m.get('deprecated', False)]
        
        print(f"✅ FREE MODELS AVAILABLE ({len(free_models)}):\n")
        
        for i, model in enumerate(free_models, 1):
            model_id = model.get('id', 'Unknown')
            name = model.get('name', 'N/A')
            context = model.get('context_length', 'N/A')
            print(f"{i:2d}. {model_id}")
            print(f"    Name: {name}")
            print(f"    Context: {context}")
            print()
        
        # Suggest best options for summarization (smaller/faster models)
        print("\n" + "="*70)
        print("RECOMMENDATIONS FOR SUMMARIZATION:")
        print("="*70)
        print("\nBest options (small, fast, reliable):")
        
        for model in free_models[:5]:
            print(f"  ✓ {model.get('id', 'Unknown')}")

except Exception as e:
    print(f"❌ Error: {e}")
