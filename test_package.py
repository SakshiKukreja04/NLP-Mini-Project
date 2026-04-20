"""Test new google-genai package syntax"""
import google.genai as genai

try:
    print("✅ google.genai imported successfully")
    print(f"Available classes: {dir(genai)[:5]}...")
except Exception as e:
    print(f"❌ Import failed: {e}")
