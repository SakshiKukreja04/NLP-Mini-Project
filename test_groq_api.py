#!/usr/bin/env python3
"""
Test Groq API Integration
Quick diagnostic tool to verify your Groq API key works
"""

from utils.summarization_groq import generate_airline_summary_groq

def test_groq():
    print("=" * 70)
    print("🧪 Testing Groq API Integration")
    print("=" * 70)
    
    # Sample airline reviews
    sample_positive = """
    The flight was excellent, staff was very friendly and helpful. 
    Service was quick and efficient. The plane was clean and comfortable.
    Arrived on time. Great experience overall!
    """
    
    sample_negative = """
    Flight was delayed for 3 hours with no explanation given.
    Crew was rude and dismissive of complaints.
    Lost my baggage and couldn't find it for days.
    Terrible customer service experience.
    """
    
    api_key = input("\n🔑 Enter your Groq API Key: ").strip()
    
    if not api_key:
        print("❌ No API key provided")
        return
    
    print("\n[TEST 1] Testing positive feedback summary...")
    result = generate_airline_summary_groq(
        sample_positive,
        api_key,
        summary_type="positive"
    )
    print(f"Result: {result[:100]}...")
    
    print("\n[TEST 2] Testing negative feedback summary...")
    result = generate_airline_summary_groq(
        sample_negative,
        api_key,
        summary_type="negative"
    )
    print(f"Result: {result[:100]}...")
    
    print("\n✅ Groq API is working!")
    print("\nYou can now use Groq in the Streamlit app:")
    print("1. Go to Text Summarization section")
    print("2. Select 'Groq' as API Provider")
    print("3. Enter your Groq API key")
    print("4. Start generating summaries!")

if __name__ == "__main__":
    test_groq()
