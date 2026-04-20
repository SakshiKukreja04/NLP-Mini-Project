"""
Setup script for InsightAI Dashboard
Installs dependencies and downloads required models
"""

import subprocess
import sys
import os


def run_command(cmd, description):
    """Run a shell command with error handling"""
    print(f"\n{'='*60}")
    print(f"📦 {description}")
    print(f"{'='*60}")
    try:
        result = subprocess.run(cmd, shell=True, check=True)
        print(f"✅ {description} - SUCCESS")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} - FAILED")
        print(f"Error: {e}")
        return False


def main():
    """Main setup function"""
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║         InsightAI Dashboard - Setup Script                   ║
    ║   NLP-Based Social Media Marketing Intelligence              ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    # Step 1: Install Python dependencies
    print("\n📋 Step 1: Installing Python Dependencies")
    if not run_command(f"{sys.executable} -m pip install -r requirements.txt", 
                      "Installing packages from requirements.txt"):
        print("⚠️  Some packages may have failed to install. You can continue.")
    
    # Step 2: Download spaCy model
    print("\n📋 Step 2: Downloading spaCy NER Model")
    if not run_command(f"{sys.executable} -m spacy download en_core_web_sm",
                      "Downloading spaCy en_core_web_sm model"):
        print("⚠️  spaCy model download failed. You can download manually:")
        print("    python -m spacy download en_core_web_sm")
    
    # Step 3: Download NLTK data
    print("\n📋 Step 3: Downloading NLTK Data")
    nltk_code = """
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
nltk.download('maxent_ne_chunker')
nltk.download('words')
print('✅ NLTK data downloaded successfully')
"""
    if not run_command(f"{sys.executable} -c \"{nltk_code}\"",
                      "Downloading NLTK data"):
        print("⚠️  NLTK data download failed. This can be done later.")
    
    # Step 4: Verify installation
    print("\n📋 Step 4: Verifying Installation")
    verify_code = """
import streamlit
import pandas
import numpy
import sklearn
import nltk
import spacy
print('✅ All core packages installed successfully!')
"""
    run_command(f"{sys.executable} -c \"{verify_code}\"",
               "Verifying core packages")
    
    # Step 5: Display instructions
    print(f"""
    {'='*60}
    ✅ Setup Complete!
    {'='*60}
    
    🚀 To start the dashboard, run:
       
       streamlit run app.py
    
    📖 For more information, see README.md
    
    📁 Project Structure:
       app.py                 - Main Streamlit application
       config.py              - Configuration and constants
       requirements.txt       - Python dependencies
       utils/                 - Reusable NLP modules
         ├── preprocessing.py - Text cleaning and processing
         ├── sentiment.py     - Sentiment analysis models
         ├── summarization.py - Text summarization
         ├── ner.py           - Named entity recognition
         └── categorization.py - Text categorization
    
    💡 Tips:
       - First run may take time to download models
       - Use CTRL+C to stop the server
       - Open browser to http://localhost:8501
       - Press 'R' to rerun the app
    
    ⚙️  Troubleshooting:
       - Clear cache: Settings → Clear Cache
       - Reinstall packages: pip install --upgrade -r requirements.txt
       - Check Python version: python --version (should be 3.8+)
    
    {'='*60}
    """)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ Setup interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ An error occurred: {e}")
        sys.exit(1)
