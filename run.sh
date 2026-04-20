#!/bin/bash

# InsightAI Dashboard Launcher (Linux/Mac)

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║  InsightAI Dashboard Launcher                        ║"
echo "║  NLP-Based Social Media Marketing Intelligence       ║"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 is not installed"
    echo "Please install Python from https://www.python.org/"
    exit 1
fi

PYTHON_VERSION=$(python3 --version 2>&1)
echo "✅ Python found: $PYTHON_VERSION"
echo ""

# Upgrade pip
echo "📦 Upgrading pip..."
python3 -m pip install --upgrade pip > /dev/null 2>&1

# Install requirements
echo "📦 Installing/updating Python dependencies..."
echo "   (This may take 2-3 minutes on first run)"
pip3 install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "❌ Failed to install dependencies"
    echo ""
    echo "Try running manually:"
    echo "  pip3 install -r requirements.txt"
    exit 1
fi

echo "✅ Requirements installed successfully"
echo ""

# Download spaCy model
echo "🔍 Downloading spaCy NER model..."
python3 -m spacy download en_core_web_sm
if [ $? -ne 0 ]; then
    echo "⚠️  spaCy model download failed (non-critical)"
    echo "You can download manually: python3 -m spacy download en_core_web_sm"
fi

echo ""
echo "✅ Setup complete!"
echo ""
echo "🚀 Starting InsightAI Dashboard..."
echo "📊 Open browser to: http://localhost:8501"
echo "💡 Press Ctrl+C to stop the server"
echo "📖 First run may take a moment while loading models..."
echo ""

# Run Streamlit app
python3 -m streamlit run app.py
