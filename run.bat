@echo off
REM InsightAI Dashboard Launcher (Windows)
setlocal enabledelayedexpansion

echo.
echo ╔══════════════════════════════════════════════════════╗
echo ║  InsightAI Dashboard Launcher                        ║
echo ║  NLP-Based Social Media Marketing Intelligence       ║
echo ╚══════════════════════════════════════════════════════╝
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python is not installed or not in PATH
    echo Please install Python from https://www.python.org/
    pause
    exit /b 1
)

for /f "tokens=*" %%i in ('python --version') do set PYTHON_VERSION=%%i
echo ✅ Python found: !PYTHON_VERSION!
echo.

REM Upgrade pip first
echo 📦 Upgrading pip...
python -m pip install --upgrade pip >nul 2>&1

REM Install requirements
echo 📦 Installing/updating Python dependencies...
echo    (This may take 2-3 minutes on first run)
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo ❌ Failed to install dependencies
    echo.
    echo Try running manually:
    echo   python -m pip install -r requirements.txt
    pause
    exit /b 1
)

echo ✅ Requirements installed successfully
echo.

REM Download spaCy NER model
echo 🔍 Downloading spaCy NER model...
python -m spacy download en_core_web_sm
if errorlevel 1 (
    echo ⚠️  spaCy model download failed (non-critical)
    echo You can download manually: python -m spacy download en_core_web_sm
)

echo.
echo ✅ Setup complete!
echo.
echo 🚀 Starting InsightAI Dashboard...
echo 📊 Open browser to: http://localhost:8501
echo 💡 Press Ctrl+C to stop the server
echo 📖 First run may take a moment while loading models...
echo.

REM Run Streamlit app
python -m streamlit run app.py

pause
