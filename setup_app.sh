#!/bin/bash

# Mental Health Sentiment Detector - Setup Script
# This script sets up and runs the Streamlit app

echo "=========================================="
echo "Mental Health Sentiment Detector Setup"
echo "=========================================="
echo ""

# Check Python version
echo "🔍 Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✅ Python version: $python_version"
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
    echo "✅ Virtual environment created"
else
    echo "✅ Virtual environment already exists"
fi
echo ""

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source venv/bin/activate  # For Linux/Mac
# For Windows, use: venv\Scripts\activate
echo "✅ Virtual environment activated"
echo ""

# Install requirements
echo "📥 Installing requirements..."
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt --quiet
    echo "✅ Requirements installed"
else
    echo "⚠️  requirements.txt not found"
    echo "   Creating basic requirements..."
    cat > requirements.txt << EOF
streamlit==1.28.0
scikit-learn==1.3.0
pandas==2.0.3
numpy==1.24.3
plotly==5.17.0
imbalanced-learn==0.11.0
nltk==3.8.1
EOF
    pip install -r requirements.txt --quiet
    echo "✅ Requirements installed"
fi
echo ""

# Check for model files
echo "🔍 Checking for model files..."
files_missing=0

if [ ! -f "models/baseline_logistic_regression.pkl" ]; then
    echo "❌ Missing: models/baseline_logistic_regression.pkl"
    files_missing=1
fi

if [ ! -f "models/tfidf_vectorizer.pkl" ]; then
    echo "❌ Missing: models/tfidf_vectorizer.pkl"
    files_missing=1
fi

if [ ! -f "models/model_metadata.json" ]; then
    echo "❌ Missing: models/model_metadata.json"
    files_missing=1
fi

if [ ! -f "data/processed/label_mapping.json" ]; then
    echo "❌ Missing: data/processed/label_mapping.json"
    files_missing=1
fi

if [ $files_missing -eq 1 ]; then
    echo ""
    echo "⚠️  Some model files are missing!"
    echo "   Please run Notebook 03 (baseline_model.ipynb) to train the model first."
    echo ""
    read -p "Do you want to continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Setup cancelled."
        exit 1
    fi
else
    echo "✅ All model files found"
fi
echo ""

# Check if app.py exists
if [ ! -f "app.py" ]; then
    echo "❌ app.py not found!"
    echo "   Please make sure app.py is in the current directory."
    exit 1
fi
echo "✅ app.py found"
echo ""

# Create .streamlit config directory if it doesn't exist
if [ ! -d ".streamlit" ]; then
    echo "📁 Creating .streamlit directory..."
    mkdir .streamlit
fi

# Create config.toml
echo "⚙️  Creating Streamlit config..."
cat > .streamlit/config.toml << EOF
[theme]
primaryColor = "#667eea"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
font = "sans serif"

[server]
headless = false
port = 8501
enableCORS = false
enableXsrfProtection = true
maxUploadSize = 200
EOF
echo "✅ Config created"
echo ""

# Create credentials template
cat > .streamlit/credentials.toml << EOF
[general]
email = ""
EOF
echo "✅ Credentials template created"
echo ""

echo "=========================================="
echo "✅ Setup Complete!"
echo "=========================================="
echo ""
echo "🚀 Starting Streamlit app..."
echo ""
echo "📌 The app will open in your browser at:"
echo "   http://localhost:8501"
echo ""
echo "⌨️  To stop the app, press Ctrl+C"
echo ""
echo "=========================================="
echo ""

# Run the app
streamlit run app.py

# Deactivate virtual environment on exit
deactivate