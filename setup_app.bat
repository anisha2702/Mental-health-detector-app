@echo off
REM Mental Health Sentiment Detector - Windows Setup Script

echo ==========================================
echo Mental Health Sentiment Detector Setup
echo ==========================================
echo.

REM Check Python version
echo Checking Python version...
python --version
if %errorlevel% neq 0 (
    echo ERROR: Python not found!
    echo Please install Python 3.8 or higher from python.org
    pause
    exit /b 1
)
echo.

REM Check if virtual environment exists
if not exist "venv\" (
    echo Creating virtual environment...
    python -m venv venv
    echo Virtual environment created
) else (
    echo Virtual environment already exists
)
echo.

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat
echo Virtual environment activated
echo.

REM Install requirements
echo Installing requirements...
if exist "requirements.txt" (
    pip install -r requirements.txt --quiet
    echo Requirements installed
) else (
    echo WARNING: requirements.txt not found
    echo Creating basic requirements...
    (
        echo streamlit==1.28.0
        echo scikit-learn==1.3.0
        echo pandas==2.0.3
        echo numpy==1.24.3
        echo plotly==5.17.0
        echo imbalanced-learn==0.11.0
        echo nltk==3.8.1
    ) > requirements.txt
    pip install -r requirements.txt --quiet
    echo Requirements installed
)
echo.

REM Check for model files
echo Checking for model files...
set files_missing=0

if not exist "models\baseline_logistic_regression.pkl" (
    echo Missing: models\baseline_logistic_regression.pkl
    set files_missing=1
)

if not exist "models\tfidf_vectorizer.pkl" (
    echo Missing: models\tfidf_vectorizer.pkl
    set files_missing=1
)

if not exist "models\model_metadata.json" (
    echo Missing: models\model_metadata.json
    set files_missing=1
)

if not exist "data\processed\label_mapping.json" (
    echo Missing: data\processed\label_mapping.json
    set files_missing=1
)

if %files_missing%==1 (
    echo.
    echo WARNING: Some model files are missing!
    echo Please run Notebook 03 (baseline_model.ipynb) to train the model first.
    echo.
    set /p continue="Do you want to continue anyway? (y/n): "
    if /i not "%continue%"=="y" (
        echo Setup cancelled.
        pause
        exit /b 1
    )
) else (
    echo All model files found
)
echo.

REM Check if app.py exists
if not exist "app.py" (
    echo ERROR: app.py not found!
    echo Please make sure app.py is in the current directory.
    pause
    exit /b 1
)
echo app.py found
echo.

REM Create .streamlit config directory
if not exist ".streamlit\" (
    echo Creating .streamlit directory...
    mkdir .streamlit
)

REM Create config.toml
echo Creating Streamlit config...
(
    echo [theme]
    echo primaryColor = "#667eea"
    echo backgroundColor = "#FFFFFF"
    echo secondaryBackgroundColor = "#F0F2F6"
    echo textColor = "#262730"
    echo font = "sans serif"
    echo.
    echo [server]
    echo headless = false
    echo port = 8501
    echo enableCORS = false
    echo enableXsrfProtection = true
    echo maxUploadSize = 200
) > .streamlit\config.toml
echo Config created
echo.

REM Create credentials template
(
    echo [general]
    echo email = ""
) > .streamlit\credentials.toml
echo Credentials template created
echo.

echo ==========================================
echo Setup Complete!
echo ==========================================
echo.
echo Starting Streamlit app...
echo.
echo The app will open in your browser at:
echo    http://localhost:8501
echo.
echo To stop the app, press Ctrl+C
echo.
echo ==========================================
echo.

REM Run the app
streamlit run app.py

REM Deactivate on exit
call venv\Scripts\deactivate.bat