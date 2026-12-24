@echo off
rem Double-click to start. The first run installs packages and builds the index.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Installing, this happens only once...
    python -m venv .venv || goto :error
    ".venv\Scripts\python.exe" -m pip install -q -r requirements.txt || goto :error
)
if not exist "data\products_clean.json" (".venv\Scripts\python.exe" -m src.preprocess || goto :error)
if not exist "data\index.json" (".venv\Scripts\python.exe" -m src.indexer || goto :error)
if not exist "data\embeddings.npz" (".venv\Scripts\python.exe" -m src.dense || goto :error)
".venv\Scripts\python.exe" -m streamlit run app.py
goto :eof
:error
echo.
echo Setup failed. Read the message above. Python 3.11 or newer must be installed.
pause
