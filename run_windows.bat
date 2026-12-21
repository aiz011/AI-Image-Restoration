@echo off
REM Hybrid AI-Based Image Restoration System - Windows launcher
cd /d %~dp0
if not exist .venv (
    echo Creating virtual environment...
    py -m venv .venv
    .venv\Scripts\python -m pip install --upgrade pip
    .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python download_weights.py
)
.venv\Scripts\python -m streamlit run app.py
pause
