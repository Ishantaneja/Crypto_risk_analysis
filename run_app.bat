@echo off
cd /d "%~dp0"
echo Starting Crypto Risk & Return Prediction Platform...
.\venv\Scripts\streamlit.exe run app.py
pause
