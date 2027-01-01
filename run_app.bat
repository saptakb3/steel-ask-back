@echo off
cd /d "%~dp0"
if not exist .venv (
  python -m venv .venv || goto fail
  .venv\Scripts\python -m pip install -r requirements.txt || goto fail
)
.venv\Scripts\python -m streamlit run app.py
goto end
:fail
echo Setup failed. Install Python 3.10 or later from python.org, then delete the .venv folder and try again.
:end
pause
