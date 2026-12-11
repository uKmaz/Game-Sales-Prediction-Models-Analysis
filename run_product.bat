@echo off
REM Starts the web app and opens the product page in the browser.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo .venv not found. Create it first:
  echo   py -3.12 -m venv .venv
  echo   .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
  echo   .venv\Scripts\python -m pip install -r requirements.txt
  pause
  exit /b 1
)
if not exist "models\metrics.json" (
  echo Models not found. Run the notebook first ^(section 12 saves the models^).
  pause
  exit /b 1
)
".venv\Scripts\python.exe" web\app.py --open --product
pause
