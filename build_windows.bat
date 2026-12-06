@echo off
cd /d "%~dp0"
if not exist .venv (
  py -3 -m venv .venv
)
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "import xgboost, pathlib; p=pathlib.Path(xgboost.__file__).parent/'lib'; print('XGBoost native files:', list(p.glob('*'))); assert list(p.glob('*.dll')), 'XGBoost DLL missing'"
pyinstaller --noconfirm --clean --windowed --onedir --name PhishGuard --paths . --collect-all phishguard --collect-all xgboost --hidden-import phishguard.model url.py
if errorlevel 1 (
  echo Build failed.
  pause
  exit /b 1
)
echo.
echo Build complete. EXE: dist\PhishGuard\PhishGuard.exe
pause
