@echo off
rem Lets you type .\bolchaal instead of activating the virtual environment.
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Set up first: uv venv --python 3.12 .venv   then   uv pip install -e ".[train,dev]"
  exit /b 1
)
"%~dp0.venv\Scripts\python.exe" -X utf8 -m bolchaal.cli %*
