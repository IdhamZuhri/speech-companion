@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [setup] Creating Python environment...
  python -m venv .venv || goto :fail
  ".venv\Scripts\python" -m pip install -q -r requirements.txt || goto :fail
)

rem Environments made before built-in speech-to-text need its package (one time).
".venv\Scripts\python" -c "import sherpa_onnx" 2>nul || (
  echo [setup] Installing speech-to-text package...
  ".venv\Scripts\python" -m pip install -q -r requirements.txt || goto :fail
)

".venv\Scripts\python" scripts\download_models.py || goto :fail

rem Start Ollama if it isn't already answering.
powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing http://localhost:11434/api/tags -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 (
  echo [setup] Starting Ollama...
  start "" /min ollama serve
  timeout /t 3 /nobreak >nul
)

rem The Mentor's memory search model (one time, ~274 MB). The app still works without it.
ollama list 2>nul | findstr /b /c:"nomic-embed-text" >nul || (
  echo [setup] Downloading the Mentor memory search model ^(~274 MB, one time^)...
  ollama pull nomic-embed-text || echo [setup] Could not download it now; the Mentor will use word search only.
)

rem Load the model into memory now so the first reply is fast.
powershell -NoProfile -Command "try { Invoke-RestMethod -Method Post http://localhost:11434/api/generate -Body '{\"model\":\"qwen3.5:4b\",\"keep_alive\":\"60m\"}' -TimeoutSec 120 | Out-Null } catch {}"

echo.
echo Speech Companion: http://localhost:8765   (Ctrl+C to quit)
start "" http://localhost:8765
".venv\Scripts\python" -m uvicorn server:app --host 127.0.0.1 --port 8765
goto :eof

:fail
echo Setup failed. See the message above.
pause
