@echo off
echo Starting Deep Learning Pipeline...

:: Start Backend in new window and wait 2 seconds
start "FastAPI Backend" cmd /k "cd /d "%~dp0" && .\venv\Scripts\activate && python -m uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000"

timeout /t 2 /nobreak >nul

:: Start Frontend in another new window
start "React Frontend" cmd /k "cd /d "%~dp0\frontend" && npm run dev"

echo Pipeline started successfully!
pause
