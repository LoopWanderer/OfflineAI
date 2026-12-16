@echo off
setlocal

REM start_offline_ai.bat -- one-click launcher for OFFLINE AI.
REM
REM Activates the local virtual environment, sets the offline runtime
REM environment variables (mirroring backend/config.py's set_offline_env()
REM so the app never reaches the network), starts uvicorn serving
REM backend.main:app on port 8000, and opens the dashboard in the default
REM browser.
REM
REM Authored in Task 0.2 (dev_phases/PHASE_0_FOUNDATION.md). Windows-only;
REM never executed in the Claude Code on web sandbox -- see
REM dev_phases/01_SANDBOX_WORKFLOW.md ("author but do not execute .bat
REM artifacts"). Real verification happens in Phase 8 (hardware bring-up)
REM on the production machine.

cd /d "%~dp0"

if not exist "env\Scripts\activate.bat" (
    echo [start_offline_ai] Virtual environment not found at env\.
    echo [start_offline_ai] Run scripts\install_offline.bat first (see docs\INSTALL_OFFLINE.md).
    exit /b 1
)

call "env\Scripts\activate.bat"
if errorlevel 1 (
    echo [start_offline_ai] Failed to activate env\. Aborting.
    exit /b 1
)

REM Offline switches -- must match backend/config.py set_offline_env().
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "HF_HOME=%~dp0hf_home"
set "TOKENIZERS_PARALLELISM=false"
REM Usage reports of onnxruntime, ultralytics and albumentations, off (KI-191).
set "ORT_DISABLE_TELEMETRY=1"
set "YOLO_OFFLINE=true"
set "NO_ALBUMENTATIONS_UPDATE=1"
set "ALBUMENTATIONS_NO_TELEMETRY=1"
REM XTTS-v2's licence (CPML, non-commercial), accepted by the owner on 2026-12-15 (KI-098).
set "COQUI_TOS_AGREED=1"

set "OFFLINE_AI_HOST=127.0.0.1"
set "OFFLINE_AI_PORT=8000"

echo [start_offline_ai] Starting backend on http://%OFFLINE_AI_HOST%:%OFFLINE_AI_PORT% ...

REM Give uvicorn a few seconds to come up, then open the dashboard in the
REM default browser without blocking the server in this window.
start "" /min cmd /c "timeout /t 3 >nul && start "" "http://%OFFLINE_AI_HOST%:%OFFLINE_AI_PORT%/""

uvicorn backend.main:app --host %OFFLINE_AI_HOST% --port %OFFLINE_AI_PORT%

endlocal
