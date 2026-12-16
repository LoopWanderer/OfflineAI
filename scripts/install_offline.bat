@echo off
setlocal enabledelayedexpansion

REM ===========================================================================
REM install_offline.bat -- PRODUCTION MACHINE (NO internet), Task 0.12.
REM
REM Creates the local Python virtual environment and installs every package
REM from the pre-built wheelhouse\ WITHOUT touching the network, sets the
REM offline runtime switches, then runs the Python verifier
REM (scripts\verify_offline_install.py) to confirm the app can boot offline
REM (01_PROJECT_DESIGN.md "On the production machine").
REM
REM Windows-first, no Docker, no Node. Authored in the Claude Code on web
REM sandbox (Linux) but NEVER executed there -- real run is Phase 8 on the
REM Windows production machine with the network cable OUT
REM (dev_phases/01_SANDBOX_WORKFLOW.md; ledger rows DV-029, DV-030).
REM
REM Prerequisites already on the machine (see docs\INSTALL_OFFLINE.md):
REM   - Python 3.11/3.12 x64 (SAME minor version the wheelhouse was built with)
REM   - the unpacked bundle: this repo + wheelhouse\ + hf_home\ + models_gguf\
REM ===========================================================================

REM Run from the repo root regardless of where the .bat is launched from.
cd /d "%~dp0.."

set "WHEELHOUSE=wheelhouse"
set "REQ=requirements.txt"
set "VENV=env"

if not exist "%REQ%" (
    echo [install_offline] ERROR: %REQ% not found in %CD%.
    exit /b 1
)
if not exist "%WHEELHOUSE%" (
    echo [install_offline] ERROR: %WHEELHOUSE%\ not found.
    echo [install_offline] Copy the wheelhouse from the dev bundle first
    echo [install_offline] ^(built by scripts\build_wheelhouse.bat^).
    exit /b 1
)

REM Locate a Python interpreter: try candidates in order, first that runs
REM wins. Uses the FOR loop variable (not %PY%) inside the block to sidestep
REM the delayed-expansion gotcha; pin to 3.11/3.12 to match the wheelhouse.
set "PY="
for %%P in ("py -3.12" "py -3.11" "py" "python") do (
    if not defined PY (
        %%~P --version >nul 2>&1 && set "PY=%%~P"
    )
)
if not defined PY (
    echo [install_offline] ERROR: no Python 3.11/3.12 found on PATH.
    echo [install_offline] Install it from the bundled python-*.exe first.
    exit /b 1
)
echo [install_offline] Using Python: %PY%
%PY% --version

REM Create the venv if it isn't there yet.
if not exist "%VENV%\Scripts\activate.bat" (
    echo [install_offline] Creating virtual environment in %VENV%\ ...
    %PY% -m venv "%VENV%"
    if errorlevel 1 (
        echo [install_offline] ERROR: venv creation failed.
        exit /b 1
    )
) else (
    echo [install_offline] Reusing existing venv in %VENV%\.
)

call "%VENV%\Scripts\activate.bat"
if errorlevel 1 (
    echo [install_offline] ERROR: could not activate %VENV%\.
    exit /b 1
)

REM Offline runtime switches -- mirror backend/config.py set_offline_env() and
REM start_offline_ai.bat so nothing reaches the network during this install
REM or the verify step.
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "HF_HOME=%CD%\hf_home"
set "TOKENIZERS_PARALLELISM=false"
REM Usage reports of onnxruntime, ultralytics and albumentations, off (KI-191).
set "ORT_DISABLE_TELEMETRY=1"
set "YOLO_OFFLINE=true"
set "NO_ALBUMENTATIONS_UPDATE=1"
set "ALBUMENTATIONS_NO_TELEMETRY=1"

echo.
echo [install_offline] Installing packages from %WHEELHOUSE%\ (no index, offline) ...
python -m pip install --no-index --find-links=".\%WHEELHOUSE%" -r "%REQ%"
if errorlevel 1 (
    echo.
    echo [install_offline] ERROR: offline pip install failed.
    echo [install_offline]   - The wheelhouse must be complete AND built for THIS
    echo [install_offline]     Python minor version + Windows x64 ^(rebuild on a
    echo [install_offline]     matching dev machine: scripts\build_wheelhouse.bat^).
    echo [install_offline]   - No network is used by design ^(--no-index^).
    exit /b 1
)

echo.
echo [install_offline] Verifying the offline install (imports + app boot) ...
python scripts\verify_offline_install.py
if errorlevel 1 (
    echo.
    echo [install_offline] ERROR: verification FAILED -- see the FAIL lines above.
    exit /b 1
)

echo.
echo [install_offline] SUCCESS. The offline environment is ready.
echo [install_offline] Start the app with:  start_offline_ai.bat
echo [install_offline] ^(Tip: verify model files too with
echo [install_offline]   python scripts\verify_offline_install.py --require-models --phase 1^)

endlocal
