@echo off
setlocal enabledelayedexpansion

REM ===========================================================================
REM build_wheelhouse.bat -- DEV MACHINE (has internet), Task 0.12.
REM
REM Downloads every Python package in requirements.txt as installer files
REM (wheels / sdists) into wheelhouse\, so the OFFLINE production machine can
REM `pip install --no-index --find-links=.\wheelhouse` with no network
REM (01_PROJECT_DESIGN.md "How to Install and Run" -> "On the dev machine").
REM
REM Windows-first, no Docker, no Node. Authored in the Claude Code on web
REM sandbox (Linux) but NEVER executed there -- real run is Phase 8 on a
REM Windows dev box (dev_phases/01_SANDBOX_WORKFLOW.md; ledger row DV-028).
REM
REM CRITICAL: the wheelhouse is platform + Python-version + ABI specific.
REM Build it on a machine whose OS (Windows x64), Python minor version
REM (3.11 or 3.12), and -- for the CUDA torch wheels added in later phases --
REM CUDA build MATCH the production machine, or the offline install will hit
REM "no matching distribution". Use the SAME Python you will install on prod.
REM ===========================================================================

REM Run from the repo root regardless of where the .bat is launched from.
cd /d "%~dp0.."

set "REQ=requirements.txt"
set "WHEELHOUSE=wheelhouse"

if not exist "%REQ%" (
    echo [build_wheelhouse] ERROR: %REQ% not found in %CD%.
    exit /b 1
)

REM Prefer the Python launcher pinned to a supported minor version; fall back
REM to whatever `py`/`python` resolves. Keep dev == prod (see note above).
set "PY=py"
where py >nul 2>&1
if errorlevel 1 (
    set "PY=python"
    where python >nul 2>&1
    if errorlevel 1 (
        echo [build_wheelhouse] ERROR: neither 'py' nor 'python' is on PATH.
        echo [build_wheelhouse] Install Python 3.11/3.12 x64 first ^(python.org^).
        exit /b 1
    )
)

echo [build_wheelhouse] Using Python launcher: %PY%
%PY% --version

if not exist "%WHEELHOUSE%" mkdir "%WHEELHOUSE%"

echo.
echo [build_wheelhouse] Upgrading pip/wheel in the dev environment ...
%PY% -m pip install --upgrade pip wheel
if errorlevel 1 (
    echo [build_wheelhouse] ERROR: could not upgrade pip/wheel.
    exit /b 1
)

echo.
echo [build_wheelhouse] Downloading packages from %REQ% into %WHEELHOUSE%\ ...
echo [build_wheelhouse]   (this pulls every dependency transitively; large)
%PY% -m pip download -r "%REQ%" -d "%WHEELHOUSE%"
if errorlevel 1 (
    echo.
    echo [build_wheelhouse] ERROR: pip download failed.
    echo [build_wheelhouse]   - Check your internet connection.
    echo [build_wheelhouse]   - For the CUDA torch build ^(later phases^), add the
    echo [build_wheelhouse]     right index, e.g.:
    echo [build_wheelhouse]       %PY% -m pip download -r %REQ% -d %WHEELHOUSE%
    echo [build_wheelhouse]         --extra-index-url https://download.pytorch.org/whl/cu124
    exit /b 1
)

echo.
echo [build_wheelhouse] Done. Wheelhouse contents:
dir /b "%WHEELHOUSE%" 2>nul | find /c /v "" > "%TEMP%\_wh_count.txt"
set /p WHCOUNT=<"%TEMP%\_wh_count.txt"
del "%TEMP%\_wh_count.txt" >nul 2>&1
echo [build_wheelhouse]   %WHCOUNT% file(s) in %WHEELHOUSE%\

echo.
echo [build_wheelhouse] Next steps:
echo [build_wheelhouse]   1. python scripts\download_all.py --phase 1   ^(fetch models^)
echo [build_wheelhouse]   2. assemble + encrypt the bundle ^(docs\INSTALL_OFFLINE.md^)
echo [build_wheelhouse]   3. on the production machine: scripts\install_offline.bat

endlocal
