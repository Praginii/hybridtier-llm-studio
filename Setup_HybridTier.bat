@echo off
setlocal
title HybridTier LLM Studio - Setup Wizard
cd /d "%~dp0"

echo ========================================================
echo    HybridTier LLM Studio - One-Click Windows Setup
echo ========================================================
echo.

rem 1. Check Python 3.10+
python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.10 or newer is required.
    echo Download from: https://www.python.org/downloads/
    echo Make sure to tick "Add python.exe to PATH".
    pause
    exit /b 1
)
for /f "delims=" %%V in ('python --version') do echo [OK] %%V detected.

rem 2. Create app folders
if not exist "engines\llama_cpp" mkdir "engines\llama_cpp"
if not exist "engines\colibri" mkdir "engines\colibri"
if not exist "models" mkdir "models"
if not exist "data" mkdir "data"
echo [OK] Verified local folders (engines, models, data).

rem 3. Install Python dependencies (quietly skip already satisfied)
echo.
echo [INFO] Installing / verifying Python packages...
python -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install Python dependencies.
    pause
    exit /b 1
)
echo [OK] Dependencies ready.

rem 4. Verify integrated portable engines
echo.
if exist "engines\llama_cpp\llama-server.exe" (
    echo [OK] Portable llama.cpp ^(Vulkan + CPU AVX2^) is integrated.
) else (
    echo [INFO] Portable llama.cpp not yet downloaded. Open Hub tab to fetch in 1 click ^(~30 MB^).
)
if exist "engines\colibri\qwen36.exe" (
    echo [OK] Portable Colibri MoE engine is integrated.
) else (
    echo [INFO] Portable Colibri not yet downloaded. Open Hub tab to fetch in 1 click ^(~22 MB^).
)

rem 5. Create Desktop shortcut
set "HYBRIDTIER_SETUP_DIR=%~dp0"
set "TARGET=%~dp0Start_HybridTier_Desktop.bat"
if exist "%~dp0dist\HybridTier_LLM\HybridTier_LLM.exe" set "TARGET=%~dp0dist\HybridTier_LLM\HybridTier_LLM.exe"
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "$ws = New-Object -ComObject WScript.Shell; " ^
    "$sc = $ws.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\HybridTier LLM Studio.lnk'); " ^
    "$sc.TargetPath = $env:TARGET; " ^
    "$sc.WorkingDirectory = $env:HYBRIDTIER_SETUP_DIR; " ^
    "$sc.Description = 'HybridTier LLM Studio - Self-Contained Local AI'; " ^
    "$sc.Save()" >nul 2>&1
if not errorlevel 1 (
    echo [OK] Desktop shortcut created: HybridTier LLM Studio
) else (
    echo [WARN] Could not create Desktop shortcut automatically.
)

echo.
echo ========================================================
echo    Setup Complete! Launching HybridTier LLM Studio...
echo ========================================================
echo.
start "" "%TARGET%"
exit /b 0
