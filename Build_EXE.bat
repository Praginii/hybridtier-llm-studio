@echo off
setlocal
title Build HybridTier_LLM.exe
cd /d "%~dp0"

python -m PyInstaller --version >nul 2>&1
if errorlevel 1 python -m pip install "PyInstaller>=6"
set EXTRA=
call build_cpu.bat
if not errorlevel 1 set "EXTRA=--add-binary ht_cpu.dll;."
echo Building standalone HybridTier_LLM.exe (--onedir)...
python -m PyInstaller %EXTRA% --noconfirm --windowed --exclude-module torch --exclude-module matplotlib --exclude-module scipy --onedir ^
    --name "HybridTier_LLM" ^
    --add-data "templates;templates" ^
    --add-data "static;static" ^
    desktop_app.py

if errorlevel 1 (
    echo [ERROR] PyInstaller build failed.
    pause
    exit /b 1
)

echo.
echo Copying portable engines folder pointer note...
if not exist "dist\HybridTier_LLM\engines" mkdir "dist\HybridTier_LLM\engines"
if not exist "dist\HybridTier_LLM\models" mkdir "dist\HybridTier_LLM\models"
if not exist "dist\HybridTier_LLM\data" mkdir "dist\HybridTier_LLM\data"
echo [OK] Build complete: dist\HybridTier_LLM\HybridTier_LLM.exe
pause
