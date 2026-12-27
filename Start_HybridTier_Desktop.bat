@echo off
title HybridTier LLM Studio (Desktop App)
cd /d "%~dp0"
python desktop_app.py
if errorlevel 1 (
    echo.
    echo Desktop app stopped with an error.
    pause
)
