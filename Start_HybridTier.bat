@echo off
title HybridTier LLM Studio
cd /d "%~dp0"
python app.py
if errorlevel 1 (
    echo.
    echo HybridTier LLM stopped with an error.
    pause
)
