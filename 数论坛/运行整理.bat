@echo off
chcp 65001 >nul
cd /d "%~dp0"
python shumo_scraper.py
echo.
pause
