@echo off
powershell.exe -NoProfile -File "%~dp0install_edge.ps1" -SkipStartup %*
exit /b %errorlevel%
