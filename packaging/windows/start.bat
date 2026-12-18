@echo off
cd /d "%~dp0"
:loop
swarmtr.exe %*
echo SWARMTR exited. Restarting in 10 seconds (close this window to stop)...
timeout /t 10 >nul
goto loop
