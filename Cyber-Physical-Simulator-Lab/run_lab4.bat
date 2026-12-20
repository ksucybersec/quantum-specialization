@echo off
rem Open Lab 4 of the Cyber-Physical Simulator Lab. A thin launcher: run_lab.bat does the work.
rem NOTE: written to mirror run_lab4.sh but not yet tried on a Windows computer.
call "%~dp0run_lab.bat" --lab lab4 %*
exit /b %ERRORLEVEL%
