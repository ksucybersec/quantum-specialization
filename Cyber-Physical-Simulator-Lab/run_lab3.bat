@echo off
rem Open Lab 3 of the Cyber-Physical Simulator Lab. A thin launcher: run_lab.bat does the work.
rem NOTE: written to mirror run_lab3.sh but not yet tried on a Windows computer.
call "%~dp0run_lab.bat" --lab lab3 %*
exit /b %ERRORLEVEL%
