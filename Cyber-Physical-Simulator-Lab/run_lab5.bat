@echo off
rem Open Lab 5 of the Cyber-Physical Simulator Lab. A thin launcher: run_lab.bat does the work.
rem NOTE: written to mirror run_lab5.sh but not yet tried on a Windows computer.
call "%~dp0run_lab.bat" --lab lab5 %*
exit /b %ERRORLEVEL%
