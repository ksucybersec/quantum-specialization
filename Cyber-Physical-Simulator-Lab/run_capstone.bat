@echo off
rem Open the Capstone of the Cyber-Physical Simulator Lab. A thin launcher: run_lab.bat does the work.
rem NOTE: written to mirror run_capstone.sh but not yet tried on a Windows computer.
call "%~dp0run_lab.bat" --lab capstone %*
exit /b %ERRORLEVEL%
