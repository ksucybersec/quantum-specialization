@echo off
rem Cyber-Physical Simulator Lab for Windows: set up (first time) and open the lab window.
rem   run_lab.bat          open the lab window on Lab 1 (sets up its Python environment the first time)
rem   run_lab.bat --lab lab3   open the window on one lab (lab1 to lab5 or capstone); run_lab1.bat .. run_lab5.bat and run_capstone.bat do this
rem                           (--data-dir PATH may be added; each option at most once; anything else is refused)
rem   run_lab.bat check    start the engine, run one known experiment, stop it
rem   run_lab.bat stop     stop a lab engine that was left running
rem   run_lab.bat progress            print one student's progress
rem   run_lab.bat students            list the students with a record on this computer
rem Needs Python 3.10 to 3.13 (3.12 recommended) from python.org (tick "Add python.exe to PATH") and Docker Desktop.
rem This file does not check the Python version itself; it uses whatever "py -3" or "python" finds.
rem Modes: run (default), check, stop, progress, students. There is no setup or verify mode here.
rem NOTE: written to mirror run_lab.sh but not yet tried on a Windows computer.
setlocal
set "LAB=%~dp0"
set "ENV_DIR=%LOCALAPPDATA%\CyberPhysicalLab\venv"
set "QUAM_EDU_PACK=%LAB%engine"
set "PYTHONPATH=%LAB%app"
set "PYTHONDONTWRITEBYTECODE=1"

rem CPS_LAB_DATA is the data folder for the window (as QUAM_LAB_DATA) and for the commands (as --data-dir), like run_lab.sh. Set before the mode dispatch so every mode sees it.
set "DATADIR="
if defined CPS_LAB_DATA set "DATADIR=--data-dir "%CPS_LAB_DATA%""

rem The data folder is, in order: --data-dir, CPS_LAB_DATA, QUAM_LAB_DATA, then the platform default (the window decides).
rem Docker is checked by the window itself after sign-in and only for a lab you may open, never before.
rem Choose the Python once: "py -3" if it runs, else "python". Every command below runs once with it, so a command that
rem refuses (an unknown student ID, a failing check) is not run a second time and prints its own error.
set "PY=py -3"
py -3 -c "import sys" >nul 2>&1 || set "PY=python"

if /I "%~1"=="check" goto :check
if /I "%~1"=="stop" goto :stop
if /I "%~1"=="progress" goto :progress
if /I "%~1"=="students" goto :students

set "ARGS=%*"
set "FIRST=%~1"
if not defined FIRST goto :checkopts
set "PFX=%FIRST:~0,2%"
if "%PFX%"=="--" goto :checkopts
goto :unknown

:checkopts
rem Refuse an unknown, repeated or unsupported option before anything is set up. The window checks again.
set "NLAB=0"
set "NDIR=0"
:optloop
if "%~1"=="" goto :optsdone
if /I "%~1"=="--lab" goto :optlab
if /I "%~1"=="--data-dir" goto :optdir
echo Unknown option. Use --lab lab1..lab5 or capstone and optionally --data-dir PATH.
exit /b 2
:optlab
if "%~2"=="" ( echo --lab needs a value ^(lab1 to lab5 or capstone^). & exit /b 2 )
rem Check the value against the whitelist with delayed expansion (never echo the raw value), then continue.
set "LABOK=0"
setlocal EnableDelayedExpansion
set "LABV=%~2"
set "OKV=0"
for %%L in (lab1 lab2 lab3 lab4 lab5 capstone) do if /I "!LABV!"=="%%L" set "OKV=1"
endlocal & set "LABOK=%OKV%"
if not "%LABOK%"=="1" ( echo Unknown lab name. Use lab1 to lab5 or capstone. & exit /b 2 )
set /a NLAB+=1
shift & shift
goto :optloop
:optdir
if "%~2"=="" ( echo --data-dir needs a folder. & exit /b 2 )
set /a NDIR+=1
shift & shift
goto :optloop
:optsdone
if %NLAB% GTR 1 ( echo --lab was given more than once; a launcher opens exactly one lab. & exit /b 2 )
if %NDIR% GTR 1 ( echo --data-dir was given more than once. & exit /b 2 )

rem Open the window. The first time, create the window's Python environment and install Qt into it.
if exist "%ENV_DIR%\Scripts\python.exe" (
  "%ENV_DIR%\Scripts\python.exe" -c "import PySide6" 2>nul && goto :launch
)
echo First run: creating the lab window's Python environment in %ENV_DIR%
if not exist "%ENV_DIR%\Scripts\python.exe" (
  %PY% -m venv "%ENV_DIR%" || goto :nopython
)
"%ENV_DIR%\Scripts\python.exe" -m pip install --quiet --upgrade pip
"%ENV_DIR%\Scripts\python.exe" -m pip install --quiet -r "%LAB%app\requirements.txt" || goto :pipfail

:launch
echo Opening the lab window. After you sign in it checks Docker; the first start imports the engine image (about a minute).
"%ENV_DIR%\Scripts\python.exe" -m cps_window %ARGS%
goto :eof

:unknown
echo Unknown command. Use run_lab.bat, run_lab.bat --lab lab1..lab5 or capstone, or one of: check, stop, progress, students.
exit /b 2

:check
docker version --format "{{.Server.Version}}" >nul 2>&1 || goto :nodocker
%PY% "%LAB%engine\quam_edu_launcher.py" selftest
goto :eof

:stop
%PY% "%LAB%engine\quam_edu_launcher.py" stop
goto :eof

:progress
set "SID="
set /p SID=Student ID (leave empty for a record from before sign-in existed): 
set "STUDENT="
if defined SID set "STUDENT=--student %SID%"
%PY% -m cps_window.progress status %STUDENT% %DATADIR%
goto :eof

:students
%PY% -m cps_window.progress students %DATADIR%
goto :eof

:nopython
echo Python was not found. Install Python 3.10 to 3.13 (3.12 recommended) from python.org (tick "Add python.exe to PATH") and run this again.
pause
exit /b 1

:pipfail
echo Could not install Qt for Python (PySide6). Check the internet connection and run this again.
pause
exit /b 1

:nodocker
echo Docker Desktop is not running. Open it, wait until it says it is running, then run this again.
pause
exit /b 1
