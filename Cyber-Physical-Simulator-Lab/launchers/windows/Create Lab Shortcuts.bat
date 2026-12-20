@echo off
rem Create Desktop shortcuts for Lab 1 to Lab 5 and the Capstone (with their icons).
rem NOTE: untested on Windows. Written to be run by double-click from the lab folder.
setlocal
set "HERE=%~dp0"
rem Find the distribution folder (holds run_lab.bat): this folder, or two levels up.
set "ROOT=%HERE%"
if not exist "%ROOT%run_lab.bat" set "ROOT=%HERE%..\..\"
if not exist "%ROOT%run_lab.bat" (
  echo Could not find run_lab.bat. Keep this file inside the lab folder.
  pause
  exit /b 1
)
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
if not "%ROOT:~-1%"=="\" set "ROOT=%ROOT%\"
rem Icons live in product\icons\ico (next to the launchers folder, or in the folder itself).
set "ICONS=%ROOT%icons\ico\"
if not exist "%ICONS%" set "ICONS=%HERE%..\..\icons\ico\"
for %%I in ("%ICONS%") do set "ICONS=%%~fI"
if not "%ICONS:~-1%"=="\" set "ICONS=%ICONS%\"

set "LAB_ROOT=%ROOT%"
set "LAB_ICONS=%ICONS%"
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ws = New-Object -ComObject WScript.Shell;" ^
  "$desk = [Environment]::GetFolderPath('Desktop');" ^
  "$labs = @(@('Lab 1 - Energy','run_lab1.bat','lab1-energy.ico'), @('Lab 2 - Communications','run_lab2.bat','lab2-communications.ico'), @('Lab 3 - Quantum Keys','run_lab3.bat','lab3-quantum-keys.ico'), @('Lab 4 - Attack and Defense','run_lab4.bat','lab4-attack-defense.ico'), @('Lab 5 - Energy and Cyber','run_lab5.bat','lab5-energy-cyber.ico'), @('Capstone','run_capstone.bat','capstone.ico'));" ^
  "foreach ($l in $labs) {" ^
  "  $s = $ws.CreateShortcut((Join-Path $desk ($l[0] + '.lnk')));" ^
  "  $s.TargetPath = Join-Path $env:LAB_ROOT $l[1];" ^
  "  $s.WorkingDirectory = $env:LAB_ROOT;" ^
  "  $ico = Join-Path $env:LAB_ICONS $l[2];" ^
  "  if (Test-Path $ico) { $s.IconLocation = $ico };" ^
  "  $s.Save(); Write-Host ('Created: ' + $l[0]) }"
if errorlevel 1 (echo Something went wrong creating the shortcuts.) else (echo Done. Look on your Desktop.)
pause
endlocal
