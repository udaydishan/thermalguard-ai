@echo off
rem Double-click to start ThermalGuard AI. Close this window to stop it.
cd /d "%~dp0thermalguard"
.venv\Scripts\python.exe -c "import fastapi, tensorflow" >nul 2>nul
if not errorlevel 1 goto run
set "PY="
for %%V in (3.10 3.12 3.11) do (
  py -%%V -c "exit()" >nul 2>nul
  if not errorlevel 1 set "PY=py -%%V"
)
if not defined PY (
  echo Python 3.11 is needed. Install the 64-bit version from python.org, then open this file again.
  pause
  exit /b 1
)
echo First start: installing the Python packages, about 2 GB. This can take a while.
%PY% -m venv --clear .venv
if errorlevel 1 goto failed
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto failed
:run
echo Starting. The page opens by itself when the app is ready.
start "" /b powershell -NoProfile -Command "for($i=0;$i -lt 600;$i++){try{$null=Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/api/health;Start-Process http://localhost:8000;break}catch{Start-Sleep 1}}"
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
exit /b
:failed
echo The installation failed. Check the internet connection and the messages above.
pause
