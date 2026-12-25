@echo off
setlocal
set "ROOT=%~dp0"
set "PYTHON="
if defined MANGA_SERVER_PYTHON (
  set "PYTHON=%MANGA_SERVER_PYTHON%"
  goto run
)
if exist "%ROOT%.venv\Scripts\python.exe" (
  set "PYTHON=%ROOT%.venv\Scripts\python.exe"
  goto run
)
if exist "%ROOT%venv\Scripts\python.exe" (
  set "PYTHON=%ROOT%venv\Scripts\python.exe"
  goto run
)
if defined USERPROFILE (
  if exist "%USERPROFILE%\opt\venv-ml\Scripts\python.exe" (
    set "PYTHON=%USERPROFILE%\opt\venv-ml\Scripts\python.exe"
    goto run
  )
  if exist "%USERPROFILE%\.venv\Scripts\python.exe" (
    set "PYTHON=%USERPROFILE%\.venv\Scripts\python.exe"
    goto run
  )
  if exist "%USERPROFILE%\venv\Scripts\python.exe" (
    set "PYTHON=%USERPROFILE%\venv\Scripts\python.exe"
    goto run
  )
)
REM fallback to py launcher then python on PATH
where py >nul 2>&1
if %ERRORLEVEL%==0 (
  set "PY_FOUND=1"
) else (
  set "PY_FOUND=0"
)
if "%PY_FOUND%"=="1" (
  py -3 --version >nul 2>&1
  if %ERRORLEVEL%==0 (
    set "PYTHON=py -3"
    goto run_py
  )
)
set "PYTHON=python"
goto run
:run_py
%PYTHON% "%ROOT%manga-server" %*
exit /b %ERRORLEVEL%
:run
"%PYTHON%" "%ROOT%manga-server" %*
exit /b %ERRORLEVEL%
