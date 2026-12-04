@echo off
rem Double-click this file to open the Word Colour screen (Windows).
rem The first start prepares a private Python environment inside this folder (a few minutes); later starts are immediate.
rem Everything it fetches is kept inside this folder. To remove it all, delete the folder.
setlocal
cd /d "%~dp0"
set "ENV=.wordcolor-env"
set "TOOLS=.wordcolor-tools"
rem the set-up tool, pinned: its checksum is written here
set "UV_VERSION=0.13.12"
set "UV_SHA256=12c4aa5774d2924cbc8b9b7a6b351951f9dfc5d7f11995742ed558434114bd1d"
if not exist "data\meta.json" (
  echo.
  echo The dictionary files are not here yet. Download them from the archive named in the README
  echo and put them in a folder called "data" next to this file, then start again.
  pause
  exit /b 1
)
rem downloads and caches stay inside this folder
set "WORDCOLOR_DATA=%CD%\data"
set "WORDCOLOR_WN=%CD%\.wordcolor-wn"
set "PIP_CACHE_DIR=%CD%\%TOOLS%\pip-cache"
set "UV_CACHE_DIR=%CD%\%TOOLS%\uv-cache"
if exist "%ENV%\Scripts\python.exe" (
  "%ENV%\Scripts\python.exe" -c "import wordcolor" 2>nul && goto run
)
echo.
echo First start: preparing Word Colour in this folder. This takes a few minutes and needs an internet connection.
if exist "%ENV%" rmdir /s /q "%ENV%"
set "PY="
for %%C in ("py -3.13" "py -3.12" "py -3.11" "py -3.10" "py -3.14" "python") do (
  if not defined PY (
    %%~C -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,14) else 1)" 2>nul && set "PY=%%~C"
  )
)
if defined PY (
  echo Using the Python already on this computer.
  %PY% -m venv "%ENV%"
  if errorlevel 1 set "PY="
)
if not defined PY (
  echo Fetching a Python for this folder ^(about 40 MB^).
  if exist "%ENV%" rmdir /s /q "%ENV%"
  if not exist "%TOOLS%" mkdir "%TOOLS%"
  powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $u='https://github.com/astral-sh/uv/releases/download/%UV_VERSION%/uv-x86_64-pc-windows-msvc.zip'; Invoke-WebRequest -UseBasicParsing -Uri $u -OutFile '%TOOLS%\uv.zip'; $got=(Get-FileHash '%TOOLS%\uv.zip' -Algorithm SHA256).Hash.ToLower(); if ($got -ne '%UV_SHA256%') { throw 'the downloaded set-up tool is not the expected file' }; Expand-Archive '%TOOLS%\uv.zip' -DestinationPath '%TOOLS%' -Force"
  if errorlevel 1 goto fail_tool
  set "UV_PYTHON_INSTALL_DIR=%CD%\%TOOLS%\python"
  "%TOOLS%\uv.exe" venv --seed --python 3.12 "%ENV%"
  if errorlevel 1 goto fail_python
)
"%ENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -q .
if errorlevel 1 goto fail_install
echo Ready.
:run
echo.
echo Opening the Word Colour screen in your browser. Keep this window open while you use it; close it to stop.
"%ENV%\Scripts\python.exe" -m wordcolor %*
if errorlevel 1 pause
goto :eof
:fail_tool
echo.
echo Could not start: the set-up tool could not be fetched or checked ^(see the message above^).
pause
exit /b 1
:fail_python
echo.
echo Could not start: Python could not be fetched ^(see the message above^).
pause
exit /b 1
:fail_install
echo.
echo Could not start: the module could not be installed ^(see the message above^).
pause
exit /b 1
