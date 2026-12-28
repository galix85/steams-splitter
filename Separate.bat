@echo off
rem Double-click this file on Windows: it installs what is missing and opens the interface.
setlocal
cd /d "%~dp0" || goto :end
set "VIRTUAL_ENV="

set "UV="
for /f "delims=" %%i in ('where uv 2^>nul') do if not defined UV set "UV=%%i"
if not defined UV if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV=%USERPROFILE%\.local\bin\uv.exe"
if not defined UV set "UV=%CD%\.tools\uv.exe"
if exist "%UV%" goto :prepare

echo Installing uv (the tool that sets up Python) inside this folder...
rem kept in .tools\, without changing your PATH
set "UV_UNMANAGED_INSTALL=%CD%\.tools"
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/0.14.0/install.ps1 | iex"
if not exist "%UV%" set "MESSAGE=Could not install uv. Check your internet connection and try again." & goto :fail

:prepare
echo Preparing the program. This takes a few minutes the first time.
"%UV%" sync --frozen --no-dev
if errorlevel 1 set "MESSAGE=The installation failed. The reason is above." & goto :fail
"%UV%" run --frozen --no-dev separate-ui
if errorlevel 1 set "MESSAGE=The program stopped. The reason is above." & goto :fail
goto :end

:fail
echo.
echo %MESSAGE%
pause
:end
