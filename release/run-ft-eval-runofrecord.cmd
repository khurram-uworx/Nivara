@echo off
setlocal EnableExtensions
REM Run-of-record runner for issue #1675 (Qwen worklog LoRA base-vs-adapted).
REM Usage:
REM   release\run-ft-eval-runofrecord.cmd preflight
REM   release\run-ft-eval-runofrecord.cmd smoke
REM   release\run-ft-eval-runofrecord.cmd full
REM
REM Writes artifacts/logs under release\vCurrent\ft-eval-runofrecord\.
REM Safe to launch detached/no-timeout for 'full' (overnight, no babysitting).

set "SCRIPT_DIR=%~dp0"
set "ROOT=%SCRIPT_DIR%.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"

set "MODE=%~1"
if "%MODE%"=="" set "MODE=preflight"

pwsh -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%run-ft-eval-runofrecord.ps1" -Mode "%MODE%" -RepoRoot "%ROOT%"
exit /b %ERRORLEVEL%
