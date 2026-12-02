@echo off
REM Canonical test-evidence runner for Nivara release prep.
REM
REM Usage:
REM   release\run-tests.cmd <version> [--releasereadiness]
REM
REM Modes:
REM   (default)             Full filtered suite:
REM                         Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu
REM   --releasereadiness    ReleaseReadiness category only
REM
REM Output:
REM   release\v<version>\filtered-suite.txt/.trx            (default mode)
REM   release\v<version>\releasereadiness.txt/.trx          (--releasereadiness)
REM
REM Writes output under release\v<version>\ so evidence is preserved outside gitignored TestResults/.
REM Safe to run in the background with no timeout.

setlocal EnableExtensions DisableDelayedExpansion

if "%~1"=="" goto :usage
if /I "%~1"=="-h" goto :usage
if /I "%~1"=="--help" goto :usage
if /I "%~1"=="/?" goto :usage

set "VERSION=%~1"
shift

set "MODE=filtered"
if /I "%~1"=="--releasereadiness" set "MODE=releasereadiness"
if not "%~1"=="" if /I not "%~1"=="--releasereadiness" (
  echo Unknown option: %~1 1>&2
  exit /b 2
)

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "REPO_ROOT=%%~fI"
set "OUTDIR=%REPO_ROOT%\release\v%VERSION%"
if not exist "%OUTDIR%" mkdir "%OUTDIR%"

if /I "%MODE%"=="releasereadiness" (
  set "FILTER=Category=ReleaseReadiness"
  set "NAME=releasereadiness"
) else (
  set "FILTER=Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu"
  set "NAME=filtered-suite"
)

set "TXT=%OUTDIR%\%NAME%.txt"
set "TRX=%NAME%.trx"

cd /d "%REPO_ROOT%"
echo Running dotnet test Nivara.slnx -c Release --filter "%FILTER%" > "%TXT%"
echo Output: %TXT%>> "%TXT%"
echo TRX: %OUTDIR%\%TRX%>> "%TXT%"
echo.>> "%TXT%"

dotnet test Nivara.slnx -c Release --filter "%FILTER%" -v n --logger "trx;LogFileName=%TRX%" --results-directory "%OUTDIR%" >> "%TXT%" 2>&1
set "EXITCODE=%ERRORLEVEL%"

echo.>> "%TXT%"
echo EXIT:%EXITCODE%>> "%TXT%"
echo EXIT:%EXITCODE%
exit /b %EXITCODE%

:usage
echo Usage: %~nx0 ^<version^> [--releasereadiness] 1>&2
echo Example: %~nx0 1.5.5 1>&2
echo Example: %~nx0 1.5.5 --releasereadiness 1>&2
exit /b 2
