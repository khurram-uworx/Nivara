@echo off
REM Canonical ModernBERT Silk parity evidence capture.
REM
REM Usage:
REM   release\modernbert-inference.cmd <version|Current> [--help]
REM
REM Writes deterministic outputs to release\v<version>\ (or release\vCurrent\):
REM   - modernbert-inference.trx  (NUnit TRX logger output)
REM   - modernbert-inference.log  (console capture; gitignored by *.log)
REM
REM Does NOT modify modernbert-inference.md (human-curated manifest).
REM Human-run only: requires local OpenCL GPU and local checkpoint under samples\data\modernbert.
REM Safe to run from repo root. Deletes owned outputs before rerun (no blind append).

setlocal EnableExtensions DisableDelayedExpansion

set "SCRIPT_NAME=%~nx0"
set "SCRIPT_DIR=%~dp0"

if "%~1"=="" goto :usage
if /I "%~1"=="-h" goto :usage
if /I "%~1"=="--help" goto :usage
if /I "%~1"=="/?" goto :usage

set "VERSION=%~1"
if not "%~2"=="" (
  echo Unknown argument: %~2 1>&2
  goto :usage
)

for %%I in ("%SCRIPT_DIR%..") do set "ROOT=%%~fI"
cd /d "%ROOT%" || (
  echo Failed to cd to repo root: %ROOT% 1>&2
  exit /b 1
)

if /I "%VERSION%"=="Current" (
  set "OUT=release\vCurrent"
) else (
  set "OUT=release\v%VERSION%"
)
if not exist "%OUT%" mkdir "%OUT%"

set "TRX=%OUT%\modernbert-inference.trx"
set "LOG=%OUT%\modernbert-inference.log"

if exist "%TRX%" del /q "%TRX%"
if exist "%LOG%" del /q "%LOG%"

echo === ModernBERT Silk parity evidence capture ===
echo Output dir: %OUT%
echo TRX: %TRX%
echo LOG: %LOG%

>> "%LOG%" echo Nivara ModernBERT Silk parity evidence capture
>> "%LOG%" echo version=%VERSION%
>> "%LOG%" echo started_utc=%DATE% %TIME%
>> "%LOG%" echo machine=%COMPUTERNAME%
>> "%LOG%" echo repo_root=%ROOT%
>> "%LOG%" echo command=dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkModernBertRealCheckpointParityTests" -v n --logger "trx;LogFileName=modernbert-inference.trx" --results-directory %OUT%
>> "%LOG%" echo.

dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkModernBertRealCheckpointParityTests" -v n --logger "trx;LogFileName=modernbert-inference.trx" --results-directory "%OUT%" >> "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"

>> "%LOG%" echo.
>> "%LOG%" echo exit_code=%RC%
>> "%LOG%" echo finished_utc=%DATE% %TIME%

if not "%RC%"=="0" (
  echo FAIL: modernbert-inference capture exited with rc=%RC%. See %LOG% 1>&2
  endlocal
  exit /b %RC%
)

if not exist "%TRX%" (
  echo FAIL: expected TRX missing: %TRX% 1>&2
  >> "%LOG%" echo artifact_verification=FAILED missing_trx=%TRX%
  endlocal
  exit /b 1
)

echo PASS: wrote %TRX% and %LOG%
endlocal
exit /b 0

:usage
echo Usage: %SCRIPT_NAME% ^<version^|Current^> 1>&2
echo Writes modernbert-inference.trx and modernbert-inference.log to release\v^<version^>\ or release\vCurrent\. 1>&2
echo Human-run only; requires local OpenCL GPU and samples\data\modernbert checkpoint. 1>&2
exit /b 2
