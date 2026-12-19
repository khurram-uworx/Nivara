@echo off
REM Canonical NivaraInference Silk CLI parity smoke evidence capture (issues #1834, #1861).
REM
REM Usage:
REM   release\silk-cli-parity-smoke.cmd <version|Current> [--help]
REM
REM Writes deterministic outputs to release\v<version>\ (or release\vCurrent\):
REM   - silk-cli-parity-smoke.trx   (NUnit TRX logger output)
REM   - silk-cli-parity-smoke.log   (console capture; gitignored by *.log)
REM   - silk-cli-parity-smoke.json  (structured per-case metadata written by the test, schema v2)
REM
REM Human-run only: requires local OpenCL GPU. Synthetic smoke cases run without checkpoints;
REM real-checkpoint cases require local checkpoints under samples\data\ and are skipped/ignored
REM by the test when absent. This is device-specific evidence, not universal release certification.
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

set "TRX=%OUT%\silk-cli-parity-smoke.trx"
set "LOG=%OUT%\silk-cli-parity-smoke.log"
set "JSON=%OUT%\silk-cli-parity-smoke.json"

if exist "%TRX%" del /q "%TRX%"
if exist "%LOG%" del /q "%LOG%"
if exist "%JSON%" del /q "%JSON%"

set "NIVARA_SILK_SMOKE_OUT=%OUT%"

echo === NivaraInference Silk CLI parity smoke evidence capture ===
echo Output dir: %OUT%
echo TRX: %TRX%
echo LOG: %LOG%
echo JSON: %JSON%

>> "%LOG%" echo Nivara NivaraInference Silk CLI parity smoke evidence capture
>> "%LOG%" echo issue=#1834,#1861
>> "%LOG%" echo schema=nivara.silk-cli-parity-smoke.v2
>> "%LOG%" echo version=%VERSION%
>> "%LOG%" echo started_utc=%DATE% %TIME%
>> "%LOG%" echo machine=%COMPUTERNAME%
>> "%LOG%" echo repo_root=%ROOT%
>> "%LOG%" echo command=dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkCliParitySmokeTests" -v n --logger "trx;LogFileName=silk-cli-parity-smoke.trx" --results-directory %OUT%
>> "%LOG%" echo.

dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkCliParitySmokeTests" -v n --logger "trx;LogFileName=silk-cli-parity-smoke.trx" --results-directory "%OUT%" >> "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"

>> "%LOG%" echo.
>> "%LOG%" echo exit_code=%RC%
>> "%LOG%" echo finished_utc=%DATE% %TIME%

if not "%RC%"=="0" (
  echo FAIL: silk-cli-parity-smoke capture exited with rc=%RC%. See %LOG% 1>&2
  endlocal
  exit /b %RC%
)

if not exist "%TRX%" (
  echo FAIL: expected TRX missing: %TRX% 1>&2
  >> "%LOG%" echo artifact_verification=FAILED missing_trx=%TRX%
  endlocal
  exit /b 1
)

if not exist "%JSON%" (
  echo WARN: metadata JSON missing: %JSON% (test may have produced no metadata) 1>&2
  >> "%LOG%" echo artifact_verification=WARN missing_json=%JSON%
) else (
  >> "%LOG%" echo artifact_verification=PASS trx=%TRX% json=%JSON%
)

echo PASS: wrote %TRX% and %LOG%
endlocal
exit /b 0

:usage
echo Usage: %SCRIPT_NAME% ^<version^|Current^> 1>&2
echo Writes silk-cli-parity-smoke.trx/log/json (schema v2) to release\v^<version^>\ or release\vCurrent\. 1>&2
echo Human-run only; requires local OpenCL GPU. Checkpoint-backed cases skip when samples\data checkpoints are absent. 1>&2
exit /b 2
