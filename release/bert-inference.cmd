@echo off
REM Canonical BERT-family Silk parity evidence capture.
REM
REM Usage:
REM   release\bert-inference.cmd <version|Current> [--help]
REM
REM Writes deterministic outputs to release\v<version>\ (or release\vCurrent\):
REM   - bert-inference.trx  (NUnit TRX logger output)
REM   - bert-inference.log  (console capture; gitignored by *.log)
REM
REM Does NOT modify bert-inference.md (human-curated manifest).
REM Human-run only: requires local OpenCL GPU and local checkpoints under samples\data\{minilm,distilbert,distilbert_sst}.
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

set "TRX=%OUT%\bert-inference.trx"
set "LOG=%OUT%\bert-inference.log"

if exist "%TRX%" del /q "%TRX%"
if exist "%LOG%" del /q "%LOG%"

echo === BERT-family Silk parity evidence capture ===
echo Output dir: %OUT%
echo TRX: %TRX%
echo LOG: %LOG%

>> "%LOG%" echo Nivara BERT-family Silk parity evidence capture
>> "%LOG%" echo version=%VERSION%
>> "%LOG%" echo started_utc=%DATE% %TIME%
>> "%LOG%" echo machine=%COMPUTERNAME%
>> "%LOG%" echo repo_root=%ROOT%
>> "%LOG%" echo command=dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkBertRealCheckpointParityTests" -v n --logger "trx;LogFileName=bert-inference.trx" --results-directory %OUT%
>> "%LOG%" echo.

dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkBertRealCheckpointParityTests" -v n --logger "trx;LogFileName=bert-inference.trx" --results-directory "%OUT%" >> "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"

>> "%LOG%" echo.
>> "%LOG%" echo exit_code=%RC%
>> "%LOG%" echo finished_utc=%DATE% %TIME%

if not "%RC%"=="0" (
  echo FAIL: bert-inference capture exited with rc=%RC%. See %LOG% 1>&2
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
echo Writes bert-inference.trx and bert-inference.log to release\v^<version^>\ or release\vCurrent\. 1>&2
echo Human-run only; requires local OpenCL GPU and samples\data\{minilm,distilbert,distilbert_sst} checkpoints. 1>&2
exit /b 2
