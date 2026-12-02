@echo off
REM Canonical Laya Silk parity evidence capture.
REM
REM Usage:
REM   release\laya-inference.cmd <version|Current> [--help]
REM
REM Writes deterministic outputs to release\v<version>\ (or release\vCurrent\):
REM   - laya-inference-narrow.trx  (SilkLayaNarrowParityTests)
REM   - laya-inference-native.trx  (SilkLayaNativeParityTests)
REM   - laya-inference-smoke.trx   (LayaDecisionEngineSilkSmokeTests)
REM   - laya-inference.log         (console capture; gitignored by *.log)
REM
REM Does NOT modify laya-inference.md (human-curated manifest).
REM Human-run only: requires local OpenCL GPU; native/smoke require local checkpoints under samples\data\laya.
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

set "LOG=%OUT%\laya-inference.log"
set "TRX_NARROW=%OUT%\laya-inference-narrow.trx"
set "TRX_NATIVE=%OUT%\laya-inference-native.trx"
set "TRX_SMOKE=%OUT%\laya-inference-smoke.trx"
set "FAILED=0"

if exist "%LOG%" del /q "%LOG%"
if exist "%TRX_NARROW%" del /q "%TRX_NARROW%"
if exist "%TRX_NATIVE%" del /q "%TRX_NATIVE%"
if exist "%TRX_SMOKE%" del /q "%TRX_SMOKE%"

echo === Laya Silk parity evidence capture ===
echo Output dir: %OUT%
echo LOG: %LOG%

>> "%LOG%" echo Nivara Laya Silk parity evidence capture
>> "%LOG%" echo version=%VERSION%
>> "%LOG%" echo started_utc=%DATE% %TIME%
>> "%LOG%" echo machine=%COMPUTERNAME%
>> "%LOG%" echo repo_root=%ROOT%
>> "%LOG%" echo.

call :run_test "narrow" "FullyQualifiedName~SilkLayaNarrowParityTests" "laya-inference-narrow.trx"
call :run_test "native" "FullyQualifiedName~SilkLayaNativeParityTests" "laya-inference-native.trx"
call :run_test "smoke" "FullyQualifiedName~LayaDecisionEngineSilkSmokeTests" "laya-inference-smoke.trx"

echo.
echo --- device-free guardrail ---
>> "%LOG%" echo.
>> "%LOG%" echo command=dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkLayaHeadKernelRegistrationTests" -v n
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkLayaHeadKernelRegistrationTests" -v n >> "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
>> "%LOG%" echo guardrail_exit_code=%RC%
if not "%RC%"=="0" (
  echo FAIL: guardrail exited with rc=%RC% 1>&2
  set "FAILED=1"
)

>> "%LOG%" echo.
>> "%LOG%" echo finished_utc=%DATE% %TIME%
>> "%LOG%" echo failed=%FAILED%

if "%FAILED%"=="1" (
  echo FAIL: one or more Laya evidence commands failed. See %LOG% 1>&2
  endlocal
  exit /b 1
)

echo PASS: Laya evidence capture completed. See %LOG%
endlocal
exit /b 0

:run_test
set "LABEL=%~1"
set "FILTER=%~2"
set "TRXNAME=%~3"
echo.
echo --- %LABEL% ---
>> "%LOG%" echo.
>> "%LOG%" echo command=dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "%FILTER%" -v n --logger "trx;LogFileName=%TRXNAME%" --results-directory %OUT%
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "%FILTER%" -v n --logger "trx;LogFileName=%TRXNAME%" --results-directory "%OUT%" >> "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
>> "%LOG%" echo %LABEL%_exit_code=%RC%
if not "%RC%"=="0" (
  echo FAIL: %LABEL% exited with rc=%RC% 1>&2
  set "FAILED=1"
  exit /b 0
)
if not exist "%OUT%\%TRXNAME%" (
  echo FAIL: expected TRX missing: %OUT%\%TRXNAME% 1>&2
  >> "%LOG%" echo %LABEL%_artifact_verification=FAILED missing_trx=%OUT%\%TRXNAME%
  set "FAILED=1"
)
exit /b 0

:usage
echo Usage: %SCRIPT_NAME% ^<version^|Current^> 1>&2
echo Writes laya-inference-narrow/native/smoke.trx and laya-inference.log to release\v^<version^>\ or release\vCurrent\. 1>&2
echo Human-run only; requires local OpenCL GPU. Native/smoke require samples\data\laya checkpoints. 1>&2
exit /b 2
