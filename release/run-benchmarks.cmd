@echo off
REM Canonical, committed benchmark runner for Nivara releases.
REM
REM Usage:
REM   release\run-benchmarks.cmd <version> [options]
REM
REM Options:
REM   --profile <name>            Leg preset: full (default), smoke (core,incident),
REM                               inference (cpu/silk/blas/embeddinggemma2/pytorch-refs),
REM                               heavy (1M incident + finetuning). Ignored when --legs is set.
REM   --only-missing              Run only legs whose expected artefacts are missing or empty.
REM   --legs <a,b,c>              Run only the named legs (comma-separated).
REM   --skip <a,b,c>              Skip named legs (recorded as SKIP in run summary).
REM   --allow-missing <a,b,c>     Allow named legs to be missing/fail without failing the run
REM                               (recorded as ALLOWED_MISSING/ALLOWED_FAIL in summary). Use
REM                               only when the environment cannot satisfy a leg; record the
REM                               reason in the release PR/notes.
REM
REM Legs:
REM   core, incident, incident-silk, incident-1m-nivara, incident-1m-polars,
REM   inference-cpu, inference-silk, inference-blas, pytorch-refs, finetuning, embeddinggemma2
REM
REM Contract:
REM   - Writes release\v<version>\run-summary.txt on every run.
REM   - Writes release\v<version>\status.txt only on full success (PASS) for a non-partial full-profile run.
REM   - Partial/recovery runs (--profile != full, --only-missing, --legs, --skip, --allow-missing) never write PASS;
REM     they write overall=PASS_PARTIAL in run-summary.txt and exit 0 when selected legs pass, but leave status.txt absent.
REM   - Deletes stale status.txt at run start; missing status.txt or non-zero exit means failed/incomplete (or partial).
REM   - On --only-missing/--legs recovery, reruns regenerate the selected leg's owned artefacts; unrelated
REM     existing artefacts are not overwritten.
REM
REM Safe to run from repo root in the background with no timeout. Never run as a blocking foreground command.
REM
REM Rows still not captured. Do not replay the inference profile to collect them.
REM Run one named command, quote the --legs list (cmd splits on commas), and stop.
REM   laya benchmark
REM   laya --silk benchmark
REM   laya benchmark --openblas --threads 2 --openblas-threads 1
REM   distilbert_sst benchmark, plus --silk and --openblas --threads 2 --openblas-threads 1
REM   modernbert benchmark, plus --silk and --openblas --threads 4 --openblas-threads 1
REM   smollm benchmark and smollm --silk benchmark
REM   qwen --plain benchmark and qwen --silk benchmark
REM     (plain pair only; qwen --silk --plain benchmark repeats the Silk plain path)
REM   finetuning, so the Silk line records device, driver, and vendor
REM Skip vision PyTorch refs unless a slowdown ratio is explicitly requested.

setlocal EnableExtensions DisableDelayedExpansion

set "SCRIPT_NAME=%~nx0"
set "SCRIPT_DIR=%~dp0"

if "%~1"=="" goto :usage
if /I "%~1"=="-h" goto :usage
if /I "%~1"=="--help" goto :usage
if /I "%~1"=="/?" goto :usage

set "VERSION=%~1"
shift

set "ONLY_MISSING=0"
set "LEGS_FILTER="
set "SKIP_LEGS="
set "ALLOW_MISSING_LEGS="
set "PROFILE=full"

:parse_args
if "%~1"=="" goto :args_done
if /I "%~1"=="--only-missing" (
  set "ONLY_MISSING=1"
  shift
  goto :parse_args
)
if /I "%~1"=="--profile" (
  if "%~2"=="" (
    echo Missing value for --profile 1>&2
    exit /b 2
  )
  set "PROFILE=%~2"
  shift
  shift
  goto :parse_args
)
if /I "%~1"=="--legs" (
  if "%~2"=="" (
    echo Missing value for --legs 1>&2
    exit /b 2
  )
  set "LEGS_FILTER=%~2"
  shift
  shift
  goto :parse_args
)
if /I "%~1"=="--skip" (
  if "%~2"=="" (
    echo Missing value for --skip 1>&2
    exit /b 2
  )
  set "SKIP_LEGS=%~2"
  shift
  shift
  goto :parse_args
)
if /I "%~1"=="--allow-missing" (
  if "%~2"=="" (
    echo Missing value for --allow-missing 1>&2
    exit /b 2
  )
  set "ALLOW_MISSING_LEGS=%~2"
  shift
  shift
  goto :parse_args
)
echo Unknown argument: %~1 1>&2
goto :usage

:args_done
if "%LEGS_FILTER%"=="" (
  if /I "%PROFILE%"=="full" set "LEGS_FILTER="
  if /I "%PROFILE%"=="smoke" set "LEGS_FILTER=core,incident"
  if /I "%PROFILE%"=="inference" set "LEGS_FILTER=inference-cpu,inference-silk,inference-blas,embeddinggemma2,pytorch-refs"
  if /I "%PROFILE%"=="heavy" set "LEGS_FILTER=incident-1m-nivara,incident-1m-polars,finetuning"
)
if not "%LEGS_FILTER%"=="" goto :profile_ok
if /I "%PROFILE%"=="full" goto :profile_ok
echo Unknown profile: %PROFILE% (expected full^|smoke^|inference^|heavy) 1>&2
exit /b 2
:profile_ok
set "ROOT=%SCRIPT_DIR%.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
cd /d "%ROOT%" || (
  echo Failed to cd to repo root: %ROOT% 1>&2
  exit /b 1
)

set "OUT=release\v%VERSION%"
if not exist "%OUT%" mkdir "%OUT%"

set "SUMMARY=%OUT%\run-summary.txt"
set "STATUS=%OUT%\status.txt"
set "FAILED=0"
set "RAN=0"
set "SKIPPED=0"
set "PASSED=0"
set "ALLOWED=0"
set "PARTIAL_RUN=0"
if /I not "%PROFILE%"=="full" set "PARTIAL_RUN=1"
if "%ONLY_MISSING%"=="1" set "PARTIAL_RUN=1"
if not "%LEGS_FILTER%"=="" set "PARTIAL_RUN=1"
if not "%SKIP_LEGS%"=="" set "PARTIAL_RUN=1"
if not "%ALLOW_MISSING_LEGS%"=="" set "PARTIAL_RUN=1"

if exist "%STATUS%" del /q "%STATUS%"

> "%SUMMARY%" echo Nivara benchmark run summary
>> "%SUMMARY%" echo version=%VERSION%
>> "%SUMMARY%" echo started_utc=%DATE% %TIME%
>> "%SUMMARY%" echo machine=%COMPUTERNAME%
>> "%SUMMARY%" echo processor=%PROCESSOR_IDENTIFIER%
>> "%SUMMARY%" echo repo_root=%ROOT%
>> "%SUMMARY%" echo out_dir=%OUT%
>> "%SUMMARY%" echo profile=%PROFILE%
>> "%SUMMARY%" echo only_missing=%ONLY_MISSING%
>> "%SUMMARY%" echo legs_filter=%LEGS_FILTER%
>> "%SUMMARY%" echo skip_legs=%SKIP_LEGS%
>> "%SUMMARY%" echo allow_missing_legs=%ALLOW_MISSING_LEGS%
>> "%SUMMARY%" echo partial_run=%PARTIAL_RUN%
>> "%SUMMARY%" echo.

echo === Nivara benchmark runner v%VERSION% ===
echo Output: %OUT%
echo Profile: %PROFILE%
echo Summary: %SUMMARY%

call :maybe_run_leg core required
call :maybe_run_leg incident required
call :maybe_run_leg incident-silk applicable
call :maybe_run_leg incident-1m-nivara applicable
call :maybe_run_leg incident-1m-polars applicable
call :maybe_run_leg inference-cpu required
call :maybe_run_leg inference-silk required
call :maybe_run_leg inference-blas required
call :maybe_run_leg pytorch-refs applicable
call :maybe_run_leg finetuning required
call :maybe_run_leg embeddinggemma2 applicable

>> "%SUMMARY%" echo.
>> "%SUMMARY%" echo totals: passed=%PASSED% failed=%FAILED% skipped=%SKIPPED% allowed=%ALLOWED% ran=%RAN%
>> "%SUMMARY%" echo finished_utc=%DATE% %TIME%

if "%FAILED%"=="0" (
  if "%PARTIAL_RUN%"=="1" (
    if exist "%STATUS%" del /q "%STATUS%"
    >> "%SUMMARY%" echo overall=PASS_PARTIAL
    echo.
    echo PASS_PARTIAL: selected legs passed but run was partial; status.txt not written. See %SUMMARY%
    endlocal
    exit /b 0
  )
  > "%STATUS%" echo PASS
  >> "%STATUS%" echo version=%VERSION%
  >> "%STATUS%" echo finished_utc=%DATE% %TIME%
  >> "%STATUS%" echo summary=%SUMMARY%
  >> "%SUMMARY%" echo overall=PASS
  echo.
  echo PASS: status marker written to %STATUS%
  endlocal
  exit /b 0
)

if exist "%STATUS%" del /q "%STATUS%"
>> "%SUMMARY%" echo overall=FAIL
echo.
echo FAIL: one or more required legs failed or were missing. See %SUMMARY% 1>&2
endlocal
exit /b 1

:usage
echo Usage: %SCRIPT_NAME% ^<version^> [--profile full^|smoke^|inference^|heavy] [--only-missing] [--legs a,b,c] [--skip a,b,c] [--allow-missing a,b,c] 1>&2
echo Profiles: full=all smoke=core,incident inference=cpu/silk/blas/embeddinggemma2/pytorch-refs heavy=1M-incident,finetuning 1>&2
echo Legs: core incident incident-silk incident-1m-nivara incident-1m-polars inference-cpu inference-silk inference-blas pytorch-refs finetuning embeddinggemma2 1>&2
exit /b 2

REM ---------------------------------------------------------------------------
REM Leg selection
REM ---------------------------------------------------------------------------
:maybe_run_leg
set "LEG=%~1"
set "LEG_CLASS=%~2"
set "LEG_SELECTED=1"
set "LEG_SKIPPED=0"
set "LEG_SKIP_REASON="
set "LEG_ALLOWED=0"

call :list_contains "%LEGS_FILTER%" "%LEG%"
if not "%LEGS_FILTER%"=="" if "%LIST_CONTAINS%"=="0" set "LEG_SELECTED=0"

call :list_contains "%SKIP_LEGS%" "%LEG%"
if "%LIST_CONTAINS%"=="1" (
  set "LEG_SELECTED=0"
  set "LEG_SKIPPED=1"
  set "LEG_SKIP_REASON=skipped_by_flag"
)

call :list_contains "%ALLOW_MISSING_LEGS%" "%LEG%"
if "%LIST_CONTAINS%"=="1" set "LEG_ALLOWED=1"

if "%LEG_SELECTED%"=="0" (
  if "%LEG_SKIPPED%"=="1" (
    call :record_skip "%LEG%" "%LEG_CLASS%" "%LEG_SKIP_REASON%"
  )
  exit /b 0
)

if "%ONLY_MISSING%"=="1" call :leg_artifacts_complete "%LEG%"
if "%ONLY_MISSING%"=="1" if "%LEG_ARTIFACTS_COMPLETE%"=="1" (
  call :record_skip "%LEG%" "%LEG_CLASS%" "only_missing_existing_artifacts"
  exit /b 0
)

call :run_leg "%LEG%" "%LEG_CLASS%" "%LEG_ALLOWED%"
exit /b 0

:list_contains
set "LIST_CONTAINS=0"
set "LIST=%~1"
set "ITEM=%~2"
if "%LIST%"=="" exit /b 0
set "LIST=,%LIST%,"
set "LIST=%LIST: =%"
call set "LIST_TEST=%%LIST:,%ITEM%,=,%%"
if not "%LIST_TEST%"=="%LIST%" set "LIST_CONTAINS=1"
exit /b 0

:record_skip
set /a SKIPPED+=1
echo [SKIP] %~1 (%~2) - %~3
>> "%SUMMARY%" echo leg=%~1 class=%~2 result=SKIP reason=%~3
exit /b 0

REM ---------------------------------------------------------------------------
REM Leg execution
REM ---------------------------------------------------------------------------
:run_leg
set "LEG=%~1"
set "LEG_CLASS=%~2"
set "LEG_ALLOWED=%~3"
set "LEG_RC=0"

echo.
echo === [%LEG%] ===
>> "%SUMMARY%" echo.
>> "%SUMMARY%" echo leg=%LEG% class=%LEG_CLASS% allowed_missing=%LEG_ALLOWED%

call :prepare_leg "%LEG%"
if errorlevel 1 (
  set "LEG_RC=1"
  goto :leg_done
)

call :do_leg_%LEG%
set "LEG_RC=%ERRORLEVEL%"

:leg_done
set /a RAN+=1
if not "%LEG_RC%"=="0" goto :leg_failed
call :verify_leg_artifacts "%LEG%"
if "%LEG_ARTIFACTS_OK%"=="1" goto :leg_passed
set "LEG_RC=1"
>> "%SUMMARY%" echo artifact_verification=FAILED
echo [FAIL] %LEG% - missing or empty expected artefact(s) 1>&2

:leg_failed
if "%LEG_ALLOWED%"=="1" (
  call :prepare_leg "%LEG%"
  set /a ALLOWED+=1
  echo [ALLOW] %LEG% - failed/missing but allowed by --allow-missing 1>&2
  >> "%SUMMARY%" echo result=ALLOWED_MISSING rc=%LEG_RC%
  exit /b 0
)
set /a FAILED+=1
echo [FAIL] %LEG% rc=%LEG_RC% 1>&2
>> "%SUMMARY%" echo result=FAIL rc=%LEG_RC%
exit /b 0

:leg_passed
set /a PASSED+=1
echo [PASS] %LEG%
>> "%SUMMARY%" echo result=PASS
exit /b 0

:prepare_leg
REM Remove owned artefacts before a selected rerun so partial/stale files are not treated as complete.
if /I "%~1"=="core" call :del_if_exist "%OUT%\core.txt" "%OUT%\nivara-perf.json"
if /I "%~1"=="incident" call :del_if_exist "%OUT%\nivaraincident.txt"
if /I "%~1"=="incident-silk" call :del_if_exist "%OUT%\nivaraincident-silk.txt"
if /I "%~1"=="incident-1m-nivara" call :del_if_exist "%OUT%\nivaraincident-1m-nivara.txt"
if /I "%~1"=="incident-1m-polars" call :del_if_exist "%OUT%\nivaraincident-1m-polars.txt"
if /I "%~1"=="inference-cpu" call :del_if_exist "%OUT%\nivarainference-cpu.txt"
if /I "%~1"=="inference-silk" call :del_if_exist "%OUT%\nivarainference-silk.txt"
if /I "%~1"=="inference-blas" call :del_if_exist "%OUT%\nivarainference-blas.txt"
if /I "%~1"=="pytorch-refs" call :del_if_exist "%OUT%\pytorch-minilm.txt" "%OUT%\pytorch-distilbert.txt" "%OUT%\pytorch-distilbert-sst.txt" "%OUT%\pytorch-modernbert.txt" "%OUT%\pytorch-smollm-f32.txt" "%OUT%\pytorch-smollm-bf16.txt"
if /I "%~1"=="finetuning" call :del_if_exist "%OUT%\nivarafinetuning.txt"
if /I "%~1"=="embeddinggemma2" call :del_if_exist "%OUT%\nivarainference-embeddinggemma2.txt"
exit /b 0

:del_if_exist
:del_if_exist_loop
if "%~1"=="" exit /b 0
if exist "%~1" del /q "%~1"
shift
goto :del_if_exist_loop

REM ---------------------------------------------------------------------------
REM Artefact checks
REM ---------------------------------------------------------------------------
:leg_artifacts_complete
set "LEG_ARTIFACTS_COMPLETE=0"
if /I "%~1"=="core" call :all_exist_nonempty "%OUT%\core.txt" "%OUT%\nivara-perf.json"
if /I "%~1"=="incident" call :all_exist_nonempty "%OUT%\nivaraincident.txt"
if /I "%~1"=="incident-silk" call :all_exist_nonempty "%OUT%\nivaraincident-silk.txt"
if /I "%~1"=="incident-1m-nivara" call :all_exist_nonempty "%OUT%\nivaraincident-1m-nivara.txt"
if /I "%~1"=="incident-1m-polars" call :all_exist_nonempty "%OUT%\nivaraincident-1m-polars.txt"
if /I "%~1"=="inference-cpu" call :all_exist_nonempty "%OUT%\nivarainference-cpu.txt"
if /I "%~1"=="inference-silk" call :all_exist_nonempty "%OUT%\nivarainference-silk.txt"
if /I "%~1"=="inference-blas" call :all_exist_nonempty "%OUT%\nivarainference-blas.txt"
if /I "%~1"=="pytorch-refs" call :all_exist_nonempty "%OUT%\pytorch-minilm.txt" "%OUT%\pytorch-distilbert.txt" "%OUT%\pytorch-distilbert-sst.txt" "%OUT%\pytorch-modernbert.txt" "%OUT%\pytorch-smollm-f32.txt" "%OUT%\pytorch-smollm-bf16.txt"
if /I "%~1"=="finetuning" call :all_exist_nonempty "%OUT%\nivarafinetuning.txt"
if /I "%~1"=="embeddinggemma2" call :all_exist_nonempty "%OUT%\nivarainference-embeddinggemma2.txt"
set "LEG_ARTIFACTS_COMPLETE=%ALL_EXIST_NONEMPTY%"
exit /b 0

:verify_leg_artifacts
call :leg_artifacts_complete "%~1"
set "LEG_ARTIFACTS_OK=%LEG_ARTIFACTS_COMPLETE%"
exit /b 0

:all_exist_nonempty
set "ALL_EXIST_NONEMPTY=1"
:all_exist_nonempty_loop
if "%~1"=="" exit /b 0
if not exist "%~1" (
  set "ALL_EXIST_NONEMPTY=0"
  exit /b 0
)
for %%F in ("%~1") do if %%~zF LEQ 0 (
  set "ALL_EXIST_NONEMPTY=0"
  exit /b 0
)
shift
goto :all_exist_nonempty_loop

REM ---------------------------------------------------------------------------
REM Command logging helper. Call :log_cmd <label> <rc>
REM ---------------------------------------------------------------------------
:log_cmd
>> "%SUMMARY%" echo cmd=%~1 rc=%~2
if not "%~2"=="0" echo [ERROR] %~1 failed with rc=%~2 1>&2
exit /b %~2

REM ---------------------------------------------------------------------------
REM Legs
REM ---------------------------------------------------------------------------
:do_leg_core
>> "%SUMMARY%" echo cmd=core line=dotnet run --project tests\Nivara.PerformanceTests -c Release -- --json "%OUT%\nivara-perf.json" --runs 3
dotnet run --project tests\Nivara.PerformanceTests -c Release -- --json "%OUT%\nivara-perf.json" --runs 3 > "%OUT%\core.txt" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd core %RC%
exit /b %RC%

:do_leg_incident
>> "%SUMMARY%" echo cmd=incident line=dotnet run --project samples\NivaraIncident -c Release -- analyze --benchmark --dataset samples\data\incident-lab --scenario A
dotnet run --project samples\NivaraIncident -c Release -- analyze --benchmark --dataset samples\data\incident-lab --scenario A > "%OUT%\nivaraincident.txt" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd incident %RC%
exit /b %RC%

:do_leg_incident-silk
>> "%SUMMARY%" echo cmd=incident-silk line=dotnet run --project samples\NivaraIncident -c Release -- analyze --benchmark --dataset samples\data\incident-lab --scenario A --silk
dotnet run --project samples\NivaraIncident -c Release -- analyze --benchmark --dataset samples\data\incident-lab --scenario A --silk > "%OUT%\nivaraincident-silk.txt" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd incident-silk %RC%
exit /b %RC%

:do_leg_incident-1m-nivara
>> "%SUMMARY%" echo cmd=incident-1m-nivara line=dotnet run --project samples\NivaraIncident -c Release -- analyze --benchmark --dataset samples\data\benchmark-1m --scenario A
dotnet run --project samples\NivaraIncident -c Release -- analyze --benchmark --dataset samples\data\benchmark-1m --scenario A > "%OUT%\nivaraincident-1m-nivara.txt" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd incident-1m-nivara %RC%
exit /b %RC%

:do_leg_incident-1m-polars
pushd samples\NivaraIncident\Python || (
  >> "%SUMMARY%" echo cmd=incident-1m-polars-pushd rc=1
  echo [ERROR] pushd samples\NivaraIncident\Python failed 1>&2
  exit /b 1
)
>> "%SUMMARY%" echo cmd=incident-1m-polars line=python benchmark.py --dataset ..\..\..\samples\data\benchmark-1m
python benchmark.py --dataset ..\..\..\samples\data\benchmark-1m > "%ROOT%\%OUT%\nivaraincident-1m-polars.txt" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd incident-1m-polars %RC%
set "LEG_INNER_RC=%RC%"
popd
exit /b %LEG_INNER_RC%

:do_leg_inference-cpu
set "F=%OUT%\nivarainference-cpu.txt"
>> "%SUMMARY%" echo cmd=inference-cpu-mobilenet line=dotnet run --project samples\NivaraInference -c Release -- mobilenet_v2 benchmark
dotnet run --project samples\NivaraInference -c Release -- mobilenet_v2 benchmark > "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-cpu-mobilenet %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-cpu-resnet18 line=dotnet run --project samples\NivaraInference -c Release -- resnet18 benchmark
dotnet run --project samples\NivaraInference -c Release -- resnet18 benchmark >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-cpu-resnet18 %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-cpu-minilm line=dotnet run --project samples\NivaraInference -c Release -- minilm benchmark
dotnet run --project samples\NivaraInference -c Release -- minilm benchmark >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-cpu-minilm %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-cpu-distilbert line=dotnet run --project samples\NivaraInference -c Release -- distilbert benchmark
dotnet run --project samples\NivaraInference -c Release -- distilbert benchmark >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-cpu-distilbert %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-cpu-distilbert_sst line=dotnet run --project samples\NivaraInference -c Release -- distilbert_sst benchmark
dotnet run --project samples\NivaraInference -c Release -- distilbert_sst benchmark >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-cpu-distilbert_sst %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-cpu-smollm line=dotnet run --project samples\NivaraInference -c Release -- smollm benchmark
dotnet run --project samples\NivaraInference -c Release -- smollm benchmark >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-cpu-smollm %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-cpu-smollm-f32 line=dotnet run --project samples\NivaraInference -c Release -- smollm --precision f32 benchmark
dotnet run --project samples\NivaraInference -c Release -- smollm --precision f32 benchmark >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-cpu-smollm-f32 %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-cpu-smollm-bf16 line=dotnet run --project samples\NivaraInference -c Release -- smollm --precision bf16 benchmark
dotnet run --project samples\NivaraInference -c Release -- smollm --precision bf16 benchmark >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-cpu-smollm-bf16 %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-cpu-qwen line=dotnet run --project samples\NivaraInference -c Release -- qwen benchmark
dotnet run --project samples\NivaraInference -c Release -- qwen benchmark >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-cpu-qwen %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-cpu-qwen-plain line=dotnet run --project samples\NivaraInference -c Release -- qwen --plain benchmark
dotnet run --project samples\NivaraInference -c Release -- qwen --plain benchmark >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-cpu-qwen-plain %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-cpu-modernbert line=dotnet run --project samples\NivaraInference -c Release -- modernbert benchmark
dotnet run --project samples\NivaraInference -c Release -- modernbert benchmark >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-cpu-modernbert %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-cpu-laya line=dotnet run --project samples\NivaraInference -c Release -- laya benchmark
dotnet run --project samples\NivaraInference -c Release -- laya benchmark >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-cpu-laya %RC%
exit /b %RC%

:do_leg_inference-silk
set "F=%OUT%\nivarainference-silk.txt"
>> "%SUMMARY%" echo cmd=inference-silk-minilm line=dotnet run --project samples\NivaraInference -c Release -- minilm --silk benchmark
dotnet run --project samples\NivaraInference -c Release -- minilm --silk benchmark > "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-silk-minilm %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-silk-distilbert line=dotnet run --project samples\NivaraInference -c Release -- distilbert --silk benchmark
dotnet run --project samples\NivaraInference -c Release -- distilbert --silk benchmark >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-silk-distilbert %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-silk-distilbert_sst line=dotnet run --project samples\NivaraInference -c Release -- distilbert_sst --silk benchmark
dotnet run --project samples\NivaraInference -c Release -- distilbert_sst --silk benchmark >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-silk-distilbert_sst %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-silk-laya line=dotnet run --project samples\NivaraInference -c Release -- laya --silk benchmark
dotnet run --project samples\NivaraInference -c Release -- laya --silk benchmark >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-silk-laya %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-silk-modernbert line=dotnet run --project samples\NivaraInference -c Release -- modernbert --silk benchmark
dotnet run --project samples\NivaraInference -c Release -- modernbert --silk benchmark >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-silk-modernbert %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-silk-qwen line=dotnet run --project samples\NivaraInference -c Release -- qwen --silk benchmark
dotnet run --project samples\NivaraInference -c Release -- qwen --silk benchmark >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-silk-qwen %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-silk-qwen-plain line=dotnet run --project samples\NivaraInference -c Release -- qwen --silk --plain benchmark
dotnet run --project samples\NivaraInference -c Release -- qwen --silk --plain benchmark >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-silk-qwen-plain %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-silk-smollm line=dotnet run --project samples\NivaraInference -c Release -- smollm --silk benchmark
dotnet run --project samples\NivaraInference -c Release -- smollm --silk benchmark >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-silk-smollm %RC%
exit /b %RC%

:do_leg_inference-blas
set "F=%OUT%\nivarainference-blas.txt"
>> "%SUMMARY%" echo cmd=inference-blas-minilm line=dotnet run --project samples\NivaraInference -c Release -- minilm benchmark --openblas --threads 2 --openblas-threads 1
dotnet run --project samples\NivaraInference -c Release -- minilm benchmark --openblas --threads 2 --openblas-threads 1 > "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-blas-minilm %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-blas-distilbert line=dotnet run --project samples\NivaraInference -c Release -- distilbert benchmark --openblas --threads 2 --openblas-threads 1
dotnet run --project samples\NivaraInference -c Release -- distilbert benchmark --openblas --threads 2 --openblas-threads 1 >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-blas-distilbert %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-blas-distilbert_sst line=dotnet run --project samples\NivaraInference -c Release -- distilbert_sst benchmark --openblas --threads 2 --openblas-threads 1
dotnet run --project samples\NivaraInference -c Release -- distilbert_sst benchmark --openblas --threads 2 --openblas-threads 1 >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-blas-distilbert_sst %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-blas-modernbert line=dotnet run --project samples\NivaraInference -c Release -- modernbert benchmark --openblas --threads 4 --openblas-threads 1
dotnet run --project samples\NivaraInference -c Release -- modernbert benchmark --openblas --threads 4 --openblas-threads 1 >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-blas-modernbert %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=inference-blas-laya line=dotnet run --project samples\NivaraInference -c Release -- laya benchmark --openblas --threads 2 --openblas-threads 1
dotnet run --project samples\NivaraInference -c Release -- laya benchmark --openblas --threads 2 --openblas-threads 1 >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd inference-blas-laya %RC%
exit /b %RC%

:do_leg_pytorch-refs
pushd samples\NivaraInference\Python || (
  >> "%SUMMARY%" echo cmd=pytorch-refs-pushd rc=1
  echo [ERROR] pushd samples\NivaraInference\Python failed 1>&2
  exit /b 1
)
>> "%SUMMARY%" echo cmd=pytorch-minilm line=python minilm_benchmark.py
python minilm_benchmark.py > "%ROOT%\%OUT%\pytorch-minilm.txt" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd pytorch-minilm %RC%
if not "%RC%"=="0" goto :pytorch_refs_fail
>> "%SUMMARY%" echo cmd=pytorch-distilbert line=python distilbert_benchmark.py
python distilbert_benchmark.py > "%ROOT%\%OUT%\pytorch-distilbert.txt" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd pytorch-distilbert %RC%
if not "%RC%"=="0" goto :pytorch_refs_fail
>> "%SUMMARY%" echo cmd=pytorch-distilbert-sst line=python distilbert_sst_benchmark.py
python distilbert_sst_benchmark.py > "%ROOT%\%OUT%\pytorch-distilbert-sst.txt" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd pytorch-distilbert-sst %RC%
if not "%RC%"=="0" goto :pytorch_refs_fail
>> "%SUMMARY%" echo cmd=pytorch-modernbert line=python modernbert_benchmark.py
python modernbert_benchmark.py > "%ROOT%\%OUT%\pytorch-modernbert.txt" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd pytorch-modernbert %RC%
if not "%RC%"=="0" goto :pytorch_refs_fail
>> "%SUMMARY%" echo cmd=pytorch-smollm-f32 line=python smollm_generate_reference.py --dtype float32
python smollm_generate_reference.py --dtype float32 > "%ROOT%\%OUT%\pytorch-smollm-f32.txt" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd pytorch-smollm-f32 %RC%
if not "%RC%"=="0" goto :pytorch_refs_fail
>> "%SUMMARY%" echo cmd=pytorch-smollm-bf16 line=python smollm_generate_reference.py --dtype bfloat16
python smollm_generate_reference.py --dtype bfloat16 > "%ROOT%\%OUT%\pytorch-smollm-bf16.txt" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd pytorch-smollm-bf16 %RC%
if not "%RC%"=="0" goto :pytorch_refs_fail
popd
exit /b 0
:pytorch_refs_fail
set "LEG_INNER_RC=%RC%"
popd
exit /b %LEG_INNER_RC%

:do_leg_finetuning
pushd samples\NivaraFineTuning || (
  >> "%SUMMARY%" echo cmd=finetuning-pushd rc=1
  echo [ERROR] pushd samples\NivaraFineTuning failed 1>&2
  exit /b 1
)
>> "%SUMMARY%" echo cmd=finetuning line=call benchmark_timing.cmd 100 2 1
call benchmark_timing.cmd 100 2 1
set "RC=%ERRORLEVEL%"
call :log_cmd finetuning %RC%
if not "%RC%"=="0" goto :finetuning_done
if not exist benchmark_results.txt (
  set "RC=1"
  >> "%SUMMARY%" echo cmd=finetuning-copy rc=1 reason=benchmark_results_missing
  echo [ERROR] finetuning benchmark_results.txt missing 1>&2
  goto :finetuning_done
)
copy /Y benchmark_results.txt "%ROOT%\%OUT%\nivarafinetuning.txt" >nul
set "RC=%ERRORLEVEL%"
>> "%SUMMARY%" echo cmd=finetuning-copy rc=%RC%
if not "%RC%"=="0" echo [ERROR] finetuning copy failed with rc=%RC% 1>&2
:finetuning_done
set "LEG_INNER_RC=%RC%"
popd
exit /b %LEG_INNER_RC%

:do_leg_embeddinggemma2
set "F=%OUT%\nivarainference-embeddinggemma2.txt"
>> "%SUMMARY%" echo cmd=embeddinggemma2-cpu line=dotnet run --project samples\NivaraInference -c Release -- embeddinggemma2 benchmark
dotnet run --project samples\NivaraInference -c Release -- embeddinggemma2 benchmark > "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd embeddinggemma2-cpu %RC%
if not "%RC%"=="0" exit /b %RC%
>> "%SUMMARY%" echo cmd=embeddinggemma2-silk line=dotnet run --project samples\NivaraInference -c Release -- embeddinggemma2 benchmark --silk
dotnet run --project samples\NivaraInference -c Release -- embeddinggemma2 benchmark --silk >> "%F%" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd embeddinggemma2-silk %RC%
if not "%RC%"=="0" exit /b %RC%
pushd samples\NivaraInference\Python || (
  >> "%SUMMARY%" echo cmd=embeddinggemma2-pytorch-pushd rc=1
  echo [ERROR] pushd samples\NivaraInference\Python failed 1>&2
  exit /b 1
)
>> "%SUMMARY%" echo cmd=embeddinggemma2-pytorch line=python embeddinggemma2_benchmark.py --model-dir ..\..\data\embeddinggemma2
python embeddinggemma2_benchmark.py --model-dir ..\..\data\embeddinggemma2 >> "%ROOT%\%OUT%\nivarainference-embeddinggemma2.txt" 2>&1
set "RC=%ERRORLEVEL%"
call :log_cmd embeddinggemma2-pytorch %RC%
set "LEG_INNER_RC=%RC%"
popd
exit /b %LEG_INNER_RC%
