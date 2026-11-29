@echo off
REM Nivara Fine-Tuning Timing Benchmark
REM Usage: benchmark_timing.cmd [examples=100] [batch_size=2] [epochs=1]
REM
REM Compares PyTorch vs Nivara fine-tuning timing on a subset of SST-2.
REM
REM Results are written to benchmark_results.txt

set "EXAMPLES=%~1"
set "BATCH_SIZE=%~2"
set "EPOCHS=%~3"
if "%EXAMPLES%"=="" set "EXAMPLES=100"
if "%BATCH_SIZE%"=="" set "BATCH_SIZE=2"
if "%EPOCHS%"=="" set "EPOCHS=1"

echo Nivara Fine-Tuning Benchmark > benchmark_results.txt
echo %DATE% %TIME% >> benchmark_results.txt
echo examples=%EXAMPLES% batch_size=%BATCH_SIZE% epochs=%EPOCHS% >> benchmark_results.txt
echo Machine: %COMPUTERNAME% %PROCESSOR_IDENTIFIER% >> benchmark_results.txt
echo. >> benchmark_results.txt

REM --- PyTorch baseline ---
echo [PyTorch] Starting...
echo. >> benchmark_results.txt
echo === PyTorch === >> benchmark_results.txt
python Python\benchmark_timing.py --epochs %EPOCHS% --batch-size %BATCH_SIZE% --max-examples %EXAMPLES% >> benchmark_results.txt 2>&1
set "PY_RC=%ERRORLEVEL%"
echo PyTorch exit code: %PY_RC% >> benchmark_results.txt
if not "%PY_RC%"=="0" echo [ERROR] PyTorch benchmark failed with rc=%PY_RC% 1>&2
echo. >> benchmark_results.txt

echo ======================== >> benchmark_results.txt
echo. >> benchmark_results.txt

REM --- Nivara baseline ---
echo [Nivara] Starting...
echo === Nivara === >> benchmark_results.txt
dotnet run --project ..\..\samples\NivaraFineTuning -c Release -- --mode train --epochs %EPOCHS% --batch-size %BATCH_SIZE% --max-examples %EXAMPLES% >> benchmark_results.txt 2>&1
set "NIV_RC=%ERRORLEVEL%"
echo Nivara exit code: %NIV_RC% >> benchmark_results.txt
if not "%NIV_RC%"=="0" echo [ERROR] Nivara benchmark failed with rc=%NIV_RC% 1>&2

echo. >> benchmark_results.txt
echo ======================== >> benchmark_results.txt
echo. >> benchmark_results.txt

REM --- Nivara (Silk/OpenCL) baseline ---
echo [Nivara Silk] Starting...
echo === Nivara (Silk/OpenCL) === >> benchmark_results.txt
dotnet run --project ..\..\samples\NivaraFineTuning -c Release -- --mode train --silk --epochs %EPOCHS% --batch-size %BATCH_SIZE% --max-examples %EXAMPLES% >> benchmark_results.txt 2>&1
set "SILK_RC=%ERRORLEVEL%"
echo Nivara Silk exit code: %SILK_RC% >> benchmark_results.txt
if not "%SILK_RC%"=="0" echo [ERROR] Nivara Silk benchmark failed with rc=%SILK_RC% 1>&2

echo. >> benchmark_results.txt
if not "%PY_RC%"=="0" exit /b %PY_RC%
if not "%NIV_RC%"=="0" exit /b %NIV_RC%
if not "%SILK_RC%"=="0" exit /b %SILK_RC%
echo Done. Results written to benchmark_results.txt
