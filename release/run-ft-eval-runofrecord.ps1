param(
  [ValidateSet('preflight','smoke','full')]
  [string]$Mode = 'preflight',
  [string]$RepoRoot = '',
  [switch]$Force
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Resolve-RepoRoot {
  param([string]$Requested)
  if ([string]::IsNullOrWhiteSpace($Requested)) {
    return (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
  }
  return (Resolve-Path $Requested).Path
}

function Ensure-Dir([string]$Path) {
  if (-not (Test-Path -LiteralPath $Path)) { New-Item -ItemType Directory -Path $Path -Force | Out-Null }
}

function Write-Utf8([string]$Path, [string]$Content) {
  $dir = Split-Path -Parent $Path
  if ($dir) { Ensure-Dir $dir }
  [System.IO.File]::WriteAllText($Path, $Content, [System.Text.UTF8Encoding]::new($false))
}

function Append-Line([string]$Path, [string]$Line) {
  $dir = Split-Path -Parent $Path
  if ($dir) { Ensure-Dir $dir }
  [System.IO.File]::AppendAllText($Path, $Line + [Environment]::NewLine, [System.Text.UTF8Encoding]::new($false))
}

function Get-UtcNow { return [DateTime]::UtcNow.ToString('o') }

function Get-Sha256([string]$Path) {
  if (-not (Test-Path -LiteralPath $Path)) { return $null }
  return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Assert-LastExit([string]$What) {
  if ($LASTEXITCODE -ne 0) { throw "$What failed with exit code $LASTEXITCODE" }
}

function Read-Json([string]$Path) {
  return (Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json)
}

function Test-NonEmptyFile([string]$Path) {
  return (Test-Path -LiteralPath $Path) -and ((Get-Item -LiteralPath $Path).Length -gt 0)
}

$repo = Resolve-RepoRoot $RepoRoot
Set-Location $repo

$outRoot = Join-Path $repo 'release\vCurrent\ft-eval-runofrecord'
$preflightDir = Join-Path $outRoot 'preflight'
$smokeDir = Join-Path $outRoot 'smoke'
$runDir = Join-Path $outRoot 'run'
$summaryPath = Join-Path $outRoot 'run-summary.txt'
$statusPath = Join-Path $outRoot 'status.txt'

$dotnet = 'dotnet'
$project = 'samples/NivaraFineTuning/NivaraFineTuning.csproj'
$modelDir = 'samples/data/qwen2.5-0.5b-instruct'
$trainData = 'samples/data/worklog/train.jsonl'
$testData = 'samples/data/worklog/test.jsonl'
$provenance = 'samples/data/worklog/provenance.json'

function Test-StepDone([string]$Name) {
  if ($Force) { return $false }
  if (-not (Test-Path -LiteralPath $summaryPath)) { return $false }
  $content = Get-Content -LiteralPath $summaryPath -Raw
  return $content.Contains("STEP=$Name STATUS=PASS")
}

function Mark-Step([string]$Name, [string]$Status, [string]$Details) {
  Append-Line $summaryPath "STEP=$Name STATUS=$Status UTC=$(Get-UtcNow) $Details"
}

function Invoke-DotNetRunStep {
  param(
    [string]$Name,
    [string]$WorkDir,
    [string[]]$DotNetArgs,
    [string[]]$ExpectedFiles
  )

  if (Test-StepDone $Name) {
    Write-Host "SKIP $Name (already PASS; use -Force to rerun)"
    return
  }

  Ensure-Dir $WorkDir
  $logPath = Join-Path $WorkDir 'console.log'
  $cmdPath = Join-Path $WorkDir 'command.txt'
  $cmdLine = "$dotnet " + (($DotNetArgs | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' ')
  Write-Utf8 $cmdPath "UTC=$(Get-UtcNow)`nCWD=$repo`n$cmdLine`n"
  Append-Line $summaryPath "STEP=$Name STATUS=START UTC=$(Get-UtcNow) log=$logPath"

  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  Push-Location $repo
  try {
    & $dotnet @DotNetArgs *> $logPath
    $exit = $LASTEXITCODE
  } finally {
    Pop-Location
  }
  $sw.Stop()

  if ($exit -ne 0) {
    Mark-Step $Name 'FAIL' "exit=$exit elapsedMs=$($sw.ElapsedMilliseconds) log=$logPath"
    throw "Step $Name failed with exit code $exit. See $logPath"
  }

  foreach ($f in $ExpectedFiles) {
    if (-not (Test-NonEmptyFile $f)) {
      Mark-Step $Name 'FAIL' "exit=0 missing_or_empty=$f log=$logPath"
      throw "Step $Name produced missing/empty artifact: $f"
    }
  }

  Mark-Step $Name 'PASS' "exit=0 elapsedMs=$($sw.ElapsedMilliseconds) log=$logPath"
  Write-Host "PASS $Name ($($sw.ElapsedMilliseconds) ms)"
}

function Invoke-Preflight {
  Ensure-Dir $preflightDir
  $envPath = Join-Path $preflightDir 'env.txt'
  $stamp = Get-UtcNow
  $gitCommit = (& git rev-parse HEAD 2>$null)
  $gitStatus = (& git status --short 2>$null) -join "`n"
  $dotnetInfo = (& dotnet --info 2>$null) -join "`n"

  $required = @(
    $modelDir,
    (Join-Path $modelDir 'config.json'),
    (Join-Path $modelDir 'tokenizer.json'),
    (Join-Path $modelDir 'vocab.json'),
    (Join-Path $modelDir 'merges.txt'),
    (Join-Path $modelDir 'model.safetensors'),
    $trainData,
    $testData,
    $provenance
  )
  $missing = @($required | Where-Object { -not (Test-Path -LiteralPath $_) })
  if ($missing.Count -gt 0) {
    throw "Preflight missing required files:`n$($missing -join "`n")"
  }

  $modelSize = (Get-Item -LiteralPath (Join-Path $modelDir 'model.safetensors')).Length
  $trainLines = (Get-Content -LiteralPath $trainData).Count
  $testLines = (Get-Content -LiteralPath $testData).Count
  $provHash = (Read-Json $provenance).provenanceHash

  $body = @(
    "UTC=$stamp",
    "REPO=$repo",
    "GIT_COMMIT=$gitCommit",
    "GIT_STATUS=",
    $gitStatus,
    "MODEL_DIR=$modelDir",
    "MODEL_SAFETENSORS_BYTES=$modelSize",
    "TRAIN_LINES=$trainLines",
    "TEST_LINES=$testLines",
    "DATASET_PROVENANCE_HASH=$provHash",
    "DOTNET_INFO=",
    $dotnetInfo
  ) -join "`n"
  Write-Utf8 $envPath $body

  if ($modelSize -lt 900000000) { throw "Preflight: model.safetensors looks too small ($modelSize bytes)" }
  if ($trainLines -ne 351) { throw "Preflight: expected 351 train lines, got $trainLines" }
  if ($testLines -ne 99) { throw "Preflight: expected 99 test lines, got $testLines" }
  if ([string]::IsNullOrWhiteSpace([string]$provHash)) { throw "Preflight: dataset provenance hash missing" }

  Copy-Item -LiteralPath $provenance -Destination (Join-Path $preflightDir 'provenance.json') -Force

  # Build once (Release) so full/smoke can use --no-build.
  $buildLog = Join-Path $preflightDir 'build.log'
  Push-Location $repo
  try {
    & $dotnet build 'Nivara.slnx' -c Release *> $buildLog
    $buildExit = $LASTEXITCODE
  } finally {
    Pop-Location
  }
  if ($buildExit -ne 0) {
    Append-Line $summaryPath "STEP=preflight STATUS=FAIL UTC=$(Get-UtcNow) build_exit=$buildExit log=$buildLog"
    throw "Preflight build failed with exit code $buildExit. See $buildLog"
  }

  Append-Line $summaryPath "STEP=preflight STATUS=PASS UTC=$(Get-UtcNow) commit=$gitCommit modelBytes=$modelSize train=$trainLines test=$testLines provenance=$provHash build=PASS"
  Write-Host "PASS preflight (build ok)"
}

function Assert-Report([string]$Path, [string]$Mode, [bool]$ExpectAdapted) {
  $r = Read-Json $Path
  if ($null -eq $r) { throw "Report is not valid JSON: $Path" }
  if ($r.mode -ne $Mode) { throw "Report mode mismatch in ${Path}: $($r.mode)" }
  if ([string]::IsNullOrWhiteSpace([string]$r.datasetProvenanceHash)) { throw "Report missing datasetProvenanceHash: $Path" }
  if ([string]::IsNullOrWhiteSpace([string]$r.commandLine)) { throw "Report missing commandLine: $Path" }
  if ([string]::IsNullOrWhiteSpace([string]$r.timestampUtc)) { throw "Report missing timestampUtc: $Path" }
  if ($null -eq $r.baseWorklogMetrics) { throw "Report missing baseWorklogMetrics: $Path" }
  if ($ExpectAdapted -and $null -eq $r.adaptedWorklogMetrics) { throw "Report missing adaptedWorklogMetrics: $Path" }
  if ($ExpectAdapted -and [string]::IsNullOrWhiteSpace([string]$r.adapterSha256)) { throw "Report missing adapterSha256: $Path" }
}

function Invoke-Smoke {
  if (-not (Test-Path -LiteralPath $summaryPath)) { Write-Utf8 $summaryPath "RUN=ft-eval-runofrecord MODE=smoke START_UTC=$(Get-UtcNow)" }
  if (-not (Test-StepDone 'preflight')) { Invoke-Preflight } else {
    # Preflight previously passed, but ensure Release build is current (smoke/full may follow a code fix).
    $buildLog = Join-Path $preflightDir 'build.log'
    Push-Location $repo
    try { & $dotnet build 'Nivara.slnx' -c Release *> $buildLog; $buildExit = $LASTEXITCODE } finally { Pop-Location }
    if ($buildExit -ne 0) { throw "Build failed with exit code $buildExit. See $buildLog" }
    Write-Host "Build OK (preflight already PASS)"
  }

  $s1 = Join-Path $smokeDir 'ft-eval-smoke'
  Invoke-DotNetRunStep -Name 'smoke-ft-eval' -WorkDir $s1 -ExpectedFiles @(
    (Join-Path $s1 'ft-eval-report.json'),
    (Join-Path $s1 'ft-eval-report.md'),
    (Join-Path $s1 'eval-cases.jsonl'),
    (Join-Path $s1 'console.log')
  ) -DotNetArgs @(
    'run','-c','Release','--no-build','--project',$project,'--','--mode','ft-eval',
    '--model-dir',$modelDir,
    '--test-data',$testData,
    '--template','qwen','--max-new-tokens','128','--max-examples','1',
    '--silk','--precision','native',
    '--per-case-out',(Join-Path $s1 'eval-cases.jsonl'),
    '--out-dir',$s1
  )
  Assert-Report (Join-Path $s1 'ft-eval-report.json') 'ft-eval' $false

  $s2 = Join-Path $smokeDir 'ft-lora-smoke'
  Invoke-DotNetRunStep -Name 'smoke-ft-lora' -WorkDir $s2 -ExpectedFiles @(
    (Join-Path $s2 'ft-lora-report.json'),
    (Join-Path $s2 'ft-lora-report.md'),
    (Join-Path $s2 'lora-adapter.json'),
    (Join-Path $s2 'eval-cases.base.jsonl'),
    (Join-Path $s2 'eval-cases.adapted.jsonl'),
    (Join-Path $s2 'console.log')
  ) -DotNetArgs @(
    'run','-c','Release','--no-build','--project',$project,'--','--mode','ft-lora',
    '--model-dir',$modelDir,
    '--train-data',$trainData,
    '--val-data',$testData,
    '--template','qwen','--epochs','1','--max-len','128','--max-examples','1',
    '--rank','8','--alpha','16','--targets','q,v','--seed','42',
    '--silk','--precision','native','--max-new-tokens','128',
    '--per-case-out',(Join-Path $s2 'eval-cases.jsonl'),
    '--out-dir',$s2
  )
  Assert-Report (Join-Path $s2 'ft-lora-report.json') 'ft-lora' $true

  Append-Line $summaryPath "SMOKE=PASS UTC=$(Get-UtcNow)"
  Write-Host "SMOKE PASS. Inspect artifacts under $smokeDir before running full mode."
}

function Invoke-Full {
  if (Test-Path -LiteralPath $statusPath) { Remove-Item -LiteralPath $statusPath -Force }
  if (-not (Test-Path -LiteralPath $summaryPath)) { Write-Utf8 $summaryPath "RUN=ft-eval-runofrecord MODE=full START_UTC=$(Get-UtcNow)" }
  if (-not (Test-StepDone 'preflight')) { Invoke-Preflight } else {
    # Preflight previously passed, but ensure Release build is current (smoke/full may follow a code fix).
    $buildLog = Join-Path $preflightDir 'build.log'
    Push-Location $repo
    try { & $dotnet build 'Nivara.slnx' -c Release *> $buildLog; $buildExit = $LASTEXITCODE } finally { Pop-Location }
    if ($buildExit -ne 0) { throw "Build failed with exit code $buildExit. See $buildLog" }
    Write-Host "Build OK (preflight already PASS)"
  }

  $r1 = Join-Path $runDir '01-baseline-eval'
  Invoke-DotNetRunStep -Name 'full-baseline-eval' -WorkDir $r1 -ExpectedFiles @(
    (Join-Path $r1 'ft-eval-report.json'),
    (Join-Path $r1 'ft-eval-report.md'),
    (Join-Path $r1 'eval-cases.jsonl'),
    (Join-Path $r1 'console.log')
  ) -DotNetArgs @(
    'run','-c','Release','--no-build','--project',$project,'--','--mode','ft-eval',
    '--model-dir',$modelDir,
    '--test-data',$testData,
    '--template','qwen','--max-new-tokens','128',
    '--silk','--precision','native',
    '--per-case-out',(Join-Path $r1 'eval-cases.jsonl'),
    '--out-dir',$r1
  )
  Assert-Report (Join-Path $r1 'ft-eval-report.json') 'ft-eval' $false

  $r2 = Join-Path $runDir '02-lora-train-eval'
  Invoke-DotNetRunStep -Name 'full-lora-train-eval' -WorkDir $r2 -ExpectedFiles @(
    (Join-Path $r2 'ft-lora-report.json'),
    (Join-Path $r2 'ft-lora-report.md'),
    (Join-Path $r2 'lora-adapter.json'),
    (Join-Path $r2 'eval-cases.base.jsonl'),
    (Join-Path $r2 'eval-cases.adapted.jsonl'),
    (Join-Path $r2 'console.log')
  ) -DotNetArgs @(
    'run','-c','Release','--no-build','--project',$project,'--','--mode','ft-lora',
    '--model-dir',$modelDir,
    '--train-data',$trainData,
    '--val-data',$testData,
    '--template','qwen','--epochs','3','--max-len','256',
    '--rank','8','--alpha','16','--targets','q,v','--seed','42',
    '--silk','--precision','native','--max-new-tokens','128',
    '--per-case-out',(Join-Path $r2 'eval-cases.jsonl'),
    '--out-dir',$r2
  )
  Assert-Report (Join-Path $r2 'ft-lora-report.json') 'ft-lora' $true

  # Final validation summary
  $baseline = Read-Json (Join-Path $r1 'ft-eval-report.json')
  $lora = Read-Json (Join-Path $r2 'ft-lora-report.json')
  $adapter = Join-Path $r2 'lora-adapter.json'
  $adapterSha = Get-Sha256 $adapter
  if ($adapterSha -ne [string]$lora.adapterSha256) { throw "Adapter SHA256 mismatch: file=$adapterSha report=$($lora.adapterSha256)" }
  if ([int]$baseline.baseWorklogMetrics.caseSuccessTotal -ne 99) { throw "Baseline caseSuccessTotal expected 99" }
  if ([int]$lora.adaptedWorklogMetrics.caseSuccessTotal -ne 99) { throw "Adapted caseSuccessTotal expected 99" }

  $summary = @(
    "RESULT=PASS",
    "UTC=$(Get-UtcNow)",
    "GIT_COMMIT=$(& git rev-parse HEAD)",
    "DATASET_PROVENANCE_HASH=$($baseline.datasetProvenanceHash)",
    "BASELINE_CASE_SUCCESS=$($baseline.baseWorklogMetrics.caseSuccessCorrect)/$($baseline.baseWorklogMetrics.caseSuccessTotal)",
    "BASELINE_CASE_SUCCESS_RATE=$($baseline.baseWorklogMetrics.caseSuccessRate)",
    "ADAPTED_CASE_SUCCESS=$($lora.adaptedWorklogMetrics.caseSuccessCorrect)/$($lora.adaptedWorklogMetrics.caseSuccessTotal)",
    "ADAPTED_CASE_SUCCESS_RATE=$($lora.adaptedWorklogMetrics.caseSuccessRate)",
    "ADAPTER_SHA256=$adapterSha",
    "BASELINE_REPORT=$r1\ft-eval-report.json",
    "LORA_REPORT=$r2\ft-lora-report.json"
  ) -join "`n"
  Append-Line $summaryPath $summary
  Write-Utf8 $statusPath "PASS`nUTC=$(Get-UtcNow)`nCOMMIT=$(& git rev-parse HEAD)`n"
  Write-Host "FULL RUN PASS. See $summaryPath"
}

Ensure-Dir $outRoot
if (-not (Test-Path -LiteralPath $summaryPath)) {
  Write-Utf8 $summaryPath "RUN=ft-eval-runofrecord START_UTC=$(Get-UtcNow) REPO=$repo"
}

switch ($Mode) {
  'preflight' { if (Test-Path -LiteralPath $statusPath) { Remove-Item -LiteralPath $statusPath -Force }; Invoke-Preflight }
  'smoke'     { if (Test-Path -LiteralPath $statusPath) { Remove-Item -LiteralPath $statusPath -Force }; Invoke-Smoke }
  'full'      { Invoke-Full }
}
