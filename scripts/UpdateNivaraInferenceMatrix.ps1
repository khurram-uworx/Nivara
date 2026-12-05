param()
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$readmePath = Join-Path $repoRoot "samples\NivaraInference\README.md"
$beginMarker = "<!-- nivara-inference-matrix:begin -->"
$endMarker = "<!-- nivara-inference-matrix:end -->"

if (!(Test-Path $readmePath)) { throw "README not found: $readmePath" }

$generated = dotnet run --project (Join-Path $repoRoot "samples\NivaraInference\NivaraInference.csproj") -c Release -- matrix --markdown
if ($LASTEXITCODE -ne 0) { throw "Matrix generator failed with exit code $LASTEXITCODE" }

# Normalize line endings to LF in memory, then write with the repo's preferred style
$generated = $generated -replace "`r`n", "`n"
$generated = $generated.TrimEnd("`n", "`r")

$content = Get-Content $readmePath -Raw
$content = $content -replace "`r`n", "`n"
$beginIdx = $content.IndexOf($beginMarker)
$endIdx = $content.IndexOf($endMarker)
if ($beginIdx -lt 0) { throw "Begin marker not found in README" }
if ($endIdx -lt 0) { throw "End marker not found in README" }
if ($endIdx -lt $beginIdx) { throw "End marker appears before begin marker" }

$before = $content.Substring(0, $beginIdx)
$after = $content.Substring($endIdx + $endMarker.Length)
# Ensure proper spacing
$newContent = $before + $beginMarker + "`n" + $generated + "`n" + $endMarker + $after

# Write back as UTF-8 without BOM, LF line endings
[System.IO.File]::WriteAllText($readmePath, $newContent, (New-Object System.Text.UTF8Encoding($false)))
Write-Host "Updated matrix in $readmePath"
