# Tests (quick guide)

## Projects
- `tests/Nivara.Tests` (NUnit 4.x): unit/integration + doc/GPU/perf-tagged NUnit tests.
- `tests/Nivara.PerformanceTests` (console): benchmark harness, run via `dotnet run -c Release --project tests/Nivara.PerformanceTests` (not `dotnet test`). Outputs machine-readable JSON with `--json`.
- `tests/Nivara.SimdProbe` (console): kernel/SIMD probe, `dotnet run -c Release --project tests/Nivara.SimdProbe -- <mode>`.

Solution: `Nivara.slnx`. Use **Release** for timing.

## NUnit categories (`Nivara.Tests`)
- `ReleaseReadiness` (most of Docs/*): snippet compilation, ADR index, and citation checks. Run in **Release Readiness** (`workflow_dispatch`) and in CD. Excluded from the PR CI job. The snippet inventory count, the reference resolver, and the coverage pins are not in this category: a new fence or a broken probe-doc link has to fail the PR job, and those checks are file scans, not the compile.
- `Gpu` (`tests/Nivara.Tests/Gpu/*`): device/OpenCL-dependent Silk tests. They must carry `[Category("Gpu")]` and are **not run** in CI or CD. Run locally only on suitable hardware: `--filter "Category=Gpu"`. Device-free CI-safe Silk contract/policy tests (reflection, source-string, static policy checks) live outside `Gpu/` (for example `tests/Nivara.Tests/Silk/`) and must not carry `[Category("Gpu")]`.
- `Performance` (NUnit `[Category("Performance")]`, timing/allocation/slow): **Not run** in CI or CD. Run explicitly when needed: `--filter "Category=Performance"`. Not the same as the `Nivara.PerformanceTests` console harness.

## What runs when (GitHub Actions)
- **CI** (`.github/workflows/ci.yml`, push to `main`/PR): `dotnet test ... --filter "Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu"`. Uploads TRX (`test-durations`).
- **CD** (`.github/workflows/cd.yml`, tag `v*` or dispatch): tests before pack/publish with `--filter "Category!=Performance&Category!=Gpu"` (so **ReleaseReadiness runs in CD**, Gpu/Performance excluded).
- **Release Readiness** (`.github/workflows/release-readiness.yml`): only `Category=ReleaseReadiness`, uploads `release-readiness-durations` TRX. Runs daily at 06:17 UTC (`17 6 * * *`) and on `workflow_dispatch`. The schedule runs from `main` only, after the workflow file is on that branch. GitHub may delay it; minute 17 avoids the top of the hour.

## Performance benchmarks (release evidence) vs NUnit `Performance`
- NUnit `Performance` tests: excluded from CI/CD; no committed release artefacts from workflows. Run locally only if you choose.
- Console/sample benchmarks (RELEASING Step 5): `Nivara.PerformanceTests`, NivaraIncident/Inference/FineTuning as documented. **Release Readiness workflow does not run these.**
- **Artefacts (committed):** `release/vX.Y.Z/` holds canonical evidence (e.g. `nivara-perf.json` from `Nivara.PerformanceTests`, sample `.txt/.csv`, `run-summary.txt`, `status.txt`). `release/vCurrent/` is mutable staging. See `RELEASING.md` “Benchmark artefact policy”.

## Quick commands
```powershell
# Default (CI-like)
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu"

# ReleaseReadiness only
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "Category=ReleaseReadiness"

# Gpu only (hardware)
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "Category=Gpu"

# NUnit Performance only
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "Category=Performance"

# Core perf harness (JSON for release artefacts)
dotnet run -c Release --project tests/Nivara.PerformanceTests -- --json release/vX.Y.Z/nivara-perf.json --runs 3
```

See also: `AGENTS.md`, `RELEASING.md`, `tests/Nivara.PerformanceTests/README.md`.