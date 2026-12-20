# Issue 1978: Consolidate sample CLI process helpers

## GitHub issues log

- [ ] #1978 — consolidate duplicated sample CLI process helpers into a shared test utility (this task)

## Problem

Six test fixtures duplicate the same sample-CLI process plumbing (resolve sample DLL, create empty temp working dir, spawn `dotnet <dll>`, capture stdout/stderr/exit, canary-calibrated timeout). Issue #1978 named 3 copies; code-memory `SymbolRecord` shows 6 `ResolveDllPath` copies:

- `tests/Nivara.Tests/Samples/ClassifierCliArgumentTests.cs` — `ResolveDllPath`, `Run`, canary timeout, calibrated.
- `tests/Nivara.Tests/Gpu/GpuClassifierCliParityTests.cs` — `ResolveDllPath`, `Run`, canary timeout (canary discards stdout/stderr tasks and ignores `WaitForExit` return), JSON parse.
- `tests/Nivara.Tests/Gpu/SilkCliParitySmokeTests.cs` — `ResolveDllPath`, `RunProcess`/`RunCli`, fixed timeouts, duration + metadata capture.
- `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` — `ResolveDllPath`, `Run`, canary timeout + `NIVARA_CLI_TIMEOUT_MS` / `NIVARA_CLI_TIMEOUT_MULTIPLIER` overrides.
- `tests/Nivara.Tests/FineTuning/FineTuningCliArgumentTests.cs` — `ResolveDllPath`, `Run`, fixed 120s timeout.
- `tests/Nivara.Tests/NivaraChat/NivaraChatCliArgumentTests.cs` — `ResolveDllPath`, `Run`, fixed 120s timeout.

Drift risk (already visible): timeout calibration/freshness handling differs, and `GpuClassifierCliParityTests.MeasureCanary` mishandles async output/exit. Issue comment also asks for an actionable "build the sample first" / DLL freshness check.

## Decision (established-way check)

The repo's established "Nivara.Samples" pattern (`samples/Nivara.Samples` library referenced by `tests/Nivara.Tests`, `InternalsVisibleTo` for tests) is for promoting reusable *in-process* sample/domain logic so tests can call it directly. These fixtures are intentionally process-level CLI contract/end-to-end tests (they assert real `dotnet <sample.dll>` exit code + stderr/stdout / shipped command JSON). The duplicated code is test infrastructure, not sample product logic. Therefore the helper belongs in `tests/Nivara.Tests` (as #1978 proposes), not in `Nivara.Samples`. Moving arg parsing into `Nivara.Samples` would be a different refactor and would not replace the end-to-end process tests.

## Proposed changes

1. **Add `tests/Nivara.Tests/SampleCliProcess.cs`** (namespace `Nivara.Tests`) — one authoritative helper:
   - `readonly record struct SampleCliResult(int ExitCode, string StdOut, string StdErr, long DurationMs)` (duration included for Silk smoke).
   - `ResolveDllPath(string dllName)` — check `AppContext.BaseDirectory`, then probe `samples/<name>/bin/{Release,Debug}/net11.0/<dll>`; throw/file-missing message that is actionable ("build the sample / build Nivara.slnx -c Release").
   - `CreateEmptyWorkingDirectory(string prefix)` + cleanup helper.
   - `Run(string dllPath, string workingDirectory, int timeoutMs, params string[] args)` returning `SampleCliResult`; drains stdout/stderr async, kills process tree on timeout, returns duration.
   - `MeasureCanaryMs(string dllPath, string workingDirectory, int timeoutMs = 60_000)` — runs `--help` canary, returns elapsed ms.
   - `CalibratedTimeoutMs(string dllPath, string workingDirectory, int floorMs = 30_000, int multiplier = 10)` honoring `NIVARA_CLI_TIMEOUT_MS` (absolute floor override) and `NIVARA_CLI_TIMEOUT_MULTIPLIER` (scale) so Inference semantics are preserved.
   - Freshness/actionable failure: `ResolveDllPath` error message names the DLL + tells user to build the sample/solution (satisfies the issue comment's actionable message; no timestamp heuristic in v1 to keep it simple/deterministic).

2. **Migrate the 6 fixtures** to use the helper; keep fixture-specific concerns local:
   - `ClassifierCliArgumentTests`: use helper resolve/create/run/calibrate; keep assertions and `[OneTimeSetUp]`/`[OneTimeTearDown]` shape.
   - `InferenceCliArgumentTests`: keep env-var override semantics via helper; keep all arg-surface tests/messages unchanged.
   - `FineTuningCliArgumentTests`: use helper resolve/create/run (fixed timeout ok, or calibrated - pick consistent simple option); keep `FindRepoRoot` (it is fixture-specific, reads README) and assertions unchanged.
   - `NivaraChatCliArgumentTests`: same as FineTuning.
   - `GpuClassifierCliParityTests`: use helper; keep `[Category("Gpu")]`, ignore-on-no-GPU, JSON parsing/assertions local; fix the canary drift by using helper.
   - `SilkCliParitySmokeTests`: use helper for `ResolveDllPath`/`CreateEmptyWorkingDirectory`/core process run where it fits, but keep its rich metadata capture, JSON report, git/checkpoint helpers, `RunSmokeCore`/`RunPairedParity` logic, and category/ignore rules local. (Avoid forcing a lossy abstraction on the most complex fixture.)

3. **No production/sample code changes.** No `Nivara.Samples` change.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before pushing / as needed).
- Targeted tests (ask/confirm not needed per targeted-tests rule; do not run full suite unprompted):
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~ClassifierCliArgumentTests|FullyQualifiedName~InferenceCliArgumentTests|FullyQualifiedName~FineTuningCliArgumentTests|FullyQualifiedName~NivaraChatCliArgumentTests"`
- GPU fixtures (`GpuClassifierCliParityTests`, `SilkCliParitySmokeTests`) are `[Category("Gpu")]` and may ignore without device/checkpoints; build + targeted run is still useful where environment allows, but do not block on unavailable GPU.
- Build: `dotnet build Nivara.slnx -c Release`.

## Planned commits

1. `docs: plan sample CLI process helper consolidation in TODO.md`
2. `test: add shared SampleCliProcess helper for sample CLI tests`
3. `test: migrate sample CLI fixtures to shared SampleCliProcess helper`
4. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## Blast radius

- Test-only. New file `tests/Nivara.Tests/SampleCliProcess.cs`; edits limited to the 6 listed test fixtures.
- No public API, no src/Nivara, no src/Nivara.Extensions, no samples, no docs (other than TODO plan lifecycle).
- Risk: behavior drift in timeout/calibration semantics for Inference fixture (has env overrides) and in Silk smoke (needs duration). Mitigated by preserving Inference override behavior in helper and keeping Silk smoke's reporting logic local.
- Existing tests are the guardrail; targeted CLI arg tests confirm no regressions.

## Deferred/follow-up

- None identified now. If DLL-freshness timestamp checking is wanted beyond actionable message, capture as a follow-up issue during execution.
