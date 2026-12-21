# Sample CLI process follow-ups (#1991, #1992)

## GitHub issues log

- [ ] #1991 — unify `SilkCliParitySmokeTests.RunProcess` with `SampleCliProcess` (created before this plan; follow-up to #1978/#1990)
- [ ] #1992 — add stale-sample-DLL freshness check to `SampleCliProcess` (created before this plan; follow-up to #1978/#1990)

> Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in this log. Do not rely on memory or wait until the end of the plan.

## Problem

PR #1990 (#1978) consolidated sample CLI process plumbing into `tests/Nivara.Tests/SampleCliProcess.cs` and migrated 6 fixtures. Two follow-ups remain in the same area:

- **#1991:** `tests/Nivara.Tests/Gpu/SilkCliParitySmokeTests.cs` still owns a generic `RunProcess(fileName, args, workingDirectory, timeoutMs)` (`:117-142`) used for non-sample commands (`dotnet --version` at `:111`, `git ...` at `:148`/`ResolveGit`) and for the CLI (`RunCli` at `:241-242`). It duplicates the core process start / async stdout+stderr drain / timeout-kill / exit-capture logic now owned by `SampleCliProcess.Run` (`SampleCliProcess.cs:54-85`). `SampleCliProcess.Run` is sample-DLL-specific (`dotnet <dll>`) and cannot serve git/dotnet-version callers.
- **#1992:** `SampleCliProcess.ResolveDllPath` (`:10-25`) returns an existing DLL (in-bin, then `samples/{sample}/bin/{Release|Debug}/net11.0`) without freshness validation; `AssertBuilt` (`:27-35`) checks existence only. A stale DLL can be picked up silently and produce false pass/fail. #1978's comment explicitly asked for "ideally checking timestamp against sources, or building it"; PR #1990 delivered the actionable missing-DLL message but not the timestamp check.

## Grounding (G1) / decisions to confirm

- Code-memory MCP: confirmed symbols `Nivara.Tests.SampleCliProcess` (Class, `tests/Nivara.Tests/SampleCliProcess.cs:8-110`) and `Nivara.Tests.Gpu.SilkCliParitySmokeTests.RunProcess(...)` (`tests/Nivara.Tests/Gpu/SilkCliParitySmokeTests.cs:117-142`). No indexed relationship edges for these test symbols; grep confirms 6 fixture references.
- No new/unstable .NET tensor/vector/BFloat16 API surface involved (test process plumbing only). microsoft-learn grounding not applicable beyond standard `System.Diagnostics.Process` behavior already used.
- Decisions / red flags (small blast radius, proposed defaults):
  1. **Generic helper shape (#1991):** add `SampleCliProcess.RunProcess(string fileName, string workingDirectory, int timeoutMs, params string[] args)` returning `SampleCliResult`; make `Run(dllPath, workingDirectory, timeoutMs, params string[] args)` delegate through it (builds `dotnet <dllPath> args`). Keeps sample convenience; unifies drain/timeout/kill. Name `RunProcess` matches issue text.
  2. **Timeout/detail normalization (#1991):** current formats differ (`SampleCliProcess`: `"TIMEOUT\n" + stderr`, exit -1; Silk: `stderr + "\n<timed out>"`, exit -1). Preserve exit -1 and preserved captured stdout/stderr; normalize to one clear format in the shared helper (`"TIMEOUT\n" + stderr` keeps the marker prominent and preserves stderr). No existing test asserts the exact timeout string. Silk smoke behavior/metadata capture remains local.
  3. **Silk bespoke exists-assert (#1992 coverage):** migrate `SilkCliParitySmokeTests.SetUp`'s `File.Exists(DllPath)` assert to `SampleCliProcess.AssertBuilt(DllPath)` so freshness applies to all 6 fixtures. Message becomes the standard actionable one (names sample + build command); this is consistent with #1990's intent.
  4. **Freshness hook (#1992):** check in `AssertBuilt` (after existence passes) via a helper e.g. `AssertFresh(dllPath)`. Determine sample name from DLL filename; locate sample project dir by probing `samples/{sampleName}` relative to `AppContext.BaseDirectory` (same base used by `ResolveDllPath`). Consider newest `LastWriteTimeUtc` among `*.cs` and `*.csproj` under that sample dir (recursive) as "source input". If the sample source dir cannot be found, skip freshness check (no false failure). If DLL is older than newest source input, fail with actionable message naming sample, dll path, newest source path/time, and suggested build command (`dotnet build samples/{sampleName}/{sampleName}.csproj -c Release` / solution). No auto-build. No deep transitive dependency scan. No env opt-out initially.
  5. **Transitive staleness limitation (accepted):** a stale `Nivara`/`Nivara.Extensions` dependency rebuilt without touching sample sources is not detected by source timestamp comparison. This is the cheap/deterministic tradeoff the issue allows; follow-up only if needed.

## Blast radius

- **Code changed:** `tests/Nivara.Tests/SampleCliProcess.cs` (new generic run helper + freshness check/helpers); `tests/Nivara.Tests/Gpu/SilkCliParitySmokeTests.cs` (use shared generic runner + `AssertBuilt`).
- **Behavior surface:** all 6 sample-CLI fixtures that call `SampleCliProcess` (`ClassifierCliArgumentTests`, `InferenceCliArgumentTests`, `FineTuningCliArgumentTests`, `NivaraChatCliArgumentTests`, `GpuClassifierCliParityTests`, `SilkCliParitySmokeTests`). Fixture-specific categories/ignore rules/timeouts/JSON assertions remain local.
- **Not changed:** no product code, no public API, no sample code, no build/CI config, no docs outside TODO/commit messages.
- **Risk:** freshness false-positives if source discovery is wrong; mitigated by "skip when sample source dir not found" and by limiting inputs to sample project `*.cs`/`*.csproj`. Timeout-message normalization is not asserted by tests.

## Proposed changes

1. `SampleCliProcess.cs`
   - Add `RunProcess(string fileName, string workingDirectory, int timeoutMs, params string[] args)` returning `SampleCliResult` with the existing safe drain/timeout/kill behavior.
   - Make `Run(...)` delegate to `RunProcess("dotnet", workingDirectory, timeoutMs, [dllPath, ..args])` (or equivalent).
   - Add freshness validation used by `AssertBuilt`:
     - resolve sample project dir (`samples/{sampleName}`) from base dir;
     - if missing, return;
     - find newest source (`*.cs`, `*.csproj`, recursive) under sample project dir;
     - if DLL last-write UTC < newest source last-write UTC, `Assert.Fail` with actionable rebuild message.
   - Keep helpers small/internal; no fixture-specific policy.
2. `SilkCliParitySmokeTests.cs`
   - Replace bespoke `RunProcess` with `SampleCliProcess.RunProcess`.
   - Replace bespoke DLL exists-assert with `SampleCliProcess.AssertBuilt(DllPath)`.
   - Keep `RunCli` local (composes dotnet + dll path + working-dir default) but call shared helper.
   - Keep metadata/reporting/ignore/timeout values local.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit / before PR).
- `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release`
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~ClassifierCliArgumentTests|FullyQualifiedName~InferenceCliArgumentTests|FullyQualifiedName~FineTuningCliArgumentTests|FullyQualifiedName~NivaraChatCliArgumentTests|FullyQualifiedName~GpuClassifierCliParityTests|FullyQualifiedName~SilkCliParitySmokeTests"`
  - Note: GPU fixtures may be ignored/skipped on machines without required GPU/checkpoints; that is existing behavior. Do not run the full suite unprompted.
- G2: review branch-as-a-whole and branch-vs-TODO; confirm `DocsCoveragePins` unaffected (no docs/citation changes).

## Planned commits

1. `docs: plan sample CLI process follow-ups in TODO.md`
2. `test: unify Silk CLI smoke process runner with SampleCliProcess` (#1991)
3. `test: fail on stale sample CLI DLLs` (#1992) (may be combined with 2 if the change is one logical unit; prefer separate if review clarity benefits)
4. `docs: remove TODO.md — plan executed` (only after G2 clears)
