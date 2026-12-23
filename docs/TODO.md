# Issue 2026 follow-up: close gaps on SilkRuntime dispose drain

## GitHub issues log

- [ ] #2026 — follow-up gaps after PR #2028 (this plan)

## Problem

PR #2028 addressed #2026 but left three gaps identified in review:
1. `ResolveDisposeDrainMode()` is private/static and reads env vars directly; no unit test pins the env parsing/default.
2. The named #1150 repro test constructs a `SilkDistilBertTrainer` (builds/compiles), so it is not the pure "construct+dispose SilkRuntime, no kernel compiled, never-flushed queue" shape described by #1150. The pure shape was manually verified on Arc 140 but not pinned by a regression test.
3. #2024 (Iris Xe 31.0.101.5333) remains unfixable by managed drain policy (native AV on Finish/Flush/ReleaseCommandQueue). The code comment documents this; no code fix is possible.

## Blast radius

- `src/Nivara.Extensions/Silk/SilkRuntime.cs` — make drain-mode decision testable (internal pure method) without changing behavior.
- `tests/Nivara.Tests/Gpu/` — add a small GPU regression test for pure construct+dispose (no kernel compile) shape.
- `tests/Nivara.Tests/` — add a focused unit test for drain-mode parsing.
- No public API shape change (method remains non-public; `InternalsVisibleTo` already exists for tests? confirm).

## Proposed changes

1. Refactor `ResolveDisposeDrainMode()` to `internal static string ResolveDisposeDrainMode(string? envValue)` (pure decision), called by `ResolveDisposeDrainMode()` / Dispose with the env var value. Keeps behavior identical.
2. Add unit tests for env parsing/default (`none/skip/off/0`, `flush`, `finish/on/1`, unknown/empty => default finish).
3. Add GPU regression test: construct and dispose `SilkRuntime` without compiling any kernel / enqueuing work (pure #1150 shape) on real OpenCL device; skip when no GPU.
4. Do not claim #2024 fixed; keep comment honest.

## Verification

- `dotnet build Nivara.slnx -c Release`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted new unit test.
- Targeted GPU construct+dispose test on Arc 140.
- Existing `SilkDistilBertTrainerTests.TrainableLayerCount_ClampsNegativeAndOversized` still passes.

## Planned commits

1. `docs: plan #2026 follow-up gaps in TODO.md`
2. `test(silk): pin dispose drain mode parsing and pure dispose repro`
3. `docs: remove TODO.md — plan executed`
