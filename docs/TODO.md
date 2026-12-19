# Remove `--auto-silk` / `--no-auto-silk` from NivaraClassifier

## GitHub issues log

- [ ] (none yet — create immediately if deferred work/concern is discovered during execution)

## Problem

`samples/NivaraClassifier` is the only sample with `--auto-silk` / `--no-auto-silk`. It silently auto-selects the Silk (OpenCL) backend based on a batch/mode heuristic and, when auto-selected but OpenCL is unavailable, silently falls back to CPU. This is the only exception to the documented Silk contract: `--silk` is an opt-in device choice with no silent CPU fallback (`docs/SILK.md`, `docs/SILK-PARITY.md`). Choosing CPU vs Silk should be the user's explicit decision; the sample should document measured figures so users can decide.

The measured CPU/Silk figures and heuristic guidance already exist in `samples/NivaraClassifier/README.md` (Intel Iris Xe iGPU, batch 1/8/32/128). They should remain as advisory guidance (device-specific, re-run `--benchmark` on your hardware), not as auto-selection logic.

## Proposed changes

1. **`samples/NivaraClassifier/Program.cs`**
   - `wantSilk = opt.Silk` (train, line ~433) and `wantSilkPredict = opt.Silk` (predict, line ~686). Remove `AutoSilk`/`ShouldAutoSilk` participation.
   - In the three `catch (InvalidOperationException ex)` blocks around Silk construction (train conv, train linear, predict), make fail-loud unconditional: print `Silk/OpenCL unavailable: {ex.Message}` to stderr and `Environment.Exit(1)`. Remove the `if (opt.Silk)` guard and the `auto-silk falling back to CPU ...` messages.
   - Remove the two "Auto-selected Silk..." Console.WriteLine messages.
   - Delete `ShouldAutoSilk()` (heuristic), `Options.AutoSilk` property (default true), the `--auto-silk`/`--no-auto-silk` parse cases, and the two help lines.
   - Keep explicit `--silk` fail-loud behavior unchanged. `--benchmark`/`--parity` behavior unchanged (benchmark already measures CPU and optionally Silk; parity already requires explicit `--silk`).

2. **`samples/NivaraClassifier/README.md`**
   - Remove the `--auto-silk` options row.
   - Rewrite the "No OpenCL device" bullet (line ~139) so it does not claim the sample falls back to CPU and exits 0 on train/predict: only `--benchmark` degrades to the CPU path; explicit `--silk` for train/predict exits 1 when OpenCL is unavailable.
   - Replace the "Auto-silk" bullet (line ~140) with advisory guidance: CPU is default; opt in with `--silk`. Summarize when Silk starts to pay off (conv from batch 8; linear inference at >=128; training marginal; short-lived processes lose ~0.2 s `BuildProgram` cost). State figures are Intel Iris Xe (device-specific) and direct users to re-run `dotnet run -c Release --project samples/NivaraClassifier -- --benchmark [--silk]` on their own hardware.
   - Keep the measured table and existing ratio/protocol text intact.

3. **`tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs`**
   - Update `NivaraClassifier_KnobContract_SourceTokensPresent`: remove auto-silk tokens and auto-fallback message tokens; keep `--silk`, the explicit unavailable message token, and "Explicit `--silk` fails loudly". Add negative assertions that `Program.cs` and README do not contain `--auto-silk` / `--no-auto-silk` (prevents creep-back). Keep help-line assertion for `--silk` only.
   - `NivaraClassifier_ParityCommandContract_SourceTokensPresent` unchanged.

4. **`docs/SILK-PARITY.md`** (lines ~22, 28, 99) and **`docs/SILK-PARITY-EVIDENCE.md`** (line ~204)
   - Remove auto-silk mentions so the parity contract stays consistent: classifier = explicit `--silk` fails loudly if OpenCL unavailable; no auto-select/fallback. Replace the evidence checklist item that mentions `--auto-silk/--no-auto-silk` with explicit `--silk` selection scenarios.

## Blast radius

- **Code:** `samples/NivaraClassifier/Program.cs` only (CLI option parsing + Silk selection branches in train/predict). No library/runtime code (`src/`) touched. No other samples touched.
- **Tests:** `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` (string-contract gate; CI-safe, no device). No other tests reference auto-silk (confirmed by grep).
- **Docs:** `samples/NivaraClassifier/README.md`, `docs/SILK-PARITY.md`, `docs/SILK-PARITY-EVIDENCE.md`. No new/removed `docs/*.md` file, no new fenced csharp block, no new `File.cs:NN` citation — so DocsCoveragePins are not expected to move.
- **Behavior change:** `--auto-silk` / `--no-auto-silk` flags removed (CLI breaking for scripts passing them; sample is not a shipped NuGet API). Default becomes CPU (same as before when no OpenCL/heuristic miss, but now also for conv/large-batch cases that used to auto-select). Explicit `--silk` unchanged.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (pre-PR formatting gate).
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkParityContractGateTests"` (covers changed contract gate).
- Because `docs/` changes: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (Docs namespace, per AGENTS.md; snapshot 66 tests ~25s — re-measure).
- Ask before running tests (AGENTS.md / skill rule 6). User explicitly requested testing during PR flow; still confirm before the long Docs run.
- Build sanity: `dotnet build samples/NivaraClassifier/NivaraClassifier.csproj -c Release`.

## Planned commit list

1. `docs: plan classifier auto-silk removal in TODO.md`
2. `fix(classifier): remove auto-silk selection and make --silk explicit opt-in`
3. `docs: document classifier CPU-vs-Silk guidance and drop auto-silk refs`
4. `test: update classifier silk contract gate for explicit --silk only`
5. (if needed) fixup commits from review findings
6. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## Reminder

As each task executes, if you find deferred work or a concern (outside this plan), create a GitHub issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number in the GitHub issues log above. Don't rely on memory or wait until the plan finishes — compaction can lose it.
