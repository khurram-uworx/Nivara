# Plan: Issue #1714 — EmbeddingGemma2 NivaraInference matrix/tests + release benchmark wiring

## Problem

Issue #1714 (milestone 1.5.7): EmbeddingGemma2 is partially wired into `samples/NivaraInference` (SupportedModes/SilkModes/usage/dispatch/README section) but missing from the enforced support surface: `SupportMatrix.cs` omits it, `InferenceCliArgumentTests.cs` has no coverage, `release/run-benchmarks.cmd` only has commented REM lines (no selectable leg/artifacts/summary), `RELEASING.md` Silk-required model list omits it, and the README authoritative matrix/release command set omits it.

## Contract (Task 1 decision gate — proposed, matches current code)

- **Modes:** default + `benchmark` only (current `SupportedModes`/`SilkModes`).
- **Devices:** CPU + `--silk` (current).
- **Precision:** F32 only. `--precision bf16/fp16` rejected (no narrow path; current generic `ConsumesNarrow` => reject). `--precision native` rejected (native only for smollm/qwen/laya; current guard). Contract will be made explicit in SupportMatrix + tests (pin rejection messages/behavior), not silently ignored.
- **BLAS:** not supported (no path; not in release BLAS leg).
- **Release benchmark:** add a selectable `embeddinggemma2` leg to `release/run-benchmarks.cmd` (CPU + Silk benchmark commands) producing deterministic artefacts; include python compare reference command as documented canonical reference (compare script already used in commented lines; benchmark script also exists) — mark as selectable/applicable leg, not bundled into inference-cpu/silk. Requires #1703-style evidence to be meaningful, but wiring is runnable now.
- **Dispatch note:** `embeddinggemma2` dispatch returns early before common `model.safetensors` existence/"Loading weights..." path (session opens model dir). Preserve.

## Blast radius

- `samples/NivaraInference/Program.cs` — only if guard/message/usage consistency needs adjustment (expected minimal/no behavior change; already wired).
- `samples/NivaraInference/SupportMatrix.cs` — add `embeddinggemma2` to `ModelOrder`, `ConsumesNarrow` (returns false/no narrow paths), ensure Evaluate renders explicit reject reasons for bf16/fp16/native; matrix output includes Gemma rows.
- `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` — add Gemma coverage (unknown mode rejected, supported modes accepted past mode gate as appropriate, silk accepted, precision rejections pinned, no-silent-ignore). Must name its own guard.
- `release/run-benchmarks.cmd` — add `embeddinggemma2` leg (help/list, selection/skip/allow-missing, prepare, artifacts-complete/verify, do_leg), remove/replace commented REM block with wired leg.
- `RELEASING.md` — add embeddinggemma2 to Silk-required model list.
- `samples/NivaraInference/README.md` — add embeddinggemma2 to authoritative precision/mode/device matrix and release benchmark commands / Silk benchmark notes consistent with SupportMatrix/runner.
- `tests/Nivara.Tests/Docs/DocsCoverageTests.cs` (`DocsCoveragePins`) — only if doc citation/file counts change (README is samples path, not docs/; pins are docs/ scoped). Verify.

No production/runtime model code changes; no new .NET APIs.

## Proposed changes

1. **SupportMatrix.cs**: add `"embeddinggemma2"` to `ModelOrder`; extend `ConsumesNarrow` to return `false` for embeddinggemma2 explicitly (or default already false) and make Evaluate return clear reject reasons (`reject (no narrow path for embeddinggemma2; f32 only)`, `reject (native only for smollm/qwen/laya)`). Ensure Silk rows emitted (Program.SilkModes already contains it).
2. **Program.cs**: keep behavior; only adjust messages if needed for clarity/consistency (prefer no change unless test/matrix contract requires). Confirm usage already includes embeddinggemma2.
3. **InferenceCliArgumentTests.cs**: add tests for embeddinggemma2: unknown mode rejected; `benchmark`/default pass mode gate (reaches model/session path; assert not mode-rejected); `--silk` accepted for supported modes; `--precision bf16/fp16/native` rejected with explicit message. Pin the guard that fires.
4. **release/run-benchmarks.cmd**: add `embeddinggemma2` selectable leg with artefact `nivarainference-embeddinggemma2.txt` capturing CPU benchmark + Silk benchmark + python compare reference; wire help/selection/prepare/verify/artifacts. Keep deterministic output paths.
5. **RELEASING.md**: include `embeddinggemma2` in Silk-required model list sentence.
6. **README.md** (samples/NivaraInference): align authoritative matrix to include embeddinggemma2 rows (f32 OK CPU/Silk, bf16/fp16/native reject) and add Gemma to release benchmark command set.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before push)
- `dotnet build samples/NivaraInference/NivaraInference.csproj -c Release`
- Targeted tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~InferenceCliArgumentTests"` (ask before running)
- `cmd /c release\run-benchmarks.cmd --help` (exit 2 smoke per issue)
- Manual check: `dotnet run --project samples/NivaraInference -- matrix` includes embeddinggemma2.

## Planned commits

1. `docs: plan embeddinggemma2 inference matrix/release wiring (#1714)`
2. `test: pin embeddinggemma2 CLI contract in inference arg tests (#1714)`
3. `fix: add embeddinggemma2 to inference support matrix (#1714)`
4. `chore: wire embeddinggemma2 release benchmark leg and docs (#1714)`
5. `docs: remove TODO.md — plan executed` (after G2)

## GitHub issues log

- [ ] #1714 — this task (existing)

## G1 grounding notes

- Code-memory symbol lookup used for `NivaraInference.Program` (SupportedModes/SilkModes/RunEmbeddingGemma2/ConsumesNarrow/Main guards), `NivaraInference.SupportMatrix` (ModelOrder/ComputeEntries/Evaluate/RenderMarkdown), and `InferenceCliArgumentTests` (no gemma symbols found).
- No new/unstable .NET tensor APIs involved; no microsoft-learn .NET API grounding required.
- Blast radius limited to NivaraInference sample CLI surface, its tests, release runner script, and README/RELEASING text.
- Decision gate (Task 1): proposed contract follows current code behavior; needs human confirmation before/during implementation if any choice differs.
