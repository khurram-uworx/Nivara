# TODO: Issue #1513 — Standardize benchmark capture metadata and comparison rules

Issue: https://github.com/khurram-uworx/Nivara/issues/1513
Branch: `khurram/1513`
Base: `main` (f6e20110)

## Problem

Benchmark captures and README/perf tables are hard to trust or compare across releases/machines because:

1. **Silk/OpenCL driver/version missing from captures** — `SilkRuntime` already captures `DriverVersion` (`src/Nivara.Extensions/Silk/SilkRuntime.cs:46,127`) and `Describe()` includes it (`:187`), but benchmark output prints only `Device: {DeviceName}`. Release artefacts (e.g. `release/v1.5.4/nivarainference-silk-v1.5.4.txt`) show no driver/version.
2. **BLAS thread settings inconsistently recorded** — `--threads` and `--blas-threads` exist and are printed at startup (`samples/NivaraInference/Program.cs:240-275,452-477`), `run-benchmarks.cmd` sets `--threads` but relies on default `--blas-threads 1`, and artefacts may not make deviations obvious.
3. **Cross-session/cross-machine ratios can leak in without marking** — RELEASING/README have prose rules (`RELEASING.md:115-116`, `samples/NivaraInference/README.md:275,294`), but there is no enforcement/check.
4. **Qwen CPU vs Silk prompt/context mismatch** — CPU `qwen benchmark` uses tool-call prompt (206 tokens, 19 generated in v1.5.4 capture; `samples/NivaraInference/Qwen.cs:912-927`), Silk `qwen --silk benchmark` uses plain prompt/`MaxNewTokensSynthetic` (36 tokens, 7 generated; `Qwen.cs:530-560`). README labels it (`samples/NivaraInference/README.md:294`), but commands/captures remain non-comparable.

## Blast radius

| Area | Files/symbols | Risk | Notes |
|---|---|---|---|
| Silk runtime metadata | `src/Nivara.Extensions/Silk/SilkRuntime.cs` (`Describe`, `DriverVersion`, `DeviceName`, `Vendor`) | Low | Already has data; mainly consumption/formatting. |
| GPU seam interfaces | `src/Nivara.Extensions/AI/GpuSeam.cs` (`IBertEncoderRunner`, `IModernBertGpuSession`, `ILayaGpuSession`), `src/Nivara.Extensions/AI/GpuTrainingSeam.cs` | Medium | Public Nivara.Extensions interfaces; adding members needs compat consideration. |
| Silk runner/session impls | `SilkBertEncoderRunner`, `SilkQwenSession`, `SilkQwenGpuRunner`, `SilkSmolLMGpuRunner`, `SilkModernBertSession/*`, `SilkLayaSession/*`, `SilkTinyShakespeareGpuRunner`, NivaraFineTuning trainers/predictors exposing DeviceName | Medium | Must expose driver info consistently. |
| NivaraInference benchmark output | `samples/NivaraInference/Program.cs`, `Qwen.cs`, `ModernBert*.cs`, `Laya*.cs`, `TypeSafe.cs`, `NivaraTypeSafeClient.cs` | Medium | Many `Device:` print sites; output format changes in captures. |
| NivaraFineTuning output | `samples/NivaraFineTuning/Program.cs` | Low-Med | Prints `Device:`/`OpenCL device:`. |
| Release tooling/docs | `release/run-benchmarks.cmd`, `RELEASING.md`, `release/README.md`, `release/TASK-TEMPLATE-BENCHMARKS.md`, `release/TASK-TEMPLATE-DOCS.md` | Low-Med | Process/docs; runner command compatibility matters. |
| Qwen benchmark semantics | `samples/NivaraInference/Qwen.cs`, `Program.cs`, `release/run-benchmarks.cmd`, `samples/NivaraInference/README.md`, possibly `docs/QWEN.md` | High | Changing prompt/token/cap/protocol affects comparability and published numbers; must not fake comparisons. |
| Enforcement/checks | release regen scripts (`samples/*/Python/regen_perf_table.py`, `release/wrap-table.py`) or new validation script/tests | Medium | Must avoid false positives; needs clear rule. |
| Docs coverage | `docs/*.md`, `docs/adr/*` citations, `DocsCoveragePins` if citations/counts change | Low | Only if doc files/citations change. |

Downstream callers/tests to watch: seam implementors in src/tests/samples; `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` (CLI surface claim), `LoraSftRunReportTests` (Device string expectations?), doc gates under `Nivara.Tests.Docs`.

## Proposed changes

### A. OpenCL driver/version in Silk captures (Ask 1)

- [x] **A1. Expose rich device description through seam/runtime path**.
  - Preferred: add `string DeviceDescription => DeviceName;` default interface member on seam interfaces that expose `DeviceName` (`IBertEncoderRunner`, `IModernBertGpuSession`, `ILayaGpuSession`, `ITextClassifierGpuTrainer`, `ITextClassifierGpuPredictor`) so existing implementors remain source/binary compatible. Override in Silk implementations to return `runtime.Describe()` or `$"{DeviceName} | driver {DriverVersion} | {Vendor}"`.
  - Alternative B: change `DeviceName` to include driver — rejected by default because it changes semantics and may break existing string comparisons/tests/logs.
  - Alternative C: only change sample print sites where concrete runtime is available — misses seam-driven paths and is easy to regress.
  - **G1 decision needed**: confirm DIM/default-member approach is acceptable for public Nivara.Extensions seams.

- [x] **A2. Update benchmark/report output to print driver/version**.
  - NivaraInference Silk/GPU benchmark lines should print `Device: {DeviceDescription}` (or explicit `Device: ..., OpenCL driver: ...`). CPU lines already include CPU identity/.NET.
  - NivaraFineTuning Silk/OpenCL lines should include driver/version.
  - If driver/version unavailable, print `OpenCL driver: unavailable (not reported by runtime/tooling)` rather than omitting silently.

- [x] **A3. Capture metadata in runner/artefacts**. (driver/version now emitted by benchmark output; runner captures it through normal stdout)
  - `release/run-benchmarks.cmd`: emit a small metadata preamble/header file or prepend metadata to each capture (machine, date, .NET, CPU, OpenCL device/driver if discoverable, AC note placeholder/manual, BLAS DLL presence/settings). At minimum, ensure Silk captures contain driver/version lines from the programs.
  - Consider a lightweight `dotnet run --project samples/NivaraInference -- device-info` or `--silk device-info` command only if needed; avoid over-engineering.

### B. Standardize BLAS thread settings (Ask 2)

- [x] **B1. Make BLAS settings explicit in runner**.
  - `release/run-benchmarks.cmd`: pass `--blas-threads 1` explicitly for every BLAS command (or the chosen standard), so captures are self-describing.
  - Keep `--threads` per-model settings documented; if changed, document reason.

- [x] **B2. Document/standardize deviations**.
  - `RELEASING.md` / `samples/NivaraInference/README.md` / `release/TASK-TEMPLATE-BENCHMARKS.md`: require recording both `--threads` and `--blas-threads` in artefact header/table notes; deviations from recommended settings must be explicitly noted in artefact and PR.
  - Ensure NivaraInference prints the BLAS line even in redirected captures (already does).

### C. Enforce cross-session/carried rule (Ask 3)

- [x] **C1. Add enforcement mechanism** (choose one; G1 decision):
  - Option 1: Add a validation script under `release/` (e.g. `check-benchmark-rules.py`) used by release checklist/CI/manual step; checks for `(carried)`/`—` when source artefact/session differs, and flags ratios computed from carried/cross-session rows.
  - Option 2: Extend existing `regen_perf_table.py` scripts to refuse/ warn on cross-session ratio recomputation unless `--allow-carried`/explicit marker.
  - Option 3: Checklist/template-only enforcement — weakest; probably insufficient given "Enforce..." in issue.
  - Preferred: lightweight script + template/checklist wiring; avoid brittle parsing where possible.

- [x] **C2. Update templates/docs**.
  - `release/TASK-TEMPLATE-BENCHMARKS.md`: add explicit "no cross-session ratio without `—`/`(carried)` + caveat" check item.
  - `RELEASING.md`: make rule auditable (artefact/note requirement).

### D. Resolve/label Qwen prompt mismatch (Ask 4)

- [x] **D1. Decide resolution strategy** (G1 decision, high impact):
  - Option 1 (resolve): make CPU and Silk Qwen benchmark commands comparable — same prompt surface, prompt token count, decode cap, warmup/timed protocol, and reporting. Likely add `qwen benchmark --plain` or align `qwen --silk benchmark` with tool prompt; update `run-benchmarks.cmd` and README tables.
  - Option 2 (label only): keep different prompts but make captures/headers unmistakably non-comparable (include prompt name/token count/decode cap in header and filename/metadata), and enforce no CPU/Silk ratio publication. Easier but leaves comparability unresolved.
  - Preferred direction: resolve by aligning on an explicitly named comparable prompt profile, while keeping any non-comparable diagnostic runs clearly labeled "non-comparable diagnostic; no ratio".

- [x] **D2. Implement chosen strategy**.
  - Update `samples/NivaraInference/Qwen.cs` benchmark headers to include prompt profile, prompt tokens, decode cap, warmup/timed protocol.
  - Update `samples/NivaraInference/Program.cs` dispatch/help if new mode/flag needed.
  - Update `release/run-benchmarks.cmd` Qwen commands.
  - Update `samples/NivaraInference/README.md` and `docs/QWEN.md` benchmark command/caveat text.

- [x] **D3. Add guardrails**.
  - If outputs remain non-comparable, enforce "no ratio" in check/script/template.
  - Add/adjust inference CLI argument tests as needed for any new flags/modes.

## Verification

- [ ] `dotnet build Nivara.slnx -c Release`
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- [ ] Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~InferenceCliArgumentTests|FullyQualifiedName~LoraSftRunReportTests|FullyQualifiedName~Nivara.Tests.Docs"`
- [ ] If docs/citations changed, full Docs namespace: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- [ ] Smoke-check benchmark output locally where feasible (no long Silk benchmark runs required; short `--help`/device-info/dry paths or targeted command if available). Do not run full benchmark suite unless explicitly approved.
- [ ] Review `git diff --check`.

## Planned commits

1. `docs: plan issue 1513 benchmark metadata/comparison rules` (this file)
2. `feat: expose OpenCL driver metadata in Silk benchmark output`
3. `chore: standardize BLAS/release benchmark capture metadata`
4. `chore: enforce cross-session benchmark comparison rules`
5. `fix: align or label Qwen benchmark prompt comparability`
6. `docs: update release/inference docs for benchmark capture rules`
7. `test: cover benchmark metadata/comparison guardrails` (may be merged into above commits if small)
8. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1513 — Standardize benchmark capture metadata and comparison rules (this task)

> Reminder: as each task executes, if you find deferred work or a concern (known limitations, follow-ups, refactors) that is outside the current plan, create a tracked issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number in the GitHub issues log in `docs/TODO.md`. Don't rely on memory or wait until the end of the plan, as compaction during execution can lose important items.

## G1 grounding notes

- [x] microsoft-learn: DIM/default interface member is "REQUIRES JUDGMENT" per .NET compatibility rules; adding a DIM with implementation is source/binary compatible for normal implementors, but `ref struct` implementors cannot use default instance members. Our seam implementors are normal classes; target is .NET 11. User cleared with "go ahead".
- [x] code-memory: confirmed seam interfaces (`IBertEncoderRunner`, `IModernBertGpuSession`, `ILayaGpuSession`, training seams) and Silk implementors; many concrete Silk classes expose `DeviceName => runtime.DeviceName`.
- [x] Decision 1 (driver metadata): cleared - use DIM `DeviceDescription` defaulting to `DeviceName`, override in Silk implementations to report driver/version/vendor.
- [x] Decision 2 (Qwen mismatch): cleared as "go ahead" - implemented pragmatic resolution: make comparable plain-prompt path explicit (`qwen --plain benchmark` CPU vs `qwen --silk benchmark` Silk), label prompt profile/tokens/cap/protocol in headers, add CPU plain benchmark to runner, mark tool-call benchmark diagnostic/non-comparable.
- [x] Decision 3 (enforcement): cleared as "go ahead" - added `release/check-benchmark-rules.py` plus template/RELEASING/release README wiring.

## G2 review checklist (before deleting TODO)

- [ ] Branch work reviewed as a whole (spec vs diff, dead code, silent failures, chunked/cached N/A, tests pin criteria).
- [ ] Branch work reviewed against this TODO item by item.
- [ ] DocsCoveragePins/citations updated if required.
- [ ] All captured issues still tracked.
- [ ] Human confirmed push/PR.