# TODO: Issue #1646 - NivaraInference Silk benchmark/compare silently widens narrow --precision to F32

## Problem
`NivaraInference` is an inference showcase; `--precision` is an inference knob and unsupported combos must fail loudly (no silent coercion). Several Silk `--precision bf16|fp16` selections are accepted but benchmark/compare silently widens to F32 and runs/reports F32.

Affected (confirmed):
- `modernbert --silk --precision bf16|fp16` + `benchmark`/`compare`/`compare-diag` (`samples/NivaraInference/Program.cs` modernbert Silk dispatch): widens via `Widen*`, calls F32 `ModernBert.BenchmarkGpu/CompareGpu` (hardcoded `precision F32`, `GpuSeamFactories.ModernBert`) or F32 `CompareDiag`.
- `laya --silk --precision bf16` + `benchmark`/`compare` (`Program.cs` laya Silk dispatch): widens to F32 and uses `GpuSeamFactories.Laya`; bf16 inference is native. (fp16/native benchmark/compare already native via `Laya.Narrow.cs` Half overloads.)
- `minilm|distilbert|distilbert_sst --silk --precision bf16|fp16` + `benchmark`/`compare` (`Program.cs` dispatch): widens to F32 and calls F32-only `Benchmark*Silk`/`Run*SilkCompare` methods; narrow inference/similarity/predict already native.

Guard split: `Program.cs` precision guard allows narrow precision for Silk narrow models before consulting `ConsumesNarrow` (`useSilk && silkNarrowModel && (bf16||fp16)` bypass), while CPU relies on `ConsumesNarrow`. `ConsumesNarrow` marks laya/modernbert compare/compare_diag as F32-only.

## Plan (inference-first, no kitchen-sink)

1. **Guard/dispatch consistency (reject loudly, no silent widen).**
   - Remove/reshape the Silk narrow bypass so unsupported narrow combos are rejected by a single clear rule. Keep support for combos that actually have a narrow path.
   - Reject loudly (named model/mode/device/precision) for combos with no narrow benchmark/compare path:
     - `modernbert --silk bf16|fp16 compare` and `compare-diag` (F32-only; CPU already rejects compare/compare_diag; reference/diag is F32).
     - `minilm --silk bf16|fp16 benchmark|compare`
     - `distilbert --silk bf16|fp16 benchmark|compare`
     - `distilbert_sst --silk bf16|fp16 benchmark|compare`
   - Do NOT reject: modernbert/laya narrow benchmark where native seam exists (support natively below); laya bf16 benchmark/compare (support natively below, matching existing fp16 native compare/benchmark).

2. **ModernBERT Silk narrow benchmark (native, not widened).**
   - Add BF16/FP16 `BenchmarkGpu` overloads in `ModernBert.Narrow.cs` (mirror F32 shape but take narrow tensors + narrow open/factory; use `GpuSeamFactories.ModernBertBf16/Fp16` or matching open delegate). Print actual precision/device (BF16/Half), not F32.
   - Wire `Program.cs` modernbert silk bf16/fp16 benchmark to native overloads (no `Widen*`, no F32 factory).
   - Keep compare/compare-diag rejected loudly for narrow (F32 reference fixture / F32-only diag).

3. **Laya Silk bf16 benchmark/compare (native, not widened).**
   - Add BF16 `RunBenchmarkGpu` / `CompareGpu` overloads in `Laya.Narrow.cs` mirroring existing Half overloads; use `GpuSeamFactories.LayaBf16` / `OpenLayaSessionBf16` (confirm actual delegate/type names in code). Print actual precision (BFloat16), honest labels.
   - Wire `Program.cs` laya silk bf16 benchmark/compare to native overloads (no widen, no F32 factory).
   - Keep fp16/native behavior unchanged.

4. **Labels/output honesty.** Ensure no affected Silk benchmark/compare path prints/implies bf16/fp16/native when it actually ran widened F32. (Addressed by 1-3.)

5. **Docs/help text.** Update `samples/NivaraInference/README.md` (and any CLI help text in Program.cs) to match supported matrix; remove/adjust stale "bf16 (widened to F32 on device for the encoder...)" note where it no longer applies.

6. **Tests.** Update/add `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` cases for newly rejected/accepted combos (reject cases must name the guard/mode/precision clearly). Run targeted tests (ask before running).

7. **Review & cleanup.** Run G2 reviews (branch as whole + against TODO). Revise `DocsCoveragePins` if required (only if docs/ changes; README is under samples/, not docs/ - expect no pin change). Remove TODO.md only when clear.

## Blast radius
- `samples/NivaraInference/Program.cs` (dispatch + guard + help text)
- `samples/NivaraInference/ModernBert.cs` / `ModernBert.Narrow.cs` (benchmark/compare overloads/labels)
- `samples/NivaraInference/Laya.Narrow.cs` (bf16 benchmark/compare overloads)
- `samples/NivaraInference/README.md` (matrix/help text)
- `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` (argument-validation coverage)
No core library (`src/Nivara*`) changes expected; no `docs/` doc pins expected.

## Verification
- `dotnet build Nivara.slnx -c Release` (or targeted projects)
- targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~InferenceCliArgumentTests"`
- targeted grep/manual sanity for no widened-F32 narrow benchmark/compare dispatch remains
- confirm README text matches matrix

## Planned commits
1. `docs: plan #1646 Silk narrow precision dispatch in TODO.md`
2. `fix: reject or natively run Silk narrow benchmark/compare per precision` (code + tests + README as one logical unit, or split if cleaner)
3. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log
- [ ] #1646 — Silk benchmark/compare silently widens narrow --precision to F32 (this work)

Reminder: as each task executes, if deferred work/concern outside this plan is found, create a GitHub issue immediately (gh issue create --repo khurram-uworx/Nivara) and record it in the log above; don't wait until end.
