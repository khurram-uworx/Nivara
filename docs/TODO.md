# TODO: Issue #1651 — ModernBERT narrow compare contract

## Problem

After #1648, ModernBERT Silk narrow benchmark runs natively, but ModernBERT narrow
`compare`/`compare_diag` is rejected (F32-only contract). ModernBERT compare is fixture/reference-driven
(`compare_meta.json` + float reference bins) and CPU reference is built as F32
(`ModernBertEncoder<float>.LoadWeights(...)` in `samples/NivaraInference/ModernBert.cs`). Laya compare uses a
different contract: in-process GPU-vs-CPU same-dtype/native comparison, so narrow compare is supported.

Knob consistency is unclear: users can select narrow precision for inference/benchmark (where supported) but
compare is F32-only for ModernBERT. The contract should be explicit and, where feasible, consistent with
Laya-style same-dtype comparison.

Issue: #1651 (milestone 1.5.6). Branch: `khurram/1651` off `khurram/1650`, PR targets `khurram/1650`.

## Contract (Option A, recommended by issue)

- **F32 fixture compare/compare_diag (CPU, and Silk compare_diag path) remain F32-only.** `Compare`/`CompareDiag`
  are HuggingFace fixture parity gates against float32 reference bins (`compare_meta.json`, `last_hidden_state_py.bin`,
  `hidden_states_py.bin`, `input_ids_py.bin`). Narrow would measure weight-rounding, not a porting defect.
- **ModernBERT Silk `compare` supports narrow bf16/fp16 as same-dtype GPU-vs-CPU in-process compare (Laya-style).**
  No Python float reference bins; compares GPU session output to CPU `ModernBertEncoder<TWeight>` reference built
  from the same narrow tensors, with the same `GateRelTol`/finiteness/padding checks as F32 `CompareGpu`.
- **`compare_diag` remains F32-only for narrow (and CPU compare remains F32-only).** Narrow requests for these
  combos reject loudly with the existing explicit "no narrow-precision path ... (no silent widen)" guard.
- **No silent widen.** Narrow tensors are loaded/used as narrow; CPU reference uses the matching narrow dtype
  contract (BF16->BF16, Half->Half), consistent with ModernBERT's existing narrow `Run<TModel,TWeight>` dispatch.

## Proposed changes

1. **`samples/NivaraInference/ModernBert.Narrow.cs`** — add narrow GPU-vs-CPU compare overloads:
   - `CompareGpu(Dictionary<string,(BFloat16[] Data,int[] Shape)> tensors, string modelDir, OpenModernBertSessionBf16 open)`
   - `CompareGpu(Dictionary<string,(Half[] Data,int[] Shape)> tensors, string modelDir, OpenModernBertSessionFp16 open)`
   - shared generic helper (e.g. `CompareGpuNarrow<TWeight>`) mirroring F32 `CompareGpu` structure but:
     - builds CPU ref as `ModernBertEncoder<TWeight>.LoadWeights(tensors, config)` (same dtype contract as Run/BF16/Half)
     - runs `session.Forward(ids, validLength)` (returns float[] like F32 session)
     - compares GPU vs CPU float outputs with same gate (`GateRelTol`, valid+padding regions, finiteness)
     - labels precision/reference clearly (e.g. "Reference: the in-process CPU ModernBERT encoder in BFloat16/Half mode.")
     - keeps meta/tokenizer/input loading identical (no python reference bins)

2. **`samples/NivaraInference/Program.cs`** — wire dispatch/guard:
   - `ConsumesNarrow` modernbert case: allow narrow for Silk compare only (Laya-style):
     `"modernbert" => mode switch { "compare" => useSilk, "compare_diag" => false, _ => true }` (or equivalent),
     so CPU narrow compare/compare_diag still reject; Silk narrow compare is consumed.
   - Silk modernbert bf16/fp16 branches: add `if (compare) return ModernBert.CompareGpu(tensorsBf16/tensorsHalf, modelDir, Nivara.AI.GpuSeamFactories.ModernBertBf16/Fp16);`
     keep compare_diag rejected by guard (no dispatch change needed except maybe comment update).
   - Update stale comments that say "compare/compare-diag are F32-only..." to reflect the split contract.

3. **`samples/NivaraInference/InferenceCompare.cs`** — add narrow ModernBERT compare-gpu wrappers for API symmetry
   (optional but small/clear): `ModernBertCompareGpu` overloads for BF16/Half delegating to `ModernBert.CompareGpu`.
   (F32 fixture `ModernBertCompare`/`ModernBertCompareDiag` remain F32-only.)

4. **`samples/NivaraInference/README.md`** — update the precision/compare matrix note (lines around 82-85) to document:
   ModernBERT Silk compare supports native narrow bf16/fp16 as same-dtype GPU-vs-CPU compare; F32 compare keeps the
   HF fixture reference path; compare_diag remains F32-only and narrow compare_diag/CPU narrow compare reject loudly.

5. **`tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs`** — update/add coverage:
   - Change `UnsupportedModesOrCombos_AreRejected` cases: `modernbert --silk --precision bf16 compare` becomes accepted
     (reaches model-file-missing path, not the precision rejection); `modernbert --precision bf16 compare` (CPU) remains
     rejected; `modernbert --silk --precision fp16 compare_diag` remains rejected.
   - Add accepted cases for `modernbert --silk compare --precision bf16/fp16` (or equivalent arg order) asserting
     "Model file not found" (passes guard/dispatch).
   - Keep/add explicit reject case for CPU narrow compare and narrow compare_diag naming the right guard.

6. **DocsCoveragePins / docs gate** — only if doc/citation counts change; this change edits README (sample, not docs/)
   so DocsCoveragePins should not require revision. Confirm via G2 review.

## Blast radius

- `samples/NivaraInference/ModernBert.Narrow.cs` (new overloads/helper; additive)
- `samples/NivaraInference/ModernBert.cs` (no behavior change; F32 compare stays)
- `samples/NivaraInference/Program.cs` (`ConsumesNarrow` + Silk modernbert dispatch + comments)
- `samples/NivaraInference/InferenceCompare.cs` (additive wrappers)
- `samples/NivaraInference/README.md` (doc text)
- `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` (CLI contract tests)
- No core library/public API changes. No `docs/` gated docs changed.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before push/PR)
- Targeted tests (autonomous): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~InferenceCliArgumentTests"`
- If docs changed under docs/: run Docs namespace tests (not expected here).
- Build sample: `dotnet build samples/NivaraInference/NivaraInference.csproj -c Release`
- Ask before full suite (not planned).

## Planned commits

1. `docs: plan ModernBERT narrow compare contract (#1651)`
2. `feat: support ModernBERT Silk narrow compare (#1651)` (code + dispatch + README + tests)

(If review finds gaps, additive fix commits before G2 conclusion.)

## GitHub issues log

- [ ] #1651 — define/support ModernBERT narrow compare contract (this task)

## Reminder

As each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue
immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number in the log above.
