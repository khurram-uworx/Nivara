# TODO: #1649 Native Silk narrow benchmark/compare for minilm/distilbert/distilbert_sst

## Problem

Issue: https://github.com/khurram-uworx/Nivara/issues/1649 (milestone 1.5.6, follow-up to #1646 / PR #1648).

For `minilm`, `distilbert`, `distilbert_sst` on Silk (`--silk`), narrow inference/similarity/predict supports `--precision bf16|fp16`, but benchmark/compare currently reject loudly because only F32 benchmark/compare plumbing exists. PR #1648 fixed the silent-widen bug by rejecting; this issue tracks adding native narrow benchmark/compare support.

## Grounding (G1)

- Codebase map (code-memory MCP `sql_query` / `get_edit_context` / `find_related_code`):
  - `samples/NivaraInference/Program.cs:2116` `OpenEncoder` delegate is float-only.
  - `BertEncoderBackend` (`:2122-2139`) is dtype-agnostic (IDisposable device + `Nivara.AI.IBertEncoderRunner`); keep unchanged.
  - Openers: F32 `OpenSilkEncoder` (`:2142`), BF16 `OpenSilkEncoderBf16` (`:2156`), FP16 `OpenSilkEncoderFp16` (`:2169`) already exist over `Nivara.Silk.SilkBertEncoderRunner` ctors (F32/BF16/Half verified in `SilkBertEncoderRunner*.cs`).
  - Benchmark helpers are F32-only and hardcode `*4.0` weight bytes: `BenchmarkMiniLm` (`:2861`), `BenchmarkDistilBertBackend` (`:3309`), `BenchmarkDistilBertSstBackend` (`:3429`).
  - Compare helpers are F32-only: `RunMiniLmCompare` (`:2903`), `RunDistilBertBackendCompare` (`:3516`), `RunDistilBertSstBackendCompare` (`:3574`).
  - Guard rejects narrow Silk benchmark/compare for these models (`:804-806`); dispatch has matching `#1646` comments (`:1021,1027,1045,1050,1067,1073`).
  - `ConsumesNarrow` (`:105-113`) already returns true for these models (all modes); the special-case flips it false.
  - Tensor load: narrow dicts are loaded as `tensorsBf16`/`tensorsHalf` (`:965-985`); F32 is lazy `F32()`.
- CPU reference dtype (issue decision: narrow-native, no hidden widen):
  - MiniLM: `MiniLMDistilled<TModel,TWeight>.LoadWeights(...)` exists (`src/Nivara.Extensions/AI/BertModel.cs:711`) and convenience `MiniLMDistilled<T> : MiniLMDistilled<T,T>` (`:969`); current call uses `MiniLMDistilled<float>.LoadWeights`.
  - DistilBERT: `DistilBertLoader.LoadEncoder` is float-only (`samples/Nivara.Samples/DistilBertModel.cs:222`) but generic `LoadEncoderWeights<TModel,TWeight>` exists (`:231`) -> add generic `LoadEncoder<TWeight>` factory.
  - DistilBERT-SST: generic `DistilBertSst.Load<T>` / `PredictLogits<T>` already exist (`samples/NivaraInference/DistilBertSst.cs:28-53`); float convenience overloads exist.
- `Unsafe.SizeOf<T>()` is stable BCL (`System.Runtime.CompilerServices` already imported in Program.cs); used for honest weight-byte reporting.
- `compare` CLI exposure: `SupportedModes`/`SilkModes` do NOT include `compare` for minilm/distilbert/distilbert_sst (`Program.cs:68-99`); mode validation rejects it before dispatch. Plan keeps compare unexposed (separate UX decision per issue) while making helpers generic and ensuring no silent widen / explicit contract.

## Proposed changes

1. **Genericize Silk encoder opener plumbing (Program.cs)**
   - Add generic `OpenSilkEncoder<TWeight>(BertConfig, Dictionary<string,(TWeight[] Data,int[] Shape)>, BertGpuNaming) where TWeight : struct, IFloatingPointIeee754<TWeight>` that constructs `SilkBertEncoderRunner` via typed switch (float/BFloat16/Half) and returns `BertEncoderBackend`.
   - Replace F32-only `OpenEncoder` delegate with generic `OpenEncoder<TWeight>(...)` (or typed delegate shape) used by benchmark/compare helpers. Keep `BertEncoderBackend` unchanged. Keep existing typed openers as thin wrappers or route through generic.

2. **Genericize benchmark helpers (no CPU reference needed)**
   - `BenchmarkMiniLm<TWeight>`, `BenchmarkDistilBertBackend<TWeight>`, `BenchmarkDistilBertSstBackend<TWeight>` taking narrow/F32 tensor dict + `OpenEncoder<TWeight>` (or Func) + precision label.
   - Weight size via `Unsafe.SizeOf<TWeight>()`; print actual precision.
   - Add narrow Silk benchmark entry points (`BenchmarkMiniLmSilkBf16/Fp16` or dispatch via generic) for the three models.

3. **Genericize compare helpers (GPU narrow, CPU reference narrow-native)**
   - `RunMiniLmCompare<TWeight>`: CPU ref `MiniLMDistilled<TWeight,TWeight>.LoadWeights(...)` / `MiniLMDistilled<TWeight>.LoadWeights(...)` (same-dtype), project outputs to float for `ParityStats`.
   - `RunDistilBertBackendCompare<TWeight>`: add `DistilBertLoader.LoadEncoder<TWeight>(...)` generic factory using `LoadEncoderWeights<TWeight,TWeight>`; use it for CPU ref.
   - `RunDistilBertSstBackendCompare<TWeight>`: use existing generic `DistilBertSst.Load<TWeight>` / `PredictLogits<TWeight>`; project logits to float for parity.
   - Keep PyTorch float32 fixture comparison as float reference; report precision label.

4. **Wire dispatch + guard (Program.cs)**
   - Remove `#1646` special-case reject for minilm/distilbert/distilbert_sst benchmark/compare on Silk when narrow path exists (`:804-806`).
   - Dispatch narrow benchmark to native generic methods (no `WidenBFloat16Tensors`/`WidenHalfTensors`).
   - Compare: keep mode unexposed in SupportedModes/SilkModes (existing UX). Since compare cannot be selected via CLI for these models, no silent-widen path exists; keep compare helpers generic/native-ready. (If compare were exposed later, dispatch can route to generic helper.)

5. **Docs + tests**
   - Update `samples/NivaraInference/README.md` matrix (narrow benchmark supported for minilm/distilbert/distilbert_sst on Silk).
   - Update `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` #1646 block: narrow Silk benchmark for these models is now accepted (reaches model load / no silent-widen reject). Keep/adjust compare assertions to match decided contract (compare not exposed).

## Blast radius

- `samples/NivaraInference/Program.cs` — opener delegate + 3 benchmark helpers + 3 compare helpers + guard + dispatch. Behavior change: narrow Silk benchmark for minilm/distilbert/distilbert_sst now runs natively instead of rejecting.
- `samples/Nivara.Samples/DistilBertModel.cs` — add generic `DistilBertLoader.LoadEncoder<TWeight>` overload (additive).
- `samples/NivaraInference/README.md` — doc matrix update.
- `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` — update #1646 narrow benchmark expectations.
- No core library (`src/Nivara`, `src/Nivara.Extensions`) behavior changes; Silk runner already supports narrow ctors.
- Downstream: NivaraInference sample CLI only. Existing F32 paths remain.

## Verification (ask before running long tests)

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~InferenceCliArgumentTests"`
- If docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (ask first; >2 min risk / suite guidance)
- Build sample: `dotnet build samples/NivaraInference/NivaraInference.csproj -c Release`

## Planned commits

1. `docs: plan #1649 narrow Silk benchmark/compare in TODO.md`
2. `feat: add native Silk narrow benchmark/compare for BERT-family models` (code + tests + README)
3. `docs: remove TODO.md — plan executed` (after G2 review clears)

## GitHub issues log

- [ ] (none yet — create immediately if deferred work/concern found)

## Reminder

As each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in this log — don't rely on memory or wait until the end of the plan.
