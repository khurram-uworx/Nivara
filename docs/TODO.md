# Plan: #1719 — typesafe nivara default to Laya native weights (F16) and honour --precision

Issue: https://github.com/khurram-uworx/Nivara/issues/1719 (milestone 1.5.7)
Branch: `khurram/1719`

## Problem

`NivaraInference --typesafe nivara` (in-process Laya SystemOne path) always loads Laya in F32:

- `samples/NivaraInference/NivaraTypeSafeClient.cs` loads weights with `SafeTensorsLoader.Read(path)` (returns `float[]`/F32) and creates the session via `Nivara.AI.GpuSeamFactories.Laya(...)` (F32 factory).
- `samples/NivaraInference/TypeSafe.cs` prints `Loading ... in-process (Silk F32)...` / `in-process Silk F32`.

Laya's native weight dtype is F16 (`model.safetensors` is F16, 843 MB), and NivaraInference's normal Laya path defaults to native (`--precision native`: F16 storage / F32 compute), per `docs/SILK.md` / `samples/NivaraInference/README.md`.

## Expected

- `typesafe nivara` should default to native Laya weights (F16 storage / F32 compute), matching the normal Laya default.
- It should honour `--precision f32|bf16|fp16|native` (same contract as other Laya modes), so users can compare precisions.
- Reject unsupported combinations loudly (no silent fallback), consistent with existing CLI validation.

## Grounding (G1) — before implementation

- [x] Code-memory navigation: located `NivaraTypeSafeClient` (samples/NivaraInference/NivaraTypeSafeClient.cs), `TypeSafe` (samples/NivaraInference/TypeSafe.cs), `GpuSeamFactories`/Laya factories (src/Nivara.Extensions/AI/GpuSeam.cs), `SafeTensorsLoader` (src/Nivara/AI/SafeTensorsLoader.cs), Program.cs dispatch/validation.
- [x] Confirmed Laya precision contract from existing dispatch (Program.cs laya case): Silk `native||fp16` => `LayaFp16` + `Half[]` tensors; `bf16` => `LayaBf16` + `BFloat16[]`; else F32 => `Laya` + `float[]`. CPU native => `Run<float,Half>` ("native (F16 storage, F32 compute)"). Typesafe nivara is the Silk in-process session path (ILayaGpuSession), so native == F16/Half storage + F32 compute.
- [x] Confirmed `SafeTensorsLoader.Read<T>()` exists for typed loads (Half/BFloat16/float).
- [x] Microsoft-learn grounding: not required for this change (no new .NET tensor/BCL API usage; reuses existing typed SafeTensorsLoader/GpuSeamFactories patterns already used by Laya). No new unstable .NET type members.
- [ ] Human clears plan (G1 gate) — user explicitly requested implementation in this turn.

### Blast radius

- `samples/NivaraInference/NivaraTypeSafeClient.cs` — constructor signature/behavior (adds precision; default native). Only real construction sites: `samples/NivaraInference/TypeSafe.cs:317,341` (confirmed by grep). No tests construct it (`NivaraTypeSafeClientTests` covers static mapping only).
- `samples/NivaraInference/TypeSafe.cs` — `Run`/`Benchmark`/`Verify`/`CreateClient` signatures gain precision; messages change.
- `samples/NivaraInference/Program.cs` — precision default/validation/dispatch/help for `typesafe` model type. Must not change smollm/qwen/laya/other model validation.
- `samples/NivaraInference/SupportMatrix.cs` — typesafe row text.
- `samples/NivaraInference/README.md` and `docs/DECISION-MODELS.md` — docs/comments mentioning "Silk F32" / "does not use same --precision" for typesafe nivara (DECISION-MODELS already has #1719 follow-up notes to resolve).
- No core library (`src/Nivara*`) behavior change; only sample + docs.

## Proposed changes

1. **`NivaraTypeSafeClient.cs`**
   - `public NivaraTypeSafeClient(string modelDir, string precision = "native")`.
   - Normalize/validate precision (`f32|bf16|fp16|native`); throw `ArgumentException` on unknown (loud).
   - Load + open session by precision:
     - `f32`: `SafeTensorsLoader.Read(path)` + `GpuSeamFactories.Laya(config, tensors, agent.HeadLayers)`
     - `native` or `fp16`: `SafeTensorsLoader.Read<Half>(path)` + `GpuSeamFactories.LayaFp16(config, tensors, agent.HeadLayers)` (Laya native = F16)
     - `bf16`: `SafeTensorsLoader.Read<BFloat16>(path)` + `GpuSeamFactories.LayaBf16(config, tensors, agent.HeadLayers)`
   - Store/display precision label (e.g. `PrecisionLabel` property) so TypeSafe can print the real mode ("native (F16 storage, F32 compute)" / "F32" / "BFloat16" / "Half") instead of hardcoded "Silk F32".

2. **`TypeSafe.cs`**
   - Add `precision` parameter (default `"native"`) to `Run`, `Benchmark`, `Verify` (or plumb through Resolve/CreateClient). `CreateClient` passes precision to `NivaraTypeSafeClient`; HTTP engines ignore precision (but CLI will reject explicit precision for HTTP engines).
   - Replace hardcoded "Silk F32" with actual precision label from client / resolved label.
   - Verify remains nivara-only (already enforced).

3. **`Program.cs`**
   - After arg parsing, when `modelType == "typesafe"` and engine is in-process nivara (`engine == "nivara"`) and `!precisionSet`, default precision to `"native"`. Do NOT default to native for HTTP typesafe engines.
   - Native-validation carve-out: allow native when `isSmolLM || isQwen || isLaya || (modelType == "typesafe" && engine == "nivara")`; otherwise keep existing error. This means `typesafe ollama --precision native` stays rejected loudly.
   - Narrow-validation carve-out: for `modelType == "typesafe"`, treat narrow precision as OK only for in-process nivara (`engine == "nivara"`); reject for HTTP engines with a clear message (no silent widen/fallback). Keep existing qwen/silk/smollm rules unchanged.
   - Explicit-precision-on-HTTP-typesafe guard: if `modelType == "typesafe"` and engine is not in-process and `precisionSet`, reject loudly ("--precision applies only to the in-process 'nivara' typesafe engine"). This covers "reject unsupported combinations loudly" (including explicit `--precision f32` on ollama/ollaya).
   - Pass `precision` to `TypeSafe.Run/Benchmark/Verify`.
   - Update help text: `typesafe nivara` lines show native default / precision-aware wording (not "Silk F32").

4. **Docs**
   - `docs/DECISION-MODELS.md`: update engine table/commands/verify text to reflect native default + `--precision` support; remove "#1719 follow-up" notes.
   - `samples/NivaraInference/README.md`: update the typesafe note (line ~394) to say precision applies to in-process nivara (same Laya contract), not to HTTP engines.
   - `samples/NivaraInference/SupportMatrix.cs`: update typesafe matrix text accordingly.

## Verification

- `dotnet build samples/NivaraInference/NivaraInference.csproj -c Release`
- Targeted tests (ask/confirm as needed): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~NivaraTypeSafeClientTests|FullyQualifiedName~InferenceCliArgumentTests"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before committing.
- Manual smoke (if model present locally): `typesafe nivara` / `--precision f32|bf16|fp16|native`.

## Planned commits

1. `docs: plan #1719 typesafe nivara precision in TODO.md`
2. `Honor --precision for typesafe nivara in-process Laya` (code: NivaraTypeSafeClient + TypeSafe + Program.cs)
3. `Update typesafe nivara precision docs` (README/DECISION-MODELS/SupportMatrix/help text alignment)
4. `docs: remove TODO.md — plan executed` (after G2 review clears)

## GitHub issues log

- [ ] (none so far; create immediately if discovered during execution)
