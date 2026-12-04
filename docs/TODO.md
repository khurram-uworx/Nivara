# TODO: Issue #1647 — NivaraInference precision/mode wiring and observability cleanup

## Problem

Issue: https://github.com/khurram-uworx/Nivara/issues/1647 (`NivaraInference: clean up precision/mode wiring and observability inconsistencies`).

`NivaraInference` is an inference showcase (`samples/NivaraInference/README.md`). Precision/device/mode selections must be applied consistently and reported honestly; `--silk` means Silk/OpenCL.

Problems reported:
1. ModernBERT Silk GPU methods (`RunGpu`, `BenchmarkGpu`, `CompareGpu`) ignore injected `OpenModernBertSession` factory and hardcode `GpuSeamFactories.ModernBert(...)`; `BenchmarkGpu` null-checks `open` then never uses it. Laya F32 GPU methods use the passed `open` factory, so ModernBERT is inconsistent.
2. SmolLM real-weights `profile` mode is conflated with benchmark (silently routed to benchmark) on both CPU and Silk dispatch; synthetic has dedicated profile methods.
3. SmolLM Silk run/benchmark output does not print flash-decode mode/chunk while Qwen Silk paths do. `RunSmolLMSyntheticBenchmarkSilk` / `RunSmolLMSyntheticProfileSilk` accept an unused `plain` parameter. Vision Silk narrow paths load F32 tensors then down-convert while code comments imply "Exactly one dtype is read per run"; this also causes an unused narrow-dtype read for vision+silk+bf16/fp16.

## Grounding / evidence (code-memory + source)

Symbols (code-memory `SymbolRecord`):
- `NivaraInference.ModernBert.RunGpu(float tensors, modelDir, OpenModernBertSession open)` — `samples/NivaraInference/ModernBert.cs:564-606`
- `NivaraInference.ModernBert.BenchmarkGpu(..., OpenModernBertSession? open = null)` — `ModernBert.cs:616-685`
- `NivaraInference.ModernBert.CompareGpu(..., OpenModernBertSession open)` — `ModernBert.cs:752-865`
- Narrow BF16/FP16 `ModernBert.RunGpu` overloads (no factory param, hardcode correct typed factory) — `samples/NivaraInference/ModernBert.Narrow.cs:8-49,51-92`
- Laya F32 GPU methods (use `open`) — `samples/NivaraInference/Laya.cs:236-285,293-345,379-452`; Laya FP16 narrow benchmark/compare use typed `OpenLayaSessionFp16` — `samples/NivaraInference/Laya.Narrow.cs:99-153,155-226`
- SmolLM real-weights dispatch — `samples/NivaraInference/Program.cs:1133-1153`; synthetic profile/benchmark dispatch — `Program.cs:843-863`
- SmolLM Silk real-weights methods — `Program.cs:4082-4267`; synthetic Silk profile/benchmark — `Program.cs:3896-4030`
- Vision Silk dispatch/load — `Program.cs:926-987`; down-convert helpers — `Program.cs:2664-2692`

Observed inconsistencies (confirmed in source):
- ModernBERT F32 Run/Benchmark/CompareGpu ignore `open` and hardcode `GpuSeamFactories.ModernBert`; BenchmarkGpu null-checks then ignores. Device line uses `$"Device: session.DeviceDescription..."` without interpolation braces (literal output bug) in Run/Benchmark/Compare.
- Dispatch passes `open` for F32 path (L1114-1120) and passes F32 factory for bf16/fp16 widened benchmark/compare (L1101-1102,1109-1110) — but methods ignore it. BF16/FP16 RunGpu dispatch uses narrow overloads (correct typed factory, no dead param).
- SmolLM real-weights `mode == "profile"` OR'd into benchmark on Silk+CPU (L1138,1141,1150-1153). No real-weights SmolLM profile implementation exists.
- SmolLM Silk real-weights Run/Benchmark do not print flash-decode mode/chunk; Qwen does (`Qwen.cs:362/432/460/...`); SmolLM synthetic Silk does (`Program.cs:3900,3990`). Real-weights SmolLM Silk device line also missing interpolation braces (L4091,4110,4196,4237).
- `RunSmolLMSyntheticBenchmarkSilk` / `RunSmolLMSyntheticProfileSilk` take `plain` (L3896,L3986) never referenced; callers pass it (L846,L856).
- Vision+Silk+bf16/fp16 loads narrow dtype eagerly (L942-959) then loads F32 and down-converts (L966-987, uses `ToBFloat16VisionTensors`/`ToHalfVisionTensors` L2664-2692) — double-read and stale "Exactly one dtype is read per run" comment (L926-928).

## Decisions (default chosen; escalate if different direction wanted)

- D1: Make ModernBERT F32 `RunGpu/BenchmarkGpu/CompareGpu` use the injected `open` factory (like Laya). Keep signatures; remove the meaningless null-check-then-ignore. Also fix device interpolation to print actual `session.DeviceDescription`. Do NOT add new narrow benchmark/compare overloads (no existing typed narrow benchmark/compare API; would expand surface beyond issue). BF16/FP16 narrow RunGpu overloads already use correct typed factories and take no dead param — leave as-is.
- D2: SmolLM real-weights `profile` -> reject loudly with clear non-zero message (not silent benchmark fallback). Applied to all 4 real-weights dispatch sites (Silk bf16, Silk f32, CPU native, CPU bf16/fp16/f32). Qwen also conflates profile/benchmark but issue scope is SmolLM; do not change Qwen.
- D3: Remove unused `plain` parameter from `RunSmolLMSyntheticBenchmarkSilk`/`RunSmolLMSyntheticProfileSilk` and update the two call sites.
- D4: Vision Silk narrow: make the comment truthful and avoid double-read by skipping eager bf16/half file reads when vision+silk narrow selected (F32 is read and down-converted for those paths; no narrow file read needed). This makes "one dtype read per run" true.

## Proposed changes

1. **`samples/NivaraInference/ModernBert.cs`**
   - `RunGpu`: use `open(config, tensors)` instead of hardcoded factory; fix device line to `$"Device: {session.DeviceDescription}, precision F32"`.
   - `BenchmarkGpu`: keep null-check (signature allows null) but actually use `open`: `ArgumentNullException.ThrowIfNull(open); using var session = open(config, tensors);`; fix device line.
   - `CompareGpu`: use `open(config, tensors)`; fix device line.

2. **`samples/NivaraInference/Program.cs` (SmolLM real-weights dispatch)**
   - Replace `(benchmark || mode == "profile")` routing with explicit handling: if `mode == "profile"` print clear error to stderr and return 1 (unsupported for real-weights smollm; suggest --benchmark or run mode). Keep `benchmark` routing unchanged. Apply at L1138, L1141, L1150-1153.

3. **`samples/NivaraInference/Program.cs` (SmolLM Silk observability)**
   - `RunSmolLMSilk` F32/BF16: fix device interpolation and add `FlashDecode: {flashDecodeMode} (kvChunk={flashDecodeKvChunkSize})` to output (consistent with Qwen/synthetic).
   - `BenchmarkSmolLMSilk` F32/BF16: fix device interpolation and print flash-decode mode/chunk.

4. **`samples/NivaraInference/Program.cs` (dead `plain`)**
   - Remove `plain` parameter from `RunSmolLMSyntheticBenchmarkSilk` and `RunSmolLMSyntheticProfileSilk` signatures/bodies (unused). Update call sites (L846, L856).

5. **`samples/NivaraInference/Program.cs` (vision narrow load/comment)**
   - Make comment accurate: vision Silk narrow path loads F32 and down-converts (runner constructed from F32 map); avoid double-read by not eagerly loading bf16/half tensors when vision+silk narrow is selected.
   - Guard: compute `bool visionSilkNarrow = useSilk && modelType is "mobilenet_v2" or "resnet18" && (bf16 || fp16);` then skip eager bf16/half read when `visionSilkNarrow` (and keep F32() path). Ensure native/layaNative semantics unaffected.

## Blast radius

- Files changed: `samples/NivaraInference/ModernBert.cs`, `samples/NivaraInference/Program.cs` only (sample code).
- Symbols changed: `ModernBert.RunGpu/BenchmarkGpu/CompareGpu` (behavior now uses injected factory; output text fixed). `Program` SmolLM dispatch + 4 SmolLM Silk methods + 2 synthetic silk signatures/call sites + tensor-load guard/comment.
- No `src/` library changes. No public API changes. No package/dep changes.
- Downstream callers: Program.cs dispatch (updated in same change). No other in-repo callers of these sample methods.
- Tests: `tests/Nivara.Tests/Docs/InferenceCliArgumentTests.cs` — covers CLI arg parsing/mode guards; does not assert smollm profile acceptance/rejection or ModernBERT factory wiring. Should be unaffected but run as verification.
- Docs: `samples/NivaraInference/README.md` likely no change needed (behavior becomes more correct/explicit). `docs/TODO.md` temporary.

## Verification

- `dotnet build Nivara.slnx -c Release` (sample compiles; confirms signature changes/call sites).
- Targeted test: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~InferenceCliArgumentTests"`.
- Grep/sanity: confirm no remaining `session.DeviceDescription` literal-without-braces in modified paths; confirm no `|| mode == "profile"` remains for smollm real-weights dispatch; confirm `plain` removed.
- Ask before running broader test suites per AGENTS.md / skill.

## Planned commits

1. `docs: plan issue 1647 inference wiring cleanup` (this file)
2. `fix: use injected ModernBERT Silk session factory` (ModernBert.cs)
3. `fix: make smollm real-weights profile mode explicit` (Program.cs dispatch)
4. `fix: align smollm silk observability and remove dead param` (Program.cs smollm silk methods + call sites)
5. `fix: make vision silk narrow dtype loading explicit` (Program.cs load/comment/guard)
6. (if needed) test/docs follow-up
7. `docs: remove TODO.md — plan executed` (after G2)

## GitHub issues log

- [ ] #1647 — this cleanup (in progress)

Reminder: as each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not rely on memory or wait until plan end.
