# TODO: #1652 Laya CPU narrow compare parity

## Problem

Issue: https://github.com/khurram-uworx/Nivara/issues/1652 (open)

After #1648, Laya Silk bf16/fp16 compare is native (GPU-vs-CPU same-dtype/native reference). Laya CPU inference/benchmark supports narrow modes, but CPU compare is F32-only (`Laya.Compare` takes float tensors in `samples/NivaraInference/Laya.cs`). This leaves a CPU/Silk knob inconsistency.

Observed current behavior:
- `Laya.Compare` (`samples/NivaraInference/Laya.cs:653-810`) is hardcoded to `Dictionary<string,(float[] Data,int[] Shape)>` + `LoadModels<float,float>(...)` and prints no precision label.
- `Program.cs` CPU Laya dispatch (`:1136-1145`) returns `Laya.Compare(F32(), modelDir)` early for all CPU compare requests (before narrow branches).
- `Program.cs` `ConsumesNarrow` (`:111-119`) marks Laya `compare => useSilk` only, so CPU bf16/fp16 compare is rejected by the narrow guard (`:811-835`).
- Native CPU (`--precision native`, Laya F16 storage/F32 compute) is **not** blocked by the bf16/fp16 guard but still hits the early F32 compare return => silent widen/misdispatch (same class of bug).
- Silk compare already supports narrow/same-dtype paths (`Laya.CompareGpu` float + Half/BF16 overloads in `Laya.Narrow.cs`) and prints precision/reference labels.
- README states "compare_diag and CPU narrow compare remain F32-only and reject loudly" (`samples/NivaraInference/README.md:85`).

## Proposed changes

1. **Genericize CPU compare** (`samples/NivaraInference/Laya.cs`)
   - Change `Compare` to generic `Compare<TModel,TWeight>(Dictionary<string,(TWeight[] Data,int[] Shape)> tensors, string modelDir, string precisionLabel)` mirroring `Run<TModel,TWeight>`/`RunBenchmark<TModel,TWeight>`.
   - Use `LoadModels<TModel,TWeight>(...)` (not float,float).
   - Add precision to output (header/device line) so labels report actual precision/path (no silent widen).
   - Keep Python-wheel fixture reference logic unchanged (prompts/logits/act/answers are float fixtures; logits/action outputs are float/double). Gate remains `GateRelTol`.
   - Add a float convenience overload `Compare(Dictionary<string,(float[] Data,int[] Shape)> tensors, string modelDir)` delegating to `Compare<float,float>(..., "F32")` to keep existing float callers stable (`InferenceCompare.LayaCompare`, perf probe).

2. **Wire Program.cs dispatch/guard** (`samples/NivaraInference/Program.cs`)
   - `ConsumesNarrow`: change Laya `"compare" => useSilk` to `"compare" => true` (CPU narrow compare supported; train/compare_diag remain false).
   - CPU Laya dispatch: replace early `if (compare) return Laya.Compare(F32(), modelDir);` with precision-branched compare:
     - bf16 -> `Laya.Compare<BFloat16,BFloat16>(tensorsBf16, modelDir, "BFloat16")`
     - layaNativeCpu -> `Laya.Compare<float,Half>(tensorsHalf, modelDir, "native (F16 storage, F32 compute)")`
     - fp16 -> `Laya.Compare<Half,Half>(tensorsHalf, modelDir, "Half")`
     - f32 -> `Laya.Compare<float,float>(F32(), modelDir, "F32")`
   - This fixes native silent widen as well as bf16/fp16 rejection.

3. **Tests** (`tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs`)
   - Move/replace rejection case `laya --precision bf16 compare` (CPU) with accepted case(s); add `fp16` and `native` CPU compare accepted cases (covering acceptance criteria + native parity/no-silent-widen).
   - Keep existing accepted F32/Silk compare cases; keep train/compare_diag rejections unchanged.
   - Verify coverage comment remains accurate.

4. **Docs** (`samples/NivaraInference/README.md`, and `docs/LAYA.md` only if needed)
   - Update README line 85: CPU narrow compare is no longer blanket F32-only for Laya (supported natively, no silent widen); `compare_diag` and ModernBERT CPU narrow compare remain F32-only/reject loudly.
   - Confirm help text/matrix is consistent.

## Blast radius

- `samples/NivaraInference/Laya.cs` — `Compare` signature becomes generic + float overload added; internal call to `LoadModels<float,float>` becomes generic. Callers of `Laya.Compare(float, string)` remain source-compatible via overload.
- `samples/NivaraInference/Program.cs` — Laya CPU compare dispatch/guard only; no other model modes affected. `ConsumesNarrow` change is scoped to Laya compare.
- `samples/NivaraInference/InferenceCompare.cs` — no required change (float wrapper still binds). `tests/Nivara.PerformanceTests/InferenceCompareProbe.cs` float caller unaffected.
- `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` — test expectation updates/additions only.
- `samples/NivaraInference/README.md` / `docs/LAYA.md` — doc text only.
- No `src/` library changes. No public Nivara package API changes. No DocsCoveragePins impact expected (no `docs/*.md` file added/removed, no citations added/removed).

## Verification

- (ask before running) `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (fix if needed)
- (ask before running) targeted tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~InferenceCliArgumentTests"`
- (ask before running, if docs touched) `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (only if doc/citation/count changes require; not expected)
- Manual smoke (needs model+fixtures, not run in CI here): `dotnet run --project samples/NivaraInference -c Release -- laya compare --precision bf16|fp16|native`

## Planned commits

1. `docs: plan Laya CPU narrow compare parity (#1652)` (this file)
2. `feat: support Laya CPU narrow compare (#1652)` (Laya.Compare generic + dispatch/guard)
3. `test: cover Laya CPU narrow compare CLI combos (#1652)` (InferenceCliArgumentTests updates)
4. `docs: record Laya CPU narrow compare support (#1652)` (README/LAYA doc tweak) — may fold into feat/test if tiny; keep logical.
5. `docs: remove TODO.md — plan executed` (only after G2 passes)

## Grounding (G1)

- Code-memory MCP: inspected `Laya.Compare` (653-810), `Laya.Run<TModel,TWeight>` (75-91), `LoadModels<TModel,TWeight>` (554-568), `Laya.CompareGpu` float/Half/BF16, Program.cs Laya dispatch/ConsumesNarrow, `InferenceCompare.LayaCompare`, `InferenceCompareProbe` caller, and existing InferenceCliArgumentTests cases.
- microsoft-learn MCP grounding: PENDING (perform after plan commit; confirm IFloatingPointIeee754/BFloat16/Half generic constraint usage pattern is consistent with existing sample patterns / .NET 11 docs; no new BCL member assumptions beyond existing code).
- Blast radius: sample CLI + sample tests + docs only; no src/ changes.

Decision/red flags to escalate: none identified so far. Native CPU compare is currently silently widened (not rejected) — fixing it is required for "no silent widen"; plan includes native acceptance. If this is not wanted, stop.

## GitHub issues log

- [ ] #1652 — Laya CPU narrow compare parity (this plan)

Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Don't wait until the end.
