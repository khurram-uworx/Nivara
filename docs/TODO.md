# Plan: Issue #1625 — promote Qwen.RunToolsSilk helper to unblock Wave 5

## Problem

Refactoring Waves 1-4 promoted test-referenced helpers from CLI sample projects into `Nivara.Samples` so `Nivara.Tests` can drop compile-time references to `NivaraChat`/`NivaraClassifier`/`NivaraInference` (Wave 5, `docs/plan/REFACTORING.md`). Wave 3 partially promoted Qwen helpers (`QwenHelpers` sidecar in `samples/Nivara.Samples/Inference/QwenHelpers.cs`, namespace `NivaraInference`) but left `NivaraInference.Qwen.RunToolsSilk<T>` in `samples/NivaraInference/Qwen.cs:351-423`.

The only compile-time test caller is `tests/Nivara.Tests/Qwen/SilkQwenToolsWeatherLoopTests.cs:50` (`NivaraInference.Qwen.RunToolsSilk(...)`), which blocks removing `samples/NivaraInference/NivaraInference.csproj` from `tests/Nivara.Tests/Nivara.Tests.csproj` (Wave 5).

Note: other `NivaraInference`-namespace usages in tests (`QwenHelpers.*`, `NivaraTypeSafeLayaMapping`) already resolve to types compiled into `Nivara.Samples`; they do not require the CLI project reference. `InferenceCliArgumentTests` is process-spawning (path-based DLL) and does not use NivaraInference types.

## Blast radius

- `samples/NivaraInference/Qwen.cs` — extract `QwenChatTemplate` (inference, MEAI-free, `:44-132`) and `QwenToolParser` (`:135-172`) into a linkable file; re-implement `RunToolsSilk` as thin CLI wrapper; centralize `GoGetWeather` usage. `RunTools` (CPU, `:705-801`) also uses the same template/parser/GoGetWeather and must keep compiling/behaving the same.
- `samples/NivaraInference/QwenTooling.cs` (new, canonical source location for the split types) — holds inference `QwenChatTemplate` + `QwenToolParser` (same namespace `NivaraInference`, internal static). Linked-compiled into `Nivara.Samples`; excluded from `NivaraInference` (Wave 4 pattern).
- `samples/Nivara.Samples/Nivara.Samples.csproj` — add Compile Include link for `QwenTooling.cs`; add `InternalsVisibleTo("NivaraInference")` (needed because promoted types remain internal and NivaraInference excludes its local copy).
- `samples/NivaraInference/NivaraInference.csproj` — add `Compile Remove="QwenTooling.cs"`.
- `samples/Nivara.Samples/Inference/QwenToolLoop.cs` (new) — narrow reusable Silk weather-tool-loop helper + result record (namespace `NivaraInference`, internal; tests are friends via existing IVT). No Console output.
- `tests/Nivara.Tests/Qwen/SilkQwenToolsWeatherLoopTests.cs` — switch to promoted helper; drop dead `LoadConfig()`/unused CPU model load; keep `[Category("Gpu")]` + model/OpenCL skip guards.
- `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` — revise only if doc/citation counts actually change (this refactor touches no `docs/*.md`; expect no pin change).

Downstream callers of `RunToolsSilk<T>` (code-memory trace): none resolved in index; source confirms only the test. Dependencies of `RunToolsSilk<T>`: `QwenChatTemplate.*`, `QwenToolParser.*`, `Qwen.IsInt8Env()`, `Qwen.GenerateSilk` (delegates to `QwenHelpers.GenerateSilk`), `Qwen.ToSilkConfig`, `Qwen.GoGetWeather`. `GoGetWeather` is also used by CPU `RunTools` (`Qwen.cs:755`).

## Proposed changes

1. **Split/promote inference tooling (Wave 4 compile-ownership pattern)**
   - Create `samples/NivaraInference/QwenTooling.cs` containing `QwenChatTemplate` and `QwenToolParser` moved verbatim from `Qwen.cs` (namespace `NivaraInference`, internal static, same behavior).
   - Remove those two classes from `samples/NivaraInference/Qwen.cs`.
   - `samples/Nivara.Samples/Nivara.Samples.csproj`: add `<Compile Include="..\NivaraInference\QwenTooling.cs" Link="Inference\QwenTooling.cs" />`.
   - `samples/NivaraInference/NivaraInference.csproj`: add `<Compile Remove="QwenTooling.cs" />`.
   - `samples/Nivara.Samples/Nivara.Samples.csproj`: add `InternalsVisibleTo` for `NivaraInference`.

2. **Add narrow reusable Silk tool-loop helper in Nivara.Samples**
   - New `samples/Nivara.Samples/Inference/QwenToolLoop.cs` (namespace `NivaraInference`).
   - `internal sealed record QwenWeatherToolLoopResult(string ToolTurnText, string ToolName, string City, string WeatherResult, string FinalAnswer, int ToolTurnTokenCount, int FinalTurnTokenCount)` with `bool Success => FinalAnswer.Contains("partly cloudy", StringComparison.OrdinalIgnoreCase)`.
   - `internal static class QwenToolLoop` with `internal static QwenWeatherToolLoopResult RunWeatherToolLoopSilk<T>(Dictionary<string, (T[] Data, int[] Shape)> tensors, string modelDir, bool useKvCache, string text, SilkFlashDecodeMode flashDecodeMode = SilkFlashDecodeMode.Off, int flashDecodeKvChunkSize = 256) where T : struct, IFloatingPointIeee754<T>`.
   - Helper does: load config/tokenizer (`LlamaLoader.LoadConfigAndTokenizer`), open `SilkQwenSession` (dispose via using), render prompt via promoted `QwenChatTemplate`, generate via `QwenHelpers.GenerateSilk`, parse via `QwenToolParser`, call `GoGetWeather`, render final prompt, generate final answer, return result. No Console I/O.
   - Centralize `GoGetWeather` as `internal static` in `QwenToolLoop` (or `QwenHelpers`) and update `Qwen.cs` to call it (used by CPU `RunTools` too) — single authoritative implementation.

3. **Keep CLI orchestration in NivaraInference**
   - Re-implement `Qwen.RunToolsSilk<T>` to call `QwenToolLoop.RunWeatherToolLoopSilk(...)` and keep existing Console output / exit-code behavior (prints header, device/config/build timing, prompt, tool turn/final answer, semantic note; returns 0/2). Console orchestration remains in NivaraInference.

4. **Update test**
   - `SilkQwenToolsWeatherLoopTests`: call promoted helper directly; assert `result.Success` is true and `result.FinalAnswer` contains `"partly cloudy"` (case-insensitive). Remove Console capture and dead `LoadConfig()`/unused model. Keep skip guards.

5. **Docs/coverage pins review**
   - No docs files changed; no citation changes. Confirm `DocsCoveragePins` unchanged. If any count is affected (unexpected), revise with arithmetic comment per AGENTS.md.

## Verification

- `dotnet build Nivara.slnx -c Release` (after each logical step as needed).
- Ask before running tests (AGENTS.md). Targeted tests (Release): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkQwenToolsWeatherLoopTests|FullyQualifiedName~SynthesizeTensorsBiasGatingTests|FullyQualifiedName~SilkQwenKvCacheTests|FullyQualifiedName~NivaraTypeSafeClientTests|FullyQualifiedName~InferenceCliArgumentTests"`.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.
- Docs gate only if docs touched (not expected): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- Confirm no remaining compile-time dependency on NivaraInference CLI types in tests: `rg "NivaraInference.Qwen\\." tests/Nivara.Tests --glob "*.cs"` should be empty (namespace usages of `NivaraInference.QwenHelpers` / `NivaraTypeSafeLayaMapping` remain and are satisfied by Nivara.Samples).

## Planned commits

1. `docs: plan #1625 RunToolsSilk promotion in TODO.md`
2. `refactor: promote Qwen tool-loop helper to Nivara.Samples` (split tooling, add helper, thin CLI wrapper, update test, csproj/IVT wiring)
3. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

(If verification/pin review forces a fix, add a focused commit before step 3 and re-run G2.)

## GitHub issues log

- [ ] #1625 — promote Qwen.RunToolsSilk helper to unblock Wave 5 (this plan)
- [ ] (none created so far)

Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in this log.
