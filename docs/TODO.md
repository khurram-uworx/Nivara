# TODO: Promote SafeTensorsLoader to Nivara (issue #1692 context)

## Problem
- `SafeTensorsLoader` (read-only SafeTensors support, BCL-only implementation) currently lives in `src/Nivara.Extensions/AI/SafeTensorsLoader.cs` (namespace `Nivara.AI`, project `Nivara.Extensions`).
- User request: promote `SafeTensorsLoader` to `Nivara` (core) as a "just file move" where practical (do **not** keep `Extensions` in namespaces). Keep writer beside it later (per #1692 intent) in the new home.
- Branch: `khurram/1692`, created off `khurram/1691`. PR target: `khurram/1691` (per user instruction).

## Proposed changes (high level)
1. **Move implementation** from `src/Nivara.Extensions/AI/SafeTensorsLoader.cs` to `src/Nivara/AI/SafeTensorsLoader.cs` (create `AI/` folder in core). Keep namespace `Nivara.AI` (no `Extensions` segment). Preserve all members/APIs and XML docs.
2. **Public API files (API Analyzers)**: move all `SafeTensorsLoader`-related entries from `src/Nivara.Extensions/PublicAPI.Unshipped.txt` to `src/Nivara/PublicAPI.Unshipped.txt` (remove from Extensions file). No shipped entries found.
3. **Project files**: no new package refs expected (uses BCL: `System.Text.Json`, `System.IO.MemoryMappedFiles`, etc., all available in core). `AllowUnsafeBlocks` already true in core. Ensure file is compiled (default Compile glob includes `**/*.cs`, so adding under `src/Nivara/AI/` is fine).
4. **Consumers in Extensions**: `src/Nivara.Extensions/AI/BertModel.cs` and `src/Nivara.Extensions/AI/EmbeddingGemma2CpuSession.cs` call `SafeTensorsLoader.Read(...)` in namespace `Nivara.AI`; after move, type is in Nivara assembly (same namespace) — should compile unchanged (Extensions already references Nivara). No `using` changes expected.
5. **Tests**: `Nivara.Tests` already references `Nivara.csproj` and `Nivara.Extensions.csproj`. Tests for `SafeTensorsLoader` (`AutoDiff/SafeTensorsLoader*Tests.cs`) use `Nivara.AI.SafeTensorsLoader` — should remain valid (type now in core assembly). `Nivara.PerformanceTests/SafeTensorsLoadBenchmark.cs` also references it; verify after move.
6. **Docs**: update `docs/SAFETENSORS.md` if it implies the implementation lives in Extensions (scan for `src/Nivara.Extensions/AI/SafeTensorsLoader` or `Nivara.Extensions`). Also consider `AGENTS.md` "Where to look" lines mentioning `Nivara.Extensions/AI/SafeTensorsLoader.cs`.
7. **`Nivara.Extensions.csproj` / XML**: no explicit compile include for the file; deletion is enough. Rebuild will refresh generated XML; PublicAPI entries removed from Extensions file.

## Blast radius (G1)
- **Files/symbols touched**: move one source file; edit two PublicAPI.Unshipped.txt files; possibly small doc edits (`docs/SAFETENSORS.md`, `AGENTS.md`). No behavior change intended.
- **Downstream**: `Nivara.Extensions` (AI code calling `SafeTensorsLoader` in same namespace), `Nivara.Tests`, `Nivara.PerformanceTests`. All already reference `Nivara` project; assembly location of the type changes (Extensions -> Nivara). Public API surface moves to Nivara package/assembly for this type.
- **Tests covering**: `tests/Nivara.Tests/AutoDiff/SafeTensorsLoaderBf16Tests.cs`, `SafeTensorsLoaderDtypeTests.cs`, `SafeTensorsLoaderHalfF16Tests.cs`. Perf benchmark `tests/Nivara.PerformanceTests/SafeTensorsLoadBenchmark.cs`.

## Verification steps (plan)
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Build: `dotnet build Nivara.slnx -c Release` (or at least affected projects)
- Targeted tests: SafeTensors loader tests in `Nivara.Tests` (Release), filter `FullyQualifiedName~SafeTensorsLoader`
- Ask human before running longer test suites

## Planned commits (iterative)
1. `docs: plan promote SafeTensorsLoader to Nivara (TODO)` (this file)
2. Move `SafeTensorsLoader.cs` to `src/Nivara/AI/` and adjust PublicAPI files (Extensions + Nivara Unshipped). Keep namespace `Nivara.AI`.
3. Update docs references (`docs/SAFETENSORS.md`, `AGENTS.md`) if needed.

## GitHub issues log
- (none created yet; will add here if any deferred work discovered)

## Notes
- User wants PR to target `khurram/1691`. Will confirm base when creating PR.
