# Issue 1931 — Promote SpaceOps MEAI tool wrappers into supported package surface

## GitHub issues log

- [ ] #1931 — promote `SpaceOpsAIFunctions` from `samples/Nivara.Samples` into `Nivara.Extensions` (`Nivara.AI`) as a supported MEAI tool surface (or record sample-only rationale). Tracking issue for this branch.

Deferred work / concerns discovered during execution (create issue immediately and record here):
- (none yet)

## Problem

PR #1929 (#1902) added `SpaceOpsAIFunctions` to `samples/Nivara.Samples/SpaceOpsAIFunctions.cs` to avoid expanding the shipped public API surface. That leaves external NuGet consumers unable to use the MEAI tool wrappers without copying the sample file or referencing the sample assembly.

`Nivara.Extensions` already ships the underlying `Nivara.AI.SpaceOps` primitives and result records and already references `Microsoft.Extensions.AI.Abstractions` (exact-pinned in `Directory.Packages.props`; `src/Nivara.Extensions/Nivara.Extensions.csproj`). ADR-011 (`docs/adr/011-public-api-gate-and-planning-surface.md`) governs the public API gate.

## Decision (G1)

**Promote** (recommended; user directed to implement). Rationale:
- The 6 wrapped primitives are already public/supported in `Nivara.Extensions` (`Nivara.AI.SpaceOps`); wrappers are stateless, flat-array/span-free, and already have strong schema/invoke/validation/loop tests.
- MEAI dependency already exists in Extensions; no new dependency.
- Keeping sample-only forces consumers to copy/fork; the issue's acceptance criteria are written for promotion.
- "Sample-only" would be defensible only if we did not want to own an MEAI-shaped tool contract as package surface; the wrappers are a thin, deterministic adapter over already-supported primitives with explicit caveats, so owning them is reasonable.

Scope: include all 6 tools (NearestReference, MembershipByKnnDistance, PopulationShiftRbfMmd, CompareChoiceLogits, KnnOutlierScores, LeaveOneOutCentroidDistances) — all already implemented. `RagSpaceOpsTools` remains sample-only (depends on `RagIndex`/`RagChunk` sample types). `NivaraAIFunctions` remains sample-only (captures model/tokenizer; different contract).

## Grounding (G1)

- MEAI grounding (microsoft-learn MCP): `AIFunctionFactory.Create` + `AIFunctionFactoryOptions` (`Name`/`Description`/`JsonSchemaCreateOptions`) + `[Description]` + `FunctionInvokingChatClient` is the current documented pattern for exposing .NET methods as `AIFunction` tools. Matches existing implementation.
- Codebase grounding (code-memory MCP): `sql_query`/`get_edit_context`/`trace_dependency` confirmed `Nivara.Samples.SpaceOpsAIFunctions` (samples/Nivara.Samples/SpaceOpsAIFunctions.cs) is only consumed by VDM sample (`samples/NivaraVdm/Program.cs`) and tests (`tests/Nivara.Tests/Samples/SpaceOpsAIFunctionsTests.cs`, `SpaceOpsAIFunctionsLoopTests.cs`); no `src/` consumers. `Nivara.AI.SpaceOps` and result records are public in Extensions. `RagSpaceOpsTools` is separate/corpus-bound.
- No new .NET/MEAI API assumption beyond what already compiles; behavior preserved.

## Blast radius

- **New public API (additive):** `src/Nivara.Extensions/AI/SpaceOpsAIFunctions.cs` (namespace `Nivara.AI`) — public static class + 6 name constants + 6 Create*Tool methods + CreateAll + 2 nested public result records (`KnnOutlierScoresResult`, `LeaveOneOutCentroidDistancesResult`). Public API review required.
- **Public API baseline:** `src/Nivara.Extensions/PublicAPI.Unshipped.txt` gains new symbols (RS0026). No Nivara core API change expected.
- **Sample removal/forward:** delete `samples/Nivara.Samples/SpaceOpsAIFunctions.cs` (duplicate) or replace with thin forwarding; update `samples/NivaraVdm/Program.cs` usings/type refs.
- **Tests:** update `tests/Nivara.Tests/Samples/SpaceOpsAIFunctionsTests.cs` and `SpaceOpsAIFunctionsLoopTests.cs` to use package type (`Nivara.AI.SpaceOpsAIFunctions`); keep assertions/coverage unchanged.
- **Docs:** `docs/SPACEOPS.md` and `docs/DECISION-MODELS.md` (scanned docs) + `samples/NivaraVdm/README.md` (not scanned) updated to reference shipped package surface. `tests/Nivara.Tests/Docs/DocumentationSnippetTests.cs` may need string update if it asserts sample-qualified name.
- **Doc gates/pins:** `DocsCoveragePins.cs` only changes if citation/file counts change; verify after docs edits.
- **No runtime behavior change** to SpaceOps primitives; wrappers keep same names/descriptions/schemas/validation/errors.

## Proposed changes

1. **Add supported wrapper in Extensions**
   - Create `src/Nivara.Extensions/AI/SpaceOpsAIFunctions.cs` in namespace `Nivara.AI`.
   - Move the implementation from the sample as-is (same tool names, descriptions, schema constraints, distance alias parsing, validation, result records). Keep nested result records as `SpaceOpsAIFunctions.KnnOutlierScoresResult` / `SpaceOpsAIFunctions.LeaveOneOutCentroidDistancesResult` to preserve shape.
   - XML docs: state MEAI tool wrappers over `SpaceOps`; keep "not a posterior" / "p-value is not P(shifted)" semantics visible in descriptions (already) and summarize in docs.

2. **Remove sample duplication**
   - Delete `samples/Nivara.Samples/SpaceOpsAIFunctions.cs`.
   - Update `samples/NivaraVdm/Program.cs` to use `Nivara.AI.SpaceOpsAIFunctions` (add/adjust using; sample project already references Extensions).
   - Keep `RagSpaceOpsTools` unchanged.

3. **Update tests**
   - Update `tests/Nivara.Tests/Samples/SpaceOpsAIFunctionsTests.cs` and `tests/Nivara.Tests/Samples/SpaceOpsAIFunctionsLoopTests.cs` to reference `Nivara.AI.SpaceOpsAIFunctions` (minimal namespace/type change). Keep all assertions intact.
   - Update `tests/Nivara.Tests/Docs/DocumentationSnippetTests.cs` only if its hardcoded strings require it for the new docs wording.

4. **Public API / pack validation**
   - Add new symbols to `src/Nivara.Extensions/PublicAPI.Unshipped.txt`.
   - Run `dotnet pack` validation for both `Nivara` and `Nivara.Extensions` with `-p:PackageVersion=0.0.0-ci`. No compat suppression expected (additive).

5. **Docs**
   - `docs/SPACEOPS.md`: change "lives in the sample layer..." to shipped `Nivara.AI.SpaceOpsAIFunctions` in `Nivara.Extensions`; update code example to `using Nivara.AI;`.
   - `docs/DECISION-MODELS.md`: update reference to shipped surface.
   - `samples/NivaraVdm/README.md`: update names/references (not scanned, but requested).
   - Run Docs gate and adjust `DocsCoveragePins` arithmetic only if counts changed.

## Verification

- Ask before running `dotnet test` (per AGENTS / skill). Targeted tests:
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --no-restore --filter "FullyQualifiedName~Nivara.Tests.Samples.SpaceOpsAIFunctionsTests|FullyQualifiedName~Nivara.Tests.Samples.SpaceOpsAIFunctionsLoopTests|FullyQualifiedName~Nivara.Tests.Docs.DocumentationSnippetTests.SpaceOpsReadme_AgentToolSnippet_MatchesCompiledShape"`
- Docs gate (if docs changed): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --no-restore --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Build: `dotnet build Nivara.slnx -c Release`
- Pack validation (both): `dotnet pack src/Nivara/Nivara.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci` and `dotnet pack src/Nivara.Extensions/Nivara.Extensions.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci`
- Format: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Sample smoke: `dotnet run --project samples/NivaraVdm/NivaraVdm.csproj -c Release -- --space-ops-tools --embedder hash`

## Planned commits

1. `docs: plan SpaceOps MEAI tool promotion in TODO.md`
2. `feat(extensions): add SpaceOpsAIFunctions MEAI tool surface`
3. `test(samples): retarget SpaceOpsAIFunctions tests to package API`
4. `docs: document shipped SpaceOps MEAI tool wrappers` (if separated; may fold small doc updates into feat/test commits to keep logical units clean)
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

(Commit boundaries may be adjusted to keep one logical change per commit; no unrelated changes.)
