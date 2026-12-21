# PR 1999 follow-up — semantics naming + corpus options

## GitHub issues log

- [ ] (none)

## Problem

1. **Result-semantics naming inconsistency (breaking cleanup):** `PopulationShiftResult` exposes `Test` (and `PopulationShiftFrame` emits a `Test` column) while the other SpaceOps results expose `Semantics`. The value text is already the same non-posterior caveat. Unify on `Semantics`.
2. **Corpus tool options object (additive):** `CorpusSpaceOpsAIFunctions.CreateAll` takes several column-name/default parameters; add an options record so growth is non-breaking/ergonomic.

## Decisions (confirmed by human)

- 1: rename `PopulationShiftResult.Test` -> `Semantics` (and frame column `Test` -> `Semantics`), including constructor/Deconstruct/property names. Intentional breaking change; update PublicAPI shipped/unshipped + compat suppressions.
- 2: additive options record (keep existing overload).

## Grounding (G1)

- Code-memory/rg blast radius:
  - `PopulationShiftResult` is shipped (`PublicAPI.Shipped.txt`: type + `Test.get/init` + Deconstruct includes `out string! Test`). Definition: `src/Nivara.Extensions/AI/SpaceOpsResults.cs`. Frame: `src/Nivara.Extensions/AI/SpaceOps.Frame.cs` (`result.Test`, column `Test`). Call sites/tests: `samples/NivaraVdm/Program.cs`, `tests/Nivara.Tests/Vdm/SpaceOpsPopulationShiftTests.cs`, `tests/Nivara.Tests/Vdm/SpaceOpsFrameTests.cs`, `tests/Nivara.Tests/Samples/RagSpaceOpsToolsTests.cs`, `tests/Nivara.Tests/Samples/CorpusSpaceOpsAIFunctionsTests.cs`.
  - `CorpusSpaceOpsAIFunctions.CreateAll` is currently unshipped (in this PR); adding an overload/options record is additive.
- No new external .NET/MEAI API. Standard C# record/options pattern.
- No probe needed.

## Blast radius

- Item 1 (breaking rename): `SpaceOpsResults.cs`, `SpaceOps.Frame.cs`, `PublicAPI.Shipped.txt`, `PublicAPI.Unshipped.txt`, `CompatibilitySuppressions.xml`, `samples/NivaraVdm/Program.cs`, SpaceOps/RAG/Corpus tests asserting `Test`/`"Test"`.
- Item 2 (additive): `CorpusSpaceOpsAIFunctions.cs` (new options record + overload), `PublicAPI.Unshipped.txt`, small test.

## Verification

- Ask before running tests.
- `dotnet build Nivara.slnx -c Release`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted tests: `FullyQualifiedName~SpaceOps|FullyQualifiedName~RagSpaceOpsTools|FullyQualifiedName~CorpusSpaceOpsAIFunctions`
- Docs gate if docs change.
- Pack validation both packages.

## Planned commits

1. `docs: plan semantics/options follow-up in TODO.md`
2. `refactor(ai): rename PopulationShiftResult.Test to Semantics`
3. `feat(ai): add CorpusSpaceOpsAIFunctions options overload`
4. `docs: remove TODO.md — plan executed`
