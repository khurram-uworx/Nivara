# Plan: #1531 XML doc burn-down (CS1570/CS1584/CS1658)

Issue: https://github.com/khurram-uworx/Nivara/issues/1531
Branch: `khurram/1551` (off `khurram/1695`, PR targets `khurram/1695`)

## Problem

Malformed XML doc comments in `src/Nivara.Extensions` emit CS1570/CS1584/CS1658. They are suppressed globally in `Directory.Build.props` (`NoWarn` includes `CS1570;CS1584;CS1658`) until burned down. Baseline in issue (pre-#1164): Extensions CS1570 32 / CS1584 2 / CS1658 2; core none.

Live refresh (2026-12-06, Release, full solution build with the 3 codes surfaced, warnings-as-errors off): **no warnings in `src/Nivara` and no other warnings anywhere in the solution**; `src/Nivara.Extensions` has **18 unique warning lines across 5 doc blocks / 4 files** (CS1570=14, CS1584=2, CS1658=2). The baseline counts were stale.

## Grounding (G1)

- Microsoft Learn (`microsoft_docs_search`): CS1570 = badly formed XML; angle brackets in doc text must be HTML-encoded as `&lt;` / `&gt;` (or CDATA). Recommended XML tags doc confirms: "If you want angle brackets to appear in the text of a documentation comment, use the HTML encoding of `&lt;` and `&gt;`..." For `cref`, generic identifiers may use braces (`List{T}`) or escaped angle brackets (`List&lt;T&gt;`); but a constructed generic with a keyword type name (`Vector{ushort}`) is parsed as a type-parameter declaration (CS1658) and is an invalid cref (CS1584). Using `<c>Vector&lt;ushort&gt;</c>` preserves meaning without a broken cref.
- Code-memory MCP: located owning symbols/docs (`SymbolRecord`) and confirmed impact (`RelationshipRecord` References) — affected types referenced by GPU tests and samples; change is doc-comment-only.
- Blast radius: 4 source files under `src/Nivara.Extensions` (doc comments only) + `Directory.Build.props` (remove 3 codes from global `NoWarn`, update tracking comment). No runtime/API/behavior change. No `docs/*.md` changes beyond this plan file, so DocsCoveragePins not expected to move.

## Proposed changes (minimal, meaning-preserving)

1. `src/Nivara.Extensions/AI/SafeTensorsLoader.cs` — `SafeTensorsLoader.WidenBf16ToF32` summary (line ~127):
   - ` <see cref="Vector{ushort}"/>` -> `<c>Vector&lt;ushort&gt;</c>` (keeps type name visible; avoids invalid constructed-generic cref).

2. `src/Nivara.Extensions/IO/ArrowInterop.cs` — `ConvertArrowColumnToNivaraColumnInt` summary (line ~1178):
   - `NivaraColumn<int>` -> `NivaraColumn&lt;int&gt;`.

3. `src/Nivara.Extensions/Silk/GpuTextConvClassifier.cs` — class summary (lines ~20,22):
   - `(ConvTextClassifierModel<float>)` -> `(ConvTextClassifierModel&lt;float&gt;)`
   - `CPU<->Silk` -> `CPU&lt;-&gt;Silk`

4. `src/Nivara.Extensions/Silk/GpuTextLinearClassifier.cs` — class summary (lines ~18,20):
   - `(TextClassifierModel<float>)` -> `(TextClassifierModel&lt;float&gt;)`
   - `CPU<->Silk` -> `CPU&lt;-&gt;Silk`

5. `src/Nivara.Extensions/Silk/GpuTokenClassifier.cs` — class summary (line ~14):
   - `CPU<->Silk` -> `CPU&lt;-&gt;Silk`

6. `Directory.Build.props`:
   - Remove `CS1570;CS1584;CS1658` from `<NoWarn>`.
   - Update the tracking comment to reflect #1531 burned down (leave #1532/#1533 as tracked).

## Verification

- `dotnet build Nivara.slnx -c Release` (clean, no CS1570/CS1584/CS1658; TreatWarningsAsErrors stays true).
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (pre-PR gate).
- Confirm no docs pin impact (no `docs/*.md` changes). If anything under docs/ changed, run `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- Ask before running broader tests; targeted build is the primary gate for this doc-comment-only change.

## Planned commits

1. `docs: plan #1531 XML doc warning burn-down in TODO.md` (this plan)
2. `Fix malformed XML docs and remove CS1570/CS1584/CS1658 suppression` (code + Directory.Build.props; build green)
3. `docs: remove TODO.md — plan executed` (after G2 review clears)

## GitHub issues log

- [ ] #1531 — burn down CS1570/CS1584/CS1658 malformed XML doc warnings (this work). No new deferred issues discovered during planning.

Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here — don't rely on memory or wait until the end of the plan.
