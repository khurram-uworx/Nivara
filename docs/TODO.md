# TODO: #1533 XML doc cref/reference warning burn-down

Issue: https://github.com/khurram-uworx/Nivara/issues/1533 (docs, Nice-to-Haves)
Branch: `khurram/1533` (based on `khurram/1532`)

## Problem

Issue #1533 tracks remaining XML-doc reference warnings in shipping source projects, suppressed in `Directory.Build.props`:
- `CS0419` ambiguous cref
- `CS1571` duplicate param tag
- `CS1574` unresolved cref
- `CS1587` XML comment not placed on a valid language element

Baseline (issue, 2026-11 snapshot): Nivara CS0419 50 / CS1571 50 / CS1574 28 / CS1587 not observed; Extensions CS0419 62 / CS1574 54 / CS1571 50 / CS1587 not observed.

Refreshed unique counts (Release rebuild, warnings surfaced; rebuild emits each warning twice so raw is 2x):
- `src/Nivara`: CS0419 28, CS1571 25, CS1574 14, CS1587 0 (total 67 unique)
- `src/Nivara.Extensions`: CS1574 51, CS0419 37, CS1571 25, CS1587 13 (total 126 unique)
- Total: 193 unique (386 raw emitted)

## Proposed changes

Behavior-neutral XML doc fixes only (no API/logic changes).

1. **CS1571 duplicate param tags — `src/Nivara/NivaraFrameExtensions.cs` (25)**
   - Remove stacked/orphaned XML doc blocks left above `Join(this NivaraFrame left, NivaraFrame right, JoinType joinType, JoinKey[] joinKeys, ...)` (lines ~555-634 region). Keep a single correct doc block for that method.

2. **CS0419 ambiguous cref — both projects (65 unique)**
   - Disambiguate overload crefs by adding parameter lists / fully-qualified signatures.
   - Hotspots: `Module.cs` (`GetParameters`/`Parameters` overloads), `QueryFrame.cs` (`AsStream` overloads), `WindowSpec.cs`/`WindowFrameExtensions.cs` (`OrderBy` overloads), `ReverseGradOperations.cs`/`ForwardGradOperations.cs`/`AttentionKernels.cs` (`MultiHeadAttention`/`ApplyMask`/`SoftmaxGradient` overloads), `FusedExpressionEvaluator.cs`/`FusedKernel.cs` (BCL overloads), `ColumnStorage.cs` (`Tensor<T>.TryGetSpan`), `BertModel.cs`/`LayaHeadModel.cs`/ModernBERT aliases (model overloads), etc.
   - Verify actual overload signatures with code-memory before editing.

3. **CS1574 unresolved cref — both projects (65 unique)**
   - Fix wrong generic arity: `LlamaCausalAttention{TModel}.ForwardCached/ForwardPrefill` -> `LlamaCausalAttention{TModel,TWeight}.ForwardCached/ForwardPrefill` (confirmed by code-memory: type has 2 generic args).
   - Qualify cross-namespace refs: `PerformanceWarning` -> `Diagnostics.PerformanceWarning` or fully qualified (symbol lives in `Nivara.Diagnostics`).
   - Fix bad/missing member refs (`MultiplyCore{T}`, `ApplyMask{T}(...)` bad cref form, `MakeGenericMethod(Type)` unresolved in XML cref context, etc.) by pointing to the real symbol/name or using `<c>` where a cref is not resolvable.
   - Verify each target with code-memory symbol lookup.

4. **CS1587 invalid XML doc placement — `src/Nivara.Extensions/Silk/SilkLlamaLoRATrainer.cs` (13 unique)**
   - Record positional-parameter `/// <summary>` comments are not valid on parameter positions. Convert to record-level `<param name="...">` documentation (or move summaries into the record summary/param tags) per C# doc rules.
   - Confirm pattern and fix style with microsoft-learn grounding.

5. **Remove suppression**
   - `Directory.Build.props`: remove `CS0419;CS1571;CS1574;CS1587` from `<NoWarn>` and update the comment. (#1532 already removed in this branch's base.)

## Grounding / decisions (G1 gate)

- Ground C# XML cref/param rules via microsoft-learn MCP (cref overload disambiguation, param on record positional params / CS1587).
- Use code-memory MCP to confirm symbol names/signatures/generic arity before fixing unresolved/ambiguous crefs.
- Decision/red flag: if a cref target symbol truly does not exist (renamed/removed), prefer correcting to the real symbol; if no real symbol exists, replace cref with `<c>`/plain text rather than inventing a target. Escalate if meaning is unclear.

## Blast radius

- Files: XML-doc comments only in `src/Nivara` and `src/Nivara.Extensions` (~25 files Nivara, ~18 files Extensions) + `Directory.Build.props`.
- No runtime/API/behavior changes; no public signature changes.
- Risk: low (doc-only). Main risk is an incorrect cref signature that still compiles but points to wrong overload — mitigated by code-memory symbol verification and clean rebuild.
- Tests: no behavior change expected; targeted build + affected-area tests if any doc-comment-adjacent test exists (unlikely). Full suite not required for doc-only changes but follow AGENTS (ask before running).

## Verification

- `dotnet build src/Nivara/Nivara.csproj -c Release -p:TreatWarningsAsErrors=false -p:NoWarn="NU1701" -t:Rebuild` (count #1533 codes, expect 0 after fixes)
- `dotnet build src/Nivara.Extensions/Nivara.Extensions.csproj -c Release -p:TreatWarningsAsErrors=false -p:NoWarn="NU1701" -t:Rebuild` (expect 0)
- `dotnet build Nivara.slnx -c Release -t:Rebuild` with normal props (must succeed after NoWarn removal)
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted tests only if warranted; ask before running tests / full suite.

## Planned commits

1. `docs: plan #1533 XML doc cref/reference warning burn-down in TODO.md`
2. `Fix duplicate/orphaned XML param docs in NivaraFrameExtensions`
3. `Fix ambiguous XML cref overload references for #1533`
4. `Fix unresolved XML cref references for #1533`
5. `Fix misplaced XML docs on SilkLlamaLoRATrainer record params`
6. `Remove #1533 XML doc cref warning suppressions`
7. `docs: remove TODO.md — plan executed` (only after G2 clears)

(Commits may be split/merged if a smaller logical unit is cleaner; each stays one logical change.)

## GitHub issues log

- [ ] (none yet) — create immediately if deferred work/concern found during execution.

Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not rely on memory.
