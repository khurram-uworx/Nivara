# Plan: Clean factories (`Task`/`Task<T>` pattern)

Branch: `khurram/clean-factories`
Skill: `iterative-work` (G1 grounding before implementation, G2 review before deleting this plan)

## Problem

Factory methods live in inconsistent / noisy places:

- `NivaraColumn<T>.Create(T[])` / `Create(ReadOnlySpan<T>)` are static factories on the generic type (`NivaraColumn<T>.Create(...)`) — not idiomatic C#; type inference is weaker than a non-generic sibling.
- `NivaraSeries<T>.Create(...)` (3 overloads) same issue.
- `ChunkedColumn<T>.Create(IEnumerable<IColumnStorage<T>>)` (internal) same issue.
- A third "builder/factory" class exists for collection expressions / nullable creation: `NivaraColumnBuilder` (public, `[CollectionBuilder]` target, only `Create<T>(ReadOnlySpan<T>)`, pure forwarder) and `NivaraColumnFactory` (public, only `CreateFromNullable<T>(T?[])`, real nullable-unbox logic but just a factory). `NivaraSeriesBuilder` same for series. These are noise; the BCL pattern is `Task`/`Task<T>` (non-generic static sibling + generic type).

User direction (confirmed): keep `Nivara` prefix; use two-class pattern (`NivaraColumn` + `NivaraColumn<T>`), not a third Builder class. `NivaraColumn` should own the bunch of creates. Builder classes confirmed not clever (CollectionBuilder target only / forwarder; factory is plain factory logic).

## Grounded facts (code-memory / source)

- Generic-type `Create` methods (exact pattern): 6 total.
  - `Nivara.NivaraColumn<T>.Create(ReadOnlySpan<T>)` — public (`src/Nivara/NivaraColumn.cs:325`)
  - `Nivara.NivaraColumn<T>.Create(T[])` — public (`src/Nivara/NivaraColumn.cs:300`)
  - `Nivara.NivaraSeries<T>.Create(ReadOnlySpan<T>, object[]?)` — public (`src/Nivara/NivaraSeries.cs:104`)
  - `Nivara.NivaraSeries<T>.Create(T[], object[]?)` — public (`src/Nivara/NivaraSeries.cs:89`)
  - `Nivara.NivaraSeries<T>.Create(T[], string[])` — public (`src/Nivara/NivaraSeries.cs:128`)
  - `Nivara.Storage.ChunkedColumn<T>.Create(IEnumerable<IColumnStorage<T>>)` — internal (`src/Nivara/Storage/ChunkedColumn.cs:310`)
- Existing companions: `NivaraColumnBuilder` (`src/Nivara/NivaraColumnBuilder.cs`, public static, collection builder, forwarder only), `NivaraSeriesBuilder` (`src/Nivara/NivaraSeriesBuilder.cs`), `NivaraColumnFactory` (`src/Nivara/NivaraColumnFactory.cs`, public static, `CreateFromNullable<T>`).
- No non-generic `NivaraColumn`/`NivaraSeries`/`ChunkedColumn` type exists today (name free; can coexist with generic arity like `Task`/`Task<T>`).
- CollectionBuilder attributes: `NivaraColumn<T>` -> `[CollectionBuilder(typeof(NivaraColumnBuilder), nameof(NivaraColumnBuilder.Create))]`; `NivaraSeries<T>` -> `[CollectionBuilder(typeof(NivaraSeriesBuilder), nameof(NivaraSeriesBuilder.Create))]`.
- Source usage blast radius (grep, excluding bin/obj): `NivaraColumn<T>.Create(` = 114 refs; `NivaraSeries<T>.Create(` = 24 refs; `ChunkedColumn<T>.Create(` = 1 ref (`tests/Nivara.Tests/Storage/ChunkedColumnTests.cs:306`).
- Related-but-not-identical members on `NivaraColumn<T>` (scope decision): `CreateFromSpans` (public static), `CreateFromOwnedArray`/`CreateFromOwnedArrays` (internal static). `NivaraSeries<T>` has internal `Empty()`.

## Proposed changes

### A. Canonical non-generic factory types (Task/Task<T> pattern)

1. **`NivaraColumn` (new, `public static class`, new file `src/Nivara/NivaraColumn.Factory.cs` or `src/Nivara/NivaraColumn.Static.cs`)** — canonical factory home:
   - `public static NivaraColumn<T> Create<T>(T[] values)` (inferable)
   - `public static NivaraColumn<T> Create<T>(ReadOnlySpan<T> values)`
   - `public static NivaraColumn<T> CreateFromNullable<T>(T?[] values) where T : struct` (moved from `NivaraColumnFactory`; keeps logic)
   - Keep implementation single-sourced (delegate to `NivaraColumn<T>` internal ctor/path or move logic; prefer minimal churn).

2. **`NivaraSeries` (new, `public static class`)**:
   - `public static NivaraSeries<T> Create<T>(T[] values, object[]? index = null)`
   - `public static NivaraSeries<T> Create<T>(ReadOnlySpan<T> values, object[]? index = null)`
   - `public static NivaraSeries<T> Create<T>(T[] values, string[] index)`

3. **`ChunkedColumn` (new, `internal static class`, in `src/Nivara/Storage/`)**:
   - `internal static IColumnStorage<T> Create<T>(IEnumerable<IColumnStorage<T>> storages)`

### B. Retire third builder/factory classes

- Remove `NivaraColumnBuilder` (public) — replaced by `NivaraColumn`. Update `[CollectionBuilder(typeof(NivaraColumnBuilder), nameof(NivaraColumnBuilder.Create))]` on `NivaraColumn<T>` to `[CollectionBuilder(typeof(NivaraColumn), nameof(NivaraColumn.Create))]`.
- Remove `NivaraColumnFactory` (public) — `CreateFromNullable<T>` moves to `NivaraColumn`.
- Remove `NivaraSeriesBuilder` (public) — replaced by `NivaraSeries`. Update `[CollectionBuilder]` on `NivaraSeries<T>`.

### C. Generic-type static `Create` methods

- Remove `NivaraColumn<T>.Create(T[])` and `Create(ReadOnlySpan<T>)` (public) — **intentional public API break** (replaced by `NivaraColumn.Create<T>`). Same for `NivaraSeries<T>.Create` overloads.
- `ChunkedColumn<T>.Create` is internal — remove/move (no public compat concern).
- Keep `NivaraColumn<T>.CreateFromSpans` (public) and internal `CreateFromOwnedArray`/`CreateFromOwnedArrays` as-is for this change (different names / internal hot path; avoid over-scope). Re-evaluate only if grounding shows a problem.

### D. Mechanical migration

- Update all source/tests/samples/docs call sites to `NivaraColumn.Create(...)` / `NivaraSeries.Create(...)` / `ChunkedColumn.Create(...)`.
- Update code referencing `NivaraColumnBuilder`/`NivaraSeriesBuilder`/`NivaraColumnFactory` (attributes, XML docs, `Metrics/NivaraMetrics.cs` error message, `Helpers/ColumnFactory.cs`).
- Update `NivaraColumn<T>.Empty()` / internal sites that used `NivaraColumn<T>.Create(ReadOnlySpan<T>.Empty)` to use canonical path (or keep an internal shim) — prefer `NivaraColumn.Create<T>(ReadOnlySpan<T>.Empty)`.

### E. Public API / docs / packaging

- Update `src/Nivara/PublicAPI.Unshipped.txt` for removed/added symbols.
- Add targeted `CompatibilitySuppressions.xml` entries for intentional breaks (tied to specific symbols) if pack validation fails. Do not bump baseline.
- Run pack validation for BOTH packages before pushing:
  - `dotnet pack src/Nivara/Nivara.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci`
  - `dotnet pack src/Nivara.Extensions/Nivara.Extensions.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci`
- Update docs/snippets mentioning old API (`docs/AGENT-CODE-EXAMPLES.md`, `docs/NIVARA-REFACTOR.md` etc as needed). Revise `DocsCoveragePins` if citation/snippet counts change (user requested).

## Decisions / red flags to escalate (G1)

- [ ] **BREAK (recommended) vs COMPAT shim** for removed public generic-type `Create` / Builder/Factory types: clean break matches "noise" direction and library is early; AGENTS allows intentional breaks with PublicAPI+suppression+PR note. Default: clean break.
- [ ] **Fold `NivaraColumnFactory.CreateFromNullable` into `NivaraColumn`**: yes (same "bunch of creates", removes third class). Confirmed by direction.
- [ ] **`CreateFromSpans` (public, on `NivaraColumn<T>`)**: leave as-is (different name/scope). No change.
- [ ] **Internal `CreateFromOwnedArray(s)`**: keep on `NivaraColumn<T>` (internal hot path) to minimize churn. No change.
- [ ] **CollectionBuilder target**: confirm C# collection-expression attribute can target `NivaraColumn.Create<T>` on a non-generic static sibling (same shape as current builder) — verify during G1 grounding (microsoft-learn) and by build.

## Verification steps

- `dotnet build Nivara.slnx -c Release`.
- Targeted tests (ask before running): column/series/storage/AutoDiff construction paths + docs gate.
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~NivaraColumn|FullyQualifiedName~NivaraSeries|FullyQualifiedName~ChunkedColumn|FullyQualifiedName~FrameDataset|FullyQualifiedName~ColumnFactory|FullyQualifiedName~SeriesBuilder"`
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (if docs changed) — review DocsCoveragePins.
- Format: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Pack validation for both packages (see above).
- Grep sanity: no remaining `NivaraColumnBuilder`/`NivaraSeriesBuilder`/`NivaraColumnFactory` refs (except historical changelog entries if any); no `NivaraColumn<T>.Create(` / `NivaraSeries<T>.Create(` call sites left.

## Planned commits

1. `docs: plan clean factory API in TODO.md` (this file)
2. `refactor: add NivaraColumn/NivaraSeries non-generic factories and migrate call sites` (core + src/tests/samples + collection builder + remove builder/factory types + PublicAPI/suppressions)
3. (if needed) `docs: update docs/snippets and coverage pins for factory API`
4. (G2) `docs: remove TODO.md — plan executed`

## Blast radius

- **Public API (breaking):** removes `NivaraColumnBuilder` type, `NivaraSeriesBuilder` type, `NivaraColumnFactory` type; removes `NivaraColumn<T>.Create(T[])`, `NivaraColumn<T>.Create(ReadOnlySpan<T>)`, `NivaraSeries<T>.Create` (3 overloads). Adds `NivaraColumn` static class, `NivaraSeries` static class. Internal: adds `ChunkedColumn` static class, removes/moves `ChunkedColumn<T>.Create`.
- **Code:** `src/Nivara/NivaraColumn.cs`, `NivaraSeries.cs`, `Storage/ChunkedColumn.cs`, new factory files, delete `NivaraColumnBuilder.cs`/`NivaraSeriesBuilder.cs`/`NivaraColumnFactory.cs`, `Helpers/ColumnFactory.cs`, `Metrics/NivaraMetrics.cs` (error message). Many AutoDiff call sites (`NivaraColumn<T>.Create(` ~114).
- **Tests/samples/docs:** mechanical rename across tests/samples; docs snippets mentioning old API; DocsCoveragePins only if counts change.
- **Packages:** Nivara public API baseline/suppressions affected; Nivara.Extensions expected no API change but must be pack-validated.

## GitHub issues log

- (none yet)

## G1 grounding notes

- Pending (run after this plan commit, before implementation): confirm CollectionBuilder target can be a non-generic static sibling with generic `Create<T>` (microsoft-learn); confirm no other `NivaraColumnBuilder/Factory` usages beyond source/docs; confirm pack validation / PublicAPI baseline expectations.
