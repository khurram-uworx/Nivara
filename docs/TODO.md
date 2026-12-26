# Plan: close the Arrow bulk-copy gaps on khurram/2077

Branch: `khurram/2077` (PR #2086). Do not open follow-up issues. Land both gaps here and update the existing PR.

## GitHub issues log

- #2077 — bulk-copy flat primitive Arrow import. Table path landed. These two gaps were left out of that issue on purpose; the human asked to close them on this branch instead of filing new issues.
- #2080 — zero-copy import. Still out of scope. Do not alias, and do not change `UseZeroCopy`.

## Problem

1. `ArrowInterop.FromArrowArray<T>` (lines 276–320) still fills a `T[]` by calling `ExtractValueFromArrowArray<T>` per index, then `NivaraColumn<T>.CreateFromSpans`, which copies again. The table path already bulk-copies eligible types through `TryCopyPrimitiveValues` / `FillChunk`.
2. `docs/plan/ARROW-REVIEW.md` still says import materialises element by element (`FromArrowTable` citation in the pillar 3 scorecard, and the §4.1 interchange sentence). `docs/plan/ARROW-ROADMAP.md` Phase D still says `FromArrowTable` materialises columns element by element. Both are false for eligible types after #2077, and will be false for the series path after this change. Import remains a copy. Parquet still copies.

## Policy

- Same eligible set, endian rule, offset rule, null-slot rule, and fall-through rule as the table path. Reuse `FillChunk`. Do not fork a second copy implementation.
- Eligible series import wraps with `ColumnStorageFactory.CreateFromOwnedArray` (`OwnedStorage`). No second copy, no `T?[]`.
- Ineligible series types keep `CreateFromSpans` after the element fill. `string`, `bool`, and `DateTime` must still round-trip.
- Empty arrays stay on the existing early return.
- Do not change `UseZeroCopy`, export, Parquet, or `PreserveChunkStructure`.
- `docs/plan/` is not in the citation scan (`DocSnippetExtractor`). Do not add a new `docs/*.md` backtick. DocsCoveragePins should not move. Re-check at G2.

## Proposed changes

### Series import

Replace the element loop in `FromArrowArray<T>` with `FillChunk(arrowArray, data, 0, nullMask, options)`.

```csharp
var data = new T[arrowArray.Length];
var nullMask = new bool[arrowArray.Length];
bool anyNull = FillChunk(arrowArray, data, 0, nullMask, options);
if (IsBulkEligible<T>())
    return new NivaraSeries<T>(new NivaraColumn<T>(OwnedStorage(data, nullMask, anyNull)));

var column = NivaraColumn<T>.CreateFromSpans(data.AsSpan(), nullMask.AsSpan());
return new NivaraSeries<T>(column);
```

`FillChunk` already decodes validity with `ArrowValidityMask.ToNullMask`, bulk-copies when the layout is eligible, scrubs null slots to `default(T)`, and falls through to `ExtractValueFromArrowArray` otherwise.

### Tests

Extend `tests/Nivara.Tests/IO/ArrowBulkImportTests.cs`. No `[TestCase]`.

- Null-free, mixed sentinel, sliced offset, and `Half` series imports match values and nulls.
- A throwing `IArrowArray` with an `Int32Type` values buffer imports, so the series path does not call the value accessor.
- Mutating the Arrow buffer after `FromArrowArray` does not change the series. `UseZeroCopy` is still unread.
- `string`, `bool`, and `DateTime` still round-trip through `ToArrowArray` / `FromArrowArray`.

### Claims

Correct the false sentences only. Do not reopen the closed roadmap and do not remove #2077 from its remaining-work list until the PR merges.

- `docs/plan/ARROW-REVIEW.md` pillar 3: eligible `FromArrowTable` / `FromArrowArray` import bulk-copies into owned storage; it is not zero-copy; ineligible types and Parquet still copy. Keep the existing `FromArrowTable` citation.
- `docs/plan/ARROW-REVIEW.md` line 15: the interchange boundary is no longer element-by-element for eligible primitives. Add a dated reconciliation rather than rewriting the historical paragraph.
- `docs/plan/ARROW-ROADMAP.md` Phase D remaining bullet: eligible import is a bulk copy, not an element walk, and not zero-copy. Parquet still copies both ways.

## Blast radius

- `FromArrowArray<T>` callers are the public series import and the tests under `FullyQualifiedName~Arrow`. Export and `FromArrowTable` stay as they are.
- `FillChunk` is shared. A change there affects both paths. Do not change its contract in this commit.
- Docs under `docs/plan/` are outside the citation scan. No pin edit unless a citation or a counted `docs/*.md` reference is added or removed.

## Verification

- `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release`
- `dotnet format Nivara.slnx whitespace` on the touched files before committing.
- After the code commit: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Arrow"` and `FullyQualifiedName~DocsCoverageTests`. The previous turn authorised this PR's targeted filters. Do not start the full suite.

## Planned commits

1. `docs: plan Arrow bulk-copy gaps in TODO.md` — this file.
2. `Copy series Arrow import through the same buffer path` — `FromArrowArray` plus tests.
3. `Correct stale Arrow import claims` — the two plan docs.
4. `docs: remove TODO.md — plan executed` — after G2.
