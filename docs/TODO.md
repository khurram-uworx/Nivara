# Issue #2081 — variable-binary string layout, only if a probe shows a hotspot

Close [issue #2081](https://github.com/khurram-uworx/Nivara/issues/2081) by a number. Either a Release probe shows a variable-binary string layout is at least 1.30× faster than `string[]` on sort or on a groupby-style hash aggregation, and we land that layout, or the probe misses the bar and we record the ratios and stop. No "measure later" follow-up. No Qwen run. No `release/run-benchmarks.cmd`.

## GitHub issues log

- none yet

As each task executes, if deferred work or a concern appears outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record it here. Do not hold it in memory.

## Blocking decision (G1 — cleared)

Human cleared CurrentCulture. The decision sort cell uses `string.CompareTo` against `ReadOnlySpan<char>.CompareTo(..., StringComparison.CurrentCulture)`. Groupby stays ordinal equality with hashes filled before the timed region. A sort-cell win authorizes only that culture span compare, not an ordinal sort. Landing, if the bar clears, still stops for a human before any `src/` edit.

## Blocking decision (G1 — original, kept for the review)

Production string sort does not use the comparator a raw byte buffer compares with.

- `SortKeyComparerFactory.Create` (`src/Nivara/Operations/SingleColumnComparers.cs`) calls `T.CompareTo`. For `string`, [String.CompareTo](https://learn.microsoft.com/dotnet/api/system.string.compareto) is culture-sensitive and case-sensitive. Microsoft’s own guidance says it cannot do an ordinal comparison.
- Groupby equality is the other contract. `GroupKeyReader<T>.ValuesEqual` uses `EqualityComparer<T>.Default`, and [String.Equals](https://learn.microsoft.com/dotnet/api/system.string.equals) is ordinal. Hash codes are `string.GetHashCode()`, already cached by `ColumnStorage<T>.TryGetHashCodes`.
- A UTF-16 char span can do both, without allocating a `string`, via [MemoryExtensions.CompareTo(ReadOnlySpan<char>, ReadOnlySpan<char>, StringComparison)](https://learn.microsoft.com/dotnet/api/system.memoryextensions.compareto). `StringComparison.CurrentCulture` is the span form of `string.CompareTo`. `StringComparison.Ordinal` (or `SequenceCompareTo` on `char`, which calls `char.CompareTo`) is ordinal and does **not** match `string.CompareTo`. Microsoft documents the split: `'i'` vs `'I'` orders differently under current culture and under ordinal.

The conversational plan used `string.CompareOrdinal` against `SequenceCompareTo`. That measures a comparator production sort does not use. A 1.30× win on that cell cannot be landed: issue acceptance requires sort order to match a `string[]` column, and an ordinal variable-binary sort would diverge from `string.CompareTo` on non-ASCII. Landing it would be a silent sort-order change.

**Recommended amendment, pending clearance:**

1. The decision sort cell uses the production comparator on both sides. `string[]` calls `CompareTo`. The variable-binary side calls `ReadOnlySpan<char>.CompareTo(other, StringComparison.CurrentCulture)`. No hand-rolled SIMD. No string allocation inside the timed compare.
2. The decision groupby cell stays ordinal, because that is what groupby already does. Hashes are filled before the timed region on both sides (`string.GetHashCode()` vs the same codes stored beside the byte buffer). Timed work is bucket insert plus key equality (`string.Equals` vs `SequenceEqual` on the char span).
3. A sort-cell ratio ≥ 1.30 authorizes a landing that sorts by scanning the char span with `StringComparison.CurrentCulture`, not by ordinal. A groupby-cell ratio ≥ 1.30 authorizes a landing whose equality scans the span. Either cell clearing the bar is enough, matching the issue. An ordinal-only sort win is not a separate decision cell and is not measured.
4. Before the timed rounds, the probe checks a handful of pairs (ASCII, case, and one non-ASCII pair such as `"é"` / `"e"`) and aborts if span `CurrentCulture` compare disagrees in sign with `string.CompareTo`. That keeps the number attached to the contract we would have to land.

If this amendment is rejected, say which comparator the decision cell should use. Do not start the probe until that is explicit.

## Problem

String columns are a `string[]` inside `ColumnStorage<T>` (`data` at `src/Nivara/Storage/ColumnStorage.cs`). Sort and groupby chase a pointer per row. Arrow’s analytic layout is a contiguous byte buffer plus an `int` offset buffer. The gap is real. It is also invasive, and nothing in the product has shown it is the hotspot. Hash caching already landed. This issue exists so the layout question is closed by a number.

.NET `string` is UTF-16. A UTF-8 offset buffer is an interchange layout, not a free win. The public API must keep returning `string`.

## Probe lifecycle

Step 0 of the harness check: `tests/Nivara.PerformanceTests` has no string-layout flag. `ChunkedColumnProbe` (`--chunked-baseline`) is the measurement template (warm both, alternate which runs first, median, wins, ±3% noise) but it measures chunked-vs-flat numeric ops, not string layout. `tests/Nivara.SimdProbe` answers hand-written numeric kernel vs BCL. Nothing existing covers this question.

No temp harness. Issue #2081 says put the probe in `tests/Nivara.PerformanceTests` and do not create a throwaway project. The probe is reusable: it is the decision record, and a later layout change would re-run the same flag.

## Proposed changes

### Always: the probe

New file `tests/Nivara.PerformanceTests/VariableBinaryStringProbe.cs`. Flag `--string-layout`, dispatched from `Program.Main` next to `--chunked-baseline`, before the generic scenario harness. Document the flag in `tests/Nivara.PerformanceTests/README.md` beside the chunked-baseline entry. No `File.cs` citation, so `DocsCoveragePins` does not move. `docs/TODO.md` is excluded from the doc scan.

Shape, from the issue, with the comparator amendment above:

- 1,000,000 rows. Cardinalities 100, 10,000, and all distinct. Length uniform in 16–32 chars. Seeded RNG, seed printed. Timed data is ASCII so length and cardinality are the variables, not a mix of linguistic weights. `CompareTo` is still the culture call on that data; that is the production cost, and it is what a landing would have to beat. A separate startup check, not part of the timed set, compares a few non-ASCII pairs so the span comparator is pinned to `string.CompareTo` before any round runs. Print both facts.
- Encoding: UTF-16LE bytes plus `int` offsets (`offsets[i]` is the start of row `i`, `offsets[n]` is the end). Not UTF-8.
- Sort: argsort of `int` indices on both sides. Do not sort the `string[]` in place and do not move variable-length bytes. Do not include `ToArray()` or indexer projection in the timed loop. Sink a checksum so the JIT cannot delete the sort.
- Groupby: open-addressed count aggregation, same table shape on both sides. Hashes precomputed. Equality is the layout difference.
- Protocol: 5 warmups, 30 rounds, alternate which side runs first, median ms, wins, min/max, noise band ±3%. Ratio = `median(string[]) / median(variable-binary)`. Greater than 1 means the new layout is faster. Land only if any of the six cells is ≥ 1.30. Print `decision: land` or `decision: do-not-land` and the winning cell if any.
- Debug build: warn and exit non-zero. The recorded run is `-c Release`. One run. Do not rerun to chase a ratio.

Command:

```text
dotnet run -c Release --project tests/Nivara.PerformanceTests -- --string-layout
```

### If the bar is missed

No files under `src/` change. The probe stays; it is the evidence. Append a decision record to the README entry: command, runtime, the six medians, and "do not land." That closes the issue. Do not file a follow-up.

### If the bar is hit

Stop. Do not edit `src/` in the same breath as the probe. The landing is larger than the issue’s file list, and these are unresolved until the number exists:

- `IColumnStorage<T>.AsSpan` / `Data` / `TryGetSpan` assume a real `T[]`. `TryGetSpan` must return false or sort takes today’s `ToArray()` path and the probe win never arrives. `AsSpan` / `Data` may lazily materialize for `ToTensor` and `CopyTo`. Sort and groupby must not call them.
- Sort and groupby equality need a storage-type branch in `SingleColumnComparers.cs` and `GroupKeyReaders.cs`. The indexer allocates a `string` per compare.
- `TryGetHashCodes` must still return `string.GetHashCode()` values. The hash is process-seeded; filling the cache projects each distinct string once.
- `Chunk` and `ChunkedColumn<T>` hold `ColumnStorage<T>`, not `IColumnStorage<T>`. A second storage type does not survive concat or slice unless those types are widened. That widening is not in the issue’s file list.
- Arrow stays element-wise. A UTF-16 buffer does not become an Arrow UTF-8 `StringArray` without a transcode. Say so. Do not block.

If the human then clears a landing, the shape is one internal type implementing `IColumnStorage<string>`. No public type. No layout enum. No dictionary encoding. No non-string migration. Null is a mask bit and a zero-length span, not `""`. Tests assert sort order, an equality filter, and groupby over nulls match a `string[]` column, and that the storage is not a `string[]`, via the internal test surface.

## Verification

- Probe startup contract check passed: span `CurrentCulture` matches `string.CompareTo`; `SequenceEqual` matches `string.Equals`.
- One Release run, 2026-12-26, runtime 11.0.1, X64, en-US, seed 2081. Log: not committed. Do not rerun.
- Ratios (string[] ms / variable-binary ms): sort 0.325 / 0.432 / 1.040 and groupby 0.287 / 0.401 / 1.785 at 100 / 10,000 / all distinct. Only groupby at all distinct clears 1.30 (1.785, 30/30). The repeated cardinalities reuse one `string` instance per distinct value, so `string.Equals` can return on reference identity.
- `src/` was not changed. Human decision, 2026-12-26: do not land. The mechanical bar fired on one cell; the other five missed, four of them by 2× or more. Realizing the one win would still need a byte-scanning groupby path and a second storage type. That does not pay.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before the probe commit, and again before any later commit.
- No NUnit timing assertion. No new NUnit test unless a landing is cleared.

## Planned commits

1. `docs: plan #2081 string-layout probe in TODO.md` — this file.
2. `Add the #2081 string-layout probe` — probe, `Program.Main` dispatch, README flag (no ratios yet).
3. `Record the #2081 string-layout ratios` — README table. Bar hit on one cell. No `src/` change. Landing paused.
4. Only if the human clears a landing despite the regressions: one commit per logical unit (storage type, sort/groupby dispatch, tests).
5. `docs: remove TODO.md — plan executed` — after both G2 reviews clear. Not yet: the land / do-not-land call is open.

## Blast radius

Probe-only (commits 2–3):

- `tests/Nivara.PerformanceTests/VariableBinaryStringProbe.cs` — new. No production caller.
- `tests/Nivara.PerformanceTests/Program.cs` — one flag branch in `Main`, same shape as `--chunked-baseline`. Does not change the default scenario harness.
- `tests/Nivara.PerformanceTests/README.md` — flag docs, then the decision record. Not under `docs/*.md`. No citation, so `DocsCoveragePins` stays at `ExpectedDocumentCount = 60` unless a later edit adds a `File.cs` citation. Prefer not to.

Not touched unless a landing is separately cleared: `ColumnStorage<T>`, `IColumnStorage<T>`, `ColumnStorageFactory`, `ChunkedColumn<T>`, `NivaraColumn<T>`, `SortKeyComparerFactory`, `GroupKeyReader<T>`, Arrow, public API, `PublicAPI.*.txt`.

Downstream of a landing, if it happens: every `ColumnStorage<string>` cast in chunk concat, every `AsSpan` / `TryGetSpan` on a string column (`NivaraColumn.ToTensor`, `CopyTo`), and sort/groupby equality. That is why the landing stops for a human even after a passing number.

## Grounding notes (filled at G1, before implementation)

- [String.CompareTo](https://learn.microsoft.com/dotnet/api/system.string.compareto): both overloads are culture-sensitive and case-sensitive. Cannot be used for ordinal.
- [String.Equals](https://learn.microsoft.com/dotnet/api/system.string.equals): ordinal. This is what groupby equality uses.
- [MemoryExtensions.CompareTo(ReadOnlySpan<char>, ReadOnlySpan<char>, StringComparison)](https://learn.microsoft.com/dotnet/api/system.memoryextensions.compareto): span compare with an explicit `StringComparison`. `CurrentCulture` is the realizable form of production sort. `SequenceCompareTo<char>` is element `CompareTo`, which for `char` is ordinal, and is the wrong decision comparator.
- Code-memory: `SortKeyComparerFactory.Create` is the only string sort compare site (`CompareTo` at `SingleColumnComparers.cs`). `TryGetHashCodes` callers are `NivaraColumn.TryGetStringHashCodes` and the string branch of `GroupKeyReader.GetHashCode`. No existing probe mode measures string layout.
