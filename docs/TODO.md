# PR #2098 follow-up — probe wording and the string comparator split

Stay on `khurram/2081`. Update PR #2098. Do not open follow-up issues. Do not rerun the string-layout probe. Do not land a variable-binary layout.

## GitHub issues log

- none. The human said address the two gaps on this branch instead of filing them.

## Problem

Two gaps were left in the #2081 close:

1. `VariableBinaryStringProbe` prints `decision: land` when any cell clears 1.30. That line is the mechanical bar. A re-run can be read as a fresh authorization to change `src/`. The product decision is already in `tests/Nivara.PerformanceTests/README.md`: do not land.
2. String sort order is culture-sensitive. Groupby equality is ordinal. The probe had to use `StringComparison.CurrentCulture` so a sort win could have been landed without changing sort order. That split is older than this PR, and it is easy to lose.

## Proposed changes

Human cleared the larger change: make string order ordinal. Equality stays ordinal. Do not rerun the layout probe. The recorded ratio table stays the CurrentCulture measurement.

### Gap 1 — probe wording

Print `bar: hit` or `bar: missed`. Never `decision: land`. The sort cell in the probe switches to `string.CompareOrdinal` / span `StringComparison.Ordinal`, matching the new product contract. The README table is explicitly the 2026-12-26 CurrentCulture run, not a live invariant.

### Gap 2 — one ordinal string order

New `ElementOrder` in core. `Comparer<T>()` returns `StringComparer.Ordinal` when `T` is `string`, otherwise `Comparer<T>.Default`. `CompareObjects` uses `string.CompareOrdinal` when both values are strings.

Call sites that order a value that might be a string:

- `SortKeyComparerFactory.Create` (`T.CompareTo`)
- `SortOperation.compareTyped` (`Comparer<T>.Default`) and `compareBoxed` (`IComparable.CompareTo`)
- `NivaraColumn` ordered comparisons (`Comparer<T>.Default` only; equality stays `EqualityComparer<T>.Default`)
- `NivaraSeries` ArgSort and top-k
- `MinAggregation` / `MaxAggregation` boxed fallback (`Comparer<object>.Default`)
- `RowGroupFilterEvaluator.CompareValues` when the target type is string
- `ClassificationMetrics.sortComparer` switches to the same helper so the special case is not copied

Not touched: numeric `Comparer<T>.Default`, `EqualityComparer<T>.Default`, groupby equality, hash codes.

Tests pin the contract that culture and ordinal disagree on: sort of `"I"`, `"i"`, `"\u0131"` is ordinal (`I`, `i`, `\u0131`); `GreaterThan` of `"i"` over `"I"` is true; string `Min` of `"i"` and `"I"` is `"I"`. The existing ASCII greater-than assertion switches from `string.Compare` to `StringComparison.Ordinal` in the same commit, because that assertion was the old contract.

No `File.cs` citation. `DocsCoveragePins` stays put.

## Blocking decision

Cleared. String order becomes ordinal. The recorded sort ratios stay the culture measurement and are labeled as such.

## Verification

- `dotnet build` the core and performance-test projects in Release.
- Targeted tests: `SortOperationTests`, the new column comparison test, `MinAggregationTests`. Ask is already covered by the human's instruction to update the PR and the earlier approval to test this branch.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Do not rerun `--string-layout`.
- Do not run the full test suite.

## Planned commits

1. `docs: plan the #2081 probe-wording follow-up in TODO.md` — this file, then amended for the ordinal decision.
2. `Order strings ordinally` — `ElementOrder` and the call sites, plus the three pinning tests.
3. `Stop the string-layout probe from authorizing a landing` — probe print, ordinal sort cell, README note that the table is the culture run.
4. `docs: remove TODO.md — plan executed` — after both G2 reviews clear.

## Blast radius

- `src/Nivara/ElementOrder.cs` — new. No public type.
- Sort, rank (via `MultiColumnComparer`), column ordered comparisons, series ArgSort/top-k, boxed string min/max, row-group filter compare. Equality and hashes unchanged.
- Existing ASCII sort and comparison tests keep passing. The new tests are the ones that would fail under culture order.
- Probe and README wording. Ratio numbers unchanged.
- No public signature change. No `DocsCoveragePins` move.
