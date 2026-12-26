# PR #2098 follow-up — probe wording and the string comparator split

Stay on `khurram/2081`. Update PR #2098. Do not open follow-up issues. Do not rerun the string-layout probe. Do not land a variable-binary layout.

## GitHub issues log

- none. The human said address the two gaps on this branch instead of filing them.

## Problem

Two gaps were left in the #2081 close:

1. `VariableBinaryStringProbe` prints `decision: land` when any cell clears 1.30. That line is the mechanical bar. A re-run can be read as a fresh authorization to change `src/`. The product decision is already in `tests/Nivara.PerformanceTests/README.md`: do not land.
2. String sort order is culture-sensitive. Groupby equality is ordinal. The probe had to use `StringComparison.CurrentCulture` so a sort win could have been landed without changing sort order. That split is older than this PR, and it is easy to lose.

## Proposed changes

### Gap 1 — probe wording

In `VariableBinaryStringProbe.Run`, print `bar: hit` or `bar: missed`, with the best cell and its ratio. Do not print `decision: land` or `decision: do-not-land`.

Update the class summary and remarks so they no longer say the probe decides landing. The remarks keep the 2026-12-26 ratios and the product decision.

Update the README sentence that says the probe prints `decision: land`. The ratio table and the do-not-land decision stay. Those numbers are the recorded run; this change does not rerun the probe and does not edit the table.

Update the PR body the same way after the commit is pushed.

### Gap 2 — pin the split, do not change production order

Do not change `Comparer<string>.Default`, `string.CompareTo`, or any sort / filter / min / max path in `src/`. That would change user-visible order for non-ASCII strings (`i` vs `I` already disagrees between current culture and ordinal). It would also make the recorded sort cell describe a comparator production no longer uses. The call sites are not one method:

- `SortKeyComparerFactory.Create` uses `T.CompareTo`.
- `SortOperation.compareTyped` uses `Comparer<T>.Default`. Rank goes through that comparer.
- `SortOperation.compareBoxed` uses `IComparable.CompareTo`.
- `NivaraColumn` ordered comparisons (`>`, `<`, and the other ordered ops) use `Comparer<T>.Default` when the numeric kernel does not apply.
- String equality and groupby use `EqualityComparer<T>.Default`, which for `string` is ordinal.

Address the gap by making the split visible on every probe run and in the README:

- At startup, after the existing contract check, print the sign of `"i".CompareTo("I")` and of `string.CompareOrdinal("i", "I")`. Abort if those signs agree: the pin would be dead. Microsoft documents that they disagree under en-US; the check is the sign difference, not a hard-coded culture name, so a culture where they happen to agree fails closed instead of printing a lie.
- README: one short paragraph. Production string order is culture-sensitive. Groupby equality is ordinal. This PR does not change either. The sort cell measured the culture comparer on purpose.

No new NUnit test. No `src/` edit. No `File.cs` citation, so `DocsCoveragePins` stays put.

## Blocking decision

Gap 2's product fix — make string order ordinal everywhere it is now culture-sensitive — is not in this plan. Blast radius is every string sort, rank, ordered filter, and string min/max. Confirm at G1 if that larger change is what "address the split" meant. If yes, stop and rewrite the plan before editing `src/`. If no, the pin above is the address.

## Verification

- `dotnet build tests/Nivara.PerformanceTests/Nivara.PerformanceTests.csproj -c Release`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Do not rerun `--string-layout`.
- Do not run the full test suite.

## Planned commits

1. `docs: plan the #2081 probe-wording follow-up in TODO.md` — this file.
2. `Stop the string-layout probe from authorizing a landing` — probe print, remarks, README pin.
3. `docs: remove TODO.md — plan executed` — after both G2 reviews clear.

## Blast radius

- `tests/Nivara.PerformanceTests/VariableBinaryStringProbe.cs` — print and remarks only. Timed cells unchanged.
- `tests/Nivara.PerformanceTests/README.md` — wording and one paragraph. Ratio table unchanged.
- PR #2098 body, after push. No `src/`. No public API. No pin move.
