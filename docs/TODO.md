# Plan: IO P1 — Fix Parquet nullable value-type null round-trip (#1695)

## Problem

GitHub issue #1695 (P1, `docs/plan/IO.md`): "nullable value type null preservation may degrade" for Parquet frame I/O. Existing coverage is incomplete: `ParquetWriterTests.WriteParquet_WithNullableValues_HandlesNullsCorrectly` writes nullable int + nullable string but only asserts the file exists (no read-back/null-mask verification). `ParquetExtendedDomainRoundTripTests` round-trips extended-domain nullable value types and passes, but there are no round-trip regression tests for basic nullable scalar value types (`int?`, `double?`, `DateTime?`, etc.) or for the scan/streaming read path.

Acceptance (issue): nullable value-type columns round-trip with identical null mask and values; regression tests cover representative nullable scalar types supported by the Parquet mapper; existing Parquet tests still pass; `docs/plan/IO.md` P1 marked complete when done. Constraints: fix in `Nivara.Extensions/IO`; preserve public API shape; explicit null-mask semantics (no NaN/coercion/defaults); do not hide data loss.

## Grounding / evidence (G1)

- Code-memory navigation (symbols): `NivaraParquetWriter.ConvertNivaraFrameToParquet` builds fields with `CreateParquetFieldWithNullability(name, columnType, column.HasNulls)` (nullable when `hasNulls || !actualType.IsValueType`); extracts `T?[]` when `hasNulls` else `T[]` (`ExtractColumnDataArrayTyped<T>` / `ExtractConvertedColumnDataArray<TSource,TTarget>`); writes via `WriteParquetColumnTypedAsync<T>` (`T?[]` when `field.IsNullable`, else `T[]`).
- `NivaraParquetReader.ReadParquetColumnAsync<T>` reads into `T?[]` when `field.IsNullable` else `T[]`; `CreateNivaraColumnFromParquetData` restores extended-domain metadata then `CreateNivaraColumn<T>` fast-paths `T?[] -> NivaraColumnFactory.CreateFromNullable` and `T[] -> NivaraColumn<T>.Create`. Lazy/scan source (`ParquetLazySource.ReadRowGroupColumns*`) and `ReadParquetStreamingInternal` reuse the same reader reconstruction helpers.
- Baseline: `dotnet test ... --filter "FullyQualifiedName~Parquet" -c Release` => 84 passed, 0 failed (before changes).
- Quick local probe (temp console, cleaned up) showed basic nullable scalar round-trips preserved null masks/values on current code for `int? double? DateTime? long? bool? float? decimal?` plus all-null/no-null int. So the delivered fix must be driven by a reproduced failing case or by closing the proven coverage gap named by the issue; do not invent behavior changes.

## Blast radius

- **Code (possible):** `src/Nivara.Extensions/IO/NivaraParquetWriter.cs`, `src/Nivara.Extensions/IO/NivaraParquetReader.cs`, `src/Nivara.Extensions/IO/TypeMapper.cs`, `src/Nivara.Extensions/IO/ParquetDataSource.cs` (only if a real bug is found in those paths). No public API shape change expected.
- **Tests:** `tests/Nivara.Tests/IO/ParquetWriterTests.cs` or a new focused Parquet round-trip test file under `tests/Nivara.Tests/IO/` (preferred to keep writer/reader tests cohesive).
- **Docs/plan:** `docs/plan/IO.md` (mark P1 complete when done). No gated `docs/*.md` file added/removed; no citation-count change expected. `DocsCoveragePins` unchanged unless a top-level `docs/*.md` or citation changes (not planned).
- **Downstream:** Parquet read/write/scan/streaming consumers; frame I/O null semantics. No core/storage/AutoDiff changes.

## Proposed changes

1. **Reproduce/confirm with regression tests (red-or-confirm).** Add round-trip tests that write then read back and assert identical null mask + values (and length) for representative nullable scalar value types supported by the mapper: at minimum `int?`, `double?`, `DateTime?` (named by issue) plus `long?`, `float?`, `bool?`, `decimal?`, `byte?`, `short?`, `uint?`, `ulong?`, `ushort?`, `sbyte?` as supported primitives. Cases per type: mixed null/non-null, all-null column, and no-null column (schema/nullability sanity). Also cover:
   - reference-type nulls round-trip (string) and non-nullable column round-trip (no regression);
   - scan/streaming path where relevant (`ReadParquetStreaming` or `ScanAsQueryFrame`/lazy scan) preserves nulls for a nullable value-type column.
   Use explicit `[Test]` methods (no `[TestCase]` null arrays) / small helper inside test class; assert null positions and values exactly.
2. **Fix only if a failing case is reproduced.** If any regression test exposes a null-mask/value loss or schema/nullability defect, fix the mapping in `Nivara.Extensions/IO` with the smallest correct change (no coercion/defaults). Candidate areas to inspect if failing: nullable-field write/read overload selection, DateTime kind/UTC normalization, multi-row-group/scan path, and nullability metadata.
3. **Mark plan item complete.** Update `docs/plan/IO.md` P1 to done with evidence.

## Verification

- Ask before running tests (AGENTS/skill rule). Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Parquet"`.
- Confirm new tests fail before fix if a bug is found; confirm all pass after.
- Format gate before push: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.

## Planned commits

1. `docs: plan Parquet nullable value-type null round-trip (#1695)`
2. `test(io): cover Parquet nullable value-type null round-trip` (+ fix commit only if needed)
3. `docs: mark IO P1 Parquet null round-trip complete` (and remove TODO on G2 clear)

## GitHub issues log

- [ ] #1695 — IO P1: Fix Parquet nullable value-type null round-trip (this plan)

## Reminder

As each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not rely on memory or wait until the end of the plan.
