# TODO: Issue #1302 — Generic-math collapse on column surface (window/sort/aggregation)

## Problem

Issue #1302 (`khurram-uworx/Nivara`, enhancement): column arithmetic already routes through `NumericKernelDispatcher` (generic `INumber<T>` / `IFloatingPointIeee754<T>` kernels, no float/double switch) and operator overloads exist on `NivaraColumn<T>`. The column surface still carries per-type switch dispatch in window, sort, and aggregation paths instead of generic-math-driven paths.

Follow-up from `docs/plan/POLARS-REVIEW.md` §5.3 and `docs/plan/POLARS-ROADMAP.md` Phase 2.

## Acceptance criteria (from issue)

- No per-type switch for types already covered by `NumericKernelDispatcher`/`WidenPrimitives` in the touched paths.
- Existing window/sort/aggregation tests stay green; results bit-identical.
- Preserve null-mask semantics and existing diagnostics.

## Grounding / constraints (G1)

- Ground .NET generic-math / TensorPrimitives / `INumber<T>` usage via microsoft-learn MCP before implementation; confirm no missing-member assumptions for Half/BFloat16.
- Navigate source via code-memory MCP (symbols/relationships) before edits.
- `NumericKernelDispatcher` arithmetic domain (covered): float,double,int,long,short,ushort,uint,ulong,byte,sbyte,char,decimal,Half,BFloat16,nint,nuint,Int128,UInt128. `WidenPrimitives` covers Half/BFloat16 narrow-float widen path.
- Existing codebase pattern for non-generic `IColumn` -> generic typed logic: cached `MethodInfo` + `MakeGenericMethod` dispatch (`ColumnFilterHelper`) or cached typed delegate dispatch (`NumericKernelDispatcher`).
- Do NOT resolve decisions/red flags by assumption; escalate to human if blast radius > trivial.

## Blast radius

- `src/Nivara/WindowFrameExtensions.cs` (internal static dispatch helpers used by frame window extensions; internal `Calculate*` methods also used by `PartitionedWindowEngine`/window ops path). Callers: frame window extension methods + partitioned window engine. Risk: runtime dispatch/constraint errors for supported numeric types.
- `src/Nivara/Operations/SortOperation.cs` (internal `MultiColumnComparer` used by `SortOperation.ComputeSortIndices` fallback). Risk: comparison ordering/null ordering regression.
- `src/Nivara/Operations/SingleColumnComparers.cs` (internal `SortKeyComparerFactory` used by `SortOperation` fast path). Risk: fast-path sort regression / null handling.
- `src/Nivara/Operations/AggregationFunction.cs` (public aggregation API types: Sum/Min/Max/Mean/etc.). Risk: result-type widening, numeric correctness, null handling, unsupported-type exceptions. Highest risk file.
- No public signature changes planned.

## Proposed changes

### 1) WindowFrameExtensions (per-type switch collapse)

- Replace `CalculateRolling`/`CalculateCumulative`/`CalculateCumulativeCount`/`CalculateShift` per-type switches with cached generic dispatch (MethodInfo/MakeGenericMethod) keyed by runtime column element type.
- Keep behavior:
  - rolling/cumulative numeric paths require `INumber<T>` (same as current generic helpers) and support the same 18 numeric types covered by NumericKernelDispatcher.
  - `CumulativeCount`/`Shift` dispatch generically for any `NivaraColumn<T>` element type (removes switch; preserves existing supported types including string/bool).
  - Unsupported types still throw `NotSupportedException` with equivalent message.
- Preserve null-handler adaptation / fill-value conversion semantics.

### 2) SortOperation + SingleColumnComparers (per-type switch collapse)

- Replace `MultiColumnComparer.compareValues` type switch with cached generic dispatch to `compareTyped<T>` for `NivaraColumn<T>` where `T : IComparable<T>`; keep boxed fallback for non-`NivaraColumn<T>`/non-generic cases.
- Replace `SortKeyComparerFactory.TryCreateKeyComparer` type switch with cached generic dispatch to `Create<T>` for `NivaraColumn<T>` where `T : IComparable<T>`.
- Preserve null ordering (NullsFirst/NullsLast), ascending/descending, and the no-nulls span fast path (`TryGetSpan` / `ToArray` copy) exactly.

### 3) AggregationFunction (per-type switch collapse)

- `SumAggregation`:
  - Replace `GetResultType` per-type switch with a type map/dispatch covering the same supported types and widened result types (byte/sbyte/short/ushort/int/uint/char/bool -> long, long->long, ulong->ulong, nint->Int128, nuint->UInt128, Int128/UInt128 identity, float/Half/BFloat16->double, double->double, decimal->decimal).
  - Replace `Apply` per-type switch with cached dispatch by source type: numeric INumber widening path + `TensorPrimitives.Sum` on widened result array; keep special-case `bool` (count trues) and `decimal` (scalar sum, not TensorPrimitives) behavior but dispatch without per-type switch for covered numeric types.
- `MinAggregation`/`MaxAggregation`:
  - Replace numeric per-type switch with generic dispatch for INumber<T> vectorized path (`TensorPrimitives.Min/Max`) for covered numeric types; keep typed scalar path for `char`/`bool`; keep boxed fallback for non-numeric comparable types.
- `MeanAggregation.ToDouble`:
  - Replace result-type switch with generic-math-driven conversion for supported widened sum types (long/ulong/Int128/UInt128/double/decimal) preserving exact conversion.
- Keep null-skipping semantics (`IsNull`/`HasValue` handling via `ExtractValidTyped`) and existing exceptions.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (after formatting).
- Targeted tests (ask/confirm before running):
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~WindowFunctions|FullyQualifiedName~WindowOperation|FullyQualifiedName~WindowSpec|FullyQualifiedName~WindowExpression|FullyQualifiedName~WindowAllocation|FullyQualifiedName~PartitionedWindowEngine|FullyQualifiedName~PolarsWindowCrossValidation|FullyQualifiedName~RollingWindowCrossValidation"`
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SortOperation"`
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~AggregationFunction"`
- If docs change: Docs namespace gate (not expected here).
- No full suite unless explicitly requested.

## Planned commits

1. `docs: plan issue 1302 generic-math dispatch collapse`
2. `refactor: collapse window frame per-type dispatch`
3. `refactor: collapse sort comparer per-type dispatch`
4. `refactor: collapse aggregation per-type dispatch`
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## GitHub issues log

- (none yet) — create issues immediately if deferred work/concerns discovered during execution.

## Review notes

- G1 (after this plan commit): ground generic-math/TensorPrimitives constraints via microsoft-learn MCP + code-memory blast radius; escalate any decision/red flag to human.
- G2 (before deleting this file): review branch as a whole + against this plan item-by-item.
- Reminder: when running long tests, ask before running (user has pre-confirmed test runs for this task) and persist output for runs >2 min.
