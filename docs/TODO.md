# TODO: Operator-level fusion rule (issue #1301)

## Problem

Issue #1301 (follow-up from POLARS-REVIEW.md §5.1 / POLARS-ROADMAP.md Phase 2): kernel-level expression fusion is delivered (`FusedExpressionEvaluator` fuses inside a `ColumnExpression` AST), but chained plan operators still materialize intermediate columns. The old `OperationFusionRule` was removed as inert (commit 4125567b: `CanApply` matched pairs but `FuseOperations` always returned `null` and could not access op internals). The optimizer currently only does pushdown/column elimination.

Decision: **pursue (all-or-nothing, full scope)**. The real blocker is gone (ops/rules are internal in same assembly). The inter-operator materialization cost is real (Filter copies every column via `ColumnFilterHelper.CreateFilteredColumn`; Select materializes computed outputs; Projection is zero-copy remap).

## Blast radius

- `src/Nivara/Optimization/OperationFusionRule.cs` (new) — new rule.
- `src/Nivara/Optimization/OptimizationRule.cs` / `OptimizationEngine.CreateDefault()` — register rule.
- `src/Nivara/Expressions/ColumnExpressionRewriter.cs` (new, internal) — AST substitution/rename rewriter used by fusions.
- `src/Nivara/Operations/` — new internal fused operation type(s) (only if needed for Filter+Projection / order-preserving Select+Filter / Filter+Select); existing ops unchanged except being inspected.
- `src/Nivara/Query/QueryOptimizer.cs` / `QueryPlan` / `IQueryOperation` — no contract change expected.
- `src/Nivara/Diagnostics/OperationDiagnostics.cs` / execution diagnostics sink — record fusion decision (issue asks for `OperationDiagnostics`).
- `tests/Nivara.Tests/QueryOptimizationPropertyTests.cs`, `tests/Nivara.Tests/QueryOptimizerTests.cs` — extend with rewrite+equivalence tests.
- No public API change; no storage/kernel change.

Downstream: optimizer is internal (`QueryOptimizer` used by `QueryFrame`/`QueryExecutor` paths). Existing fusion-named tests (`Property_OperationFusion_PreservesResults`, `OperationFusion_ShouldCombineMultipleFilters`) must stay green.

## Proposed changes (all pairs, no deferrals)

### A. ColumnExpression AST rewriter (new, internal)
`ColumnExpressionRewriter` walks and rewrites nodes. Capabilities:
- `Substitute(expr, IReadOnlyDictionary<string, ColumnExpression> map)` — replace `ColumnReference(name)` with mapped expression (for Select+Select inlining, Select+Filter condition rewrite, Projection+Select rename-back).
- `RenameReferences(expr, IReadOnlyDictionary<string,string> renameMap)` — rename column refs (Projection+Filter: rewrite condition back to source names).
- Must handle every node type: `ColumnReference`, `LiteralExpression`, `BinaryExpression`, `ComparisonExpression`, `ScalarExpression`, `ConditionalExpression`, `NotExpression`, `IsNullExpression`, `IsNotNullExpression`, `WindowExpression`. Unknown node type => throw `NotSupportedException` (fail loudly, never silently drop).

### B. OperationFusionRule (new)
- `Name = "Operation Fusion"`, priority 80 (after predicate/projection pushdown 100/90, before/around column elimination 70) — fuses what remains after pushdown; document rationale.
- `CanApply`: any adjacent fusible pair.
- `Apply`: left-to-right pass, repeat to fixed point (chains) with defensive iteration cap.
- `FuseOperations`: returns a real fused `IQueryOperation` (never detect-but-null).

Supported pairs (all {Filter,Select,Projection} + Sort+Sort):

1. **Filter + Filter** -> `Filter(left AND right)` (`BinaryExpression(BinaryOperator.And, ...)`).
2. **Projection + Projection** -> composed `Projection` mapping (apply first then second).
3. **Select + Select** -> one `Select` with second expressions inlined over first (substitution). Output names = second's output names.
4. **Filter + Projection** -> fused op: evaluate mask once, materialize only projection's source columns (filtered), then remap names. Avoids copying columns dropped by projection.
5. **Projection + Filter** -> rewrite filter condition source names via reverse projection map, produce `Filter(rewritten)` + Projection equivalent as one fused op (mask on input, output projected+filtered columns). (Equivalent; projection is rename/subset.)
6. **Filter + Select** -> fused op (filter-first semantics preserved): evaluate mask on input, materialize only columns needed by condition+select exprs filtered by mask, evaluate select exprs. Bit-identical to filter-then-select.
7. **Select + Filter** -> fused op (select-then-filter semantics preserved, no error-order change): evaluate select expressions on full input, evaluate filter condition on select output, mask select output. Condition may reference select aliases (already on select output). Do NOT push filter before select (would hide select errors on filtered-out rows).
8. **Select + Projection** -> one `Select`: keep only projected outputs, renaming as projection requests (projection over select outputs is a rename/subset of select outputs).
9. **Projection + Select** -> one `Select`: rewrite select expr column refs from projected names back to source names; drop projection. (Select only references projected schema.)
10. **Sort + Sort** -> merged `Sort` only when second sort is stable: keys = second.keys + first.keys with de-dup by column name (second wins precedence, keep first only as tiebreakers not already present). `stable = second.stable`. If second is unstable, do NOT fuse.

All fusions must be schema-equivalent (`TransformSchema` sequential == fused).

### C. Fused operation implementation
- Use concrete fused op classes where a single existing op type cannot represent the combined behavior (Filter+Projection, Filter+Select, Select+Filter need mask+project/select in one Execute). Keep internal, sealed.
- Reuse `FusedExpressionEvaluator` and `ColumnFilterHelper.ApplyMask`/`CreateFilteredColumn` patterns; preserve null-mask semantics.
- `ExecuteAsync` consistent with existing ops (honor cancellation).

### D. Diagnostics
- Record fusion decision via `OperationDiagnostics` (issue requirement): emit `OperationDiagnostics` with `OperationType = "OperatorFusion"` / note identifying fused pair/count through the diagnostics sink when available.
- Also record meaningful `OptimizationStatistics` (rule name, counts, metadata with fused pair info) — engine already collects this.

### E. Tests (acceptance criteria)
- Plan-rewrite equivalence property-style NUnit tests (parameterized) covering each pair + chains, including nulls:
  - Filter+Filter, Projection+Projection, Select+Select (inlined alias), Filter+Projection, Projection+Filter, Filter+Select, Select+Filter (incl. case pinning select-then-filter error/order semantics), Select+Projection, Projection+Select, Sort+Sort (stable merge; unstable not fused).
- Assert bit-identical results (row count, schema names/types, values, null masks, order where defined).
- Assert rule actually rewrites plan (op count/types) — no inert regression.
- Keep existing `OperationFusion_ShouldCombineMultipleFilters` and `Property_OperationFusion_PreservesResults` green.
- Test AST rewriter covers node types / fails loudly on unknown.

## Verification

- Ask before running tests.
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~QueryOptimization|FullyQualifiedName~QueryOptimizer|FullyQualifiedName~OperationFusion|FullyQualifiedName~ColumnExpressionRewriter"`
- Then broader query tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Query|FullyQualifiedName~Execution"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet build Nivara.slnx -c Release` (clean)

## Planned commits

1. `docs: plan operator-level fusion rule (#1301)` (this file)
2. `feat: add column expression AST rewriter for fusion` (rewriter + tests)
3. `feat: add operator fusion rule for select/filter/project/sort` (rule + fused ops + registration)
4. `test: add fusion equivalence and plan-rewrite coverage` (property-style tests / pinning)
5. `docs: remove TODO.md — plan executed` (after G2 reviews clear)

(Commits may be split/merged to keep one logical change each; tests land with the change they verify.)

## GitHub issues log

- [ ] #1301 — Operator-level fusion rule (this work)
- (add any deferred/follow-up issues discovered during execution immediately via `gh issue create --repo khurram-uworx/Nivara`)

Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here — don't rely on memory or wait until the end of the plan.