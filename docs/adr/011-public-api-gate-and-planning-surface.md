# ADR-011: Public API gate and planning surface

**Status:** Accepted
**Date:** 2026-11-29
**Issue:** #1165

## Context

Nivara exposed parts of its query-planning model publicly (`IQueryOperation`, `IQuerySource`, `QueryPlan`, and `QueryFrame.ToQueryPlan()`), while the core user contract is `NivaraFrame`/`QueryFrame` and related data/diagnostics types. `ColumnExpression` was public abstract with a `protected set` on `ResultType`, making it both an accidental subclassing seam and a mutable-contract trap.

At the same time, there was no per-symbol public-API review gate. Package validation (`EnablePackageValidation` with a baseline package and `CompatibilitySuppressions.xml`) existed in both packable projects, but it does not provide the symbol-level shipped/unshipped review workflow needed to make public-surface changes explicit in PRs.

## Decision

### 1. Public API review gate

- Add `Microsoft.CodeAnalysis.PublicApiAnalyzers` to both packable projects (`Nivara`, `Nivara.Extensions`).
- Maintain `PublicAPI.Shipped.txt` and `PublicAPI.Unshipped.txt` per packable project, with `#nullable enable`.
- Treat PublicAPI baselines as the reviewable per-symbol public-surface contract. Changes to public API require deliberate PublicAPI updates.
- Keep existing package validation enabled as a complementary baseline compatibility gate. Package validation catches breaks against the baseline package; PublicApiAnalyzers catches and reviews symbol-level API additions/removals/changes.
- Pre-existing analyzer baseline diagnostics that are not part of #1165 are configured in `.editorconfig` with explicit justification (`RS0026`, `RS0027`, `RS0041`).

### 2. Planning model is not a public seam (Decision A)

- `IQueryOperation<T>`, `IQueryOperation`, `IQuerySource`, and `QueryPlan` are internal implementation types.
- `QueryFrame.ToQueryPlan()` is internal. Public query inspection remains available through `QueryFrame.Explain()` / diagnostics APIs that do not expose planning types.
- The supported query contract remains `NivaraFrame`, `QueryFrame`, schema/column/frame types, and intentionally public query options/diagnostics.

### 3. Expression and aggregation contracts

- `ColumnExpression` remains public as a supported expression value type used by the QueryFrame expression DSL. It is **not** a supported external subclassing contract.
- `ColumnExpression.ResultType` has no public or protected setter. Trusted internal subclasses may resolve type through a private protected setter.
- `AggregationFunction` remains public as a supported extension seam for group-by aggregations, included in the PublicAPI baseline and subject to normal API review.

## Consequences

- Planning-model refactors no longer imply public compatibility obligations, but the change is intentionally breaking for code that consumed planning types or `QueryFrame.ToQueryPlan()`.
- Package validation suppressions document the intentional 1.5.4-baseline breaks for this decision.
- Future public API additions/removals/changes fail build until reviewed in PublicAPI files, making API diffs visible in PRs.
- The repo now has two complementary API gates: PublicApiAnalyzers (symbol review) and package validation (baseline compatibility).
- A future release should move declared shipped APIs from `PublicAPI.Unshipped.txt` to `PublicAPI.Shipped.txt` as part of the release process.