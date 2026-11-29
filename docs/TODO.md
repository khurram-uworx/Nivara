# TODO: Issue #1165 — Public API compatibility gate + planning model surface

## Problem

Issue [#1165](https://github.com/khurram-uworx/Nivara/issues/1165) (medium, review, milestone 1.5.5): there is no per-symbol public-API review gate, while parts of the query-planning model are public. Accidental public-surface changes are easy to miss, and planning-model refactors become unannounced breaking changes.

Confirmed baseline (2026-11-29, branch `khurram/1165`, base `1331dc71`):

- No `PublicAPI.Shipped.txt` / `PublicAPI.Unshipped.txt`, no `Microsoft.CodeAnalysis.PublicApiAnalyzers` reference in build/package/workflow files.
- Package validation **is** enabled for both packable projects: `EnablePackageValidation=true`, `PackageValidationBaselineVersion=1.5.4` in `src/Nivara/Nivara.csproj` and `src/Nivara.Extensions/Nivara.Extensions.csproj`; both have `CompatibilitySuppressions.xml`. This catches breaks against baseline package but does not provide the shipped/unshipped per-symbol review workflow requested by the issue.
- Public planning/expression surface confirmed by code-memory/source:
  - `IQueryOperation<T>`, `IQueryOperation`, `IQuerySource` — `public` (`src/Nivara/Query/IQueryInterfaces.cs`).
  - `QueryPlan` — `public sealed` (`src/Nivara/Query/QueryPlan.cs`); exposes source, operations, `WithOperation(s)`, `Serialize`, `ToDebugString`.
  - `ColumnExpression` — `public abstract` (`src/Nivara/Expressions/ColumnExpression.cs:38`); `public virtual Type ResultType { get; protected set; } = typeof(object);` (line 43) — protected setter is a compatibility/immutability trap. Internal subclasses/factory methods live in same file; `ColumnExpressions` is public static factory.
  - `AggregationFunction` — `public abstract` (`src/Nivara/Operations/AggregationFunction.cs`); concrete aggregations and `AggregationFunctions` factory are public.
  - `OperationType` constants class is `internal static` (`src/Nivara/Query/OperationType.cs`); `QueryNode` internal; `ExecutionEngine`/`IExecutionStrategy` internal; `ExecutionStrategy` enum public. Concrete `*Operation` classes checked are internal/sealed but implement public `IQueryOperation`.
  - Public operation-adjacent user-API types: `SortKey/Direction/NullOrdering`, `SortExpressionKey`, `JoinKey/Type/ColumnDisambiguationStrategy`, `ConcatenationMismatchHandling`, `WindowSpec`, `QueryFrame`, `QueryDiagnosticMode`, `NivaraExecutionContext/ExecutionProgress/BudgetEnforcement`.
- `QueryFrame` exposes planning model publicly today: `ToQueryPlan()` returns `QueryPlan` (`src/Nivara/Query/QueryFrame.cs:1091`), and it builds/holds `IQueryOperation` lists internally.

## Blast radius

| Area | Files/symbols | Risk |
|---|---|---|
| Build/analyzers | `Directory.Packages.props`, `Directory.Build.props` (or per-csproj), `src/Nivara/Nivara.csproj`, `src/Nivara.Extensions/Nivara.Extensions.csproj`, new `PublicAPI.Shipped.txt`/`PublicAPI.Unshipped.txt` per project | Med — analyzer warnings become build errors; baseline generation touches many symbols |
| Planning model | `src/Nivara/Query/IQueryInterfaces.cs`, `QueryPlan.cs`, `QueryFrame.cs`, optimizer/execution/operation implementations (~216 refs for QueryPlan/IQueryOperation/IQuerySource in src) | High — visibility/contract changes can break consumers and tests |
| Expression model | `src/Nivara/Expressions/ColumnExpression.cs` (subclasses assign `ResultType` after validation) | High — public abstract + protected setter; internal subclasses mutate ResultType in `Validate()` |
| Aggregations | `src/Nivara/Operations/AggregationFunction.cs` and public concrete aggregations | Med — likely intentional extension point, but must be decided/documented |
| Tests/docs | `tests/Nivara.Tests/*` (public API surface tests, expression/plan tests), `docs/adr/*`, `docs/TODO.md`, `DocsCoveragePins` only if doc/citation counts change | Med |

## Decisions / red flags (G1 — escalate before implementation)

1. **Planning model contract**: make `IQueryOperation`, `IQueryOperation<T>`, `IQuerySource`, `QueryPlan` internal (or `[EditorBrowsable(Never)]` + obsolete path) vs keep as supported extension seam with ADR + conformance tests. `QueryFrame.ToQueryPlan()` currently returns `QueryPlan` publicly; internalizing plan types requires public API redesign/break.
2. **`ColumnExpression` extensibility**: keep `public abstract` as supported seam (fix setter, document invariants, ADR) vs restrict (internalize/seal hierarchy). Internal subclasses currently set `ResultType` during `Validate()`; removing protected setter needs an internal mutation path.
3. **`AggregationFunction`**: keep as supported public extension point (document + ADR mention) vs narrow. Custom aggregations are plausible user extensibility.
4. **Gate shape**: add PublicApiAnalyzers alongside existing package validation (preferred) or replace? Package validation baselines/suppressions already exist; PublicApiAnalyzers gives symbol-level review. Need to decide RS diagnostic severity and whether to include internal/API-surface test.
5. **"Every public type intentionally public" scope**: full audit of both packages is large; prioritize planning/column/frame/query surface per issue comment, but acceptance criterion states "Every public type in Nivara and Nivara.Extensions..." — clarify whether baseline+review satisfies "intentionally public (documented)" or if XML docs/gate is required now (ties #1164).

## Proposed plan

### P0 — G1 grounding (after this plan commit, before implementation)

- [ ] Use microsoft-learn MCP to confirm current guidance for `Microsoft.CodeAnalysis.PublicApiAnalyzers`, `PublicAPI.Shipped.txt`/`Unshipped.txt`, RS0026/RS0016, and interaction with `EnablePackageValidation`.
- [ ] Use code-memory to map external/test usages of `QueryPlan`, `IQueryOperation`, `IQuerySource`, `ColumnExpression`, `AggregationFunction`, `QueryFrame.ToQueryPlan`.
- [ ] Present decisions/red flags to human; get explicit clearance on planning model + ColumnExpression + scope.

### P1 — Add Public API analyzer gate

- [ ] Add `Microsoft.CodeAnalysis.PublicApiAnalyzers` (central package version) to `Nivara` and `Nivara.Extensions`.
- [ ] Generate/curate `PublicAPI.Shipped.txt` and `PublicAPI.Unshipped.txt` for each packable project. Mark public API files as analyzer-additional files as required.
- [ ] Configure RS diagnostics so unreviewed public API changes fail build/CI (respecting repo warning policy; avoid noisy non-API RS rules if any).
- [ ] Keep `EnablePackageValidation` and existing `CompatibilitySuppressions.xml`; document relationship in ADR.
- [ ] Verify `dotnet build Nivara.slnx -c Release` and `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` pass.

### P2 — `ColumnExpression.ResultType` setter fix

- [ ] Remove public/protected setter from `ColumnExpression.ResultType`; keep behavior for internal subclasses that resolve type during validation.
- [ ] Add/adjust internal API for subtype type resolution (e.g. protected init/private set + internal/protected `SetResultType`/`ResolveResultType` used only by trusted subclasses, or constructor-driven). Avoid public/protected mutable setter.
- [ ] Update tests if any rely on protected setter semantics; add regression test asserting no public/protected setter.

### P3 — Planning model decision implementation

- [ ] Apply the human-cleared decision for `IQueryOperation`, `IQueryOperation<T>`, `IQuerySource`, `QueryPlan`, `QueryFrame.ToQueryPlan`, and related planning types.
- [ ] If internalized: update all src/tests, add compatibility suppressions/baseline updates as needed, update docs/samples. If kept as seam: add ADR + conformance tests + XML docs.
- [ ] Ensure `OperationType` constant class exposure matches decision.

### P4 — Public surface audit + tests

- [ ] Enumerate exported/public types for `Nivara` and `Nivara.Extensions`; confirm each is intentionally public (documented) or moved internal per decision.
- [ ] Add test or build step that makes public-surface diff reviewable (PublicApiAnalyzers baselines satisfy this; add explicit reflection/enumeration test only if useful).
- [ ] Update `CompatibilitySuppressions.xml` only with deliberate, documented suppressions.

### P5 — ADR + docs/changelog

- [ ] Add ADR recording planning-surface decision, ColumnExpression contract, and gate choice (PublicApiAnalyzers + package validation).
- [ ] Update `CHANGELOG.md` / docs as needed for any public API change. Add ADR entry to AGENTS.md ADR list.
- [ ] Update DocsCoveragePins if doc/citation counts change; run docs gate.

### P6 — Verification, review, PR

- [ ] Targeted tests for changed areas; ask before full suite / long runs.
- [ ] G2 review: branch as a whole + branch vs TODO. Remove TODO only when clear.
- [ ] Push branch and create/update PR after explicit confirmation (user already requested; reconfirm at execution time if scope changed).
- [ ] Run PR test plan, fix issues, update PR description/comment.

## Verification

```powershell
dotnet build Nivara.slnx -c Release
dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~PublicApi|FullyQualifiedName~ColumnExpression|FullyQualifiedName~QueryPlan|FullyQualifiedName~QueryFrame"
# docs gate if docs changed:
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"
```

Ask before running full `dotnet test` suite (`Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu`).

## Planned commits

1. `docs: plan public API gate and planning surface for #1165`
2. `build: add PublicApiAnalyzers baselines for packable projects` (after G1)
3. `fix: remove protected ResultType setter from ColumnExpression`
4. `refactor: apply planning-surface decision for #1165` (may split)
5. `test/docs: cover public API surface and record ADR for #1165`
6. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1165 — No public API compatibility gate, and the query-planning model is public (this plan)
- [ ] (add discoveries here immediately during execution)

## Notes

- Do not push before human review; PR/push only with explicit confirmation.
- Ask before running `dotnet test` / long-running verification.
- Package validation remains enabled; do not remove existing compatibility baselines without deliberate review.
- If grounding reveals a wrong assumption in this plan, amend plan and escalate — no quick-win assumptions.
