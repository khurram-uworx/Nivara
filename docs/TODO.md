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

**G1 cleared (2026-11-29, user confirmed):**
1. **Planning model contract** — **A (internalize/non-seam)**: make `IQueryOperation`, `IQueryOperation<T>`, `IQuerySource`, `QueryPlan` internal; remove/replace public `QueryFrame.ToQueryPlan()` exposure as needed (breaking, deliberate; handle baseline/suppressions/migration notes). Keep `QueryFrame`/`NivaraFrame` as contract.
2. **`ColumnExpression` extensibility** — keep public as supported expression value type, not a supported external subclassing seam; fix `ResultType` setter (no public/protected setter), add internal/private-protected mutation path for trusted subclasses, document invariants/ADR.
3. **`AggregationFunction`** — keep public as supported extension seam; document/ADR and include in PublicAPI baseline.
4. **Gate shape** — add PublicApiAnalyzers alongside existing package validation (both stay). Curated PublicAPI baselines are the reviewed inventory; add reflection/enumeration test only if useful.
5. **"Every public type intentionally public" scope** — satisfy by reviewing/curating PublicAPI baselines + ADR decisions; do not expand into full XML-doc completeness beyond #1164 scope unless needed. Use PublicApiAnalyzers baselines as reviewable diff.

## Proposed plan

### P0 — G1 grounding (after this plan commit, before implementation)

- [x] Use microsoft-learn MCP / official roslyn-analyzers docs to confirm current guidance for `Microsoft.CodeAnalysis.PublicApiAnalyzers`, `PublicAPI.Shipped.txt`/`Unshipped.txt`, RS0026/RS0016, and interaction with `EnablePackageValidation`.
- [x] Use code-memory to map external/test usages of `QueryPlan`, `IQueryOperation`, `IQuerySource`, `ColumnExpression`, `AggregationFunction`, `QueryFrame.ToQueryPlan`.
- [x] Present decisions/red flags to human; get explicit clearance on planning model + ColumnExpression + scope. (Decision A confirmed.)

### P1 — Add Public API analyzer gate

- [x] Add `Microsoft.CodeAnalysis.PublicApiAnalyzers` (central package version 5.6.0) to `Nivara` and `Nivara.Extensions`.
- [x] Generate/curate `PublicAPI.Shipped.txt` and `PublicAPI.Unshipped.txt` for each packable project. Mark public API files as analyzer-additional files as required.
- [x] Configure RS diagnostics so unreviewed public API changes fail build/CI (respecting repo warning policy; avoid noisy non-API RS rules if any). Baseline suppressions: RS0026/RS0027/RS0041 set to none in .editorconfig as pre-existing baseline.
- [x] Keep `EnablePackageValidation` and existing `CompatibilitySuppressions.xml`; document relationship in ADR.
- [x] Verify `dotnet build Nivara.slnx -c Release` and `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` pass.

### P2 — `ColumnExpression.ResultType` setter fix

- [x] Remove public/protected setter from `ColumnExpression.ResultType`; keep behavior for internal subclasses that resolve type during validation.
- [x] Add/adjust internal API for subtype type resolution (private protected setter used by trusted subclasses). Avoid public/protected mutable setter.
- [x] Update tests if any rely on protected setter semantics; add regression test asserting no public/protected setter.

### P3 — Planning model decision implementation

- [x] Apply the human-cleared decision for `IQueryOperation`, `IQueryOperation<T>`, `IQuerySource`, `QueryPlan`, `QueryFrame.ToQueryPlan`, and related planning types.
- [x] If internalized: update all src/tests, add compatibility suppressions/baseline updates as needed, update docs/samples. If kept as seam: add ADR + conformance tests + XML docs.
- [x] Ensure `OperationType` constant class exposure matches decision.

### P4 — Public surface audit + tests

- [x] Enumerate exported/public types for `Nivara` and `Nivara.Extensions`; confirm each is intentionally public (documented) or moved internal per decision. PublicAPI.Shipped/Unshipped baselines provide the reviewed per-symbol inventory; planning-model types removed from public surface per Decision A.
- [x] Add test or build step that makes public-surface diff reviewable (PublicApiAnalyzers baselines satisfy this; explicit reflection/enumeration test not added as not necessary).
- [x] Update `CompatibilitySuppressions.xml` only with deliberate, documented suppressions (CP0001/CP0002 for Decision A planning-model/ResultType setter removals).

### P5 — ADR + docs/changelog

- [x] Add ADR recording planning-surface decision, ColumnExpression contract, and gate choice (PublicApiAnalyzers + package validation). `docs/adr/011-public-api-gate-and-planning-surface.md`.
- [x] Update `CHANGELOG.md` / docs as needed for any public API change. Add ADR entry to AGENTS.md ADR list.
- [x] Update DocsCoveragePins if doc/citation counts change; run docs gate (66 passed).

### P6 — Verification, review, PR

- [x] Targeted tests for changed areas; asked before full suite / long runs.
- [x] G2 review: branch as a whole + branch vs TODO. Remove TODO only when clear.
- [x] Push branch and create/update PR after explicit confirmation (user already requested; reconfirm at execution time if scope changed). PR #1535.
- [x] Run PR test plan, fix issues, update PR description/comment. Full suite green; PR description and verification comment updated.

## Verification

```powershell
dotnet build Nivara.slnx -c Release
dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~PublicApi|FullyQualifiedName~ColumnExpression|FullyQualifiedName~QueryPlan|FullyQualifiedName~QueryFrame"
# docs gate if docs changed:
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"
```

Ask before running full `dotnet test` suite (`Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu`).

### Results (2026-11-29)

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` — pass.
- `dotnet build Nivara.slnx -c Release` — pass (0 warnings/errors).
- Targeted: `ColumnExpressionTests|QueryPlan|QueryFrame|Execution|IQueryOperation|ToQueryPlan` — 542 passed, 0 failed.
- Docs gate: `FullyQualifiedName~Nivara.Tests.Docs` — 66 passed, 0 failed (DocsCoveragePins updated for ADR-011: ExpectedDocumentCount 60→61, ExpectedDocumentReferenceCount 525→526).
- Full suite: `Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu` — 4751 passed, 0 failed, 0 skipped (9m 4s).
- `dotnet pack` Nivara + Nivara.Extensions — pass; package validation clean.

## Planned commits

1. `docs: plan public API gate and planning surface for #1165` — `b1f26436`
2. `docs: record G1 clearance for #1165` — `b18f1f97` (added)
3. `fix: remove protected ResultType setter from ColumnExpression` — `77b01418`
4. `refactor: internalize query planning model for #1165` — `110b5f2c`
5. `build: add PublicApiAnalyzers gate for Nivara packages` — `04c9ba04`
6. `docs: record ADR for public API gate and planning surface` — `8c50978f`
7. `test: update docs coverage pins for ADR-011` — `6fd197e5`
8. `docs: reconcile TODO for G2 closeout` — (this commit)
9. `docs: remove TODO.md — plan executed` — (after G2 clears)

## GitHub issues log

- [x] #1165 — No public API compatibility gate, and the query-planning model is public (implemented by PR #1535)
- No new deferred-work issues created during execution.

## G2 review

### (a) Branch as a whole

- **ACs (#1165):** PublicApiAnalyzers + PublicAPI.Shipped/Unshipped baselines added for both packable projects; package validation kept; build fails on undeclared public API (RS0016 observed during bootstrap). Planning model internalized per Decision A (`IQueryOperation*`, `IQuerySource`, `QueryPlan` internal; `QueryFrame.ToQueryPlan()` internal) with deliberate package-validation suppressions. `ColumnExpression.ResultType` has no public/protected setter (`private protected set`) with regression test. PublicAPI baselines provide reviewable per-symbol surface diff. ADR-011 records planning-surface/gate decisions; AGENTS ADR index and CHANGELOG updated.
- **Correctness/risk:** `InternalsVisibleTo` covers tests using `ToQueryPlan()`/planning types. No concrete `*Operation` types exposed in PublicAPI baseline. RS0026/RS0027/RS0041 suppressed in `.editorconfig` as documented pre-existing baseline (conscious tradeoff, recorded in ADR/CHANGELOG). PublicAPI files currently list current surface in Unshipped (initial adoption); gate still enforces review on changes.
- **Tests:** targeted 542 pass; docs gate 66 pass; full suite (excl. Performance/ReleaseReadiness/Gpu) 4751 pass; packs clean.

### (b) Branch vs TODO

- Problem/decisions match landed work (Decision A). Planned changes landed with minor commit-order split (G1 clearance commit added; build/refactor split). Verification completed and recorded. Blast radius matched; no unintended public planning types found in PublicAPI. DocsCoveragePins updated for ADR-011. No deferred-work issues discovered.

**G2 status:** clear; TODO may be removed.

## Notes

- Do not push before human review; PR/push only with explicit confirmation.
- Ask before running `dotnet test` / long-running verification.
- Package validation remains enabled; do not remove existing compatibility baselines without deliberate review.
- If grounding reveals a wrong assumption in this plan, amend plan and escalate — no quick-win assumptions.
