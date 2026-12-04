# TODO — #1632 NivaraChat eval E3: small committed regression fixture

## Problem

Issue #1632 tracks the remaining Wave E3 scope (`docs/plan/NIVARACHAT-EVALS.md` §11 Wave E3). Groundwork already exists (commit `18871f6f`): `.gitignore` re-includes `samples/data/nivarachat/eval/fixture-*.tsv|json|md`; committed fixture files `fixture-relevance.tsv`, `fixture-queries.tsv`, `fixture-folds.tsv`; and `RagEvalLabelsTests.Fixture_RelevanceTsv_LoadsWithProvenanceAndStableShape` validates label load/provenance and a deterministic metric shape.

Remaining acceptance criteria to satisfy/confirm:

- Small committed fixture exists under `samples/data/nivarachat/eval/` with provenance header and deterministic contents. (present; confirm)
- Deterministic split/fold assignment for the fixture is persisted and committed. (file present; needs explicit test/validation)
- Ensure fixture labels carry a valid provenance header generated from the deterministic judge path / compatible schema. (present; confirm)
- Add an offline golden/acceptance test that runs `--rag-eval --offline` or an equivalent helper path over the fixture and asserts stable metric shape or exact numbers.
- Keep fixture tiny/fast enough for normal targeted CI runs.

## Blast radius

- `samples/data/nivarachat/eval/fixture-*.tsv` (data only, already committed) — confirm/only touch if fixture needs expansion.
- `tests/Nivara.Tests/Samples/RagEvalLabelsTests.cs` — extend/add fixture golden acceptance test (existing test stays green).
- Possibly `tests/Nivara.Tests/Samples/RagEvalMetricsTests.cs` or a new small test file in `tests/Nivara.Tests/Samples/` if a clearer home is needed (prefer extending existing suite per skill).
- No `src/` changes. No sample runtime behavior changes. No docs count/pin changes expected unless docs are edited.

Downstream/coverage:
- Existing tests: `RagEvalLabelsTests`, `RagEvalMetricsTests`, `RagEvalModeTests`, `RagEvalJudgeTests`, `RetrievalTrainerTests` (issue verification filter).
- Helper path reused by `RagEvalMode.Run` (`samples/NivaraChat/Modes/RagEvalMode.cs::Run`) is `RagEvalMetrics.ComputeConfigMetrics` (`samples/NivaraChat/Helpers/RagEvalMetrics.cs::ComputeConfigMetrics`) plus `RagEvalLabels.Load` / `EvalGroundTruth.Load`.

## Proposed changes

1. **Confirm fixture artifacts** (no code change unless needed)
   - `fixture-relevance.tsv`: has `# rag-eval-provenance` header matching `RagEvalProvenance.CurrentSchemaVersion` / `RagEvalJudge.PromptVersion`; 3 queries, 5 graded rows, deterministic.
   - `fixture-queries.tsv`: loadable by `EvalGroundTruth.Load` (`query<TAB>relevant<TAB>notes`); 3 queries, notes `auto: fixture`.
   - `fixture-folds.tsv`: committed deterministic split/fold assignment (`query, split, fold`).

2. **Add offline golden/acceptance test over the fixture (equivalent helper path)**
   - Add a test in `tests/Nivara.Tests/Samples/RagEvalLabelsTests.cs` (or adjacent eval test class if clearer) that:
     - loads `fixture-relevance.tsv` via `RagEvalLabels.Load` and validates provenance (`ValidateRequired` + expected schema/prompt version/model fields as appropriate);
     - loads `fixture-queries.tsv` via `EvalGroundTruth.Load` and asserts deterministic query/stratum shape;
     - loads/asserts `fixture-folds.tsv` deterministic split/fold assignment (read file as TSV rows; assert expected stable mapping). No production fold loader exists; test pins the committed assignment.
     - runs an equivalent eval helper path over the fixture without network/model: for each fixture query, build deterministic retrieved-id rankings per config (e.g. a fixed "best" ranking derived from grades desc/chunk-id asc and a fixed "content-only-like" alternate ranking), then compute metrics with `RagEvalMetrics.ComputeConfigMetrics` (the same helper `RagEvalMode.Run` uses) and assert stable exact/golden numbers (P@k/R@k/MRR/nDCG@k/unlabeled) and aggregate shape.
   - No embedding/index/Ollama/model dependency. No `MultiViewIndex.BuildAsync`, no `IChatClient`.

3. **DocsCoveragePins / docs review**
   - No `docs/*.md` added/removed and no `File.cs:NN` citations changed; DocsCoveragePins not expected to change. Confirm during G2.

## Verification

- Ask before running `dotnet test`.
- `dotnet build Nivara.slnx -c Release`
- Targeted tests (per issue): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~RagEval|FullyQualifiedName~RetrievalTrainerTests|FullyQualifiedName~RagLearn"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Docs namespace tests only if docs are touched (not expected).

## Planned commits

1. `docs: plan #1632 eval fixture golden acceptance`
2. `test: add offline golden acceptance over NivaraChat eval fixture` (the fixture/test change)
3. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1632 — NivaraChat eval E3: small committed regression fixture (this plan)

## Notes / constraints

- Do NOT push. Do NOT use skill. (user requested iterative-work skill explicitly; follow it.)
- Capture any deferred work as a GitHub issue immediately and record here.
- If grounding/review surfaces a decision/red flag with non-trivial blast radius, stop and ask human.
- `fixture-folds.tsv` has no runtime loader; plan intentionally validates via test (minimal scope) rather than adding new public/runtime API.
- `RagEvalMode.Run` is not used directly because it requires `MultiViewIndex`/embeddings; "equivalent helper path" means the same deterministic metric/label/query components it uses.

## Grounding (G1)

Pending — to be completed after plan commit before implementation.
