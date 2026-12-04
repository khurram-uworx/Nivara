# Plan: Issue #1630 — NivaraChat eval E5 run-of-record and public claims

Branch: `khurram/1630` (created from `main`)
Issue: https://github.com/khurram-uworx/Nivara/issues/1630
Plan reference: `docs/plan/NIVARACHAT-EVALS.md` (Wave E5, P1-P7, gates G1-G3)

## Problem

Issue #1630 asks for a defensible, reproducible run-of-record for learned-vs-fixed retrieval, or to explicitly correct/remove unsupported public claims. The current codebase has partial eval/learn substrate but is missing the run-of-record artifacts and some code plumbing (fold persistence/filtering, full end-to-end learned eval flow, reproducible report/weights per fold/seed, and blog-claim cleanup).

## Hard gates / red flags (must not be resolved by assumption)

- **E0 (owner/cost):** explicit owner for judge-model cost/runtime and human query review is required before labelling spend. NOT confirmed by this session.
- **G1 (human review):** 200-query set must be human-reviewed and committed before any labelling spend. I cannot human-review queries.
- **G2:** label coverage and v1-to-v2 agreement sanity before training.
- **G3:** out-of-fold results reviewed before any conclusion/README/blog correction.
- **No run-of-record without real labels/runs:** I must not fabricate eval numbers, labels, folds-as-run-of-record, or "passing" claims. Any report produced without the gated run is a scaffold/dry-run only and must be labeled as such.

**Decision needed from human (blocking for run-of-record, not for code plumbing):** confirm E0 owner/cost/runtime and whether to execute G1-G3 in this PR window. If not, this PR should land code/docs plumbing + blog-claim correction only (no run-of-record numbers).

## Blast radius (expected)

- `samples/Nivara.Samples/Chat/Helpers/` — eval/learn helpers: `QuerySplit`/fold persistence (new or extended), `RagEvalJudge`/`RagEvalLabels` (only if gaps remain), `LearnedWeightsExport` (fold/seed metadata), `RetrievalEvaluation`/`RetrievalTrainingData` (fold-aware helpers / CV support), possibly `EvalGroundTruth` (strata/query handling), candidate-union plumbing.
- `samples/NivaraChat/Modes/RagEvalMode.cs` — `--fold` real support, learned-global/gated end-to-end scoring, per-stratum reporting, unlabelled-retrieved counts, paired comparisons.
- `samples/NivaraChat/Modes/RagLearnMode.cs` — fold-aware training/export (per fold/seed), optional CV orchestration/reporting hooks; no fake metrics.
- `tests/Nivara.Tests/Samples/` — `RetrievalTrainerTests`, `RagEvalJudgeTests`, `RetrievalLabelsTests`, and/or new focused tests for fold persistence / eval fold filtering / weights export / blog-claim guard where appropriate.
- `docs/blog/rag/2-differentiable-rag-from-fixed-weights-to-learned-fusion.md` — remove/qualify unsupported run-of-record claims (no invented numbers).
- `docs/plan/NIVARACHAT-EVALS.md` — only if needed for status alignment (careful; plan doc is reference).
- `samples/data/nivarachat/eval/` — only if committing real human-reviewed artifacts; `.gitignore` may need adjustment per plan (only with real artifacts).
- No `src/` changes.

## Proposed changes (code-plumbing slice; no fabricated run-of-record)

1. **Grounding (G1 skill gate)**: confirm IChatClient/ChatOptions JSON/seed usage against microsoft-learn; inspect code-memory symbols for `RagEvalMode`, `RagLearnMode`, `RetrievalTrainer`, `RetrievalEvaluation`, `QuerySplit`, `LearnedWeightsExport`, `RagEvalLabels`.
2. **Fold persistence (P3)**: add deterministic fold assignment (5-fold, FNV-1a seed-stable) persisted to `folds.tsv` (committed artifact path), read-back API, and tests. Keep `QuerySplit` behavior intact.
3. **Learned weights export / fold metadata (P5)**: extend export/report flow so fold/seed/label fingerprint are recorded per run; support writing per-fold weights files without retraining-in-eval. Tests for round-trip/schema.
4. **Eval mode fold + learned end-to-end (P6)**: implement real `--fold` filter (reads folds file), score `learned-global` (and gated if present) end-to-end via `MultiViewScoring.Rank` over full corpus / candidate union as required; report per-stratum metrics and paired comparisons vs fixed(default); count retrieved-but-unlabelled. Golden/focused tests for fixed-path parity.
5. **Learn mode CV support (E5 code side)**: add fold-aware training path / per-fold export support so 5-fold CV can be run by explicit command; aggregate out-of-fold results only from real runs. (No fake run.)
6. **Blog/public-claim cleanup**: remove or qualify unsupported numeric claims in `docs/blog/rag/2-differentiable-rag-from-fixed-weights-to-learned-fusion.md` (line with 452/2,060/21,092 etc.) with wording that does not invent a run-of-record. Run Docs namespace tests.
7. **DocsCoveragePins review**: if doc/citation counts change, update pins with arithmetic in the same commit.

## Out of scope / blocked (needs human)

- Creating/approving the 200-query human-reviewed set (G1).
- Running cloud judge grading spend / producing `relevance-v2.tsv` (E0/G1/G2).
- Producing real out-of-fold run-of-record numbers / `915-EVAL.md` final verdict (G3).
- README/blog claims asserting improvement without satisfying decision rule.

## Verification steps (before each commit as relevant)

- Ask before running `dotnet test` / long-running commands.
- `dotnet build Nivara.slnx -c Release`
- Targeted tests for touched area (RetrievalTrainerTests / RagEval* / new tests)
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` when docs/blog changes
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push/PR

## Planned commits

1. `docs: plan issue 1630 eval E5 work in TODO.md`
2. `feat: add deterministic fold persistence for retrieval eval` (code + tests)
3. `feat: support fold-aware learned eval and weight exports` (code + tests)
4. `docs: correct unsupported nivarachat eval claims` (blog cleanup + pins if needed)
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

(Commit list may adjust after grounding; any adjustment recorded here.)

## GitHub issues log

- [ ] #1630 — NivaraChat eval E5 run-of-record and public claims (this plan)
- [ ] (add discoveries here immediately during execution)
