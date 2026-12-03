# TODO: Issue #1622 — NivaraChat eval E0-E4

## Problem

Issue: https://github.com/khurram-uworx/Nivara/issues/1622
Plan: `docs/plan/NIVARACHAT-EVALS.md` (Reassessment 2026-12-03, section 11)

NivaraChat has partial eval/learn substrate (`RagEvalJudge`, `RagEvalLabels`, `RagEvalMode`,
`RagLearnMode`, `RetrievalTrainer`, `RetrievalEvaluation`, related tests), but there is no
reproducible, non-leaky run-of-record proving learned fusion retrieves better than fixed fusion.
The full P1-P7 campaign is too large/expensive to pull in by default.

## E0 decision (recorded from user direction, 2026-12-03)

User confirmed in-session:

- **Release claim / scope:** `substrate + opportunistic run-of-record groundwork`. E0/E1/E2 are
  required; E3/E4 included if we get a chance; E5 only if we get bonus time. No cloud-graded
  run-of-record or public headline claim is promised in this PR.
- **Judge/model owner:** not assigned for a cloud-graded campaign in this PR. E1 makes the
  judge/provenance path deterministic and fail-loud; any actual large judge run remains an
  explicit follow-up owned outside this PR.
- **Artifact location:** committed eval fixtures/artifacts (if E3 lands) under
  `samples/data/nivarachat/eval/` with `.gitignore` re-include; generated local run artifacts
  remain gitignored unless intentionally committed as fixture/report.
- **Corpus/version policy:** accepted. Eval labels must carry corpus fingerprint/provenance;
  doc/chunker/corpus edits invalidate labels and require regeneration/review.
- **Blog-claim correction scope:** deferred with E5 unless bonus time explicitly allows it.
  Unsupported figures in `docs/blog/rag/2-differentiable-rag-from-fixed-weights-to-learned-fusion.md`
  are not corrected in this PR by default.
- **Wave status:** E1=go, E2=go, E3=go-if-chance, E4=go-if-chance, E5=defer (bonus only).

## G1 red flags / decisions to resolve before implementation

1. **P1 vs E1 scope:** Full P1 in the plan says "rewrite RagEvalJudge to call Ollama client
   directly..." and add JSON schema/format, model digest, etc. Wave E1 scope is narrower:
   deterministic batch composition, explicit temperature/seed/options passed through actual client
   path used; retry with bounded backoff; parse/transport failure fails run or marks query failed -
   never fabricate zero grades silently; provenance header schema + validation/refusal on mismatch;
   tests. I plan to implement **Wave E1 scope** (not full P1 Ollama-direct rewrite) unless human
   directs otherwise, because it gives high value with lower blast/risk and preserves the existing
   `IChatClient` abstraction used by the sample.
2. **"Never fabricate zero grades silently" behavior change:** current `RagEvalJudge` catches
   transport/parse errors and returns/pads zeros. E1 changes this to fail loudly / mark query
   failed. This is an intentional contract change; tests and callers must be updated. Need human
   confirmation that failing the eval run (or surfacing failed queries explicitly) is acceptable.
3. **Provenance header / offline mismatch refusal:** `RagEvalLabels` currently loads/saves simple
   TSV with optional comment header. E1 adds schema/provenance validation; offline mode must refuse
   mismatched/incomplete provenance. Need to define the minimum required provenance fields and the
   mismatch policy (exact match? required subset?).
4. **Corpus fingerprint definition:** plan says "sorted path plus content hash of every scanned
   markdown file" / corpus fingerprint in header. Need to pick a stable, cheap fingerprint format
   (e.g. SHA256 over sorted `relativePath + NUL + contentHash` lines) and include chunker/version
   fields available from `CorpusIdentity` / index build.
5. **E3 fixture location / gitignore:** `samples/data/nivarachat` is gitignored. E3 requires
   re-including only eval artifacts. I need to confirm the exact allowlist pattern so we do not
   accidentally commit caches/models.
6. **E4 query strata schema:** adding `stratum` to query TSV requires backward-compatible loader.
   Need to confirm whether stratum is a new column, derived from notes, or both. Also "auto strata
   are regression checks, not improvement claims" needs clear report/output wording.
7. **Microsoft Learn grounding:** I must ground .NET/Microsoft.Extensions.AI/API behavior used by
   E1 (ChatOptions/seed/temperature/response format, IChatClient determinism expectations) via
   microsoft-learn MCP before implementation. I will record findings here after G1.

## G1 grounding (2026-12-03)

- **Microsoft.Extensions.AI (microsoft-learn):** `ChatOptions` exposes `Seed` (`long?`), `Temperature` (`float?`), `ResponseFormat` (`ChatResponseFormat?`), `ModelId`, and `AdditionalProperties`. `ChatResponseFormat` supports `Text`/`Json`/schema JSON. This confirms E1 can pass deterministic options through the existing `IChatClient` path without rewriting to OllamaSharp directly.
- **Current implementation:** `RagEvalJudge` uses `IChatClient.GetResponseAsync`, catches transport exceptions and returns zero grades, pads missing parse grades with zeros. `RagEvalLabels.Save` writes an optional comment header and TSV rows; `Load` ignores `#` lines. `RagEvalMode` already writes a simple corpus/chunker header but does not validate it on load/offline.
- **Corpus identity available:** `CorpusIdentity(ContentHash, FileCount, ChunkCount, ChunkerVersion, ChunkSize, DocsDir, Backend, Dimension)` exists in `samples/NivaraChat/Helpers/MultiViewIndex.cs`. E1 provenance can build on this.
- **Blast radius (code-memory/grep):** sample-only. Key symbols: `RagEvalJudge` (Helpers), `RagEvalLabels` (Helpers), `RagEvalMode` (Modes), `RagLearnMode` (Modes), `RetrievalLabels`/`RetrievalTrainer`/`RetrievalEvaluation`/`RetrievalTrainingData`/`EvalGroundTruth` (Helpers), `ModeContext` (Modes), `Program.cs` arg parsing. Tests: `tests/Nivara.Tests/Samples/RagEvalMetricsTests.cs`, `RetrievalTrainerTests.cs`, `RetrievalLabelsTests.cs`, `SilkRetrievalTrainerTests.cs`, and nearby sample tests. No `src/Nivara*` changes expected.

## G1 decisions (human cleared)

- **E1 scope:** Wave E1 subset (Recommended) — keep `IChatClient`; deterministic ordering/options, bounded retry, no fabricated zeros, provenance header+validation.
- **Judge failure:** Fail run loudly (Recommended) — throw/abort eval run with clear error; do not persist fabricated zero grades for failed query/batch.
- **Provenance mismatch:** Strict required fields (Recommended) — offline refuses if header missing or required fields mismatch; new generation writes new file, never merges old.
- **Minor defaults (proceeding unless corrected):** corpus fingerprint built from `CorpusIdentity` fields (content hash + chunker version/size + backend/dimension + file/chunk count); E3 `.gitignore` re-include narrowly scoped to `samples/data/nivarachat/eval/` fixture files only; E4 stratum derived from query notes/explicit column with backward-compatible loader.

## Proposed changes

### E1 — Deterministic judge and provenance (GO)

Files:
- `samples/NivaraChat/Helpers/RagEvalJudge.cs` — stable candidate ordering before batching;
  explicit options; bounded retry/backoff for transport/parse; no fabricated zero grades on
  failure (throw/return explicit failure result surfaced by caller); parse failure reporting.
- `samples/NivaraChat/Helpers/RagEvalLabels.cs` — provenance header schema (schema version,
  model, model digest if available, prompt version, temperature, seed, runs, corpus fingerprint,
  chunker/version fields, date); parse/validate header; save header; mismatch detection.
- `samples/NivaraChat/Modes/RagEvalMode.cs` — pass deterministic options; handle judge failures
  loudly; write provenance header; refuse offline load on mismatch/incomplete provenance; stable
  candidate ordering before grading.
- `samples/NivaraChat/Modes/ModeContext.cs` / `Program.cs` — only if new flags/options needed; keep
  existing defaults pragmatic and documented.
- Tests: new/extended tests under `tests/Nivara.Tests/Samples/` for batch ordering stability,
  malformed response not persisted as zeros, header round-trip/mismatch rejection, retry/failure
  behavior. May add `RagEvalJudgeTests.cs` / `RagEvalLabelsTests.cs` extensions.

### E2 — Weights export + learned-model eval hook (GO)

Files:
- `samples/NivaraChat/Helpers/RetrievalTrainer.cs` or new helper — learned weights export model
  (`schemaVersion`, seed, split/fold id, label-file fingerprint, model kind/global/gate params,
  hyperparameters, training summary). Round-trip load.
- `samples/NivaraChat/Modes/RagLearnMode.cs` — export `learned-weights.json` (default next to
  report / configurable path); include provenance/fingerprint fields.
- `samples/NivaraChat/Modes/RagEvalMode.cs` — `--weights-file <path>` loads learned config;
  optional `--fold <n|all>` if fold files exist, explicit "no folds" behavior otherwise; add
  `learned-global` / `learned-gated` rows when weights provided; include in judged candidate union
  / unlabelled-hit accounting.
- `samples/NivaraChat/Shared/ModeContext.cs`, `Program.cs` — add `WeightsFile`, `Fold` options
  as needed for rag-eval.
- Tests: round-trip weights export reproducing in-process scores; fixed-weight path unchanged
  (golden); learned config participates in candidate union/accounting.

### E3 — Small committed regression fixture (GO if chance)

Files:
- `.gitignore` — re-include only `samples/data/nivarachat/eval/` artifacts needed for fixture;
  keep caches/models ignored.
- `samples/data/nivarachat/eval/...` — tiny committed fixture, labels with provenance header,
  split/fold assignment for fixture.
- Tests: offline golden/acceptance test over fixture asserting stable metric shape or exact
  numbers.

### E4 — Query strata and reporting hygiene (GO if chance)

Files:
- `samples/NivaraChat/Helpers/EvalGroundTruth.cs` — query TSV schema gains stratum metadata
  (curated/generated/auto-heading/auto-title) with backward-compatible loader.
- `samples/NivaraChat/Modes/RagEvalMode.cs` — per-stratum metrics; report auto strata as
  regression checks, not improvement claims.
- `samples/NivaraChat/Helpers/*` — any report/model types needed.
- Tests: loader backward compat, stratum reporting.

### E5 — Run-of-record and public claims (DEFERRED / bonus only)

Not planned for this PR unless explicitly requested after E0-E4. Would require owner for
judge-model cost/runtime and human query review; docs/blog updates and Docs namespace tests.

## Blast radius

- **Sample-only code:** all planned code changes are under `samples/NivaraChat/**` and
  `tests/Nivara.Tests/Samples/**`. No `src/Nivara*` production library changes expected.
- **Behavior changes:** RagEval judge failure behavior (no silent zeros), offline provenance
  mismatch refusal, rag-eval output/report shape (provenance/strata/learned rows), rag-learn
  artifact output (`learned-weights.json`). Existing tests touching these paths may need updates.
- **Data/gitignore:** `.gitignore` change for eval fixture allowlist can affect what gets tracked;
  must be narrowly scoped.
- **Docs:** `docs/TODO.md` temporary; `docs/plan/NIVARACHAT-EVALS.md` only if we record decision
  note (avoid unless useful). Blog deferred.
- **Downstream callers:** sample CLI modes only; no public Nivara package API. Tests in
  `tests/Nivara.Tests/Samples/` are the primary guardrail.

## Verification

- `dotnet build Nivara.slnx -c Release`
- Targeted tests before each commit as appropriate (ask before running): 
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~RagEval|FullyQualifiedName~RetrievalTrainerTests|FullyQualifiedName~RetrievalLabelsTests|FullyQualifiedName~RagLearn"`
  - broader Samples filter if needed: `FullyQualifiedName~Nivara.Tests.Samples`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before committing.
- Docs namespace tests if docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Final G2: review branch as a whole + against this TODO before deleting TODO.

## Planned commits

1. `docs: plan issue 1622 NivaraChat eval E0-E4`
2. `Make RagEval judge deterministic and fail loud` (E1)
3. `Add RagEval provenance header validation` (E1)
4. `Export learned retrieval weights and load them in rag-eval` (E2)
5. `Add small NivaraChat eval fixture and offline regression test` (E3, if reached)
6. `Add query strata and per-stratum rag-eval reporting` (E4, if reached)
7. `docs: remove TODO.md — plan executed` (only after G2 clear)

## GitHub issues log

- [ ] #1622 — NivaraChat eval E0: decision gate for next-dot-release scope (this work implements agreed E0-E2/E3-E4 scope)

As each task executes, if deferred work or concerns are found outside this plan, create a GitHub
issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record it here.

## Status (2026-12-03)

- [x] E0 decision recorded (user confirmed E1/E2 go, E3/E4 if chance, E5 bonus only).
- [x] E1 deterministic judge/fail-loud + provenance validation implemented.
- [x] E2 learned weights export + rag-eval --weights-file hook implemented.
- [x] E3 small committed eval fixture + offline regression test implemented.
- [x] E4 query strata + per-stratum reporting implemented.
- [ ] E5 deferred (no bonus time used in this PR).
