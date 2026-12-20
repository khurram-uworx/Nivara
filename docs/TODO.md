# TODO — #1981 Refresh benchmark README tables from release/v1.5.8 artefacts

## GitHub issues log

- [ ] #1981 — [release v1.5.8] Refresh benchmark README tables from release/v1.5.8 artefacts (this task)

## Problem

Issue #1981 tracks RELEASING Step 5 follow-up for v1.5.8: refresh benchmark README tables from real `release/v1.5.8/` artefacts. `release/v1.5.8/RELEASE-REVIEW.md` records that core perf + NivaraIncident (10M + 1M) README tables were already updated, but inference/fine-tuning/embeddinggemma2 README tables were intentionally not regenerated; #1981 remains open.

Evidence (real, committed): `release/v1.5.8/status.txt` = `PASS_COMPOSED`; `release/v1.5.8/benchmark-manifest.json` (target 1.5.8, baseline 1.5.7, fresh=8 carried=2 waived_missing=0).
- FRESH legs: core, incident, incident-1m-nivara, incident-1m-polars, inference-cpu, pytorch-refs, finetuning, embeddinggemma2.
- CARRIED legs (from v1.5.7, waiver in RELEASE-REVIEW): inference-silk, inference-blas (laya rc=1 + runner failure-path deleted partial captures; no rerun; no fabricated numbers; no cross-session/cross-machine ratios).

Constraints (RELEASING.md Step 5 / issue): record only real measured numbers; no fabricated numbers and no cross-session/cross-machine ratios. Carried values keep provenance and must not compute ratios. Silk rows need device/driver recorded when rerun; BLAS rows need `--threads`/`--blas-threads` recorded. Qwen comparable pair is plain-prompt only.

## Grounding / evidence notes (G1)

- Code-memory MCP used to navigate: `semantic_search` ("release benchmark README tables refresh ..."), `sql_query` over `SymbolRecord`/`ChunkRecord` to locate `release/compose-benchmarks.py` symbols (7 functions) and doc chunks containing "Release benchmark"/hidden markers; confirmed target docs.
- Microsoft-learn MCP not applicable (no .NET API behavior change; docs/provenance-only refresh). Grounded instead in repo source-of-truth: `RELEASING.md`, `release/README.md`, `release/TASK-TEMPLATE-BENCHMARKS.md`, `release/v1.5.8/benchmark-manifest.json`, `release/v1.5.8/run-summary.txt`, artefact files, and `release/v1.5.8/RELEASE-REVIEW.md`.
- Important evidence limit: v1.5.8 inference-cpu artefact contains MobileNetV2/ResNet-18/MiniLM/DistilBERT only (distilbert_sst skipped; no modernbert/laya/smollm/qwen CPU rows). v1.5.8 inference-silk/blas artefacts are carried copies from v1.5.7 and contain MiniLM/DistilBERT only (distilbert_sst skipped). pytorch-refs FRESH contains minilm/distilbert/modernbert/smollm-f32/smollm-bf16. finetuning FRESH contains PyTorch + Nivara + Nivara Silk DistilBERT SST-2 fine-tune numbers. embeddinggemma2 FRESH contains CPU/Silk/PyTorch numbers.
- Therefore rows not present in v1.5.8/carry-baseline artefacts must remain explicitly marked as carried/not rerun with provenance (no new numbers/ratios). This is a constraint, not a guess.

## Blast radius

Docs-only. No runtime code, no public API, no packages.

Files to change:
- `samples/NivaraInference/README.md` — refresh hidden-marker inference tables/provenance text to v1.5.8 evidence (update values present in v1.5.8; mark missing rows as carried with provenance; no cross-session ratios).
- `docs/DISTELBERT.md` — "Release benchmark (last reading)" block refreshed to v1.5.8 evidence.
- `docs/MODERNBERT.md` — same.
- `docs/LAYA.md` — same (no v1.5.8 CPU/silk/blas laya measurement; carry forward with explicit provenance).
- `docs/VISION.md` — same (MobileNetV2/ResNet-18 CPU fresh in v1.5.8).
- `docs/SMOLLM.md` — same (pytorch smollm refs fresh; no v1.5.8 smollm nivara inference capture; carry forward with provenance).
- `docs/QWEN.md` — same (no v1.5.8 qwen capture; carry forward with provenance).
- `docs/EMBEDDINGS.md` — add/refresh embeddinggemma2 benchmark reading from v1.5.8 fresh artefact (only real numbers).
- `samples/NivaraFineTuning/README.md` — only if a versioned reading/table is warranted; otherwise leave unchanged (currently no numeric benchmark table). 
- `docs/TODO.md` — deleted before PR/push per skill after reviews clear.

No `src/`/`tests/` code changes expected; no DocsCoveragePins change expected unless a cited doc line anchor count changes (citations use symbol anchors, not line numbers) or doc file count changes (none added/removed).

## Proposed changes

1. Refresh `samples/NivaraInference/README.md`:
   - Update "Captured settings..." / BLAS section text to reference v1.5.8 manifest evidence where applicable.
   - Update hidden `inference-perf-blas` table: MiniLM/DistilBERT use values from v1.5.8 carried blas artefact (carried from v1.5.7 baseline, manifest); DistilBERT SST-2/ModernBERT/Laya rows not present in v1.5.8 artefact -> mark carried/not rerun in v1.5.8 with explicit provenance, no ratios.
   - Update hidden `inference-perf-main` table: MobileNetV2/ResNet-18/MiniLM/DistilBERT CPU rows refreshed from v1.5.8 fresh inference-cpu artefact; MiniLM/DistilBERT PyTorch rows refreshed from v1.5.8 fresh pytorch refs; rows without v1.5.8 measurements (DistilBERT SST-2 CPU/PyTorch/Silk/BLAS, SmolLM, ModernBERT, Laya, Qwen) marked carried from prior captured baseline with explicit provenance/no cross-session ratio. Silk/BLAS carried rows labeled carried from v1.5.7 baseline per v1.5.8 manifest.
   - Refresh recording/provenance paragraph to v1.5.8 (`release/v1.5.8/benchmark-manifest.json`, run-summary PASS_COMPOSED), list fresh vs carried legs, machine/driver from artefacts.

2. Refresh per-model docs (`docs/DISTELBERT.md`, `docs/VISION.md`, `docs/MODERNBERT.md`, `docs/LAYA.md`, `docs/SMOLLM.md`, `docs/QWEN.md`) with "Release benchmark (last reading)" blocks using v1.5.8 artefacts where numbers exist; otherwise carry forward with explicit "not rerun in v1.5.8 / carried" provenance and no ratios.

3. Refresh/add `docs/EMBEDDINGS.md` EmbeddingGemma2 benchmark reading from fresh `release/v1.5.8/nivarainference-embeddinggemma2.txt` (CPU 1003.2 ms/sentence, Silk 342.9 ms/sentence, PyTorch 523.7 ms/sentence, same 4 sentences / 3 iters; Silk device Intel(R) Graphics; driver not recorded in artefact - state as not recorded).

4. `samples/NivaraFineTuning/README.md`: keep as-is unless a numeric table exists; no fabricated table.

5. After review passes, `git rm docs/TODO.md`.

## Verification

- `git diff --check`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (ask before running long commands? format is quick; follow AGENTS)
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (ask before running) - covers snippet gate + docs coverage/ADR/citation gates.
- Manual sanity: confirm every number added/changed appears in a v1.5.8 artefact (or is explicitly labeled carried with baseline named); no cross-session ratios computed.

## Planned commits

1. `docs: plan #1981 benchmark README refresh in TODO.md`
2. `docs: refresh inference README tables from v1.5.8 artefacts` (or split by file group if clearer)
3. `docs: refresh model benchmark readings from v1.5.8 artefacts`
4. `docs: remove TODO.md — plan executed` (only after G2 review passes)

## Carry-forward / decision notes

- No new GitHub issue created during planning. If implementation finds a mismatch requiring a decision (e.g. whether to add a new fine-tuning benchmark table schema), create issue and pause/ask.
- Silk/BLAS carried from v1.5.7 baseline in v1.5.8 manifest: values in carried artefacts are real v1.5.7 measurements; provenance must say carried (baseline v1.5.7, v1.5.8 manifest PASS_COMPOSED).
