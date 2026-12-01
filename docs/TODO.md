# TODO — #1563 Silk CLI/sample CPU vs Silk coverage inventory

## Problem

Issue [#1563](https://github.com/khurram-uworx/Nivara/issues/1563) (milestone 1.5.5, `documentation`, `high`) asks for a concrete CPU vs Silk coverage inventory for shipped/maintained sample and CLI surfaces, so “everything in parity” claims can be tied to enumerated surfaces. #1556 delivered `docs/SILK-PARITY.md` as the parity contract, but it contains model/workflow-level seeded rows (mostly TBD), not the sample/CLI surface inventory #1563 requires.

Dependency #1556 is closed. Coordination: `docs/plan/SILK-CPU-PARITY.md` (SILK-PARITY-02).

## Proposed changes

### 1) Add CLI/sample inventory to `docs/SILK-PARITY.md`

Add a new section `## CLI/sample coverage inventory (#1563)` (or similarly named) in `docs/SILK-PARITY.md`, placed after Training parity / before "How to use this matrix" or as a clearly linked section. Keep the #1556 contract intact ("Not listed => not a release claim", status labels, parity axes).

Inventory columns (per issue): surface/mode, CPU path, Silk (`--silk`) path, key flags/precisions noted, parity tests referenced / evidence pointer, status, gaps/follow-up.

**Status vocabulary decision (G1 escalation):** #1563 asks for `supported/documented, missing, experimental`; `docs/SILK-PARITY.md` already defines `Supported (release claim) / Supported (best-effort / documented limits) / Not supported (by design) / TBD`. Plan proposes using the existing matrix labels for consistency with #1556 contract, and adding a parenthetical mapping note in the inventory section (`supported/documented` maps to supported/best-effort depending on evidence; `missing` maps to TBD/gap or Not supported by design with rationale; `experimental` maps to Supported (best-effort / documented limits) with explicit limits). **Need human confirmation before implementation if this mapping is not acceptable.**

### 2) Inventory rows (minimum scope from issue)

#### `samples/NivaraInference` (CLI)
Source: `samples/NivaraInference/Program.cs` `SupportedModes`/`SilkModes`/`ConsumesNarrow`; `samples/NivaraInference/README.md`.

| Surface | CPU | Silk | Key flags/precisions | Evidence | Status | Gap/follow-up |
|---|---|---|---|---|---|---|
| minilm (default/benchmark/similarity) | yes | yes | `--silk`, `--precision f32/bf16/fp16/native` (per README; fp16 native device path on Silk) | README, Program.cs SupportedModes/SilkModes | TBD pending evidence review | enumerate parity tests |
| distilbert (default/benchmark) | yes | yes | `--silk`, precisions per README | README, Program.cs | TBD | tests |
| distilbert_sst (default/benchmark/predict) | yes | yes | `--silk`, precisions | README, Program.cs | TBD | tests |
| modernbert (default/benchmark/train-head) | yes | yes | `--silk`, `--seq/--warmup/--iters`, precisions; compare/compare_diag CPU-side diagnostic? | README, docs/MODERNBERT.md | TBD | clarify compare/diag scope |
| laya (default/benchmark/train) | yes | yes | `--silk`, `--precision native` default, F16/BF16/F32 paths | README, docs/DECISION-MODELS.md | TBD | tests |
| smollm (default/benchmark/ab/generate/profile) | yes | yes (no ab in SilkModes) | `--silk`, `--precision`, INT8 env `NIVARA_SILK_INT8_DECODE`, flash-decode flags | README, docs/SMOLLM.md, Program.cs | TBD | `ab` missing on Silk - gap or by design |
| qwen (default/tools/benchmark/profile/distill) | yes | yes (tools/benchmark/distill/profile; default/tools path supported?) | `--silk`, `--plain`, flash-decode, INT8 env, native precision rules, distill constraints | README, docs/QWEN.md, Program.cs | TBD | confirm default/tools parity on Silk |
| mobilenet_v2 (default/benchmark) | yes | yes | `--silk`; narrow on Silk only per ConsumesNarrow; vision image path support | README, docs/VISION.md | TBD | tests |
| resnet18 (default/benchmark) | yes | yes | same as mobilenet_v2 | README, docs/VISION.md | TBD | tests |
| typesafe (default/benchmark/verify) | yes | no (not in SilkModes) | HTTP client demo; no weights-backed model | Program.cs, README | Not supported (by design) or missing - confirm | document exception |

*Note: Program.cs contains compare/compare_diag methods and extra modes; inventory must be grounded in actual dispatch, not only SupportedModes table.*

#### `samples/NivaraFineTuning` (CLI)
Source: `samples/NivaraFineTuning/Program.cs` (modes `train/eval/predict/ft-lora/ft-eval`, `--silk`, `Run*Silk` methods), `samples/NivaraFineTuning/README.md`, `docs/LORA.md`.

Rows: train, eval, predict, ft-lora, ft-eval - CPU vs Silk, adapter load/merge/export notes, precision/targets, evidence pointers. Gaps filed/marked per acceptance criteria.

#### `samples/NivaraChat` (CLI)
Source: `samples/NivaraChat/README.md`, code-memory symbols (`SilkTinyShakespeareSession`, `SilkSmolLMChatClient`, `SilkQwenChatClient`, `SilkTextClassifier`, `LayaDecisionEngine(..., useSilk)`, `SilkRetrievalTrainer`, training `--silk`).

Rows: `--rag/--rag-agent/--rag-multiview/--rag-learn` with `--silk`; `--smollm --silk`; `--qwen --silk`; `--tinyshakespeare --silk`; Laya/Nivara engine options (high level); training modes with `--silk` as applicable; non-Silk modes explicitly out of scope for Silk claim or marked N/A.

#### TinyShakespeare / GPT sample entrypoints
- `samples/NivaraChat --tinyshakespeare` (CPU) / `--tinyshakespeare --silk` (SilkTinyShakespeareSession) - evidence README/code.
- `samples/NivaraGpt` - no Silk CLI/source support found (only bin/obj artifact strings). Mark missing/not supported with rationale.
- `samples/MicroGpt` - same as NivaraGpt; no Silk. Mark explicitly.
- Library/API: `SilkTinyShakespeareGpuRunner/Session/Trainer`, `TinyShakespeareConfig` already in SILK-PARITY.md model rows - cross-reference.

#### Other samples advertising Silk support
- `samples/NivaraClassifier` - `--silk`, `--auto-silk`, linear/conv training+predict, benchmark; documented in README. Status best-effort/documented limits per heuristics.
- `samples/NivaraIncident` - `--silk` for grouped aggregation/analyze/benchmark; F32, fails loudly if no OpenCL device. README evidence.
- `samples/Nivara.Samples` helpers (MiniLMEmbedder SilkEmbeddingGenerator, Incident SilkProfitability) - supporting library code, not CLI sample; note as out-of-scope/supporting unless promoted.

### 3) Gaps/follow-up issues

For every gap, either link existing follow-up issue (#1566/#1567/#1568/#1569/#1570/#1571 as appropriate) or create a new issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record in the log. Do not leave gaps untracked.

### 4) `docs/plan/SILK-CPU-PARITY.md`

Update only if issue links/status need changing (optional per issue; recommended). At minimum ensure #1563 row still accurate.

### 5) DocsCoveragePins review

After edits, review `DocsCoveragePins` / doc gates. This change edits existing docs only (no new doc file expected unless we choose subdoc; prefer section in existing SILK-PARITY.md). Citation count may change only if we add `File.cs::Symbol` citations. Run Docs tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.

## Verification steps

1. `git status` clean before commit; selective staging.
2. `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (after edits).
3. Ask before running tests. Then run targeted docs gate: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (captures output to file/TRX if >2 min; ~25s expected).
4. If any fenced C# added, confirm ADR-005 compliance and snippet gate passes.
5. Review diff against acceptance criteria and G2 reviews before deleting TODO.

## Planned commits

1. `docs: plan Silk CLI/sample coverage inventory in TODO.md (#1563)` — this file.
2. `docs: add CLI/sample CPU vs Silk coverage inventory (#1563)` — `docs/SILK-PARITY.md` (+ any minimal sample README clarifications only if required; avoid).
3. `docs: record #1563 follow-up gaps/issues` (only if new issues created / plan doc links updated) — may be folded into commit 2 if small.
4. `docs: remove TODO.md — plan executed (#1563)` — after G2 clears.

## Blast radius

- **Docs only:** `docs/SILK-PARITY.md` (primary), possibly `docs/plan/SILK-CPU-PARITY.md` (optional link/status touch), no code changes expected.
- **Tests/gates:** `tests/Nivara.Tests/Docs/*` including `DocsCoveragePins.cs`, `DocsCoverageTests`, snippet gate, ADR index checks. No new doc file planned => ExpectedDocumentCount unchanged. No new `File.cs::Symbol` citations planned => citation pins unchanged. If we add citations, pins must be updated with arithmetic per AGENTS.md.
- **No public API / runtime behavior changes.** No product features.
- **Risk:** inaccurate inventory claims. Mitigate by grounding every row in source/README/test evidence and marking unknowns TBD/gap with follow-up.

## GitHub issues log

- [ ] #1563 — Silk: inventory CLI/sample CPU vs Silk coverage and record gaps (this plan)
- [ ] Any gaps discovered during inventory: create issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record number here.

## G1 grounding checklist (to complete after plan commit)

- [ ] Read #1556 body/acceptance for matrix contract.
- [ ] Read `docs/SILK-PARITY.md` status labels and confirm mapping for #1563 status vocabulary.
- [ ] Use microsoft-learn MCP only if needed for doc claims; this is mostly repo-inventory work.
- [ ] Use code-memory MCP to confirm sample mode/flag symbols and Silk entrypoints.
- [ ] Confirm no decision/red flag remains unresolved; escalate to human before implementation.

*Reminder: as each task executes, if you find deferred work or a concern outside the current plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log — don't wait until plan end.*
