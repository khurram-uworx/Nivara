# Plan: Silk inference release-evidence gaps (#1608)

## Problem

Issue [#1608](https://github.com/khurram-uworx/Nivara/issues/1608) tracks residual release-evidence gaps for the three Silk inference rows already assessed in #1588/#1595/#1597/#1598:

- `docs/SILK-PARITY.md:38` — BERT-family encoder (MiniLM / DistilBERT / DistilBERT+SST-2)
- `docs/SILK-PARITY.md:39` — ModernBERT
- `docs/SILK-PARITY.md:40` — Laya (decision head)

All three rows are `Supported (best-effort / documented limits)`. They have substantial automated evidence (GPU-gated local-checkpoint parity tests, synthetic narrow tests, smoke/guardrail tests), but they lack consolidated release-claim evidence bundles. #1608 requires making residual gaps/blocker lists explicit, ensuring CLI mode coverage is either automated or explicitly documented as human-run evidence with metadata, making BF16/FP16/native real-checkpoint claim boundaries explicit per row, staging artifacts under `release/vCurrent/<area>/`, and updating `docs/SILK-PARITY.md` and `docs/SILK-PARITY-EVIDENCE.md` in the same PR. No row may be upgraded to `Supported (release claim)` without complete evidence.

## Grounding / G1 notes

- **Microsoft Learn MCP**: not directly applicable to this docs/evidence/process change (no new .NET/Tensor/Vector API usage). Grounding is based on existing repo contracts: `docs/SILK-PARITY-EVIDENCE.md` canonical release-claim evidence bundle template, `RELEASING.md`/`release/README.md` staging rules, `AGENTS.md` docs/release/pin rules.
- **Codebase navigation (code-memory MCP)**: confirmed key symbols/tests exist — `SilkBertRealCheckpointParityTests`, `SilkModernBertRealCheckpointParityTests`, `SilkLayaNarrowParityTests`, `SilkLayaNativeParityTests`, `LayaDecisionEngineSilkSmokeTests`; NivaraInference `SupportedModes`/`SilkModes` include `minilm/distilbert/distilbert_sst/modernbert/laya` (`samples/NivaraInference/Program.cs:68-93`).
- **Existing staging artifacts**: `release/vCurrent/bert-inference/README.md` and `release/vCurrent/modernbert-inference/README.md` exist with captured local runs (staging only, not release claims). `release/vCurrent/laya-inference/` does not exist; evidence map already defines the Laya checklist/layout at `docs/SILK-PARITY-EVIDENCE.md:68-100`.
- **DocsCoveragePins**: `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` pins document/citation counts for top-level `docs/*.md` and citations; adding files under `release/` is outside those pins and `release/` is excluded from widened doc-reference/citation scan per AGENTS. No pin change expected; verify before PR.

## Blast radius

| Area | Files | Risk |
|---|---|---|
| Parity matrix | `docs/SILK-PARITY.md` | Medium - published contract; rows 38-40 gaps/follow-up must become #1608-explicit without upgrading status to release claim |
| Evidence map | `docs/SILK-PARITY-EVIDENCE.md` | Medium - canonical evidence contract; rows 105-107, 143-147, 214-216, and possibly Laya checklist must explicitly record #1608 blocker boundaries |
| Release staging | `release/vCurrent/bert-inference/README.md`, `release/vCurrent/modernbert-inference/README.md`, new `release/vCurrent/laya-inference/README.md` | Low/Medium - staging only, mutable; must not fabricate captured evidence; must follow canonical template and redaction/provenance rules |
| Tests/code | None planned | None - no product/test behavior changes planned; any automated CLI smoke would be a separate decision (see Red flags) |
| Docs gates/pins | `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` (verify only) | Low - expected no change |

## Proposed changes

### 1. Add Laya staging evidence README (blocker-list / bundle template)

Create `release/vCurrent/laya-inference/README.md` following the canonical template in `docs/SILK-PARITY-EVIDENCE.md` and the Laya checklist (lines 68-100). Include:

- Status: staging only, not a release claim; no upgrade without complete bundle.
- Issue: #1608 (and reference #1597/#1588 context).
- Explicit blocker list for release claim: no consolidated device/driver release-evidence bundle; checkpointed tests local-only/ignored in CI; no automated NivaraInference CLI end-to-end mode-gated parity smoke; BF16/FP16/native real-checkpoint claim boundaries not fully evidence-bundled beyond existing synthetic/checkpointed tests; trainer tests training-adjacent.
- Required metadata fields (canonical template) with `TBD`/`not captured in this staging pass` where not actually captured.
- Human-run checklist commands with required metadata capture notes (narrow/native/smoke NUnit filters; NivaraInference laya default/benchmark/train; diagnostic compare/compare_diag boundary).
- BF16/FP16/native claim boundary: synthetic BF16/FP16/activation-BF16 session parity exists (`SilkLayaNarrowParityTests`); checkpointed native Half-storage CPU↔Silk parity exists (`SilkLayaNativeParityTests`); no consolidated real-checkpoint BF16/FP16/native release-evidence bundle captured. Any release claim must name exact storage/compute dtype, checkpoint format, device/driver.
- Checkpoint provenance/redaction note: `samples/data/laya/*` local-only, gitignored; no credentials/private prompts/artifacts committed.

If local OpenCL + checkpoints are available and the human approves running GPU tests, capture an actual local run and record TRX/log artifacts under `release/vCurrent/laya-inference/`; otherwise keep the README as an explicit blocker-list staging template with no fabricated results.

### 2. Refresh BERT-family and ModernBERT staging READMEs

Update `release/vCurrent/bert-inference/README.md` and `release/vCurrent/modernbert-inference/README.md`:

- Add #1608 to issue references (keep prior issue refs).
- Make blocker list explicit in a dedicated section/table: no consolidated device/driver release-evidence bundle suitable for release claim; local-checkpoint tests ignored in CI; no automated NivaraInference CLI end-to-end mode-gated parity smoke; BF16/FP16/native real-checkpoint CPU↔Silk parity not evidence-bundled.
- Make BF16/FP16/native claim boundaries explicit per row.
- Keep existing captured local run data truthful; mark stale metadata fields (commit/branch/date) as historical capture and note that promotion requires refreshed capture on release candidate commit.
- Keep human-run CLI commands and required metadata capture instructions.

### 3. Update SILK-PARITY.md rows 38-40

For BERT-family, ModernBERT, Laya:

- Keep status `Supported (best-effort / documented limits)` (no release-claim upgrade).
- Update gaps/follow-up to reference #1608 and list residual blockers explicitly: consolidated device/driver release-evidence bundle missing; local-checkpoint GPU-gated tests ignored when OpenCL/checkpoints absent; no automated NivaraInference CLI end-to-end mode-gated parity smoke (human-run checklist documented with metadata); BF16/FP16/native real-checkpoint claim boundaries explicit/not evidence-bundled.
- Keep existing evidence citations; add `release/vCurrent/<area>/README.md` staging artifact pointer where appropriate.

### 4. Update SILK-PARITY-EVIDENCE.md

- **Rows 105-107 (inference matrix):** add #1608 residual-blocker wording, explicit BF16/FP16/native claim boundary per row, explicit "CLI coverage: human-run checklist with metadata, no automated mode-gated smoke" (unless automated smoke is added - see red flag), and staging artifact references (`release/vCurrent/bert-inference/`, `modernbert-inference/`, `laya-inference/`).
- **Rows 143-147 (CLI/sample inventory for NivaraInference):** ensure minilm/distilbert/distilbert_sst/modernbert/laya mode entries explicitly state human-run evidence requires canonical metadata and is not a release-claim bundle; add #1608 follow-up.
- **Rows 214-216 (gap summary):** update residual-gap text to include #1608 as the tracking issue; keep prior issue refs.
- **Laya checklist (68-100):** add reference to `release/vCurrent/laya-inference/README.md` staging artifact and #1608.
- **References (bottom):** add #1608.

### 5. Verify docs/pins/gates

- Confirm no DocsCoveragePins change needed (no new top-level `docs/*.md`, no citation count change expected unless we add/remove citations; `release/` excluded from widened scan).
- Run `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` as needed.
- Run docs ReleaseReadiness gate: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`. Ask before running.

## Red flags / decisions needing human clearance (G1)

1. **Evidence capture vs blocker list:** AC allows "explicit release-claim blocker list or a complete captured evidence bundle". I can create truthful blocker-list staging READMEs and doc updates without fabricating evidence. Capturing real GPU parity runs requires OpenCL + local checkpoints + human approval to run tests; artifacts/logs/TRX would need to be produced and recorded. How far should I go in this PR: (A) docs/blocker-list/staging-template updates only, (B) also capture local GPU test runs if environment is available, after asking before each long-running test command, (C) add automated CLI mode-gated smoke tests where feasible?
2. **Automated CLI end-to-end mode-gated parity smoke:** AC says "either automated or explicitly documented as human-run evidence with metadata". There is no existing NUnit pattern for launching NivaraInference CLI as a subprocess parity smoke in GPU-gated tests; it would be hardware/checkpoint dependent and potentially long-running. Default proposal: explicitly document human-run CLI evidence with canonical metadata in evidence map + staging READMEs, and record automated CLI smoke as a residual gap/follow-up if not feasible. If you want automation, I need direction on scope/category (Gpu? Explicit? smoke-only exit code?).
3. **Staging README historical captures:** existing bert/modernbert staging READMEs contain captured runs from #1595/#1598 on older commits/branches. I plan to preserve them as historical captures and add #1608 blocker-list/refresh notes, not rewrite them as if captured on this branch. Confirm this is acceptable.

## Verification

- [ ] `git diff --check` clean.
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` passes (after formatting if needed).
- [ ] Ask before running tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (doc gates, ReleaseReadiness namespace - may be long; capture output).
- [ ] If human approves GPU capture: run targeted GPU filters for relevant parity tests and capture TRX/logs under `release/vCurrent/<area>/`.
- [ ] Confirm `docs/SILK-PARITY.md` and `docs/SILK-PARITY-EVIDENCE.md` both updated.
- [ ] Confirm no row upgraded to `Supported (release claim)`.
- [ ] Confirm BF16/FP16/native boundaries explicit per row.
- [ ] Confirm CLI mode coverage is automated or explicitly documented as human-run evidence with metadata.
- [ ] Review DocsCoveragePins before PR; revise only if required.

## Planned commits

1. `docs: align Silk inference parity rows to best-effort status` (already committed - carried-in local change).
2. `docs: plan #1608 Silk inference release-evidence gaps`
3. `docs: add Laya inference staging evidence blocker list (#1608)` (new `release/vCurrent/laya-inference/README.md`; refresh bert/modernbert staging READMEs as needed)
4. `docs: record #1608 residual release-evidence gaps in Silk parity docs` (SILK-PARITY.md + SILK-PARITY-EVIDENCE.md updates, references, boundaries)
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

Additional fix commits only if verification/review finds gaps.

## GitHub issues log

- [ ] #1608 — Silk inference release-evidence gaps: BERT-family, ModernBERT, Laya (post-1595/1597/1598) (this plan)
- [ ] (add any newly discovered deferred work immediately during execution)

## Reminder

As each task executes, if you find deferred work or a concern outside this plan, create a tracked issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number in the GitHub issues log above. Do not rely on memory or wait until the plan finishes.
