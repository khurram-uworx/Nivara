# TODO — Issue #1566: Silk Qwen/SmolLM LoRA release certification criteria and doc/test gaps

> Iterative-work plan file. Created on branch `khurram/1566`.  
> Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log — do not rely on memory or wait until plan end.

## Problem

Issue [#1566](https://github.com/khurram-uworx/Nivara/issues/1566) (open, milestone 1.5.5, labels `documentation,medium`) asks for release certification criteria for Qwen/SmolLM LoRA workflows on Silk (training and inference/adapter consumption) and closure of documentation/test gaps so claims in `docs/LORA.md` and the SILK parity matrix are precise and honest.

Blockers named by the issue are resolved: #1556 is CLOSED (parity matrix published) and #1548 is CLOSED (GemmBiasRope follow-up). Coordination with #1548 remains relevant only as claim context where fused paths affect Qwen/SmolLM Silk behavior.

### Acceptance criteria (issue)

1. `docs/LORA.md` contains an explicit **release certification / claim boundary** section (or equivalent) aligned with the parity matrix.
2. Parity matrix rows for Qwen/SmolLM LoRA (train/eval/inference adapter load) have clear status and evidence pointers.
3. Any remaining gaps are tracked as linked issues/tasks with priority.

### Constraints (issue / AGENTS)

- Do not overclaim: if evidence is not met, state “implemented / best-effort” rather than “release-certified”.
- Follow `AGENTS.md` (GPU test categories, no unprompted full-suite runs).
- Docs-only unless implementation fixes are required; prefer separate issues for code changes.
- `docs/` changes: run doc-related gates as appropriate; do not silently change DocsCoveragePins expectations without following the documented process.
- C# fenced blocks in gated docs must follow ADR-005 (none planned).

## Grounding / current evidence (pre-plan checkout)

- `docs/LORA.md` already states honesty boundaries (`:21-22`, `:158-175`) and has a parity/evidence table (`:137-156`), but lacks an explicit “Release certification / claim boundary” section aligned with `docs/SILK-PARITY.md` status labels.
- `docs/SILK-PARITY.md` exists; LoRA rows are incomplete/stale for AC#2:
  - Inference row “Causal LM LoRA adapter decode/inference...” is `TBD` with `#1566,#1567` gaps (`:46`).
  - Training row “Causal LM LoRA (Llama-family workflows, e.g. Qwen/SmolLM)” is `TBD` with `#1566-primary,#1568,#1569` (`:56`).
  - CLI rows `ft-lora`/`ft-eval` are best-effort and point at `#1566,#1569` (`:94-95`).
  - NivaraChat Qwen row says “Adapter consumption on Silk is not supported (explicit error per README) — #1566” (`:113`), which conflicts with current code/docs behavior.
- Code behavior (verified by grep/read):
  - `samples/NivaraFineTuning/Program.cs` routes `ft-lora --silk` to `RunFtLoraSilk` (`:946,1105`) and `ft-eval --silk` to `RunFtEvalSilk` (`:1465,1547`); Silk paths fail clearly when OpenCL unavailable / no CPU fallback (`docs/LORA.md:61-62,73-80`, code paths to confirm during implementation).
  - `samples/NivaraChat/Qwen/QwenMode.cs:399-425` rejects `--merge-adapter` on Silk with `NotSupportedException` “...no silent fallback...”; supports `--adapter` via `session.LoadAdapterBundle`.
  - `samples/NivaraChat/SmolLM/SmollmMode.cs:259-279` same behavior for SmolLM.
  - `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` / `SilkSmolLMGpuRunner.cs` implement `LoadLoraAdapter` using `SilkLoraAdapterLoader` and LoRA decode ops; `SilkLoraAdapterLoader.cs` validates `nivara-lora-sft-adapters-v1` bundle slots.
  - NivaraInference has no `--adapter`/`--merge-adapter` CLI flags (grep check); issue text “NivaraChat/inference” should be documented precisely as NivaraChat Qwen/SmolLM inference paths (and not overclaim NivaraInference flags).
- Tests/evidence already present (code-memory SQL): `tests/Nivara.Tests/Gpu/SilkLlamaLoRATrainerParityTests.cs`, `SilkLoraDecodeFusionParityTests.cs`, `SilkGemmGemvLoraTests.cs`, `tests/Nivara.Tests/Silk/SilkLoraAdapterLoaderTests.cs`, `tests/Nivara.Tests/NivaraChat/LoraAdapterLoaderTests.cs`. Real-checkpoint smoke scaffolded as `[Explicit, Category("Gpu")]` per docs.

## Blast radius

| File | Planned change | Risk | Dependents / checks |
|---|---|---|---|
| `docs/LORA.md` | Add explicit release certification / claim boundary section; tighten existing status/behavior wording; align with parity matrix labels and evidence. | Doc accuracy/overclaim risk; no runtime impact. | Doc gates, snippet gate (no new C# blocks expected), DocsCoveragePins only if citations added/removed. |
| `docs/SILK-PARITY.md` | Update LoRA inference/training rows and NivaraChat Qwen/SmolLM/CLI rows for clear status/evidence pointers; remove stale #1566 “not supported” claim where code supports adapter load. | Doc consistency risk; matrix is source of truth. | Cross-links from SILK/ACCELERATION already exist; no pin changes expected unless citation counts change. |
| `docs/QWEN.md` | Clarify Silk `--adapter` / `--merge-adapter` behavior if stale/inconsistent. | Small doc consistency fix. | Snippet gate unaffected (no C# blocks touched). |
| `docs/SMOLLM.md` | Clarify Silk `--adapter` / `--merge-adapter` behavior if stale/inconsistent. | Small doc consistency fix. | Same. |
| `samples/NivaraChat/README.md` | Ensure adapter/merge-adapter/Silk behavior matches code and LORA release boundary. | Sample doc accuracy. | Same. |
| `samples/NivaraFineTuning/README.md`, `LORA-TUNING.md` | Align release/certification/boundary language and Silk no-fallback/adapter semantics as needed. | Sample doc accuracy. | Same. |
| `docs/plan/SILK-CPU-PARITY.md` | Update #1566 note/state only if needed for coordination accuracy. | Plan doc; excluded from top-level doc pin. | No DocsCoveragePins impact. |
| `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` | Only if citation/file counts change due edits (not expected for this doc-only issue). | Test pin churn. | Must follow pin arithmetic comments if touched. |

No `src/` or `samples/*.cs` code changes planned. If code behavior contradicts docs in a way requiring code fix, create/follow a separate issue rather than bundling risky code changes into this docs/certification issue (unless trivial and clearly required by acceptance).

## Proposed changes

### 1) `docs/LORA.md` — explicit release certification / claim boundary (AC#1)

Add a dedicated section, e.g. `## Release certification / claim boundary`, placed near Status/Parity & guardrails (exact placement chosen for readability) containing:

- **Claim labels used** (aligned with `docs/SILK-PARITY.md`): Supported (release claim) / Supported (best-effort / documented limits) / Not supported (by design) / TBD. State that “release-certified parity” requires evidence-backed criteria below; otherwise use best-effort/implemented language.
- **Certification criteria for Qwen/SmolLM Silk LoRA workflows** (train, eval, inference adapter consumption):
  - Required automated evidence: GPU-gated parity/smoke tests and categories (name the specific test classes/files currently present; distinguish `[Category("Gpu")]` / `[Explicit]` real-checkpoint smoke as device-specific smoke, not portable release certification).
  - Tolerances/rules: reference existing parity matrix tolerances (A-E) and state scope.
  - Supported checkpoints/configs: Qwen2.5-0.5B-Instruct, SmolLM-135M-Instruct (and template names) as applicable; state any config limits.
  - Hardware/driver assumptions: OpenCL-capable device, driver/runtime behavior; evidence is device/config specific.
  - What is device-specific smoke vs certified: synthetic GPU-gated parity vs real-checkpoint explicit smoke; real-checkpoint full TrainStep/grad parity limitations as already documented.
- **Behavior boundary / no silent fallback:** `ft-lora --silk`, `ft-eval --silk` run on Silk or fail clearly; `NivaraChat` Qwen/SmolLM `--adapter` supported on Silk for bundle consumption; `--merge-adapter` with `--silk` not supported and errors clearly (no silent CPU fallback). CPU path supports `--adapter` and `--merge-adapter`.
- **Bundle/interop:** `nivara-lora-sft-adapters-v1` is the shared SFT bundle; CPU↔Silk interop expectations and validation (rank/alpha/count/shapes) stated consistently; distinguish from `nivara-lora-adapter-v1`.
- **Current claim status:** honest summary — implemented/best-effort for stated workflows; not blanket release-certified real-checkpoint parity beyond recorded evidence. Identify remaining gaps and link issues.

Also update Status/Runbook/Guardrails text for consistency (remove ambiguity, keep existing evidence).

### 2) `docs/SILK-PARITY.md` — clear LoRA rows/evidence (AC#2)

- Update inference row `Causal LM LoRA adapter decode/inference (where supported)` (`:46`) with concrete CPU/Silk paths, data/format notes, API/feature/numeric/release evidence, and status. Expected status: **Supported (best-effort / documented limits)** for adapter bundle consumption where implemented (Qwen/SmolLM Silk sessions/runners + NivaraChat `--adapter` on Silk; ft-eval --silk), with explicit exceptions (`--merge-adapter --silk` unsupported; real-checkpoint release certification not claimed). Evidence pointers: `docs/LORA.md` release-certification section, `SilkLoraAdapterLoader.cs`, `SilkQwenGpuRunner.cs`, `SilkSmolLMGpuRunner.cs`, Qwen/SmolLM chat modes, loader/decode/parity tests.
- Update training row `Causal LM LoRA (Llama-family workflows, e.g. Qwen/SmolLM)` (`:56`) with clear parity definition, evidence, status **Supported (best-effort / documented limits)**, and gaps/follow-ups. Evidence pointers: `SilkLlamaLoRATrainer*`, `LoraSftAdapterBundle`, FineTuning ft-lora/ft-eval Silk paths, `SilkLlamaLoRATrainerParityTests`, `SilkLoraDecodeFusionParityTests`, `SilkGemmGemvLoraTests`.
- Update CLI rows `ft-lora` and `ft-eval` (`:94-95`) to reference the new LORA certification boundary and ensure evidence pointers are specific.
- Fix NivaraChat Qwen row (`:113`) stale claim: Silk `--adapter` supported for Qwen/SmolLM bundle consumption; `--merge-adapter --silk` errors clearly. Keep status best-effort/documented limits; point gap to #1566/#1569 as appropriate.
- Check NivaraChat SmolLM row (`:111`) for adapter note consistency.
- Ensure “not listed => not a release claim” remains intact.

### 3) Supporting docs consistency (AC#1/AC#2)

- `docs/QWEN.md`, `docs/SMOLLM.md`: align NivaraChat adapter/merge-adapter behavior with code and new boundary (Silk supports `--adapter`; `--merge-adapter --silk` errors clearly; no silent fallback; not release-certified beyond recorded evidence where applicable).
- `samples/NivaraChat/README.md`: same, keep wording precise.
- `samples/NivaraFineTuning/README.md`, `samples/NivaraFineTuning/LORA-TUNING.md`: align with certification boundary and report/bundle semantics.
- `docs/plan/SILK-CPU-PARITY.md`: update #1566 row/state note only if needed (optional, coordination).

### 4) Gaps / follow-up issues (AC#3)

Identify missing automated parity tests or evidence artifacts required for release-certified claims. If gaps exist (expected: real-checkpoint non-smoke parity/CI device coverage/hardware matrix/release evidence capture), create/link follow-up issues with priority and record them in GitHub issues log. Do not create duplicates; reference existing #1569/#1567/#1548 context where appropriate.

## Verification steps

1. `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (after doc/code edits; fix if needed).
2. Doc gates for changed docs area (ask before long runs): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
3. If DocsCoveragePins counts change, update pins with arithmetic comments and rerun doc tests.
4. Targeted sanity checks as needed: grep/read for stale claims (`release-certified`, `CPU-only`, `--merge-adapter --silk`, `not supported` for Silk adapter). No full `dotnet test` suite unprompted.
5. Review branch diff against AC#1-#3 and issue constraints before G2.

## Planned commits

1. `docs: plan issue 1566 LoRA certification boundary`
2. `docs: add LoRA release certification and claim boundary`
3. `docs: align SILK-PARITY LoRA rows with evidence and boundaries`
4. `docs: sync Qwen/SmolLM/Chat/FineTuning LoRA adapter claims` (may merge with 2/3 if small; keep logical units)
5. `docs: record follow-up gaps for LoRA release certification` (only if new issues/docs updates needed)
6. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1566 — Silk Qwen/SmolLM LoRA: define release certification criteria and close doc/test gaps (this plan)
- [ ] #1556 — parity matrix source of truth (closed; dependency resolved)
- [ ] #1548 — GemmBiasRope follow-up (closed; coordinate claim impact)
- [ ] #1569 — parity test/gate completeness and release-evidence plan (existing; reference for gaps if applicable)
- [ ] #1567 — Silk inference API consistency (existing; reference if adapter API consistency gaps remain)

<!-- Add newly created follow-up issues here immediately when discovered. -->
