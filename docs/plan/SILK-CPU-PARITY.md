# Silk CPU/Parity Consistency Plan (Next Release)

## Purpose

This document is the coordination hub for making **Silk** (`Nivara.Extensions`, namespace `Nivara.Silk`) **first-class** and **in parity with CPU paths** for **inference, training, and related workflows** targeted for the next release.

It captures **shared context** that coding agents should read before picking up any linked GitHub issue. Individual issues contain the executable task details (scope, acceptance criteria, likely files). This file lists issues, their priority/labels, and sequencing.

> **Do not treat “Silk exists” as parity.** Parity means explicit, testable agreements across the axes below (see **Parity axes**). Until a published matrix says otherwise, undocumented behavior is a gap.

## Decisions (recorded for next agents)

| Date | Issue | Decision | Rationale / impact |
|---|---|---|---|
| 2026-12-01 | #1563 | CLI/sample inventory status uses existing SILK-PARITY labels (`Supported (release claim)`, `Supported (best-effort / documented limits)`, `Not supported (by design)`, `TBD`) with an explicit mapping note for #1563's requested vocabulary (`supported/documented`, `missing`, `experimental`). | Keeps the #1556 matrix contract consistent; avoids two conflicting status vocabularies. Inventory includes the mapping note in `docs/SILK-PARITY.md`. |
| 2026-12-01 | #1563 | CLI/sample coverage inventory lives as a section in `docs/SILK-PARITY.md` (not a separate subdoc). | Preserves the single-source-of-truth contract from #1556; easy to discover and cross-link. |
| 2026-12-01 | #1563 | Diagnostic/hidden CLI modes observed in dispatch (e.g. NivaraInference `compare`/`compare_diag`) are inventoried explicitly when they affect parity claims, even if absent from `SupportedModes`. | Prevents “supported by code but invisible in matrix” gaps; status/evidence must be stated honestly. |
| 2026-12-01 | #1563 | Supporting library helpers (e.g. `samples/Nivara.Samples` Silk helpers) are noted as out-of-scope CLI/sample parity surfaces unless promoted to a shipped CLI/sample; gaps are mapped to existing follow-up issues where possible. | Avoids inflating CLI inventory with library internals while keeping traceability. |

## Shared context (read first)

- **Repo / product notes (from `AGENTS.md`):**
  - GitHub: `khurram-uworx/Nivara` (use `--repo khurram-uworx/Nivara` for `gh`).
  - Solution: `Nivara.slnx` (not `.sln`). Prefer `dotnet build Nivara.slnx -c Release` for performance-sensitive validation.
  - Silk/OpenCL backend and BERT/ModernBERT/Laya model layer live in `Nivara.Extensions` (`Nivara.Silk`, `Nivara.AI`). Key docs: `docs/SILK.md`, `docs/ACCELERATION.md`, `docs/LORA.md`, `docs/QWEN.md`, `docs/DISTELBERT.md`, `docs/HALF-F16.md`, `docs/DECISION-MODELS.md`, `docs/EMBEDDINGS.md`.
  - Coding/verification rules that apply to Silk work: follow `AGENTS.md` (formatting `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`, targeted tests first, GPU/Performance categories when applicable, do not run long full suites unprompted, capture long test output to files/TRX when needed, change→test/doc coupling in `AGENTS.md`).
- **Silk code anchors (non-exhaustive):**
  - Core Silk: `src/Nivara.Extensions/Silk/` (runners, sessions, trainers, `SilkRuntime`, `SilkLauncher`/`SilkKernels` internal per docs, configs such as `QwenSilkConfig`, `SmolLMConfig`, `TinyShakespeareConfig`, quant/flash types).
  - AI/model layer integration points live under `src/Nivara.Extensions/AI/` where relevant.
  - Samples often referenced in parity discussions: `samples/NivaraInference`, `samples/NivaraFineTuning`, `samples/NivaraChat`, TinyShakespeare/GPT samples, vision samples (MobileNetV2/ResNet18 paths as applicable).
- **Known in-repo debt/gaps called out elsewhere:**
  - `docs/TODO.md` section **“#1548 — Silk GemmBiasRope F16/act variants and LoRA-composed follow-up”** (open issue **[#1548](https://github.com/khurram-uworx/Nivara/issues/1548)**). Treat as a release-gate item for any parity claims that depend on those fused paths.
  - `docs/LORA.md` states Silk causal-LM LoRA is implemented with synthetic GPU-gated parity evidence in places, but **release-certified real-checkpoint parity beyond recorded evidence is not claimed** there — release claims must be explicit.
- **Non-goals / scope discipline (avoid “everything” ambiguity):**
  - “Everything” means **enumerated, claimed surfaces only**. The parity matrix must list what is **Supported (release claim)**, **Supported (best-effort / documented limits)**, or **Not supported (by design)**. Anything unlisted is not a release claim.
  - Device-specific evidence is not universal certification; release notes/matrix must state hardware/driver assumptions where applicable.

## Parity axes (use these terms in issues and docs)

1. **API/ergonomics parity** — comparable entrypoints, naming, ownership/disposal, and configuration patterns between CPU and Silk for the same capability (where both exist).
2. **Feature/capability parity** — same user-facing modes/flags/features on Silk as on CPU, or an intentional documented exception.
3. **Numerical/behavioral parity** — defined tests/tolerances/rules (argmax equality, bounded logit deltas, loss/grad expectations, etc.) with stated scope.
4. **Precision/quant/feature matrix** — documented, test-backed support per model/workflow (F32/BF16/FP16, INT8/block quant, flash decode, LoRA adapter loading rules on Silk inference, etc.).
5. **Training parity** — for each **claimed** training workflow, either Silk equivalent with parity evidence or explicit out-of-scope/not-claimed labeling.
6. **Release evidence** — benchmarks/gates/docs/samples exist and are current for claimed surfaces.

## Issues (authoritative list)

| ID (in this doc) | GitHub issue | Title | Priority label | State | Blocked by | Notes |
|---|---|---|---|---|---|---|
| SILK-PARITY-01 | [#1556](https://github.com/khurram-uworx/Nivara/issues/1556) | Silk parity: define axes and publish single parity matrix (inference + training) | `high` | open | — | Decision/coordination gate; unblocks most others. |
| SILK-PARITY-02 | [#1563](https://github.com/khurram-uworx/Nivara/issues/1563) | Silk: inventory CLI/sample CPU vs Silk coverage and record gaps | `high` | open | #1556 | Covers NivaraInference, NivaraFineTuning, NivaraChat (Laya), TinyShakespeare/vision surfaces. |
| SILK-PARITY-03 | [#1548](https://github.com/khurram-uworx/Nivara/issues/1548) | Silk GemmBiasRope F16/Bf16Act/LoRA-composed follow-up (execute) | `high` | closed | — (coordinate with matrix intent) | Track execution against `docs/TODO.md`; no regressions on existing f32/bf16 no-LoRA aligned path. |
| SILK-PARITY-04 | [#1566](https://github.com/khurram-uworx/Nivara/issues/1566) | Silk Qwen/SmolLM LoRA: define release certification criteria and close doc/test gaps | `medium` | open | #1556; coordinate with #1548 if fused paths affect claims | Align `docs/LORA.md` + matrix; define “release-certified parity”. |
| SILK-PARITY-05 | [#1567](https://github.com/khurram-uworx/Nivara/issues/1567) | Silk inference API consistency: TinyShakespeare, vision entrypoints, documented exceptions | `medium` | open | #1556 | Sessions/runners/`Open` patterns, ownership notes, matrix-driven exceptions. |
| SILK-PARITY-06 | [#1568](https://github.com/khurram-uworx/Nivara/issues/1568) | Silk training parity decisions for non-LoRA trainers (evidence or explicit non-parity labels) | `medium` | open | #1556 | DistilBERT/Laya/ModernBERT head trainers, TinyShakespeare trainer, etc. |
| SILK-PARITY-07 | [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) | Silk parity test/gate completeness and CI/GPU/release-evidence plan | `medium` | open | #1556, #1568 | Map tests to matrix rows; categories; release evidence captures. |
| SILK-PARITY-08 | [#1570](https://github.com/khurram-uworx/Nivara/issues/1570) | Silk public API guide + docs consistency sweep | `medium` | open | #1556, #1567, #1568 | `docs/SILK.md`, `ACCELERATION.md`, `HALF-F16.md`, `QWEN.md`, `DISTELBERT.md`, `LORA.md`, `DECISION-MODELS.md`, sample READMEs. |
| SILK-PARITY-09 | [#1571](https://github.com/khurram-uworx/Nivara/issues/1571) | Silk release checklist and release-notes support statement | `low` | open | #1556, #1563, #1548, #1566, #1567, #1568, #1569, #1570 | Final packaging gate before/for release claiming Silk parity scope. Per-claim metadata schema is canonical in `docs/SILK-PARITY-EVIDENCE.md` (Release-claim evidence bundle template, #1590); #1571 checklist/support statement should reference it, not duplicate fields. |
| SILK-PARITY-10 | [#1607](https://github.com/khurram-uworx/Nivara/issues/1607) | Silk causal LM parity gates and release evidence: SmolLM, Qwen2.5 (post-1589) | `medium` | open | #1589, #1569 | Addressed in branch `khurram/1607`: added GPU-gated synthetic behavior gates (INT8 env opt-in, flash-decode On) for SmolLM/Qwen sessions; updated `docs/SILK-PARITY.md` and `docs/SILK-PARITY-EVIDENCE.md` (CLI mode-gated parity remains human-run with rationale). No release-claim upgrade. |

## Suggested execution order (high level)

1. **#1556** (matrix + axes) — unblock planning truth.
2. **#1563** and **#1548** can proceed in parallel after/alongside alignment with matrix intent.
3. **#1566, #1567, #1568** in parallel where feasible, grounded in the matrix.
4. **#1569, #1570** after the above stabilize.
5. **#1571** last (release packaging).

## Coordination notes for agents

- Prefer **targeted** builds/tests; do not run full `dotnet test` suite unprompted (see `AGENTS.md`). For docs-only matrix work, still run doc-related gates when touching `docs/` per repo rules.
- Any change that affects public `Nivara.Silk` API should call out breaking vs additive in the issue/PR description.
- When editing fenced C# in gated docs, follow `docs/adr/005-snippet-gate-authoring-contract.md` and run snippet/doc gates as appropriate.
- Link PRs/issues back to this file and to the relevant matrix rows once #1556 lands.

## References

- `AGENTS.md` (repo rules, Silk pointers, testing/formatting)
- `docs/SILK.md`, `docs/ACCELERATION.md`
- `docs/SILK-PARITY.md`, `docs/SILK-PARITY-EVIDENCE.md` (parity contract and test/evidence map)
- `docs/LORA.md`, `docs/QWEN.md`, `docs/DISTELBERT.md`, `docs/HALF-F16.md`, `docs/DECISION-MODELS.md`
- `docs/TODO.md` (#1548)
- `docs/TASKS-TEMPLATE.md` (task breakdown template used when expanding work)

## Silk release checklist (driver) — #1571

Use this checklist when preparing a release that claims Silk/OpenCL parity scope. Treat `docs/SILK-PARITY.md` as the single source of truth for what is claimed; treat `docs/SILK-PARITY-EVIDENCE.md` as the source of truth for per-claim evidence metadata (the **“Release-claim evidence bundle template (canonical)”**). Do **not** duplicate the evidence bundle field schema here — reference the canonical template.

- [x] **Parity matrix published/current**: `docs/SILK-PARITY.md` reflects the intended release claims (status labels, non-goals, and “Not listed => not a release claim”). No row is marked **Supported (release claim)** without concrete evidence pointers.
- [x] **Claimed rows have evidence**: Every **Supported (release claim)** row/mode has a completed canonical release-claim evidence bundle (per `docs/SILK-PARITY-EVIDENCE.md`) with artifacts promoted to `release/vX.Y.Z/...` (or staged then promoted per `RELEASING.md` / `release/README.md`). Hardware/driver assumptions are stated where applicable.
- [x] **#1548 and blocking TODOs resolved or explicitly excluded**: `docs/TODO.md` (#1548) and any blocking TODOs called out in this plan are resolved, or explicitly excluded from this release’s claims (stated in `docs/SILK-PARITY.md` notes/matrix as appropriate).
- [ ] **Benchmarks/evidence captured per plan**: Evidence captured following `docs/SILK-PARITY-EVIDENCE.md` (human-run rules respected; no polling by agents for long benchmarks). Metadata is complete (command/filter, commit SHA, env, artifacts, pass/fail/limits).
- [x] **CLI/sample inventory complete**: `docs/SILK-PARITY.md` “CLI/sample coverage inventory (#1563)” is accurate for shipped surfaces claimed this release; unsupported/by-design entries are explicit.
- [ ] **No silent CPU fallback for in-scope `--silk` paths**: Verified for in-scope `--silk` entry points that behavior fails loudly or errors clearly (no silent fallback) as documented.
- [ ] **Docs consistency**: Links verified among `docs/plan/SILK-CPU-PARITY.md`, `docs/SILK-PARITY.md`, `docs/SILK-PARITY-EVIDENCE.md`, `docs/SILK.md`, `docs/ACCELERATION.md`, and relevant model/sample docs referenced by claimed rows. Release-notes draft below matches `docs/SILK-PARITY.md` (no extra claims).
- [ ] **Sign-off**: Release driver signs off this checklist; draft release-notes text reviewed/approved in #1571 (or the release PR) before publishing.

### Draft release-notes support statement (template)

Use this as a starting point for release notes (replace `vX.Y.Z`). Only list items that are **Supported (release claim)** in `docs/SILK-PARITY.md` at release time.

> **Silk (OpenCL) support in vX.Y.Z**  
> Nivara’s Silk (`Nivara.Extensions`, namespace `Nivara.Silk`) OpenCL backend is available behind `--silk` (and related sample/CLI flags) for the **claimed surfaces listed in the Silk parity matrix**: see [`docs/SILK-PARITY.md`](SILK-PARITY.md) (single source of truth) and the evidence/test map in [`docs/SILK-PARITY-EVIDENCE.md`](SILK-PARITY-EVIDENCE.md).  
> **Claimed in this release (from the matrix):** list only models/modes/precisions/training workflows marked **Supported (release claim)** in `docs/SILK-PARITY.md`. Anything not listed there is **not** a release claim.  
> **Limits and honesty:** entries labeled **Supported (best-effort / documented limits)** or **TBD** in the matrix are not blanket release claims. Device-specific evidence is not universal certification; see matrix notes for hardware/driver assumptions and known constraints (for example, some LoRA flows have documented non-claims). In-scope `--silk` paths do **not** silently fall back to CPU where documented (failures are explicit).  
> **Learn more:** [`docs/SILK.md`](SILK.md), [`docs/ACCELERATION.md`](ACCELERATION.md), and the model/sample docs linked from `docs/SILK-PARITY.md` (e.g. `QWEN.md`, `SMOLLM.md`, `DISTELBERT.md`, `MODERNBERT.md`, `DECISION-MODELS.md`, `LORA.md`, `VISION.md`).