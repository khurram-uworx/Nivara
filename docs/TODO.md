# TODO — #1598 BERT-family inference CPU↔Silk real-checkpoint parity gates and mode evidence

## Problem

Issue [#1598](https://github.com/khurram-uworx/Nivara/issues/1598) (follow-up from #1588/#1569) reports gaps in `docs/SILK-PARITY-EVIDENCE.md` for the BERT-family inference row (MiniLM / DistilBERT / DistilBERT+SST-2):

- Existing automated coverage is synthetic Silk-narrow-vs-Silk-F32 (`tests/Nivara.Tests/Gpu/SilkBertNarrowParityTests.cs`) plus training-adjacent true-BF16 `SilkDistilBertTrainer` parity/smoke (`tests/Nivara.Tests/Gpu/SilkBertBf16ParityTests.cs`, `tests/Nivara.Tests/Gpu/SilkBertBf16SmokeTests.cs`).
- No consolidated **CPU (non-Silk reference implementation) ↔ Silk** parity gate enumerated for **real MiniLM/DistilBERT/DistilBERT+SST-2 checkpoints/modes**.
- `NivaraInference` mode coverage (minilm/distilbert/distilbert_sst default/benchmark/similarity/predict) is not mapped to automated GPU-gated parity tests or an explicit human-run evidence checklist.
- Precision/native-weight expectations for any release claim are not standardized.
- Release evidence bundles (commands, commit SHA, OS/.NET SDK, GPU/driver/OpenCL, artifacts) are not captured under `release/vCurrent` then `release/vX.Y.Z/` per repo policy.

## Decisions / red flags (G1 — require human clearance before implementation)

1. **Real checkpoints are local-only / gitignored.** `samples/data/minilm`, `samples/data/distilbert`, `samples/data/distilbert_sst` exist in this workspace but are not committed. Automated GPU-gated tests can be added, but they must `Assert.Ignore` when checkpoint files or OpenCL are absent. CI/CD/RR will not execute them. Is "automated GPU-gated, local-checkpoint, ignore-when-missing" acceptable as satisfying "define and add..." for this issue, with the remaining release-claim gap documented explicitly?
2. **CPU reference definition.** Issue asks for "CPU (non-Silk reference implementation) ↔ Silk". Proposed CPU refs: `MiniLMDistilled<float>` / `BertEncoder` path in `src/Nivara.Extensions/AI/BertModel.cs` for MiniLM; `DistilBertForSequenceClassification<float>` in `samples/Nivara.Samples/DistilBertModel.cs` for DistilBERT/DistilBERT+SST-2. Silk ref: `SilkBertEncoderRunner` (`src/Nivara.Extensions/Silk/SilkBertEncoderRunner*.cs`). Need confirmation these are the intended CPU refs.
3. **What "real-checkpoint parity" compares.** MiniLM CPU `MiniLMDistilled.Forward` returns L2-normalized CLS embedding; Silk runner returns raw hidden (+ optional logits). Comparison needs a defined contract (raw hidden row/CLS, normalized embedding, argmax/logits, tolerance). DistilBERT SST has logits; base DistilBERT headless/with-head behavior depends on checkpoint. I need to confirm checkpoint shapes/keys before finalizing assertions.
4. **Release evidence bundles (item 4).** I can create `release/vCurrent/bert-inference/` staging artifacts (command checklist, metadata template, placeholder capture files) and document exact commands. I cannot fabricate device-specific pass/fail/driver evidence. Real GPU evidence capture is human-run unless explicitly approved. I will flag this as a gap unless the human wants me to run GPU tests now on this machine.
5. **Scope of "add tests".** Options: (A) add real-checkpoint CPU↔Silk NUnit tests in `tests/Nivara.Tests/Gpu/` (ignore if missing), plus doc mapping; (B) only enumerate human-run checklist; (C) both. Issue says "define and add (or explicitly enumerate)..." so (A)+(doc enumeration) is my proposed default.

## Proposed changes

### 1. Real-checkpoint CPU↔Silk parity tests (GPU-gated)

- Add `tests/Nivara.Tests/Gpu/SilkBertRealCheckpointParityTests.cs` (or split per model) with `[TestFixture] [Category("Gpu")]`.
- Tests `Assert.Ignore` when no OpenCL device or required checkpoint files are missing.
- Checkpoint resolution: look under `samples/data/minilm`, `samples/data/distilbert`, `samples/data/distilbert_sst` relative to test directory/repo root; document provenance.
- **MiniLM**: load real checkpoint; CPU ref `BertEncoder<float>`/`MiniLMDistilled<float>` or agreed reference; Silk ref `SilkBertEncoderRunner(..., BertGpuNaming.Bert)`. Compare defined outputs with documented tolerance.
- **DistilBERT**: load real checkpoint; CPU ref `DistilBertForSequenceClassification<float>` or encoder-only as appropriate; Silk ref `SilkBertEncoderRunner(..., BertGpuNaming.DistilBert)`. Compare hidden/logits per checkpoint capability.
- **DistilBERT+SST-2**: CPU ref `DistilBertForSequenceClassification<float>`; Silk ref runner with DistilBert naming/head. Compare logits, argmax, and bounded max-abs/relative tolerance.
- Document tolerances and scope in test XML docs and in `docs/SILK-PARITY-EVIDENCE.md`.

### 2. NivaraInference mode mapping / evidence checklist

- Update `docs/SILK-PARITY-EVIDENCE.md` BERT-family inference row (currently line ~71) and CLI/sample rows (~109-111) to map `NivaraInference` modes:
  - `minilm`: default, benchmark, similarity
  - `distilbert`: default, benchmark
  - `distilbert_sst`: default, benchmark, predict
- For each mode, record: existing automated evidence, gate type, exact human-run command, expected signal, required metadata, and residual gaps.
- Add/extend automated GPU-gated tests only where they add real signal without making fake release claims.

### 3. Precision/native-weight expectations

- Standardize in `docs/SILK-PARITY-EVIDENCE.md` (and cross-ref `docs/SILK-PARITY.md` if needed) the precision/native-weight expectations for BERT-family inference release claims:
  - F32 reference path;
  - BF16/FP16 narrow Silk paths (already synthetic-parity covered) — best-effort/device-dependent unless real-checkpoint evidence captured;
  - native-weight/storage semantics as implemented by `NivaraInference`/runner loaders;
  - explicitly not claimed without evidence.

### 4. Release evidence bundle staging

- Create `release/vCurrent/bert-inference/README.md` or evidence checklist capturing required metadata and exact commands (per canonical template in `docs/SILK-PARITY-EVIDENCE.md`).
- Do not fabricate device results. If tests/benchmarks are run here with approval, capture raw logs/TRX under `release/vCurrent/bert-inference/`.
- Note promotion to `release/vX.Y.Z/bert-inference/` before any release claim.

### 5. Docs/pin updates

- Update `docs/SILK-PARITY-EVIDENCE.md`, `docs/SILK-PARITY.md` as needed.
- Revise `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` if citation/doc-ref counts change.
- Run `dotnet format Nivara.slnx whitespace` before commits; run docs gate when docs change.

## Verification

- Ask before running `dotnet test` (AGENTS rule).
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkBertRealCheckpointParityTests|FullyQualifiedName~InferenceCliArgumentTests"` (expect ignores if no OpenCL/checkpoints; CLI tests should pass).
- Docs gates (if docs touched): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- Formatting: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.
- Build: `dotnet build Nivara.slnx -c Release`.

## Planned commits (logical units)

1. `docs: plan #1598 BERT-family CPU↔Silk parity evidence` — this TODO.
2. `test(gpu): add BERT-family real-checkpoint CPU↔Silk parity gates` — new GPU-gated tests (after G1 clearance).
3. `docs: map BERT-family inference parity evidence and mode checklist` — SILK-PARITY-EVIDENCE/SILK-PARITY updates, precision/native expectations, release-evidence staging, pins.

(Adjust if review/G1 requires splitting.)

## Blast radius

| Area | Files | Risk |
|---|---|---|
| New GPU tests | `tests/Nivara.Tests/Gpu/SilkBertRealCheckpointParityTests.cs` (+ maybe helpers) | Low; `[Category("Gpu")]`, ignored when no OpenCL/checkpoint. No CI/CD impact. |
| Parity/evidence docs | `docs/SILK-PARITY-EVIDENCE.md`, `docs/SILK-PARITY.md` | Medium; pinned citation/doc-ref counts, doc gates, release-claim wording must stay honest. |
| Release staging | `release/vCurrent/bert-inference/*` | Low; staging only, not release claim. |
| Coverage pins | `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` | Medium; wrong pin breaks Docs tests. |
| CLI tests | `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` | Low/none unless modes/options change (not planned). |

No production/runtime code changes planned unless G1 reveals a real parity bug requiring a fix; if so, escalate first.

## GitHub issues log

- [ ] #1598 — BERT-family inference CPU↔Silk real-checkpoint parity gates and mode evidence (this task)
- [ ] (add discoveries here immediately during execution)

## Grounding / G1 checklist

- [ ] Read issue #1598 and refs (`docs/SILK-PARITY-EVIDENCE.md`, `docs/SILK-PARITY.md`, test files).
- [ ] Inspect CPU refs (`MiniLMDistilled`, `BertEncoder`, `DistilBertForSequenceClassification`) and Silk ref (`SilkBertEncoderRunner`, `BertGpuNaming`).
- [ ] Inspect real checkpoint dirs present locally (`samples/data/minilm`, `samples/data/distilbert`, `samples/data/distilbert_sst`) for shapes/keys/config; confirm ignore behavior.
- [ ] Ground .NET/numeric claims via microsoft-learn MCP where relevant (Half/BFloat16/Tensor behavior) before asserting tolerances.
- [ ] Confirm `release/vCurrent` staging policy (`RELEASING.md`, AGENTS, docs/SILK-PARITY-EVIDENCE template).
- [ ] Raise decisions/red flags above to human; do not implement until cleared.
