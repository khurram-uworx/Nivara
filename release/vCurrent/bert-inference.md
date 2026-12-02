# BERT-family inference CPU↔Silk parity evidence (staging)

**Status:** staging only — not a release claim. Promote the `bert-inference.md`/`.trx`/`.log` bundle to `release/vX.Y.Z/` before any release claim, and only with a complete device/driver/checkpoint metadata bundle and reviewed limits.

Issues: [#1608](https://github.com/khurram-uworx/Nivara/issues/1608) (residual release-evidence gaps), [#1598](https://github.com/khurram-uworx/Nivara/issues/1598) (real-checkpoint parity mapping).
Canonical template: `docs/SILK-PARITY-EVIDENCE.md` § "Release-claim evidence bundle template (canonical)".

## Release-claim blocker list (#1608)

This row does **not** have a complete captured release-claim evidence bundle. Do not upgrade `docs/SILK-PARITY.md` BERT-family row to `Supported (release claim)` until every blocker below is resolved or explicitly accepted in a reviewed release claim.

| Blocker | Status | Required to close |
|---|---|---|
| Consolidated device/driver release-evidence bundle | Missing | Capture a complete canonical bundle on a release-candidate commit with device/driver/OpenCL metadata, artifact paths, pass/fail/skip counts, and limits. |
| Local-checkpoint tests ignored in CI / local-only | Open | GPU-gated tests `Assert.Ignore` when OpenCL/checkpoints absent; CI/CD/RR cannot run them. Capture local/hardware evidence with full metadata; do not claim CI coverage. |
| Automated NivaraInference CLI end-to-end mode-gated parity smoke | Missing (human-run documented) | Either add automated mode-gated CLI smoke/gates where feasible, or capture explicit human-run CLI evidence with canonical metadata for every claimed mode. Current state: human-run checklist below, no automated CLI smoke. |
| BF16/FP16/native real-checkpoint CPU↔Silk parity not evidence-bundled | Open | F32 CPU↔Silk real-checkpoint parity is the baseline gate (`SilkBertRealCheckpointParityTests`). BF16/FP16 Silk narrow paths have synthetic coverage (`SilkBertNarrowParityTests`) but no real-checkpoint CPU↔Silk release-evidence bundle. `--precision native` behavior follows NivaraInference/Silk loader semantics; any release claim must name exact storage/compute dtype, checkpoint format, and device/driver. Do not claim real-checkpoint narrow/native parity without captured artifacts. |

## Captured run (local, historical)

The run below was captured during #1598 on a local branch. It is **not** a release-claim bundle. Promotion requires a refreshed capture on a release-candidate commit with complete canonical metadata, including OpenCL runtime details and checkpoint hashes/provenance.

| Field | Value |
|---|---|
| Matrix row / claim | BERT-family inference (MiniLM / DistilBERT base / DistilBERT+SST-2), F32 CPU reference ↔ Silk F32 runner, real local checkpoints |
| Evidence type | NUnit GPU-gated local-checkpoint parity tests |
| Command / filter | `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkBertRealCheckpointParityTests" -v n --logger "trx;LogFileName=SilkBertRealCheckpointParityTests.trx" --results-directory TestResults` |
| Date / commit / branch | 2026-12-02T09:32:17+05:00 / `3555406930799e9bd598de3770ec0a2a1db6cd4c` / `khurram/1598` (local working branch; update with final PR/merge commit before promotion) |
| Environment | OS: Microsoft Windows 10.0.26300; .NET SDK: 11.0.100 (global.json pinned); GPU: Intel(R) Graphics; Driver: 32.0.101.8826; OpenCL runtime: not separately captured in this staging note (capture `clinfo`/driver details before release claim) |
| Model/checkpoint provenance | Local gitignored checkpoints under `samples/data/minilm` (all-MiniLM-L6-v2, BertModel, 384/12/6), `samples/data/distilbert` (DistilBertForMaskedLM base, dim=768, no seq-class head), `samples/data/distilbert_sst` (DistilBertForSequenceClassification, SST-2, classifier/pre_classifier present). Checksums not recorded in this staging pass; record SHA256/hashes before release claim. |
| Config | F32 tensors; seqLen=16; deterministic fixed token IDs; full attention mask; scaled residual bound `max(|cpu-silk|/(1+|cpu|)) <= 1e-3`; argmax equality for SST-2 logits. No BF16/FP16/native real-checkpoint run captured here. |
| Artifacts | `release/vCurrent/bert-inference.trx`, `release/vCurrent/bert-inference.log` |
| Result | 3 passed, 0 failed, 0 skipped (local machine with OpenCL + checkpoints present). Tests: `MiniLM_RealCheckpoint_CpuVsSilk_ClsEmbeddingParity`, `DistilBertBase_RealCheckpoint_CpuVsSilk_HiddenParity`, `DistilBertSst2_RealCheckpoint_CpuVsSilk_LogitsParity`. |
| Limits | Device-specific; not universal certification. Local checkpoints required (tests ignore when absent). CI/CD/RR do not run these tests. No BF16/FP16/native real-checkpoint CPU↔Silk release evidence. No automated NivaraInference CLI end-to-end mode-gated parity smoke (human-run checklist documented below). DistilBERT base checkpoint is MLM/headless — hidden parity only, no logits claim. #1608 blocker list above remains open. |

## Required human-run / release-claim follow-up commands

Canonical capture (writes deterministic outputs `bert-inference.trx` and `bert-inference.log`; does not modify this `.md`):

```powershell
cmd /c release\bert-inference.cmd Current
```

Raw command (equivalent, for manual runs):

```bash
# Real-checkpoint CPU↔Silk parity (GPU, local checkpoints required)
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkBertRealCheckpointParityTests" -v n --logger "trx;LogFileName=bert-inference.trx" --results-directory release\vCurrent > release\vCurrent\bert-inference.log 2>&1
```

NivaraInference mode smoke/checklist (human-run, GPU where `--silk`; capture metadata per command):

```bash
dotnet run --project samples/NivaraInference -c Release -- minilm --silk
dotnet run --project samples/NivaraInference -c Release -- minilm --silk benchmark
dotnet run --project samples/NivaraInference -c Release -- minilm --silk similarity
dotnet run --project samples/NivaraInference -c Release -- distilbert --silk
dotnet run --project samples/NivaraInference -c Release -- distilbert --silk benchmark
dotnet run --project samples/NivaraInference -c Release -- distilbert_sst --silk
dotnet run --project samples/NivaraInference -c Release -- distilbert_sst --silk benchmark
dotnet run --project samples/NivaraInference -c Release -- distilbert_sst --silk predict --text "This movie was great."
```

Record for every run: date, commit SHA, branch/tag, OS, .NET SDK (`global.json`), GPU name, OpenCL driver/runtime, checkpoint path/hash/version, precision/native flags, command, raw artifact paths, pass/fail/skip, and explicit limits. Do not upgrade SILK-PARITY rows to "Supported (release claim)" without a complete bundle.
