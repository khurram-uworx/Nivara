# ModernBERT inference CPU↔Silk parity evidence (staging)

**Status:** staging only — not a release claim. Promote the `modernbert-inference.md`/`.trx`/`.log` bundle to `release/vX.Y.Z/` before any release claim, and only with a complete device/driver/checkpoint metadata bundle and reviewed limits.

Issues: [#1608](https://github.com/khurram-uworx/Nivara/issues/1608) (residual release-evidence gaps), [#1595](https://github.com/khurram-uworx/Nivara/issues/1595) (real-checkpoint parity mapping).
Canonical template: `docs/SILK-PARITY-EVIDENCE.md` § "Release-claim evidence bundle template (canonical)".

## Release-claim blocker list (#1608)

This row does **not** have a complete captured release-claim evidence bundle. Do not upgrade `docs/SILK-PARITY.md` ModernBERT row to `Supported (release claim)` until every blocker below is resolved or explicitly accepted in a reviewed release claim.

| Blocker | Status | Required to close |
|---|---|---|
| Consolidated device/driver release-evidence bundle | Missing | Capture a complete canonical bundle on a release-candidate commit with device/driver/OpenCL metadata, artifact paths, pass/fail/skip counts, and limits. |
| Local-checkpoint test ignored in CI / local-only | Open | GPU-gated test `Assert.Ignore`s when OpenCL/checkpoint absent; CI/CD/RR cannot run it. Capture local/hardware evidence with full metadata; do not claim CI coverage. |
| Automated NivaraInference CLI end-to-end mode-gated parity smoke | Missing (human-run documented) | Either add automated mode-gated CLI smoke/gates where feasible, or capture explicit human-run CLI evidence with canonical metadata for every claimed mode. Current state: human-run checklist below, no automated CLI smoke. |
| BF16/FP16/native real-checkpoint CPU↔Silk parity not evidence-bundled | Open | F32 CPU↔Silk real-checkpoint parity is the baseline gate (`SilkModernBertRealCheckpointParityTests`). BF16/FP16 Silk narrow paths have synthetic coverage (`SilkModernBertNarrowParityTests`) but no real-checkpoint CPU↔Silk release-evidence bundle. `--precision native` behavior follows NivaraInference/Silk loader semantics; any release claim must name exact storage/compute dtype, checkpoint format, and device/driver. Do not claim real-checkpoint narrow/native parity without captured artifacts. |
| Training-adjacent evidence boundary | Explicit | ModernBERT train-head evidence is training-adjacent, not encoder inference release claim. Do not count it as encoder inference parity. |

## Captured run (local, historical)

The run below was captured during #1595 on a local branch. It is **not** a release-claim bundle. Promotion requires a refreshed capture on a release-candidate commit with complete canonical metadata, including OpenCL runtime details and checkpoint hashes/provenance.

| Field | Value |
|---|---|
| Matrix row / claim | ModernBERT inference (encoder), F32 CPU reference ↔ Silk F32 session, real local checkpoint |
| Evidence type | NUnit GPU-gated local-checkpoint parity test |
| Command / filter | `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkModernBertRealCheckpointParityTests" -v n --logger "trx;LogFileName=SilkModernBertRealCheckpointParityTests.trx" --results-directory TestResults` |
| Date / commit / branch | 2026-12-02T10:14:54+05:00 / `20cc676cb007fe4be19dcf7904a0af4a0fe59b6d` / `khurram/1595` (local working branch; update with final PR/merge commit before promotion) |
| Environment | OS: Microsoft Windows 10.0.26300; .NET SDK: 11.0.100 (global.json pinned); GPU: Intel(R) Graphics; Driver: 32.0.101.8826; OpenCL runtime: not separately captured in this staging note (capture `clinfo`/driver details before release claim) |
| Model/checkpoint provenance | Local gitignored checkpoint under `samples/data/modernbert` (`config.json`, `model.safetensors`, `tokenizer.json`, compare fixtures present). Checksums not recorded in this staging pass; record SHA256/hashes before release claim. |
| Config | F32 tensors; seqLen=16; validLength=12; deterministic fixed token IDs (no tokenizer dependency); pad token from config; scaled residual bound `max(|cpu-silk|/(1+|cpu|)) <= 1e-3`; non-finite asserted. No BF16/FP16/native real-checkpoint run captured here. |
| Artifacts | `release/vCurrent/modernbert-inference.trx`, `release/vCurrent/modernbert-inference.log` |
| Result | 1 passed, 0 failed, 0 skipped (local machine with OpenCL + checkpoint present). Test: `ModernBert_RealCheckpoint_CpuVsSilk_HiddenParity`. |
| Limits | Device-specific; not universal certification. Local checkpoint required (test ignores when absent). CI/CD/RR do not run this test. No BF16/FP16/native real-checkpoint CPU↔Silk release evidence. No automated NivaraInference CLI end-to-end mode-gated parity smoke (human-run checklist documented below). Train-head evidence is training-adjacent, not encoder inference release claim. #1608 blocker list above remains open. |

## Required human-run / release-claim follow-up commands

Canonical capture (writes deterministic outputs `modernbert-inference.trx` and `modernbert-inference.log`; does not modify this `.md`):

```powershell
cmd /c release\modernbert-inference.cmd Current
```

Raw command (equivalent, for manual runs):

```bash
# Real-checkpoint CPU↔Silk parity (GPU, local checkpoint required)
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkModernBertRealCheckpointParityTests" -v n --logger "trx;LogFileName=modernbert-inference.trx" --results-directory release\vCurrent > release\vCurrent\modernbert-inference.log 2>&1
```

NivaraInference mode smoke/checklist (human-run, GPU where `--silk`; capture metadata per command):

```bash
dotnet run --project samples/NivaraInference -c Release -- modernbert --silk
dotnet run --project samples/NivaraInference -c Release -- modernbert --silk benchmark --seq 128,512 --iters 3 --warmup 1
dotnet run --project samples/NivaraInference -c Release -- modernbert --silk train-head
```

Record for every run: date, commit SHA, branch/tag, OS, .NET SDK (`global.json`), GPU name, OpenCL driver/runtime, checkpoint path/hash/version, precision/native flags, command, raw artifact paths, pass/fail/skip, and explicit limits. Do not upgrade SILK-PARITY rows to "Supported (release claim)" without a complete bundle.
