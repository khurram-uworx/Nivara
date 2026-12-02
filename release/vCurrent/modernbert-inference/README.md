# ModernBERT inference CPU↔Silk parity evidence (staging)

**Status:** staging only — not a release claim. Promote to `release/vX.Y.Z/modernbert-inference/` before any release claim, and only with complete device/driver/metadata and reviewed limits.

Issue: [#1595](https://github.com/khurram-uworx/Nivara/issues/1595)  
Canonical template: `docs/SILK-PARITY-EVIDENCE.md` § "Release-claim evidence bundle template (canonical)".

## Captured run (local)

| Field | Value |
|---|---|
| Matrix row / claim | ModernBERT inference (encoder), F32 CPU reference ↔ Silk F32 session, real local checkpoint |
| Evidence type | NUnit GPU-gated local-checkpoint parity test |
| Command / filter | `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkModernBertRealCheckpointParityTests" -v n --logger "trx;LogFileName=SilkModernBertRealCheckpointParityTests.trx" --results-directory TestResults` |
| Date / commit / branch | 2026-12-02T10:14:54+05:00 / `20cc676cb007fe4be19dcf7904a0af4a0fe59b6d` / `khurram/1595` (local working branch; update with final PR/merge commit before promotion) |
| Environment | OS: Microsoft Windows 10.0.26300; .NET SDK: 11.0.100 (global.json pinned); GPU: Intel(R) Graphics; Driver: 32.0.101.8826; OpenCL runtime: not separately captured in this staging note (capture `clinfo`/driver details before release claim) |
| Model/checkpoint provenance | Local gitignored checkpoint under `samples/data/modernbert` (`config.json`, `model.safetensors`, `tokenizer.json`, compare fixtures present). Checksums not recorded in this staging pass; record SHA256/hashes before release claim. |
| Config | F32 tensors; seqLen=16; validLength=12; deterministic fixed token IDs (no tokenizer dependency); pad token from config; scaled residual bound `max(|cpu-silk|/(1+|cpu|)) <= 1e-3`; non-finite asserted. No BF16/FP16/native real-checkpoint run captured here. |
| Artifacts | `release/vCurrent/modernbert-inference/SilkModernBertRealCheckpointParityTests.trx`, `release/vCurrent/modernbert-inference/SilkModernBertRealCheckpointParityTests.log` |
| Result | 1 passed, 0 failed, 0 skipped (local machine with OpenCL + checkpoint present). Test: `ModernBert_RealCheckpoint_CpuVsSilk_HiddenParity`. |
| Limits | Device-specific; not universal certification. Local checkpoint required (test ignores when absent). CI/CD/RR do not run this test. No BF16/FP16/native real-checkpoint CPU↔Silk release evidence. No NivaraInference CLI end-to-end mode-gated parity smoke. Train-head evidence is training-adjacent, not encoder inference release claim. |

## Required human-run / release-claim follow-up commands

Capture with full metadata before any release claim:

```bash
# Real-checkpoint CPU↔Silk parity (GPU, local checkpoint required)
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkModernBertRealCheckpointParityTests" -v n --logger "trx;LogFileName=SilkModernBertRealCheckpointParityTests.trx" --results-directory TestResults

# NivaraInference mode smoke/checklist (human-run, GPU where --silk)
dotnet run --project samples/NivaraInference -c Release -- modernbert --silk
dotnet run --project samples/NivaraInference -c Release -- modernbert --silk benchmark --seq 128,512 --iters 3 --warmup 1
dotnet run --project samples/NivaraInference -c Release -- modernbert --silk train-head
```

Record for every run: date, commit SHA, branch/tag, OS, .NET SDK (`global.json`), GPU name, OpenCL driver/runtime, checkpoint path/hash/version, precision/native flags, command, raw artifact paths, pass/fail/skip, and explicit limits. Do not upgrade SILK-PARITY rows to "Supported (release claim)" without a complete bundle.
