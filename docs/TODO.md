# Plan: Silk training second-device evidence + promotion decision (#2012)

## GitHub issues log

- [ ] #2012 — capture second-device Silk training parity evidence and decide promotion (this plan)

## Problem

Issue #2012 (follow-up to #1863 / PR #2011) requires second-device, materially-different OpenCL evidence for the 6 Silk training parity rows before strengthening any claim beyond one-device scope. PR #2011 captured first-device evidence (Intel(R) Graphics, driver 32.0.101.8991, 2026-08-24, Win 10.0.26300, .NET 11.0.101, commit `a25dc617...`). The rows are already marked `Supported (release claim, device-scoped evidence)` in `docs/SILK-PARITY*.md`; remaining gap is cross-hardware/device-matrix evidence (and LoRA real-checkpoint backward/step parity remains bounded).

Human confirmed this machine is a separate/second OpenCL device/driver for #2012 capture.

## Detected second-device metadata (to record factually)

- GPU (WMI): Intel(R) Iris(R) Xe Graphics, driver 31.0.101.5333, driver date 2024-02-21, Intel Corporation
- OS: Microsoft Windows 11 Pro 10.0.26200
- .NET: 11.0.101 (`dotnet --version`)
- Device tag (filenames): `intel-iris-xe-31.0.101.5333` (distinct from first-device TRX names)
- Evidence commit/branch: record tested commit SHA on `khurram/2012` at capture time (no source changes planned)

## Scope / blast radius (no code changes)

- `release/vCurrent/silk-parity-evidences/<row>.md` (6 manifests): add second-device "Canonical metadata (captured run - <device>)" section; keep first-device capture intact; adjust "Gaps blocking promotion" factually.
- `release/vCurrent/silk-parity-evidences/<row>/` artifact folders: add `*-intel-iris-xe-31.0.101.5333.trx` and classifier `parity-all-intel-iris-xe-31.0.101.5333.json` (and optionally .txt). Do not overwrite first-device artifacts.
- `docs/SILK-PARITY-EVIDENCE.md`: update the 6 training matrix rows (132-137) and contract/gap text to mention both device captures/device matrix when present.
- `docs/SILK-PARITY.md`: update rows 72-77 (and any residual-gap lines that must remain factual). Only strengthen wording where decision rule is satisfied; do not promote to universal/cross-hardware claim. If still single-vendor/limited, state "device-matrix evidence captured (N devices)" factually.
- No source code, no PublicAPI, no DocsCoveragePins expected (no new docs/citations/ADRs; release/ is excluded from widened doc scan). Verify pins after edits.

## Decision rule (must hold)

Do not promote to a universal/cross-hardware claim from one device. With a second device, promote only if: CPU-parity contract for row met on Silk for claimed scope; justified reference parity gate (and real-checkpoint gate where required by contract) passes on captured devices; manifest metadata complete (device/driver/OS/SDK/commit/command/artifacts/result/limits); remaining limits explicit (dtype scope, demo scope, LoRA real-checkpoint backward/step still bounded if not captured). If any not true, keep row as best-effort / do not over-claim and record exact gap.

## Planned commands (sequential, Release, human-approved)

```bash
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkDistilBertTrainerTests|FullyQualifiedName~SilkDistilBertTrainerBf16ParityTests|FullyQualifiedName~SilkDistilBertTrainerBf16SmokeTests|FullyQualifiedName~SilkDistilBertTrainerTrueBf16SmokeTests" --logger "trx;LogFileName=distilbert-finetuning-intel-iris-xe-31.0.101.5333.trx" --results-directory release/vCurrent/silk-parity-evidences/distilbert-finetuning

dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkLayaHeadTrainerTests|FullyQualifiedName~SilkLayaHeadTrainerBf16ParityTests|FullyQualifiedName~SilkLayaHeadTrainerBf16SmokeTests|FullyQualifiedName~SilkLayaHeadTrainerSmokeTests" --logger "trx;LogFileName=laya-head-training-intel-iris-xe-31.0.101.5333.trx" --results-directory release/vCurrent/silk-parity-evidences/laya-head-training

dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkModernBertHeadTrainerTests" --logger "trx;LogFileName=modernbert-head-training-intel-iris-xe-31.0.101.5333.trx" --results-directory release/vCurrent/silk-parity-evidences/modernbert-head-training

dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkTinyShakespeareTrainerTests" --logger "trx;LogFileName=tinyshakespeare-training-intel-iris-xe-31.0.101.5333.trx" --results-directory release/vCurrent/silk-parity-evidences/tinyshakespeare-training

dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GpuTextConvClassifierTests|FullyQualifiedName~GpuTextLinearClassifierTests|FullyQualifiedName~GpuTokenClassifierTests" --logger "trx;LogFileName=gpu-text-classifiers-intel-iris-xe-31.0.101.5333.trx" --results-directory release/vCurrent/silk-parity-evidences/gpu-text-classifiers

dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkLlamaLoRATrainerParityTests|FullyQualifiedName~SilkLoraDecodeFusionParityTests|FullyQualifiedName~SilkGemmGemvLoraTests" --logger "trx;LogFileName=causal-lm-lora-training-intel-iris-xe-31.0.101.5333.trx" --results-directory release/vCurrent/silk-parity-evidences/causal-lm-lora-training

dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkLlamaLoRATrainerParityTests.RealCheckpoint_Qwen05B_LoraQv_ForwardLossParitySmoke|FullyQualifiedName~SilkLlamaLoRATrainerParityTests.RealCheckpoint_SmolLM135M_LoraQv_ForwardLossParitySmoke" --logger "trx;LogFileName=causal-lm-lora-realcheckpoint-smoke-intel-iris-xe-31.0.101.5333.trx" --results-directory release/vCurrent/silk-parity-evidences/causal-lm-lora-training

dotnet run -c Release --project samples/NivaraClassifier -- --command parity --silk --mode all --json > release/vCurrent/silk-parity-evidences/gpu-text-classifiers/parity-all-intel-iris-xe-31.0.101.5333.json
```

## Verification

- Each GPU test command exits 0 (or records explicit skip reason if OpenCL unavailable / checkpoint missing); no "ignored as evidence" passes.
- Classifier parity command exits 0 and JSON reports ok/argmax mismatches 0.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkParityContractGateTests"` (CI-safe gate)
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Docs"` (docs gate namespace; ask before running full suite not needed for targeted, but targeted runs are fine per AGENTS). Check DocsCoveragePins if needed.

## Planned commits

1. `docs: plan #2012 second-device Silk parity evidence capture in TODO.md`
2. `docs: record Intel Iris Xe Silk training parity evidence for #2012` (manifests + artifacts + SILK-PARITY*.md updates)
3. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## As-you-go reminder

As each task executes, if deferred work/concern appears outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record it in the GitHub issues log. Don't rely on memory.
