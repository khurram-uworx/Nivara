# GPU text classifiers Silk parity evidence (staging)

Status: **staging / not a release claim**. This file is mutable staging under `release/vCurrent/` (promote to `release/vX.Y.Z/` before release cut; versioned release folders are immutable).

Issue: #1859 (GPU text classifiers: CPU/Silk parity surface + numeric parity gate + release gate)
Related (closed context): #1837, #1591, #1590, #1571, #1568, #1866

## Claim boundary (explicit)

- Surface: `GpuTextConvClassifier`, `GpuTextLinearClassifier`, `GpuTokenClassifier` (`src/Nivara.Extensions/Silk/`).
- CPU AutoDiff references (same-shape parity targets): `TextClassifierModel<T>` (`src/Nivara/AutoDiff/Nn/TextClassifierModel.cs`), `ConvTextClassifierModel<T>` (`samples/Nivara.Samples/ConvTextClassifierModel.cs`), `TokenClassifierModel<T>` (`samples/Nivara.Samples/TokenClassifierModel.cs`).
- **Supported surface (explicit):** F32 GPU compute/storage/training/inference. **Quantization:** N/A by design (no classifier quantization format/path/kernels). **Native classifier weight binary format:** N/A by design (classifiers use `SetWeights` / `SetWeightsCpuLayout` array contract; no safetensors/native classifier weight artifact). **BF16/FP16 GPU kernels:** not implemented.
- **No universal release claim.** Device-specific evidence bundle captured on this machine (Intel/Windows OpenCL) with component TRX + refreshed CLI parity oracle; status remains `Supported (best-effort / documented limits)` in `docs/SILK-PARITY.md` unless/until promoted with accepted release evidence.
- Real CPU↔Silk numeric parity gate/oracle exists: component GPU-gated tests (logits/grad/argmax vs CPU AutoDiff refs on identical weights) + `NivaraClassifier --command parity --silk` deterministic numeric oracle + CI-safe contract gate (`SilkParityContractGateTests.NivaraClassifier_ParityCommandContract_SourceTokensPresent`).

## CPU-parity contract (must be satisfied for promotion)

| Contract item | Value (source-verified) |
|---|---|
| Modes/workflow | Inference/predict + training-adjacent classifier workflow (forward/predict/train/backward/Adam/export/save-load); not a full trainer-framework workflow |
| CPU reference | `TextClassifierModel<T>`, sample `ConvTextClassifierModel<T>`, sample `TokenClassifierModel<T>` (AutoDiff) on identical weights/batch |
| Silk ops | `Forward`/`Predict`/`Train`/`Backward`/`AdamUpdate*`/`SetWeights*`/`Export*`/`SaveWeights`/`LoadWeights`/`Dispose` (conv/linear/token) |
| Dtypes/precision | F32 only (actual GPU compute/storage/training/inference). BF16/FP16 GPU kernels not implemented; quantization/native classifier binary format N/A by design |
| Checkpoint/export | `SaveWeights`/`LoadWeights` + CPU-layout `SetWeightsCpuLayout`/`ExportCpuLayout`; no real checkpoint/model-zoo contract |
| Optimizer | Adam as implemented by classifier Train path; parity = logits/grad/argmax vs CPU AutoDiff reference |
| Known limits | F32 only; GPU-gated; no CI; no device bundle captured for promotion |

## Evidence (component, automated GPU-gated; not CI)

| Test | Category | What it proves | Boundary |
|---|---|---|---|
| `tests/Nivara.Tests/Gpu/GpuTextConvClassifierTests.cs` | `Gpu` | Forward/logits vs CPU AutoDiff reference (`2e-4` tol, summation-order bound), grad/train smoke, CPU-layout/export, dispose guards (F32) | Local OpenCL required; `Assert.Ignore` when unavailable; excluded CI/CD/RR |
| `tests/Nivara.Tests/Gpu/GpuTextLinearClassifierTests.cs` | `Gpu` | Same boundary for linear classifier | Same |
| `tests/Nivara.Tests/Gpu/GpuTokenClassifierTests.cs` | `Gpu` | Same boundary for token/per-token classifier | Same |

Command (local OpenCL machine):

```bash
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GpuTextConvClassifierTests|FullyQualifiedName~GpuTextLinearClassifierTests|FullyQualifiedName~GpuTokenClassifierTests"
```

## CLI numeric parity oracle (human-run device evidence; required for promotion)

```bash
dotnet run -c Release --project samples/NivaraClassifier -- --command parity --silk --mode all
```

Expected: exit 0, `PARITY PASS`; per-mode `maxAbsLogitDiff` within tolerance and `argmaxMismatches == 0`. Fails loudly (non-zero) on mismatch or when OpenCL unavailable.

## Human-run functional smoke (optional)

```bash
dotnet run --project samples/NivaraClassifier -c Release -- --command train --silk --epochs 1 --mode linear --num-samples 64 --save <tmp>
dotnet run --project samples/NivaraClassifier -c Release -- --command predict --silk --load <tmp> --mode linear --text "this is great"
dotnet run --project samples/NivaraClassifier -c Release -- --command train --silk --epochs 1 --mode conv --num-samples 64 --save <tmp>
```

Expected: exit 0, finite loss/metrics/prediction. Not a CPU↔Silk numeric parity claim.

## Canonical metadata (last captured run — component tests)

| Field | Value |
|---|---|
| Matrix row / claim | GPU text classifiers (conv/linear/token), inference + training-adjacent; F32-only; release claim (device-scoped, #1863 accepted scope; not universal/cross-hardware) |
| Evidence type | NUnit GPU component parity tests (automated, GPU-gated) + CLI numeric parity oracle (human-run; capture required for promotion) |
| Command / filter | `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GpuTextConvClassifierTests|FullyQualifiedName~GpuTextLinearClassifierTests|FullyQualifiedName~GpuTokenClassifierTests" --logger "trx;LogFileName=gpu-text-classifiers.trx" --results-directory release/vCurrent/silk-parity-evidences/gpu-text-classifiers` |
| Date / commit / branch | 2026-12-14T05:20:30Z / `4eb4ad7edf16e4c8c8cb600131c1b809185e5979` / `iceman/1837` |
| Environment (OS/.NET/GPU/OpenCL driver-runtime) | Windows 10.0.26300 / .NET 11.0.101 / Intel(R) Graphics / driver 32.0.101.8991 (2026-08-24) |
| Model/checkpoint provenance | N/A (synthetic/random weights in tests; demo sample data; no real checkpoint contract) |
| Config | F32 only; test-defined batch/seq/epochs (see test sources) |
| Artifacts | `release/vCurrent/silk-parity-evidences/gpu-text-classifiers/gpu-text-classifiers.trx` (log captured locally; `*.log` is gitignored) |
| Result | **PASS** — 17 passed, 0 failed, 0 skipped, 3 s (Nivara.Tests.dll net11.0) |
| Limits | Device-specific; not universal certification; no bf16/fp16/native/narrow GPU kernels; no quant/native classifier weight format. NivaraClassifier `parity` command added by #1859 — re-capture parity command output on device for promotion. |

## Canonical metadata (CLI parity oracle capture — refreshed #1863)

| Field | Value |
|---|---|
| Evidence type | CLI numeric parity oracle (deterministic seeded CPU<->Silk compare) |
| Command | `dotnet run -c Release --project samples/NivaraClassifier -- --command parity --silk --mode all --json` |
| Date / commit / branch | 2026-12-22T15:59:26Z / `a25dc617a9f0618e6881456ab2e8722ed3b91025` / `khurram/1863` |
| Environment (OS/.NET/GPU/driver) | Windows 10.0.26300 / .NET 11.0.101 / Intel(R) Graphics / driver 32.0.101.8991 (2026-08-24) |
| Config | F32; vocab=256 embed=32 hidden=64 seqLen=20 batch=8 numClasses=2 seed=42 tolerance=0.0002; modes=linear,conv,token |
| Artifacts | `release/vCurrent/silk-parity-evidences/gpu-text-classifiers/parity-all.json` |
| Result | **PARITY PASS** — linear maxAbsLogitDiff=7.450581E-09 argmaxMismatches=0; conv maxAbsLogitDiff=6.3329935E-08 argmaxMismatches=0; token maxAbsLogitDiff=7.450581E-09 argmaxMismatches=0 |
| Limits | Device-specific; not universal certification; F32 only; quantization/native classifier binary format N/A by design. |

## Canonical metadata (captured run - #1863)

| Field | Value |
|---|---|
| Evidence type | GPU-gated synthetic CPU-reference component tests (automated NUnit), local OpenCL capture |
| Command / filter | `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GpuTextConvClassifierTests|FullyQualifiedName~GpuTextLinearClassifierTests|FullyQualifiedName~GpuTokenClassifierTests" --logger "trx;LogFileName=gpu-text-classifiers.trx" --results-directory release/vCurrent/silk-parity-evidences/gpu-text-classifiers` |
| Date / commit / branch | 2026-12-22T15:59:26Z / `a25dc617a9f0618e6881456ab2e8722ed3b91025` / `khurram/1863` |
| Environment (OS/.NET/GPU/OpenCL driver-runtime) | Windows 10.0.26300 / .NET 11.0.101 / Intel(R) Graphics / driver 32.0.101.8991 (2026-08-24) |
| Model/checkpoint provenance | synthetic/random weights in tests; no real checkpoint |
| Config | F32; test-defined batch/seq/epochs (see test sources) |
| Artifacts | `release/vCurrent/silk-parity-evidences/gpu-text-classifiers/gpu-text-classifiers.trx` |
| Result | **PASS** - 22 passed, 0 failed, 0 skipped, 4 s (Nivara.Tests.dll net11.0) |
| Limits | Device-specific; not universal certification; F32 only; BF16/FP16 GPU kernels not implemented; quantization/native classifier binary format N/A by design |

## Canonical metadata (captured run - #2012, Intel Iris Xe 31.0.101.5333)

| Field | Value |
|---|---|
| Evidence type | GPU-gated synthetic CPU-reference component tests (automated NUnit) + CLI numeric parity oracle, local OpenCL capture |
| Command / filter | `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GpuTextConvClassifierTests|FullyQualifiedName~GpuTextLinearClassifierTests|FullyQualifiedName~GpuTokenClassifierTests" --logger "trx;LogFileName=gpu-text-classifiers-intel-iris-xe-31.0.101.5333.trx" --results-directory release/vCurrent/silk-parity-evidences/gpu-text-classifiers` |
| Command (parity oracle) | `dotnet run -c Release --project samples/NivaraClassifier -- --command parity --silk --mode all --json > release/vCurrent/silk-parity-evidences/gpu-text-classifiers/parity-all-intel-iris-xe-31.0.101.5333.json` |
| Date / commit / branch | 2026-12-23T10:43:50Z / `e81a497fc3b4db8b5397c27fd9cc337b38e6a4c9` / `khurram/2012` |
| Environment (OS/.NET/GPU/OpenCL driver-runtime) | Microsoft Windows 11 Pro 10.0.26200 / .NET 11.0.101 / Intel(R) Iris(R) Xe Graphics / driver 31.0.101.5333 (2024-02-21) |
| Model/checkpoint provenance | synthetic/random weights in tests/oracle; no real checkpoint |
| Config | F32; test-defined batch/seq/epochs (see test sources); parity oracle F32 vocab=256 embed=32 hidden=64 seqLen=20 batch=8 numClasses=2 seed=42 tolerance=0.0002 modes=linear,conv,token |
| Artifacts | `release/vCurrent/silk-parity-evidences/gpu-text-classifiers/gpu-text-classifiers-intel-iris-xe-31.0.101.5333.trx`, `release/vCurrent/silk-parity-evidences/gpu-text-classifiers/parity-all-intel-iris-xe-31.0.101.5333.json` |
| Result | **PASS** - component tests 22 passed, 0 failed, 0 skipped, 1 s (Nivara.Tests.dll net11.0). Parity oracle PASS (`ok:true`; linear/conv/token argmaxMismatches=0; maxAbsLogitDiff 7.450581E-09 / 6.7055225E-08 / 7.450581E-09). |
| Limits | Device-specific; not universal certification; F32 only; BF16/FP16 GPU kernels not implemented; quantization/native classifier binary format N/A by design |

## Gaps blocking promotion

- Device-matrix evidence captured (2 devices: Intel(R) Graphics / 32.0.101.8991 / Win 10.0.26300; Intel(R) Iris(R) Xe Graphics / 31.0.101.5333 / Win 11 Pro 10.0.26200). Not universal/cross-hardware certification.
- F32 only; BF16/FP16 GPU kernels not implemented; quantization/native classifier binary format N/A by design (explicit limit).

## Notes

- Captured run is local device evidence only (not CI, not a release claim).
- Do not upgrade SILK-PARITY status to `Supported (release claim)` beyond the evidence-backed scope without a captured device/driver evidence bundle that includes the `--command parity --silk --mode all` output and explicit claim boundary.


