# GPU text classifiers Silk parity evidence (staging)

Status: **staging / not a release claim**. This file is mutable staging under `release/vCurrent/` (promote to `release/vX.Y.Z/` before release cut; versioned release folders are immutable).

Issue: #1837 (Silk parity: vision end-to-end evidence and GPU text classifier claim-boundary hardening)
Related: #1591, #1590, #1571, #1568

## Claim boundary (explicit)

- Surface: `GpuTextConvClassifier`, `GpuTextLinearClassifier`, `GpuTokenClassifier` (`src/Nivara.Extensions/Silk/`).
- CPU AutoDiff references (same-shape parity targets): `TextClassifierModel<T>` (`src/Nivara/AutoDiff/Nn/TextClassifierModel.cs`), `ConvTextClassifierModel<T>` (`samples/Nivara.Samples/ConvTextClassifierModel.cs`), `TokenClassifierModel<T>` (`samples/Nivara.Samples/TokenClassifierModel.cs`).
- **F32 only** (#1274). No bf16/fp16, no narrow storage/loaders, no native-weight path.
- **Not a release claim / no release certification.** Status remains `Supported (best-effort / documented limits)` in `docs/SILK-PARITY.md`.
- End-to-end sample/CLI CPU↔Silk *parity* gate is **not applicable** as a release claim: NivaraClassifier is a demo/sample (no checkpoint/model-id parity contract, no CPU↔Silk numeric parity oracle in CLI). Component GPU-gated tests are the parity evidence (identical weights, CPU AutoDiff reference). Sample `--silk` commands are demo/smoke only (human-run), not parity gates.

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

## Human-run demo smoke (not parity gate, optional)

NivaraClassifier `--silk` demo smoke (captures only when actually run):

```bash
dotnet run --project samples/NivaraClassifier -c Release -- --command train --silk --epochs 1 --mode linear --num-samples 64 --save <tmp>
dotnet run --project samples/NivaraClassifier -c Release -- --command predict --silk --load <tmp> --mode linear --text "this is great"
# optional conv
dotnet run --project samples/NivaraClassifier -c Release -- --command train --silk --epochs 1 --mode conv --num-samples 64 --save <tmp>
```

Expected: exit 0, finite loss/metrics/prediction. Not a CPU↔Silk numeric parity claim.

## Canonical metadata (captured run)

| Field | Value |
|---|---|
| Matrix row / claim | GPU text classifiers (conv/linear/token), inference + training-adjacent; F32-only; best-effort (no release claim) |
| Evidence type | NUnit GPU component parity tests (automated, GPU-gated) + optional human-run demo smoke (not parity gate; not run) |
| Command / filter | `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GpuTextConvClassifierTests|FullyQualifiedName~GpuTextLinearClassifierTests|FullyQualifiedName~GpuTokenClassifierTests" --logger "trx;LogFileName=gpu-text-classifiers.trx" --results-directory release/vCurrent/silk-parity-evidences/gpu-text-classifiers` |
| Date / commit / branch | 2026-12-14T05:20:30Z / `4eb4ad7edf16e4c8c8cb600131c1b809185e5979` / `iceman/1837` |
| Environment (OS/.NET/GPU/OpenCL driver-runtime) | Windows 10.0.26300 / .NET 11.0.101 / Intel(R) Graphics / driver 32.0.101.8991 (2026-08-24) |
| Model/checkpoint provenance | N/A (synthetic/random weights in tests; demo sample data; no real checkpoint contract) |
| Config | F32 only; test-defined batch/seq/epochs (see test sources) |
| Artifacts | `release/vCurrent/silk-parity-evidences/gpu-text-classifiers/gpu-text-classifiers.trx`, `release/vCurrent/silk-parity-evidences/gpu-text-classifiers/gpu-text-classifiers.log` |
| Result | **PASS** — 17 passed, 0 failed, 0 skipped, 3 s (Nivara.Tests.dll net11.0) |
| Limits | Device-specific; not universal certification; no bf16/fp16/native/narrow; no end-to-end CLI parity gate (not applicable); no release-certified claim. NivaraClassifier demo smoke not run in this capture. |

## Notes

- Captured run is local device evidence only (not CI, not a release claim).
- Do not upgrade SILK-PARITY status to "Supported (release claim)" without release-scope evidence/bundle and explicit claim boundary.
