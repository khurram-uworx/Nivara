# Issue #1859 — Full narrow/quant/native support for GPU text classifiers (max scope, A)

## GitHub issues log

- [ ] #1859 — continue implementation on PR #1972 (user-directed, option A: absolute every-op kernels)

## Problem
User requested full narrow+quant+native support for GPU text classifiers (`GpuTextLinearClassifier`, `GpuTextConvClassifier`, `GpuTokenClassifier`). Prior PR state was F32-only with explicit N/A.

## Scope (confirmed by human: A)
Absolute every-op kernels/paths: BF16 + FP16 + F32 + weight-only INT8 block32 quantized storage/compute path where applicable, plus native binary weight format. No silent fallback. Breaking API ok.

## Planned changes
1. Add classifier dtype/quant model + native versioned binary weight bundle (`.ntcw`) save/load for all 3 classifiers (f32/bf16/fp16 payloads; quantized payload metadata).
2. Add Silk narrow/quant kernel variants needed by classifier ops (embed gather/sum, emb scatter add, reductions, relu backward, gemm tn/nt, conv1d fwd/bwd, maxpool fwd/bwd, adam/sgd update variants) for BF16/FP16 and INT8-weight dequant paths.
3. Rework `GpuTextLinearClassifier` to support f32/bf16/fp16 (+ quantized weight storage path) for every op (forward+backward+optimizer+export/import).
4. Rework `GpuTextConvClassifier` same.
5. Rework `GpuTokenClassifier` same.
6. Update `NivaraClassifier` CLI/parity to exercise dtype/quant/native bundle; update docs/SILK-PARITY evidence/contracts; add/adjust tests.
7. G2 review and remove TODO.

## Blast radius
- `src/Nivara.Extensions/Silk/{GpuTextLinearClassifier,GpuTextConvClassifier,GpuTokenClassifier,SilkKernels,SilkRuntime,SilkLauncher}.cs` (+ new classifier weight-format/helper types)
- `samples/NivaraClassifier/Program.cs`, `samples/Nivara.Samples/ConvTextClassifierModel.cs` (minor)
- tests: GPU classifier tests, SilkParityContractGateTests, docs tests/pins
- docs: SILK-PARITY*.md, samples/NivaraClassifier/README.md, release evidence manifest

## Verification
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- targeted build/tests (ask before running tests)
- GPU-gated classifier tests on real OpenCL
- parity command smoke for f32 and narrow/quant/native paths

## Commits
- plan (this)
- infra/format/kernels slices
- linear/conv/token classifier rewrites
- cli/docs/tests
- remove TODO
