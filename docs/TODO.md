# Issue #1859 — Full narrow/quant/native support for GPU text classifiers (max scope)

## GitHub issues log

- [ ] #1859 — continue implementation on PR #1972 (user-directed)

## Problem
User requested full narrow+quant+native support for GPU text classifiers (GpuTextLinear/Conv/TokenClassifier). Current state: F32-only runtime, no narrow weight ingest, no quantized weights, no native binary weight format.

## Grounded facts
- Classifiers are f32 OpenCL kernels (GEMM, embedding gather/pool, Adam). SilkRuntime supports f32 buffer alloc/upload/download; narrow types exist in other model paths.
- SilkWeightQuantization exists (Int8Block32/Int4Block32/Q4K) for other runners.
- No classifier binary/native weight format exists.

## Decisions (G1) - proceed with honest scoped slices
- **Narrow (BF16/FP16):** add real narrow weight ingest APIs (`SetWeights`/`SetWeightsCpuLayout` overloads accepting `Half[]`/`BFloat16[]`) that convert to f32 for the existing f32 compute path ("narrow storage ingest, f32 compute"). Expose precision selection in parity/CLI as accepted input dtypes for weight ingest (f32/bf16/fp16) while compute remains f32; reject unsupported runtime compute claims. (True bf16/fp16 compute kernels would require new OpenCL kernels - tracked as follow-up only if needed; this slice is real and honest.)
- **Quant:** add weight-only int8 block-32 quantization for classifier weight payloads (quantize on set/export, dequantize-to-f32 on load/upload) using a simple classifier-owned quant format; no fake int8 GEMM kernel.
- **Native format:** add versioned binary classifier weight bundle (`.ntcw`/`NivaraTextClassifierWeights`) save/load for the 3 classifier shapes (embedding + fc/conv weights), supporting f32 and quantized payloads. This is the native binary format.

## Planned changes
1. Add narrow weight ingest overloads (Half/BF16) to 3 GPU classifiers + tests.
2. Add binary weight bundle format save/load + tests.
3. Add weight-only int8 block quantization encode/decode for classifier weights + tests.
4. Wire parity/CLI to exercise narrow ingest / quantized/native bundle round-trip.
5. Update docs/contracts.

## Verification
- build, format, targeted tests, GPU parity.

## Commits
- plan, narrow ingest, native format, quant, wiring/docs, TODO removal
