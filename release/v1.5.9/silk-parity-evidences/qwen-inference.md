# Qwen2.5 (causal LM) Silk parity evidence (staging)

Status: **staging / not a release claim**. This file is mutable staging under `release/vCurrent/` (promote to `release/vX.Y.Z/` before release cut; versioned release folders are immutable).

Issue: #1861 (SmolLM/Qwen: complete real-checkpoint CLI mode-gated CPU/Silk parity + release evidence)
Related: #1589, #1607, #1834, #1569

## Claim boundary (explicit)

- Surface: `NivaraInference qwen` modes `default/tools/benchmark/profile/distill` (Silk) and CPU equivalents; plain prompt path supported. Precision matrix per `SupportMatrix`/`SmolLmQwenParityMatrix`: f32/native accepted (bf16 native path via BF16 storage/F32 compute as documented); bf16 CPU rejected for default/tools/profile (benchmark/distill only where allowed); fp16 rejected.
- Knobs: `--quantization int8` (CPU+Silk block-32; env `NIVARA_QUANT_INT8` opt-in), `--quantization int4` Silk-only, `--flash-decode on/off` + `--flash-decode-kv-chunk <n>` Silk-only, KV-cache on by default; `--no-kv-cache` allowed for tools/default path only (not benchmark/profile/distill).
- **Not a release claim / no release certification.** Status remains `Supported (best-effort / documented limits)` in `docs/SILK-PARITY.md`. Promotion requires a complete human-run OpenCL device/driver evidence bundle with real checkpoints.

## Evidence (automated; local GPU/checkpoint gated)

| Test / gate | Category | What it proves | Boundary |
|---|---|---|---|
| `tests/Nivara.Tests/Qwen/SilkQwenRealCheckpointParityTests.cs` | `Gpu` | Real-checkpoint CPU<->Silk greedy decode token parity (f32, BF16/native) + prefill logit tolerance; flash-decode off/on (kv-chunk 64/256) token identity; INT8 block-32 CPU-vs-Silk greedy token parity. | Requires local OpenCL + `samples/data/qwen2.5-0.5b-instruct` (config/tokenizer/model). `Assert.Ignore` when absent. Not CI. Device/checkpoint-specific. |
| `tests/Nivara.Tests/Qwen/SilkQwenParityTests.cs` / `SilkQwenBf16ParityTests.cs` / `SilkQwenKvCacheTests.cs` | `Gpu` (+ one Performance) | Synthetic CPU<->Silk prefill/cached/greedy/BF16 parity; KV-cache on/off token identity; flash-decode on finite-output smoke; INT8 env opt-in finite-output smoke. | Synthetic weights; OpenCL-gated. |
| `tests/Nivara.Tests/Qwen/SilkQwenToolsWeatherLoopTests.cs` | `Gpu` | Real-checkpoint Silk tool-loop acceptance smoke (weather tool). | Real checkpoint + OpenCL; acceptance smoke, not release certification. |
| `tests/Nivara.Tests/Gpu/SilkCliParitySmokeTests.cs` (Qwen cases) | `Gpu`,`Performance` | Paired CPU/Silk synthetic smoke (benchmark/profile, bf16/native, flash-decode on+kv-chunk, INT8); real-checkpoint Silk/CPU tools smoke and Silk distill smoke when checkpoint present; loud-rejection cases (fp16, kv-chunk without flash-decode on). JSON schema v2 metadata includes commit/branch/tag, OS/.NET SDK/runtime, machine/CPU, GPU/OpenCL driver, checkpoint hash/provenance, per-case parity. | CLI end-to-end exit/signal. Real-checkpoint cases skip when absent. Not a perf/release claim. |
| `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` (`NivaraInference_SmolLmQwenParityMatrix_*`) | (default CI) | Canonical mode/config matrix matches `SupportMatrix`/CLI modes and README. | Static contract; no OpenCL/checkpoints. |

## Human-run capture (required for release-claim promotion)

```bash
cmd /c release\silk-cli-parity-smoke.cmd Current
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkQwenRealCheckpointParityTests|FullyQualifiedName~SilkQwenParityTests|FullyQualifiedName~SilkQwenBf16ParityTests|FullyQualifiedName~SilkQwenKvCacheTests|FullyQualifiedName~SilkQwenToolsWeatherLoopTests" --logger "trx;LogFileName=qwen-silk-parity.trx" --results-directory release\vCurrent
```

## Canonical metadata (no device capture in this PR)

| Field | Value |
|---|---|
| Matrix row / claim | Qwen2.5-0.5B causal LM (NivaraInference default/tools/benchmark/profile/distill, Silk) - best-effort, not release claim |
| Evidence type | Automated GPU-gated real-checkpoint + synthetic parity tests + CLI smoke (v2 metadata). No new OpenCL device capture in this PR. |
| Date / commit / branch | 2026-12-19 / see PR commit / `khurram/1861` |
| Environment | Not captured (no local OpenCL). Required for promotion: OS, .NET SDK (`global.json`), CPU/GPU model, OpenCL driver/runtime. |
| Model/checkpoint provenance | Local `samples/data/qwen2.5-0.5b-instruct/model.safetensors` + tokenizer/config (not committed). Capture SHA256/provenance in smoke JSON when running. |
| Config | f32/bf16/native; flash-decode off/on (kv-chunk 64/256); INT8 block-32; max_new_tokens=8 (real-checkpoint tests) / CLI paths. |
| Artifacts | This staging manifest; smoke script outputs `silk-cli-parity-smoke.{trx,log,json}` (schema v2) when captured. No device artifact captured in this PR. |
| Limits | No OpenCL capture in this PR; local-checkpoint/GPU-gated tests ignored on machines without prerequisites; not universal certification; no throughput parity claim; distill parity remains smoke/contract bounded. |
