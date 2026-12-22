# EmbeddingGemma2 (text embedder) Silk parity evidence (staging)

Status: **staging / not a release claim**. This file is mutable staging under `release/vCurrent/` (promote to `release/vX.Y.Z/` before release cut; versioned release folders are immutable).

Issue: #1858 (full Silk parity; device-resident default + explicit host-resident opt-in)
Related: #1696, #1703, #1736, #1834, #1837, #1839

## Claim boundary (explicit)

- Surface: `Nivara.Silk.SilkEmbeddingGemma2Session` (public) / `SilkEmbeddingGemma2TextRunner` (internal) (`src/Nivara.Extensions/Silk/`); CPU reference `Nivara.AI.EmbeddingGemma2CpuSession` / `EmbeddingGemma2CpuTextEncoder` (`src/Nivara.Extensions/AI/`); NivaraInference mode `embeddinggemma2` (default/benchmark, CPU+Silk).
- **Default path (`DeviceResident`, full Silk):** GEMM, RMSNorm, RoPE application, bidirectional GQA, GELU-tanh, per-head RMSNorm, PLE slice/norm, multiply/scale, masked mean-pool, embedding lookup + embed scale, and final L2 normalization run on Silk/OpenCL kernels (real `SilkRuntime` required). The embedding table is uploaded to device at init (~262k*vocab*768*4 bytes, ~768 MB f32 for the 270M 262k-vocab model), which is real memory pressure on shared-memory iGPU targets; allocation/init failure is loud (no silent fallback).
- **Explicit opt-in (`HostResident`, memory-saving hybrid):** embedding lookup + embed scale and final L2 normalization remain CPU-side; the rest of the forward runs on Silk/OpenCL kernels. This is a documented consumer choice, not a silent fallback.
- RoPE cos/sin tables are CPU-built once at init for `maxSeqLen` and uploaded/cached as device buffers (no CPU trig in the forward path).
- **Scope/limits:** pooled 768-dim output only; batch=1 only; F32-only (no narrow/native precision path, no quant/flash-decode/LoRA). Not a blanket release claim; evidence is device/checkpoint-specific.
- **Not a release claim / no release certification.** Status remains `Supported (best-effort / documented limits)` in `docs/SILK-PARITY.md`.

## Evidence (automated GPU-gated; not CI)

| Test | Category | What it proves | Boundary |
|---|---|---|---|
| `tests/Nivara.Tests/Gpu/SilkEmbeddingGemma2ParityTests.cs` (`ForwardPooled_MatchesCpuReference`, `ForwardPooled_HostResident_MatchesCpuReference`) | `Gpu` | Synthetic CPU `EmbeddingGemma2CpuTextEncoder` vs Silk `SilkEmbeddingGemma2TextRunner` pooled parity for both `DeviceResident` (default full Silk) and explicit `HostResident` opt-in (tiny config, pooled 768-dim contract, abs `1e-3f`) | Synthetic fixture; local OpenCL required; `Assert.Ignore` when unavailable; excluded CI/CD/RR |
| `tests/Nivara.Tests/Gpu/SilkEmbeddingGemma2RealCheckpointParityTests.cs` (`EmbeddingGemma2_RealCheckpoint_CpuVsSilk_PooledEmbeddingParity`) | `Gpu` | Real-checkpoint CPU vs Silk pooled embedding parity (dim=768, finite, L2 norm ~1.0, scaled residual `max(|cpu-silk|/(1+|cpu|)) <= 1e-3`, cosine >= 0.999; prints SHA256/revision/cosine matrices) | Local OpenCL + local checkpoint required; `Assert.Ignore` when unavailable; excluded CI/CD/RR; device/checkpoint-specific |
| `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` (`EmbeddingGemma2_AcceptedModes_ReachDispatch`) | (normal) | CLI dispatch surface accepts supported embeddinggemma2 mode/flag combos and reaches Gemma dispatch | CLI contract only; no model/GPU required; not numeric parity |
| `tests/Nivara.Tests/Gpu/SilkCliParitySmokeTests.cs` (`EmbeddingGemma2_RealCheckpoint_Silk_Default_Smoke`, `EmbeddingGemma2_RealCheckpoint_Silk_Benchmark_Smoke`) | `Gpu` | Real CLI end-to-end smoke on Silk (`--silk` default/benchmark): exit 0, no fatal output, expected signal | **Checkpoint-gated exit/signal smoke only; not numeric CPU↔Silk parity.** Requires local OpenCL + local checkpoint; skipped when absent. |

Commands (local OpenCL machine):

```bash
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkEmbeddingGemma2ParityTests|FullyQualifiedName~SilkEmbeddingGemma2RealCheckpointParityTests"
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkCliParitySmokeTests.EmbeddingGemma2_RealCheckpoint_Silk_Default_Smoke|FullyQualifiedName~SilkCliParitySmokeTests.EmbeddingGemma2_RealCheckpoint_Silk_Benchmark_Smoke"
# or capture script (writes silk-cli-parity-smoke.{trx,log,json}):
cmd /c release\silk-cli-parity-smoke.cmd Current
```

## Human-run end-to-end / perf capture (when capturing evidence)

```bash
dotnet run --project samples/NivaraInference -c Release -- embeddinggemma2
dotnet run --project samples/NivaraInference -c Release -- embeddinggemma2 --silk
dotnet run --project samples/NivaraInference -c Release -- embeddinggemma2 benchmark
dotnet run --project samples/NivaraInference -c Release -- embeddinggemma2 --silk benchmark
```

Torch reference (cosine-matrix smoke, not HF raw-forward parity gate; requires Python/transformers `embedding_gemma2` support):

```bash
python samples/NivaraInference/Python/embeddinggemma2_benchmark.py --model-dir samples/data/embeddinggemma2
```

## Canonical metadata (recorded local run; pre-#1858 hybrid path)

This section records the local evidence already documented in `docs/SILK-PARITY-EVIDENCE.md` / issue #1703/#1736. It was captured on the pre-#1858 permanent-hybrid path (CPU embedding lookup/scale + CPU final L2 norm). #1858 moved the default to full device-side execution (`DeviceResident`) and kept the hybrid as explicit `HostResident`; **fresh device-resident evidence capture is still required** for a release claim.

| Field | Value |
|---|---|
| Matrix row / claim | EmbeddingGemma2 text embedder (pooled 768-dim), CPU+Silk; F32-only; best-effort (no release claim) |
| Evidence type | GPU-gated synthetic CPU↔Silk parity + GPU-gated real-checkpoint CPU↔Silk parity (automated tests, local device/checkpoint). Torch reference = cosine-matrix smoke only. No new post-#1858 capture in this PR. |
| Date / device / OS / .NET | 2026-12-07 / Intel(R) Iris(R) Xe Graphics (local) / Windows 10.0.26200 / .NET 11.0.100 |
| Model/checkpoint provenance | `google/embeddinggemma-2` (local, not committed) under `samples/data/embeddinggemma2` (`config.json`, `model.safetensors`, `tokenizer.model`); pinned HF revision `f9972ac22e696a105c482202646979e33e4b5a1e`; `model.safetensors` SHA256 `197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79` |
| Config | max_seq_len 512; 4 fixed SearchDocument-prompted sentences (real-checkpoint parity test); F32; pooled 768-dim output |
| Parity result (recorded, pre-#1858 hybrid path) | PASS (local OpenCL+checkpoint). dim=768, finite, L2 norm ~1.0, scaled residual `max(|cpu-silk|/(1+|cpu|)) <= 1e-3`, cosine >= 0.999 (cosine 1.000000 reported for 4 fixed SearchDocument sentences). |
| Perf result (recorded, same machine, pre-#1858 hybrid path) | Torch 1559.2 ms/sentence, Nivara CPU 3947.9 ms/sentence, Nivara Silk 1095.2 ms/sentence (3 iters x 4 sentences, same prompt/profile). Device-specific; not a release perf claim. |
| Artifacts | This staged manifest. Original captured raw log/artifact was not retained in `release/vCurrent/` after cleanup; rerun the commands above on a local OpenCL+checkpoint machine to regenerate. |
| Limits | Device/checkpoint-specific; not universal certification; no consolidated device/driver release-evidence bundle; CLI smoke is checkpoint-gated exit/signal only (not numeric CPU↔Silk parity); recorded numbers are pre-#1858 hybrid-path capture — fresh device-resident capture still needed. |

## Notes

- #1858 removed the *permanent/forced* hybrid: default is full device-side (`DeviceResident`), and `HostResident` is an explicit memory-saving opt-in (not a silent fallback). Do not describe the hybrid as the only path.
- Do not upgrade SILK-PARITY status to "Supported (release claim)" without release-scope evidence/bundle and explicit claim boundary.
