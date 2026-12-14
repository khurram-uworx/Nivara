# EmbeddingGemma2 (text embedder) Silk parity evidence (staging)

Status: **staging / not a release claim**. This file is mutable staging under `release/vCurrent/` (promote to `release/vX.Y.Z/` before release cut; versioned release folders are immutable).

Issue: #1839 (Silk parity: EmbeddingGemma2 hybrid CPU/Silk contract and remaining evidence gaps)
Related: #1696, #1703, #1736, #1834, #1837

## Claim boundary (explicit)

- Surface: `Nivara.Silk.SilkEmbeddingGemma2Session` (public) / `SilkEmbeddingGemma2TextRunner` (internal) (`src/Nivara.Extensions/Silk/`); CPU reference `Nivara.AI.EmbeddingGemma2CpuSession` / `EmbeddingGemma2CpuTextEncoder` (`src/Nivara.Extensions/AI/`); NivaraInference mode `embeddinggemma2` (default/benchmark, CPU+Silk).
- **Hybrid CPU/Silk contract (permanent, documented):** GEMM, RMSNorm, RoPE application, bidirectional GQA, GELU-tanh, per-head RMSNorm, PLE slice/norm, multiply/scale, masked mean-pool, and embedding-projection GEMM run on Silk/OpenCL kernels (real `SilkRuntime` required). Embedding lookup + embed scale and final L2 normalization remain intentionally CPU-side (~512 MB f32 vocab embedding table makes device residency impractical on shared-memory iGPU targets; final norm is 768 downloaded floats and no device reduce-sumsq kernel exists). RoPE cos/sin tables are CPU-built once at init for `maxSeqLen` and uploaded/cached as device buffers (no CPU trig in the forward path).
- **Scope/limits:** pooled 768-dim output only; batch=1 only; F32-only (no narrow/native precision path, no quant/flash-decode/LoRA). Not a blanket release claim; evidence is device/checkpoint-specific.
- **Not a release claim / no release certification.** Status remains `Supported (best-effort / documented limits)` in `docs/SILK-PARITY.md`.

## Evidence (automated GPU-gated; not CI)

| Test | Category | What it proves | Boundary |
|---|---|---|---|
| `tests/Nivara.Tests/Gpu/SilkEmbeddingGemma2ParityTests.cs` (`ForwardPooled_MatchesCpuReference`) | `Gpu` | Synthetic CPU `EmbeddingGemma2CpuTextEncoder` vs Silk `SilkEmbeddingGemma2TextRunner` pooled parity (tiny config, pooled 768-dim contract, abs `1e-3f`) | Synthetic fixture; local OpenCL required; `Assert.Ignore` when unavailable; excluded CI/CD/RR |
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

## Canonical metadata (recorded local run; no new capture in this PR)

This section records the local evidence already documented in `docs/SILK-PARITY-EVIDENCE.md` / issue #1703/#1736. No new device capture was performed for #1839.

| Field | Value |
|---|---|
| Matrix row / claim | EmbeddingGemma2 text embedder (pooled 768-dim), CPU+Silk hybrid OpenCL; F32-only; best-effort (no release claim) |
| Evidence type | GPU-gated synthetic CPU↔Silk parity + GPU-gated real-checkpoint CPU↔Silk parity (automated tests, local device/checkpoint). Torch reference = cosine-matrix smoke only. No new capture in this PR. |
| Date / device / OS / .NET | 2026-12-07 / Intel(R) Iris(R) Xe Graphics (local) / Windows 10.0.26200 / .NET 11.0.100 |
| Model/checkpoint provenance | `google/embeddinggemma-2` (local, not committed) under `samples/data/embeddinggemma2` (`config.json`, `model.safetensors`, `tokenizer.model`); pinned HF revision `f9972ac22e696a105c482202646979e33e4b5a1e`; `model.safetensors` SHA256 `197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79` |
| Config | max_seq_len 512; 4 fixed SearchDocument-prompted sentences (real-checkpoint parity test); F32; pooled 768-dim output |
| Parity result (recorded) | PASS (local OpenCL+checkpoint). dim=768, finite, L2 norm ~1.0, scaled residual `max(|cpu-silk|/(1+|cpu|)) <= 1e-3`, cosine >= 0.999 (cosine 1.000000 reported for 4 fixed SearchDocument sentences). |
| Perf result (recorded, same machine) | Torch 1559.2 ms/sentence, Nivara CPU 3947.9 ms/sentence, Nivara Silk 1095.2 ms/sentence (3 iters x 4 sentences, same prompt/profile). Device-specific; not a release perf claim. |
| Artifacts | This staged manifest. Original captured raw log/artifact was not retained in `release/vCurrent/` after cleanup; rerun the commands above on a local OpenCL+checkpoint machine to regenerate. |
| Limits | Device/checkpoint-specific; not universal certification; no consolidated device/driver release-evidence bundle; CLI smoke is checkpoint-gated exit/signal only (not numeric CPU↔Silk parity); no new capture in this PR. |

## Notes

- Hybrid boundary is a permanent documented contract for this surface (rationale above); do not describe it as a temporary gap without a scoped follow-up issue and product-target change.
- Do not upgrade SILK-PARITY status to "Supported (release claim)" without release-scope evidence/bundle and explicit claim boundary.
