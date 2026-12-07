# EmbeddingGemma2 inference evidence (issue #1703)

## Scope

Real-checkpoint CPU↔Silk parity/correctness gate and perf evidence for EmbeddingGemma-2-270m text embeddings.

- Model: `google/embeddinggemma-2` (text-only, 768-dim pooled embedding)
- Pinned HF revision (from local HF download metadata): `f9972ac22e696a105c482202646979e33e4b5a1e`
- `model.safetensors` SHA256: `197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79`
- Profile: `SearchDocument` prompt (`title: none | text: {content}`), mean pooling, L2 normalize, max seq len 512
- Correctness gate: `tests/Nivara.Tests/Gpu/SilkEmbeddingGemma2RealCheckpointParityTests.cs` (`[Category("Gpu")]`, ignores when OpenCL/checkpoint missing)

## Environment

- Date: 2026-12-07 14:19:33 +05:00
- Commit: `986f0fd03b6c030d30cdadf74f4233fee8fe1118` (branch `khurram/1703`, local working state at capture time)
- OS: Microsoft Windows 10.0.26200
- .NET SDK: 11.0.100
- GPU: Intel(R) Iris(R) Xe Graphics
- Checkpoint location (local, not committed): `samples/data/embeddinggemma2` (HF `google/embeddinggemma-2`)

## CPU↔Silk parity (real checkpoint, correctness gate)

Command:

```powershell
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkEmbeddingGemma2RealCheckpointParityTests" --logger "console;verbosity=detailed"
```

Result: **Passed** (1/1, ~31s)

Captured output (from test):

```text
model_id: google/embeddinggemma-2
revision: f9972ac22e696a105c482202646979e33e4b5a1e
model.safetensors.sha256: 197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79
max_seq_len: 512
[0] cpu_norm=1.000000 silk_norm=1.000000 cosine=1.000000
[1] cpu_norm=1.000000 silk_norm=1.000000 cosine=1.000000
[2] cpu_norm=1.000000 silk_norm=1.000000 cosine=1.000000
[3] cpu_norm=1.000000 silk_norm=1.000000 cosine=1.000000
CPU cosine matrix:
1.0000 0.5799 0.5887 0.5804
0.5799 1.0000 0.5882 0.8748
0.5887 0.5882 1.0000 0.5826
0.5804 0.8748 0.5826 1.0000
Silk cosine matrix:
1.0000 0.5799 0.5887 0.5804
0.5799 1.0000 0.5882 0.8748
0.5887 0.5882 1.0000 0.5826
0.5804 0.8748 0.5826 1.0000
```

Gate assertions: dim=768, all finite, L2 norm ~1.0 (±1e-3), per-vector scaled residual <= 1e-3, CPU↔Silk cosine >= 0.999.

## Perf artifact (real checkpoint)

Commands (human-run / captured on local machine):

```powershell
# Nivara CPU
dotnet run --project samples/NivaraInference -c Release -- embeddinggemma2 benchmark

# Nivara Silk/OpenCL
dotnet run --project samples/NivaraInference -c Release -- embeddinggemma2 --silk benchmark

# Torch reference (requires transformers/sentence-transformers support for embedding_gemma2)
python samples/NivaraInference/Python/embeddinggemma2_benchmark.py --model-dir samples/data/embeddinggemma2 --warmup 1 --iterations 3
```

| Backend | Avg / sentence | Iterations | Notes |
|---|---:|---:|---|
| Nivara CPU | 3947.9 ms | 3 iters x 4 sentences | `SearchDocument` prompt, max seq 512, mean pool + L2 norm |
| Nivara Silk/OpenCL (Intel Iris Xe Graphics) | 1095.2 ms | 3 iters x 4 sentences | Hybrid OpenCL path (device kernels + CPU glue), same prompt/profile |
| Torch float32 CPU (reference, sentence-transformers/transformers) | 1559.2 ms | 3 iters x 4 sentences | Same 4 sentences/prompt/max seq 512, float32 CPU, `samples/NivaraInference/Python/embeddinggemma2_benchmark.py` after upgrading transformers to support `embedding_gemma2`. Cosine matrix matched Nivara. |

Nivara CPU/Silk cosine matrix (benchmark output, identical):

```text
  1.0000   0.5799   0.5887   0.5804 
  0.5799   1.0000   0.5882   0.8748 
  0.5887   0.5882   1.0000   0.5826 
  0.5804   0.8748   0.5826   1.0000 
```

## CPU-glue decision (#1736)

- **Embedding lookup + embed scale:** intentionally CPU-side. The token embedding table is ~512 MB f32 for the 262k-vocab model (`VocabSize*HiddenSize*4`), so device residency is impractical on shared-memory iGPU targets; the per-call copy is only `seqLen*hidden` floats and remains a fused CPU loop.
- **RoPE cos/sin tables:** CPU-built once at init for `maxSeqLen` and uploaded/cached as device buffers (no CPU trig in the forward path). The rotary kernel indexes by `posId * halfDim`, so the maxSeqLen table is valid for any `seqLen <= maxSeqLen`.
- **Final L2 normalization:** intentionally CPU-side (768 downloaded floats; no device reduce-sumsq kernel; negligible cost vs forward).

Perf impact: no agent-run before/after benchmark was captured in #1736 (benchmarks are human-run). RoPE precompute moves one-time CPU trig from first forward to init; embedding lookup and final L2 norm are unchanged. Re-measure on the same machine/protocol before claiming any perf delta.

## Limits / claim boundary

- Device-specific evidence (Intel Iris Xe Graphics, Windows 10.0.26200, .NET 11.0.100). Not a universal performance/certification claim.
- Correctness gate is CPU↔Silk parity on this real checkpoint; not a bit-identical claim.
- Torch reference was captured after upgrading local transformers to a version that recognizes `embedding_gemma2`; absolute perf is machine/runtime-dependent (compare only like-for-like on same machine).
- Perf is not a CI gate; rerun with the same commands and record machine/device/driver/commit metadata.
- **Release artifact status:** staged in `release/vCurrent/` (mutable). Promote to a versioned `release/vX.Y.Z/` folder when the relevant release is cut, keeping model/revision/hash, device/driver/OS/SDK/commit, commands, and raw outputs.
