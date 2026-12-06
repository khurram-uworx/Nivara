using Nivara.AI;

namespace Nivara.Silk;

/// <summary>
/// EmbeddingGemma-2 text-only (270M) forward behind the Silk session API.
/// Correctness-first: currently delegates to the CPU reference encoder (preserved for parity) while
/// device-kernel execution is implemented incrementally. Primary output is pooled 768-dim vectors.
/// </summary>
internal sealed class SilkEmbeddingGemma2TextRunner : IDisposable
{
    readonly EmbeddingGemma2CpuTextEncoder cpu;
    readonly SilkRuntime? runtime;

    public SilkEmbeddingGemma2TextRunner(
        SilkRuntime? runtime,
        EmbeddingGemma2TextConfig config,
        Dictionary<string, (float[] Data, int[] Shape)> tensors,
        int maxSeqLen)
    {
        this.runtime = runtime;
        cpu = new EmbeddingGemma2CpuTextEncoder(config, tensors, maxSeqLen);
    }

    /// <summary>Returns pooled embeddings (batch * embeddingDim).</summary>
    public float[] ForwardPooled(int[] inputIds, float[] attentionMask, int batch, int seqLen)
    {
        // TODO(#1696): device-kernel path (GEMM/RMSNorm/attention/RoPE on OpenCL). CPU reference preserved for parity.
        _ = runtime;
        return cpu.ForwardPooled(inputIds, attentionMask, batch, seqLen);
    }

    public void Dispose()
    {
        // runtime is owned by session
    }
}
