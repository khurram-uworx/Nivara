using Nivara.AutoDiff.Nn;
using System.Diagnostics;

namespace Nivara.Silk;

/// <summary>
/// SmolLM (Llama-family causal LM) forward through the hand-authored OpenCL kernels, F32 only.
/// Mirrors <c>LlamaForCausalLM&lt;T&gt;</c> / <see cref="LlamaDecoderBlock{T}"/> operation
/// for operation. Prefill-only (no KV cache): generation runs the full forward each step, matching
/// the CPU cache-free path.
/// </summary>
public sealed partial class SilkQwenGpuRunner : IDisposable
{
    readonly SilkRuntime runtime;
    readonly QwenSilkConfig config;
    readonly int hiddenDim;
    readonly int intermediateDim;
    readonly int numHeads;
    readonly int numKvHeads;
    readonly int headDim;
    readonly int qDim;
    readonly int kvDim;
    readonly float eps;
    readonly float scale;
    readonly int maxPos;
    readonly float ropeTheta;
    readonly int seqCap;
    readonly int vocabSize;

    readonly nint tokEmb;
    readonly bool bf16Weights;
    readonly bool f16Weights;
    nint tokEmbInt8;
    nint tokEmbInt8Scale;
    int tokEmbInt8NumBlocks;
    readonly bool int8Weights;
    nint tokEmbInt4;
    nint tokEmbInt4Scale;
    int tokEmbInt4NumBlocks;
    readonly bool int4Weights;
    readonly bool q4kWeights;
    readonly Dictionary<string, (nint Buffer, long ByteLength)>? q4kRawBuffers;
    readonly nint finalNormW;
    readonly LayerWeights[] layers;

    readonly RotaryEmbedding<float> rotary;
    SilkRuntime.SilkBuffer cosBuf;
    SilkRuntime.SilkBuffer sinBuf;
    int ropeTableRows;

    SilkRuntime.SilkBuffer x;
    SilkRuntime.SilkBuffer normed;
    SilkRuntime.SilkBuffer q;
    SilkRuntime.SilkBuffer k;
    SilkRuntime.SilkBuffer v;
    SilkRuntime.SilkBuffer context;
    SilkRuntime.SilkBuffer projected;
    SilkRuntime.SilkBuffer gate;
    SilkRuntime.SilkBuffer up;
    SilkRuntime.SilkBuffer mlp;
    SilkRuntime.SilkBuffer idsBuf;
    SilkRuntime.SilkBuffer posIdsBuf;

    int[]? posIdHost;
    int[]? tokenIdHost;

    // Reused logits device buffer for ForwardCachedArgmax (avoids per-token Allocate/Release).
    SilkRuntime.SilkBuffer logitsBuf;
    // KV cache (device, per layer). Capacity = seqCap positions.
    readonly nint[] kCache;
    readonly nint[] vCache;
    int cachedLen;

    // Device-side argmax partial buffers (#663).
    nint partialArgmaxIdx;
    nint partialArgmaxVal;
    int argmaxGroups;

    // LoRA inference slots (optional). A/B are F32 device buffers.
    int loraRank;
    float loraScale;
    nint loraTmpBuf; // [maxSeqLen, rank]
    nint loraOutBuf; // [maxSeqLen, maxOutDim]

    // Flash-decode (kv-split + reduction, #1497). Partial buffers are sized on demand.
    readonly SilkFlashDecodeMode flashDecodeMode;
    readonly int flashDecodeKvChunkSize;
    SilkRuntime.SilkBuffer flashPartialMx;
    SilkRuntime.SilkBuffer flashPartialSum;
    SilkRuntime.SilkBuffer flashPartialAccv;

    // Decode profiling (opt-in). Enabled only for diagnostic runs; normal path is unchanged.
    int profileTokens;
    int profileDispatches;
    int profileCopies;
    double profileEmbedMs;
    double profileQkvMs;
    double profileRotaryMs;
    double profileCacheCopyMs;
    double profileAttentionOProjMs;
    double profileMlpMs;
    double profileFinalNormLmHeadMs;
    double profileArgmaxMs;

    /// <summary>Enables per-phase decode profiling. When true, each profiled decode token records
    /// wall-clock phase timings with <see cref="SilkRuntime.Finish"/> boundaries and accumulates
    /// dispatch/copy counts.</summary>
    public bool ProfilingEnabled { get; set; }

    /// <summary>Clears accumulated decode profiling counters.</summary>
    public void ResetDecodeProfile()
    {
        profileTokens = 0;
        profileDispatches = 0;
        profileCopies = 0;
        profileEmbedMs = 0;
        profileQkvMs = 0;
        profileRotaryMs = 0;
        profileCacheCopyMs = 0;
        profileAttentionOProjMs = 0;
        profileMlpMs = 0;
        profileFinalNormLmHeadMs = 0;
        profileArgmaxMs = 0;
    }

    /// <summary>Returns the accumulated decode profiling snapshot.</summary>
    public SilkDecodeProfile GetDecodeProfile() => new(
        profileTokens,
        profileDispatches,
        profileCopies,
        profileEmbedMs,
        profileQkvMs,
        profileRotaryMs,
        profileCacheCopyMs,
        profileAttentionOProjMs,
        profileMlpMs,
        profileFinalNormLmHeadMs,
        profileArgmaxMs);

    bool disposed;

    /// <summary>
    /// Initializes a new instance of the <see cref="SilkQwenGpuRunner"/> class for native GGUF Q4_K weights.
    /// </summary>
    /// <remarks>
    /// Stores native Q4_K super-block bytes on device (no dequant-to-F32 requantization). Mixed GGUF artifacts are supported:
    /// Q4_K tensors are stored native; F32 tensors are uploaded as F32; other quantized tensor types are dequantized to F32 for upload
    /// (explicit mixed-artifact support, not native Q4_K execution). Execution kernels for Q4_K land in #1816.
    /// </remarks>
    internal SilkQwenGpuRunner(
        SilkRuntime runtime,
        QwenSilkConfig config,
        Dictionary<string, (Nivara.AI.GgufTensorInfo Info, byte[] RawBytes, int[] Shape)> tensors,
        string sourcePath,
        SilkWeightQuantization quantization,
        SilkFlashDecodeMode flashDecodeMode = SilkFlashDecodeMode.Off,
        int flashDecodeKvChunkSize = 256)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(tensors);
        ArgumentException.ThrowIfNullOrWhiteSpace(sourcePath);

        this.runtime = runtime;
        this.config = config;
        this.flashDecodeMode = flashDecodeMode;
        this.flashDecodeKvChunkSize = flashDecodeKvChunkSize;
        int8Weights = false;
        int4Weights = false;
        q4kWeights = quantization == SilkWeightQuantization.Q4K;
        if (!q4kWeights)
            throw new NotSupportedException($"GGUF raw-tensor constructor requires {nameof(SilkWeightQuantization.Q4K)} quantization. Got '{quantization}'.");
        this.bf16Weights = false;

        hiddenDim = config.HiddenSize;
        intermediateDim = config.IntermediateSize;
        numHeads = config.NumAttentionHeads;
        numKvHeads = config.NumKeyValueHeads;
        headDim = hiddenDim / numHeads;
        qDim = numHeads * headDim;
        kvDim = numKvHeads * headDim;
        eps = config.RmsNormEps;
        scale = 1f / MathF.Sqrt(headDim);
        maxPos = config.MaxPositionEmbeddings;
        ropeTheta = config.RopeTheta;
        seqCap = maxPos;
        vocabSize = config.VocabSize;

        var buffers = new Dictionary<string, (nint Buffer, long ByteLength)>(StringComparer.Ordinal);
        try
        {
            foreach (var (name, tensor) in tensors)
            {
                var info = tensor.Info;
                if (info.Type == Nivara.AI.GgmlType.Q4_K)
                {
                    long expected = Nivara.AI.GgufTensorDecoder.GetTensorByteLength(info, sourcePath);
                    if (tensor.RawBytes.LongLength != expected)
                        throw new InvalidOperationException($"GGUF tensor '{name}' in '{sourcePath}' has raw byte length {tensor.RawBytes.LongLength} but expected {expected} for Q4_K.");
                    nint buf = runtime.AllocateBytes((ulong)tensor.RawBytes.Length);
                    runtime.Upload(buf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(tensor.RawBytes.AsSpan()));
                    buffers[name] = (buf, tensor.RawBytes.LongLength);
                }
                else if (info.Type == Nivara.AI.GgmlType.F32)
                {
                    if (tensor.RawBytes.Length % sizeof(float) != 0)
                        throw new InvalidOperationException($"GGUF tensor '{name}' in '{sourcePath}' has invalid F32 byte length {tensor.RawBytes.Length}.");
                    var floats = new float[tensor.RawBytes.Length / sizeof(float)];
                    System.Buffer.BlockCopy(tensor.RawBytes, 0, floats, 0, tensor.RawBytes.Length);
                    nint buf = runtime.Allocate(floats.Length);
                    runtime.Upload(buf, floats);
                    buffers[name] = (buf, tensor.RawBytes.LongLength);
                }
                else
                {
                    // Mixed artifact support (D3/Q4_K_M): non-Q4_K quantized tensors are dequantized to F32 for upload.
                    // This keeps Q4_K native while making mixed artifacts constructible.
                    var decoded = Nivara.AI.GgufTensorDecoder.Decode(info, tensor.RawBytes, sourcePath);
                    nint buf = runtime.Allocate(decoded.Data.Length);
                    runtime.Upload(buf, decoded.Data);
                    buffers[name] = (buf, (long)decoded.Data.Length * sizeof(float));
                }
            }
        }
        catch
        {
            foreach (var b in buffers.Values)
            {
                try { runtime.Release(b.Buffer); } catch { }
            }
            throw;
        }

        q4kRawBuffers = buffers;
        // Buffers are stored for #1816 kernel wiring. Execution is explicitly guarded.
        tokEmb = 0;
        tokEmbTransposed = 0;
        tokEmbInt8 = 0;
        tokEmbInt8Scale = 0;
        tokEmbInt8NumBlocks = 0;
        tokEmbInt4 = 0;
        tokEmbInt4Scale = 0;
        tokEmbInt4NumBlocks = 0;
        finalNormW = 0;
        layers = Array.Empty<LayerWeights>();
        rotary = new RotaryEmbedding<float>(headDim, maxPos, ropeTheta);
        kCache = Array.Empty<nint>();
        vCache = Array.Empty<nint>();
    }

    internal static SilkQwenGpuRunner FromGgufQ4K(
        SilkRuntime runtime,
        QwenSilkConfig config,
        string ggufPath,
        SilkFlashDecodeMode flashDecodeMode = SilkFlashDecodeMode.Off,
        int flashDecodeKvChunkSize = 256)
    {
        var (_, tensors) = Nivara.AI.GgufQwenModelReader.LoadRawMapped(ggufPath);
        return new SilkQwenGpuRunner(runtime, config, tensors, ggufPath, SilkWeightQuantization.Q4K, flashDecodeMode, flashDecodeKvChunkSize);
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="SilkQwenGpuRunner"/> class.
    /// </summary>
    public SilkQwenGpuRunner(
        SilkRuntime runtime,
        QwenSilkConfig config,
        Dictionary<string, (float[] Data, int[] Shape)> tensors,
        SilkWeightQuantization quantization = SilkWeightQuantization.None)
        : this(runtime, config, tensors, quantization, SilkFlashDecodeMode.Off, 256)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="SilkQwenGpuRunner"/> class.
    /// </summary>
    public SilkQwenGpuRunner(
        SilkRuntime runtime,
        QwenSilkConfig config,
        Dictionary<string, (float[] Data, int[] Shape)> tensors,
        SilkWeightQuantization quantization,
        SilkFlashDecodeMode flashDecodeMode,
        int flashDecodeKvChunkSize = 256)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(tensors);

        this.runtime = runtime;
        this.config = config;
        this.flashDecodeMode = flashDecodeMode;
        this.flashDecodeKvChunkSize = flashDecodeKvChunkSize;
        if (flashDecodeMode == SilkFlashDecodeMode.On)
            SilkLauncher.ValidateFlashDecodeConfig(runtime, config.NumAttentionHeads, config.NumKeyValueHeads, config.HiddenSize / config.NumAttentionHeads, flashDecodeKvChunkSize);
        else if (flashDecodeMode != SilkFlashDecodeMode.Off)
            throw new ArgumentOutOfRangeException(nameof(flashDecodeMode), flashDecodeMode, "Unsupported flash-decode mode.");
        int8Weights = quantization == SilkWeightQuantization.Int8Block32;
        int4Weights = quantization == SilkWeightQuantization.Int4Block32;
        q4kWeights = quantization == SilkWeightQuantization.Q4K;
        if (quantization != SilkWeightQuantization.None && !int8Weights && !int4Weights && !q4kWeights)
            throw new NotSupportedException($"Quantization '{quantization}' is not supported by SilkQwenGpuRunner yet.");
        this.bf16Weights = false && !int8Weights && !int4Weights && !q4kWeights;
        q4kRawBuffers = null;
        hiddenDim = config.HiddenSize;
        intermediateDim = config.IntermediateSize;
        numHeads = config.NumAttentionHeads;
        numKvHeads = config.NumKeyValueHeads;
        headDim = hiddenDim / numHeads;
        qDim = numHeads * headDim;
        kvDim = numKvHeads * headDim;
        eps = config.RmsNormEps;
        scale = 1f / MathF.Sqrt(headDim);
        maxPos = config.MaxPositionEmbeddings;
        ropeTheta = config.RopeTheta;
        seqCap = maxPos;
        vocabSize = config.VocabSize;
        runtime.EnsureAttentionLocalMemory(headDim);

        try
        {
            tokEmb = UploadPlain(tensors, "model.embed_tokens.weight");
            var tokEmbT = WeightLayout.Transposed(tensors, "model.embed_tokens.weight", "Silk");
            tokEmbTransposed = runtime.Allocate(tokEmbT.Length);
            runtime.Upload(tokEmbTransposed, tokEmbT);
            if (int8Weights)
            {
                var (qw, sc) = SilkInt8Quantizer.Quantize(tokEmbT.AsSpan(), hiddenDim, vocabSize);
                tokEmbInt8 = runtime.Allocate(qw.Length);
                runtime.Upload(tokEmbInt8, qw.AsSpan());
                tokEmbInt8Scale = runtime.Allocate(sc.Length);
                runtime.Upload(tokEmbInt8Scale, sc.AsSpan());
                tokEmbInt8NumBlocks = (hiddenDim + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
            }
            if (int4Weights)
            {
                var (qw, sc) = SilkInt4Quantizer.Quantize(tokEmbT.AsSpan(), hiddenDim, vocabSize);
                tokEmbInt4 = runtime.AllocateBytes((ulong)qw.Length);
                runtime.Upload(tokEmbInt4, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(qw.AsSpan()));
                tokEmbInt4Scale = runtime.Allocate(sc.Length);
                runtime.Upload(tokEmbInt4Scale, sc.AsSpan());
                tokEmbInt4NumBlocks = (hiddenDim + SilkInt4Quantizer.BlockSize - 1) / SilkInt4Quantizer.BlockSize;
            }
            finalNormW = UploadPlain(tensors, "model.norm.weight");

            layers = new LayerWeights[config.NumHiddenLayers];
            for (int i = 0; i < layers.Length; i++)
                layers[i] = new LayerWeights(this, tensors, i);

            kCache = new nint[config.NumHiddenLayers];
            vCache = new nint[config.NumHiddenLayers];
            for (int i = 0; i < config.NumHiddenLayers; i++)
            {
                kCache[i] = runtime.Allocate(maxPos * kvDim);
                vCache[i] = runtime.Allocate(maxPos * kvDim);
            }

            rotary = new RotaryEmbedding<float>(headDim, maxPos, ropeTheta);

            argmaxGroups = (vocabSize + 255) / 256;
            partialArgmaxIdx = runtime.Allocate(argmaxGroups);
            partialArgmaxVal = runtime.Allocate(argmaxGroups);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Gets device name.</summary>
    public string DeviceName => runtime.DeviceName;

    /// <inheritdoc cref="SilkRuntime.DeviceDescription"/>
    public string DeviceDescription => runtime.DeviceDescription;

    void ThrowIfQ4KExecutionNotImplemented()
    {
        if (q4kWeights)
            throw new NotSupportedException("Native GGUF Q4_K execution kernels are not implemented yet (storage/plumbing only; see #1816).");
    }

    /// <summary>
    /// Runs the forward pass.
    /// </summary>
    /// <param name="tokenIds">The token ids.</param>
    /// <returns>The result.</returns>
    public float[] Forward(int[] tokenIds)
    {
        ThrowIfQ4KExecutionNotImplemented();
        int seqLen = tokenIds.Length;
        if (seqLen <= 0) throw new ArgumentOutOfRangeException(nameof(tokenIds));
        if (seqLen > seqCap) throw new ArgumentOutOfRangeException(nameof(tokenIds), $"seqLen {seqLen} exceeds {seqCap}.");

        EnsureWorkspace(seqLen);
        EnsureRopeTables(seqLen);

        if (posIdHost is null || posIdHost.Length < seqLen)
            posIdHost = new int[seqLen];
        for (int p = 0; p < seqLen; p++) posIdHost[p] = p;

        runtime.Upload(idsBuf.Handle, tokenIds.AsSpan(0, seqLen));
        runtime.Upload(posIdsBuf.Handle, posIdHost.AsSpan(0, seqLen));

        // gather embedding -> x
        runtime.SetBuffer(SilkKernels.GatherRows, 0, tokEmb);
        // reuse gather: table=tokEmb, ids=idsBuf, y=x
        GatherTokEmb(tokEmb, idsBuf.Handle, x.Handle, seqLen * hiddenDim, hiddenDim);

        for (int li = 0; li < layers.Length; li++)
        {
            LayerWeights w = layers[li];

            // input norm
            SilkLauncher.RmsNorm(runtime, x.Handle, w.InputNormW, normed.Handle, seqLen, hiddenDim, eps);

            // Q/K/V
            ProjectQkvPrefill(normed.Handle, w, seqLen);

            // causal GQA attention -> context
            SilkLauncher.CausalGqaAttention(runtime, q.Handle, k.Handle, v.Handle, context.Handle, seqLen, numHeads, numKvHeads, headDim, scale);

            // O proj + residual
            GemmWithLora(context.Handle, w.WoPrefill, w.WoScale, (int)((qDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.OLora, projected.Handle, seqLen, qDim, hiddenDim);
            SilkLauncher.RmsNormResidual(runtime, x.Handle, projected.Handle, w.PostNormW, x.Handle, normed.Handle, seqLen, hiddenDim, eps);
            // post norm (fused residual add + RMSNorm)

            // gate/up + swiglu
            if (w.GateLora is null && w.UpLora is null)
            {
                GemmSwiGlu(normed.Handle, w.WgatePrefill, w.WupPrefill, mlp.Handle, seqLen, hiddenDim, intermediateDim);
            }
            else
            {
                GemmWithLora(normed.Handle, w.WgatePrefill, w.WgateScale, (int)((hiddenDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.GateLora, gate.Handle, seqLen, hiddenDim, intermediateDim);
                GemmWithLora(normed.Handle, w.WupPrefill, w.WupScale, (int)((hiddenDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.UpLora, up.Handle, seqLen, hiddenDim, intermediateDim);
                SilkLauncher.SwiGlu(runtime, gate.Handle, up.Handle, mlp.Handle, seqLen, intermediateDim);
            }

            // down + residual
            if (w.DownLora is null)
            {
                GemmAdd(mlp.Handle, w.WdownPrefill, x.Handle, x.Handle, seqLen, intermediateDim, hiddenDim);
            }
            else
            {
                GemmWithLora(mlp.Handle, w.WdownPrefill, w.WdownScale, (int)((intermediateDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.DownLora, projected.Handle, seqLen, intermediateDim, hiddenDim);
                SilkLauncher.Add(runtime, x.Handle, projected.Handle, x.Handle, seqLen * hiddenDim);
            }
        }

        // final norm
        SilkLauncher.RmsNorm(runtime, x.Handle, finalNormW, normed.Handle, seqLen, hiddenDim, eps);

        // tied LM head: logits = normed @ tokEmb^T  (last row only to save memory)
        // Compute for all rows but read back all; caller (generation) uses last row.
        nint logitsBuf = runtime.Allocate(seqLen * vocabSize);
        Gemm(normed.Handle, tokEmbTransposed, logitsBuf, seqLen, hiddenDim, vocabSize);
        // tokEmb is [vocab,hidden]; need transposed [hidden,vocab]. We don't have it precomputed.
        // Fallback: compute via host transpose on demand is expensive; instead store tokEmbT.
        var logits = runtime.Download(logitsBuf, seqLen * vocabSize);
        runtime.Release(logitsBuf);
        return logits;
    }

    // We need tokEmb transposed for LM head. Store it.
    nint tokEmbTransposed;

    // placeholder to satisfy field init order; set in constructor after tokEmb upload
    // (handled below via late init in constructor)

    /// <summary>
    /// Executes forward last logits.
    /// </summary>
    /// <param name="tokenIds">The token ids.</param>
    /// <returns>The result.</returns>
    public float[] ForwardLastLogits(int[] tokenIds)
    {
        ThrowIfQ4KExecutionNotImplemented();
        var all = Forward(tokenIds);
        int seqLen = tokenIds.Length;
        var last = new float[vocabSize];
        Array.Copy(all, (seqLen - 1) * vocabSize, last, 0, vocabSize);
        return last;
    }

    /// <summary>Device-side argmax over the last row of a full forward (#663).</summary>
    public int ForwardLastArgmax(int[] tokenIds) => ForwardArgmax(tokenIds);

    /// <summary>
    /// Executes forward argmax.
    /// </summary>
    /// <param name="tokenIds">The token ids.</param>
    /// <returns>The result.</returns>
    public int ForwardArgmax(int[] tokenIds)
    {
        ThrowIfQ4KExecutionNotImplemented();
        int seqLen = tokenIds.Length;
        if (seqLen <= 0) throw new ArgumentOutOfRangeException(nameof(tokenIds));
        if (seqLen > seqCap) throw new ArgumentOutOfRangeException(nameof(tokenIds));

        EnsureWorkspace(seqLen);
        EnsureRopeTables(seqLen);

        if (posIdHost is null || posIdHost.Length < seqLen)
            posIdHost = new int[seqLen];
        for (int p = 0; p < seqLen; p++) posIdHost[p] = p;

        runtime.Upload(idsBuf.Handle, tokenIds.AsSpan(0, seqLen));
        runtime.Upload(posIdsBuf.Handle, posIdHost.AsSpan(0, seqLen));

        GatherTokEmb(tokEmb, idsBuf.Handle, x.Handle, seqLen * hiddenDim, hiddenDim);

        for (int li = 0; li < layers.Length; li++)
        {
            LayerWeights w = layers[li];

            SilkLauncher.RmsNorm(runtime, x.Handle, w.InputNormW, normed.Handle, seqLen, hiddenDim, eps);

            ProjectQkvPrefill(normed.Handle, w, seqLen);

            SilkLauncher.CausalGqaAttention(runtime, q.Handle, k.Handle, v.Handle, context.Handle, seqLen, numHeads, numKvHeads, headDim, scale);

            GemmWithLora(context.Handle, w.WoPrefill, w.WoScale, (int)((qDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.OLora, projected.Handle, seqLen, qDim, hiddenDim);
            SilkLauncher.RmsNormResidual(runtime, x.Handle, projected.Handle, w.PostNormW, x.Handle, normed.Handle, seqLen, hiddenDim, eps);

            // gate/up + swiglu
            if (w.GateLora is null && w.UpLora is null)
            {
                GemmSwiGlu(normed.Handle, w.WgatePrefill, w.WupPrefill, mlp.Handle, seqLen, hiddenDim, intermediateDim);
            }
            else
            {
                GemmWithLora(normed.Handle, w.WgatePrefill, w.WgateScale, (int)((hiddenDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.GateLora, gate.Handle, seqLen, hiddenDim, intermediateDim);
                GemmWithLora(normed.Handle, w.WupPrefill, w.WupScale, (int)((hiddenDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.UpLora, up.Handle, seqLen, hiddenDim, intermediateDim);
                SilkLauncher.SwiGlu(runtime, gate.Handle, up.Handle, mlp.Handle, seqLen, intermediateDim);
            }

            if (w.DownLora is null)
            {
                GemmAdd(mlp.Handle, w.WdownPrefill, x.Handle, x.Handle, seqLen, intermediateDim, hiddenDim);
            }
            else
            {
                GemmWithLora(mlp.Handle, w.WdownPrefill, w.WdownScale, (int)((intermediateDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.DownLora, projected.Handle, seqLen, intermediateDim, hiddenDim);
                SilkLauncher.Add(runtime, x.Handle, projected.Handle, x.Handle, seqLen * hiddenDim);
            }
        }

        nint lastRowView = runtime.CreateSubview(x.Handle, (seqLen - 1) * hiddenDim, hiddenDim);
        nint logitsBuf = runtime.Allocate(vocabSize);
        RmsNormLmHead(lastRowView, finalNormW, tokEmbTransposed, logitsBuf, 1, hiddenDim, vocabSize, eps);
        int argmax = ArgMaxDevice(logitsBuf, vocabSize);
        runtime.Release(logitsBuf);
        runtime.Release(lastRowView);
        return argmax;
    }

    /// <summary>
    /// Executes forward prefill argmax.
    /// </summary>
    /// <param name="tokenIds">The token ids.</param>
    /// <returns>The result.</returns>
    public int ForwardPrefillArgmax(int[] tokenIds)
    {
        ThrowIfQ4KExecutionNotImplemented();
        int seqLen = tokenIds.Length;
        if (seqLen <= 0) throw new ArgumentOutOfRangeException(nameof(tokenIds));
        if (seqLen > seqCap) throw new ArgumentOutOfRangeException(nameof(tokenIds));
        cachedLen = 0;

        EnsureWorkspace(seqLen);
        EnsureRopeTables(seqLen);

        if (posIdHost is null || posIdHost.Length < seqLen)
            posIdHost = new int[seqLen];
        for (int p = 0; p < seqLen; p++) posIdHost[p] = p;

        runtime.Upload(idsBuf.Handle, tokenIds.AsSpan(0, seqLen));
        runtime.Upload(posIdsBuf.Handle, posIdHost.AsSpan(0, seqLen));

        GatherTokEmb(tokEmb, idsBuf.Handle, x.Handle, seqLen * hiddenDim, hiddenDim);

        for (int li = 0; li < layers.Length; li++)
        {
            LayerWeights w = layers[li];

            SilkLauncher.RmsNorm(runtime, x.Handle, w.InputNormW, normed.Handle, seqLen, hiddenDim, eps);

            ProjectQkvPrefill(normed.Handle, w, seqLen);

            runtime.CopyBuffer(k.Handle, kCache[li], 0, 0, seqLen * kvDim);
            runtime.CopyBuffer(v.Handle, vCache[li], 0, 0, seqLen * kvDim);

            SilkLauncher.CausalGqaAttention(runtime, q.Handle, k.Handle, v.Handle, context.Handle, seqLen, numHeads, numKvHeads, headDim, scale);

            GemmWithLora(context.Handle, w.WoPrefill, w.WoScale, (int)((qDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.OLora, projected.Handle, seqLen, qDim, hiddenDim);
            SilkLauncher.RmsNormResidual(runtime, x.Handle, projected.Handle, w.PostNormW, x.Handle, normed.Handle, seqLen, hiddenDim, eps);

            // gate/up + swiglu
            if (w.GateLora is null && w.UpLora is null)
            {
                GemmSwiGlu(normed.Handle, w.WgatePrefill, w.WupPrefill, mlp.Handle, seqLen, hiddenDim, intermediateDim);
            }
            else
            {
                GemmWithLora(normed.Handle, w.WgatePrefill, w.WgateScale, (int)((hiddenDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.GateLora, gate.Handle, seqLen, hiddenDim, intermediateDim);
                GemmWithLora(normed.Handle, w.WupPrefill, w.WupScale, (int)((hiddenDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.UpLora, up.Handle, seqLen, hiddenDim, intermediateDim);
                SilkLauncher.SwiGlu(runtime, gate.Handle, up.Handle, mlp.Handle, seqLen, intermediateDim);
            }

            if (w.DownLora is null)
            {
                GemmAdd(mlp.Handle, w.WdownPrefill, x.Handle, x.Handle, seqLen, intermediateDim, hiddenDim);
            }
            else
            {
                GemmWithLora(mlp.Handle, w.WdownPrefill, w.WdownScale, (int)((intermediateDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.DownLora, projected.Handle, seqLen, intermediateDim, hiddenDim);
                SilkLauncher.Add(runtime, x.Handle, projected.Handle, x.Handle, seqLen * hiddenDim);
            }
        }

        nint lastRowView = runtime.CreateSubview(x.Handle, (seqLen - 1) * hiddenDim, hiddenDim);
        nint logitsBuf = runtime.Allocate(vocabSize);
        RmsNormLmHead(lastRowView, finalNormW, tokEmbTransposed, logitsBuf, 1, hiddenDim, vocabSize, eps);
        int argmax = ArgMaxDevice(logitsBuf, vocabSize);
        runtime.Release(logitsBuf);
        runtime.Release(lastRowView);

        cachedLen = seqLen;
        return argmax;
    }

    /// <summary>
    /// Steady-state cached decode: no <see cref="SilkRuntime.Finish"/> is issued unless profiling
    /// is enabled. See docs/SILK.md "Steady-state decode sync contract (#1468)" for the remaining
    /// per-token sync points (token/pos uploads, argmax partial readback) and their justification.
    /// </summary>
    public int ForwardCachedArgmax(int tokenId, int position)
    {
        ThrowIfQ4KExecutionNotImplemented();
        if (position < 0) throw new ArgumentOutOfRangeException(nameof(position));
        if (position + 1 > seqCap) throw new ArgumentOutOfRangeException(nameof(position));

        EnsureWorkspace(1);

        if (posIdHost is null || posIdHost.Length < 1)
            posIdHost = new int[1];
        posIdHost[0] = position;

        if (tokenIdHost is null || tokenIdHost.Length < 1)
            tokenIdHost = new int[1];
        tokenIdHost[0] = tokenId;

        runtime.Upload(idsBuf.Handle, tokenIdHost.AsSpan(0, 1));
        runtime.Upload(posIdsBuf.Handle, posIdHost.AsSpan(0, 1));

        bool profile = ProfilingEnabled;
        Stopwatch? sw = profile ? Stopwatch.StartNew() : null;
        int d0 = profile ? runtime.KernelDispatchCount : 0;
        int c0 = profile ? runtime.QueueCopyCount : 0;

        GatherTokEmb(tokEmb, idsBuf.Handle, x.Handle, hiddenDim, hiddenDim);
        if (profile) { runtime.Finish(); profileEmbedMs += sw!.Elapsed.TotalMilliseconds; sw.Restart(); }

        for (int li = 0; li < layers.Length; li++)
        {
            LayerWeights w = layers[li];

            EnsureRopeTables(position + 1);
            bool fusedRope = TryRmsNormGemvQkvRope(x.Handle, w.InputNormW,
                [
                    new(w.Wq, w.QBias, q.Handle, qDim, w.WqScale),
                    new(w.Wk, w.KBias, k.Handle, kvDim, w.WkScale),
                    new(w.Wv, w.VBias, v.Handle, kvDim, w.WvScale),
                ],
                [w.QLora, w.KLora, w.VLora],
                hasBias: true, aRows: 1, aCols: hiddenDim, eps: eps,
                posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, numHeads, numKvHeads, headDim);
            if (!fusedRope)
            {
                RmsNormGemv(x.Handle, w.InputNormW,
                    [
                        new(w.Wq, w.QBias, q.Handle, qDim, w.WqScale),
                        new(w.Wk, w.KBias, k.Handle, kvDim, w.WkScale),
                        new(w.Wv, w.VBias, v.Handle, kvDim, w.WvScale),
                    ],
                    [w.QLora, w.KLora, w.VLora],
                    hasBias: true, aRows: 1, aCols: hiddenDim, eps: eps);
            }
            if (profile) { runtime.Finish(); profileQkvMs += sw!.Elapsed.TotalMilliseconds; sw.Restart(); }

            if (!fusedRope)
                SilkLauncher.RotaryQk(runtime, q.Handle, k.Handle, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, 1, numHeads, numKvHeads, headDim, headDim / 2);
            if (profile) { runtime.Finish(); profileRotaryMs += sw!.Elapsed.TotalMilliseconds; sw.Restart(); }

            runtime.CopyBuffer(k.Handle, kCache[li], 0, position * kvDim, kvDim);
            runtime.CopyBuffer(v.Handle, vCache[li], 0, position * kvDim, kvDim);
            if (profile) { runtime.Finish(); profileCacheCopyMs += sw!.Elapsed.TotalMilliseconds; sw.Restart(); }

            int kvLen = position + 1;
            DecodeOproj(q.Handle, kCache[li], vCache[li], context.Handle,
                w.Wo, w.WoScale, w.OLora, x.Handle, x.Handle, kvLen, numHeads, numKvHeads, headDim, qDim, hiddenDim, scale);
            if (profile) { runtime.Finish(); profileAttentionOProjMs += sw!.Elapsed.TotalMilliseconds; sw.Restart(); }

            MlpBlock(x.Handle, w.PostNormW, w.Wgate, w.WgateScale, w.GateLora, w.Wup, w.WupScale, w.UpLora, w.Wdown, w.WdownScale, w.DownLora,
                x.Handle, x.Handle, hiddenDim, intermediateDim, eps);
            if (profile) { runtime.Finish(); profileMlpMs += sw!.Elapsed.TotalMilliseconds; sw.Restart(); }
        }

        logitsBuf = runtime.Ensure(logitsBuf, vocabSize);
        if (int8Weights)
        {
            int nbH = (hiddenDim + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
            SilkLauncher.RmsNormLmHeadInt8(runtime, x.Handle, finalNormW, tokEmbInt8, tokEmbInt8Scale, logitsBuf.Handle, hiddenDim, vocabSize, nbH, eps);
        }
        else if (int4Weights)
        {
            int nbH = (hiddenDim + SilkInt4Quantizer.BlockSize - 1) / SilkInt4Quantizer.BlockSize;
            SilkLauncher.RmsNormLmHeadInt4(runtime, x.Handle, finalNormW, tokEmbInt4, tokEmbInt4Scale, logitsBuf.Handle, hiddenDim, vocabSize, nbH, eps);
        }
        else
        {
            RmsNormGemv(x.Handle, finalNormW,
                [new(tokEmbTransposed, 0, logitsBuf.Handle, vocabSize)],
                hasBias: false, aRows: 1, aCols: hiddenDim, eps: eps);
        }
        if (profile) { runtime.Finish(); profileFinalNormLmHeadMs += sw!.Elapsed.TotalMilliseconds; sw.Restart(); }

        int argmax = ArgMaxDevice(logitsBuf.Handle, vocabSize);
        if (profile) { runtime.Finish(); profileArgmaxMs += sw!.Elapsed.TotalMilliseconds; }

        if (profile)
        {
            profileTokens++;
            profileDispatches += runtime.KernelDispatchCount - d0;
            profileCopies += runtime.QueueCopyCount - c0;
        }

        if (position + 1 > cachedLen) cachedLen = position + 1;
        return argmax;
    }

    int ArgMaxDevice(nint logits, int count)
    {
        SilkLauncher.ArgMaxPartial(runtime, logits, partialArgmaxIdx, partialArgmaxVal, count, argmaxGroups);
        var indices = runtime.DownloadInt(partialArgmaxIdx, argmaxGroups);
        var values = runtime.Download(partialArgmaxVal, argmaxGroups);
        int best = indices[0];
        float bestVal = values[0];
        for (int i = 1; i < argmaxGroups; i++)
            if (values[i] > bestVal) { bestVal = values[i]; best = indices[i]; }
        return best;
    }

    /// <summary>
    /// Executes reset cache.
    /// </summary>
    public void ResetCache() => cachedLen = 0;

    /// <summary>Gets cached length.</summary>
    public int CachedLength => cachedLen;

    /// <summary>
    /// Loads adapter bundle.
    /// </summary>
    /// <param name="adapterPath">The adapter path.</param>
    public void LoadAdapterBundle(string adapterPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(adapterPath);
        var artifact = Nivara.AI.LoraAdapterIO.LoadAuto(adapterPath);

        var targets = SilkLoraAdapterLoader.ParseTargets(artifact.Manifest.Targets);
        var expected = SilkLoraAdapterLoader.BuildExpectedSlots(targets, layers.Length, hiddenDim, qDim, kvDim, intermediateDim);
        var parsed = SilkLoraAdapterLoader.ValidateAndParse(artifact, expected);

        ReleaseAllLora();

        loraRank = artifact.Manifest.Rank;
        loraScale = artifact.Manifest.Alpha / artifact.Manifest.Rank;
        int maxOut = Math.Max(hiddenDim, Math.Max(qDim, Math.Max(kvDim, intermediateDim)));
        loraTmpBuf = runtime.Allocate(seqCap * loraRank);
        loraOutBuf = runtime.Allocate(seqCap * maxOut);

        for (int i = 0; i < expected.Count; i++)
        {
            var slot = expected[i];
            var data = parsed[i];
            var pair = new LoraPair
            {
                A = runtime.Allocate(data.A.Length),
                B = runtime.Allocate(data.B.Length),
                InFeatures = slot.InFeatures,
                OutFeatures = slot.OutFeatures,
            };
            runtime.Upload(pair.A, data.A);
            runtime.Upload(pair.B, data.B);
            AssignLora(slot.Layer, slot.Target, pair);
        }

    }

    void ReleaseAllLora()
    {
        foreach (var layer in layers ?? Array.Empty<LayerWeights>())
        {
            ReleaseLoraPair(ref layer.QLora);
            ReleaseLoraPair(ref layer.KLora);
            ReleaseLoraPair(ref layer.VLora);
            ReleaseLoraPair(ref layer.OLora);
            ReleaseLoraPair(ref layer.GateLora);
            ReleaseLoraPair(ref layer.UpLora);
            ReleaseLoraPair(ref layer.DownLora);
        }
        if (loraTmpBuf != 0) { runtime.Release(loraTmpBuf); loraTmpBuf = 0; }
        if (loraOutBuf != 0) { runtime.Release(loraOutBuf); loraOutBuf = 0; }
        loraRank = 0;
        loraScale = 0f;
    }

    void ReleaseLoraPair(ref LoraPair? pair)
    {
        if (pair is null) return;
        if (pair.A != 0) runtime.Release(pair.A);
        if (pair.B != 0) runtime.Release(pair.B);
        pair = null;
    }

    void AssignLora(int layerIndex, SilkLlamaLoRATarget target, LoraPair pair)
    {
        var layer = layers[layerIndex];
        switch (target)
        {
            case SilkLlamaLoRATarget.Q: layer.QLora = pair; break;
            case SilkLlamaLoRATarget.K: layer.KLora = pair; break;
            case SilkLlamaLoRATarget.V: layer.VLora = pair; break;
            case SilkLlamaLoRATarget.O: layer.OLora = pair; break;
            case SilkLlamaLoRATarget.Gate: layer.GateLora = pair; break;
            case SilkLlamaLoRATarget.Up: layer.UpLora = pair; break;
            case SilkLlamaLoRATarget.Down: layer.DownLora = pair; break;
            default: throw new InvalidOperationException($"Unsupported LoRA target '{target}'.");
        }
    }

    /// <summary>Prefills the cache with <paramref name="tokenIds"/> and returns last-row logits.</summary>
    public float[] ForwardPrefill(int[] tokenIds)
    {
        ThrowIfQ4KExecutionNotImplemented();
        int seqLen = tokenIds.Length;
        if (seqLen <= 0) throw new ArgumentOutOfRangeException(nameof(tokenIds));
        if (seqLen > seqCap) throw new ArgumentOutOfRangeException(nameof(tokenIds));
        cachedLen = 0;

        EnsureWorkspace(seqLen);
        EnsureRopeTables(seqLen);

        if (posIdHost is null || posIdHost.Length < seqLen)
            posIdHost = new int[seqLen];
        for (int p = 0; p < seqLen; p++) posIdHost[p] = p;

        runtime.Upload(idsBuf.Handle, tokenIds.AsSpan(0, seqLen));
        runtime.Upload(posIdsBuf.Handle, posIdHost.AsSpan(0, seqLen));

        // gather embedding -> x
        GatherTokEmb(tokEmb, idsBuf.Handle, x.Handle, seqLen * hiddenDim, hiddenDim);

        for (int li = 0; li < layers.Length; li++)
        {
            LayerWeights w = layers[li];

            SilkLauncher.RmsNorm(runtime, x.Handle, w.InputNormW, normed.Handle, seqLen, hiddenDim, eps);

            ProjectQkvPrefill(normed.Handle, w, seqLen);

            // capture K/V (RoPE'd) into cache
            runtime.CopyBuffer(k.Handle, kCache[li], 0, 0, seqLen * kvDim);
            runtime.CopyBuffer(v.Handle, vCache[li], 0, 0, seqLen * kvDim);

            SilkLauncher.CausalGqaAttention(runtime, q.Handle, k.Handle, v.Handle, context.Handle, seqLen, numHeads, numKvHeads, headDim, scale);

            GemmWithLora(context.Handle, w.WoPrefill, w.WoScale, (int)((qDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.OLora, projected.Handle, seqLen, qDim, hiddenDim);
            SilkLauncher.RmsNormResidual(runtime, x.Handle, projected.Handle, w.PostNormW, x.Handle, normed.Handle, seqLen, hiddenDim, eps);

            // gate/up + swiglu
            if (w.GateLora is null && w.UpLora is null)
            {
                GemmSwiGlu(normed.Handle, w.WgatePrefill, w.WupPrefill, mlp.Handle, seqLen, hiddenDim, intermediateDim);
            }
            else
            {
                GemmWithLora(normed.Handle, w.WgatePrefill, w.WgateScale, (int)((hiddenDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.GateLora, gate.Handle, seqLen, hiddenDim, intermediateDim);
                GemmWithLora(normed.Handle, w.WupPrefill, w.WupScale, (int)((hiddenDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.UpLora, up.Handle, seqLen, hiddenDim, intermediateDim);
                SilkLauncher.SwiGlu(runtime, gate.Handle, up.Handle, mlp.Handle, seqLen, intermediateDim);
            }

            if (w.DownLora is null)
            {
                GemmAdd(mlp.Handle, w.WdownPrefill, x.Handle, x.Handle, seqLen, intermediateDim, hiddenDim);
            }
            else
            {
                GemmWithLora(mlp.Handle, w.WdownPrefill, w.WdownScale, (int)((intermediateDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.DownLora, projected.Handle, seqLen, intermediateDim, hiddenDim);
                SilkLauncher.Add(runtime, x.Handle, projected.Handle, x.Handle, seqLen * hiddenDim);
            }
        }

        // fused final norm + tied LM head on the last row
        nint lastRowView = runtime.CreateSubview(x.Handle, (seqLen - 1) * hiddenDim, hiddenDim);
        nint logitsBuf = runtime.Allocate(vocabSize);
        RmsNormLmHead(lastRowView, finalNormW, tokEmbTransposed, logitsBuf, 1, hiddenDim, vocabSize, eps);
        var logits = runtime.Download(logitsBuf, vocabSize);
        runtime.Release(logitsBuf);
        runtime.Release(lastRowView);

        cachedLen = seqLen;
        return logits;
    }

    /// <summary>Decodes one token at <paramref name="position"/>, appending to cache, returns logits.</summary>
    public float[] ForwardCached(int tokenId, int position)
    {
        ThrowIfQ4KExecutionNotImplemented();
        if (position < 0) throw new ArgumentOutOfRangeException(nameof(position));
        if (position + 1 > seqCap) throw new ArgumentOutOfRangeException(nameof(position));

        EnsureWorkspace(1);

        if (posIdHost is null || posIdHost.Length < 1)
            posIdHost = new int[1];
        posIdHost[0] = position;

        if (tokenIdHost is null || tokenIdHost.Length < 1)
            tokenIdHost = new int[1];
        tokenIdHost[0] = tokenId;

        runtime.Upload(idsBuf.Handle, tokenIdHost.AsSpan(0, 1));
        runtime.Upload(posIdsBuf.Handle, posIdHost.AsSpan(0, 1));

        // gather embedding -> x (single row)
        GatherTokEmb(tokEmb, idsBuf.Handle, x.Handle, hiddenDim, hiddenDim);

        for (int li = 0; li < layers.Length; li++)
        {
            LayerWeights w = layers[li];

            EnsureRopeTables(position + 1);
            bool fusedRope = TryRmsNormGemvQkvRope(x.Handle, w.InputNormW,
                [
                    new(w.Wq, w.QBias, q.Handle, qDim, w.WqScale),
                    new(w.Wk, w.KBias, k.Handle, kvDim, w.WkScale),
                    new(w.Wv, w.VBias, v.Handle, kvDim, w.WvScale),
                ],
                [w.QLora, w.KLora, w.VLora],
                hasBias: true, aRows: 1, aCols: hiddenDim, eps: eps,
                posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, numHeads, numKvHeads, headDim);
            if (!fusedRope)
            {
                RmsNormGemv(x.Handle, w.InputNormW,
                    [
                        new(w.Wq, w.QBias, q.Handle, qDim, w.WqScale),
                        new(w.Wk, w.KBias, k.Handle, kvDim, w.WkScale),
                        new(w.Wv, w.VBias, v.Handle, kvDim, w.WvScale),
                    ],
                    [w.QLora, w.KLora, w.VLora],
                    hasBias: true, aRows: 1, aCols: hiddenDim, eps: eps);
                SilkLauncher.RotaryQk(runtime, q.Handle, k.Handle, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, 1, numHeads, numKvHeads, headDim, headDim / 2);
            }

            // append k/v to cache at row position
            runtime.CopyBuffer(k.Handle, kCache[li], 0, position * kvDim, kvDim);
            runtime.CopyBuffer(v.Handle, vCache[li], 0, position * kvDim, kvDim);

            int kvLen = position + 1;
            DecodeOproj(q.Handle, kCache[li], vCache[li], context.Handle,
                w.Wo, w.WoScale, w.OLora, x.Handle, x.Handle, kvLen, numHeads, numKvHeads, headDim, qDim, hiddenDim, scale);

            MlpBlock(x.Handle, w.PostNormW, w.Wgate, w.WgateScale, w.GateLora, w.Wup, w.WupScale, w.UpLora, w.Wdown, w.WdownScale, w.DownLora,
                x.Handle, x.Handle, hiddenDim, intermediateDim, eps);
        }

        nint logitsBuf = runtime.Allocate(vocabSize);
        if (int8Weights)
        {
            int nbH = (hiddenDim + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
            SilkLauncher.RmsNormLmHeadInt8(runtime, x.Handle, finalNormW, tokEmbInt8, tokEmbInt8Scale, logitsBuf, hiddenDim, vocabSize, nbH, eps);
        }
        else if (int4Weights)
        {
            int nbH = (hiddenDim + SilkInt4Quantizer.BlockSize - 1) / SilkInt4Quantizer.BlockSize;
            SilkLauncher.RmsNormLmHeadInt4(runtime, x.Handle, finalNormW, tokEmbInt4, tokEmbInt4Scale, logitsBuf, hiddenDim, vocabSize, nbH, eps);
        }
        else
        {
            RmsNormGemv(x.Handle, finalNormW,
                [new(tokEmbTransposed, 0, logitsBuf, vocabSize)],
                hasBias: false, aRows: 1, aCols: hiddenDim, eps: eps);
        }
        var logits = runtime.Download(logitsBuf, vocabSize);
        runtime.Release(logitsBuf);

        if (position + 1 > cachedLen) cachedLen = position + 1;
        return logits;
    }

    void EnsureWorkspace(int seqLen)
    {
        int rows = seqLen;
        x = runtime.Ensure(x, rows * hiddenDim);
        normed = runtime.Ensure(normed, rows * hiddenDim);
        q = runtime.Ensure(q, rows * qDim);
        k = runtime.Ensure(k, rows * kvDim);
        v = runtime.Ensure(v, rows * kvDim);
        context = runtime.Ensure(context, rows * qDim);
        projected = runtime.Ensure(projected, rows * hiddenDim);
        gate = runtime.Ensure(gate, rows * intermediateDim);
        up = runtime.Ensure(up, rows * intermediateDim);
        mlp = runtime.Ensure(mlp, rows * intermediateDim);
        idsBuf = runtime.Ensure(idsBuf, rows);
        posIdsBuf = runtime.Ensure(posIdsBuf, rows);
    }

    void EnsureRopeTables(int seqLen)
    {
        if (ropeTableRows >= seqLen) return;
        // Pre-size to seqCap on first growth so decode does not reallocate/re-upload
        // one row per token (see issue #1468). seqLen <= seqCap by construction.
        int rows = seqCap;
        int half = headDim / 2;
        var cos = new float[rows * half];
        var sin = new float[rows * half];
        rotary.GetPositionTables(0, rows, out var cosMem, out var sinMem);
        cosMem.CopyTo(cos);
        sinMem.CopyTo(sin);
        cosBuf = runtime.Ensure(cosBuf, rows * half);
        sinBuf = runtime.Ensure(sinBuf, rows * half);
        runtime.Upload(cosBuf.Handle, cos);
        runtime.Upload(sinBuf.Handle, sin);
        ropeTableRows = rows;
    }

    nint UploadPlain(Dictionary<string, (float[] Data, int[] Shape)> tensors, string key)
    {
        var t = WeightLayout.Req(tensors, key, "Silk");
        nint buf = runtime.Allocate(t.Data.Length);
        runtime.Upload(buf, t.Data);
        return buf;
    }

    void GemmBase(nint a, nint b, nint bScale, nint c, int aRows, int aCols, int bCols, int numBlocks)
    {
        if (int8Weights)
        {
            if (aRows == 1)
                SilkLauncher.GemmGemvInt8(runtime, a, b, bScale, c, aCols, bCols, numBlocks);
            else
                SilkLauncher.GemmInt8(runtime, a, b, bScale, c, aRows, aCols, bCols, numBlocks);
            return;
        }
        if (int4Weights)
        {
            if (aRows == 1)
                SilkLauncher.GemmGemvInt4(runtime, a, b, bScale, c, aCols, bCols, numBlocks);
            else
                SilkLauncher.GemmInt4(runtime, a, b, bScale, c, aRows, aCols, bCols, numBlocks);
            return;
        }
        if (bf16Weights) SilkLauncher.GemmBf16(runtime, a, b, c, aRows, aCols, bCols);
        else SilkLauncher.Gemm(runtime, a, b, c, aRows, aCols, bCols);
    }

    void Gemm(nint a, nint b, nint c, int aRows, int aCols, int bCols)
    {
        if (bf16Weights) SilkLauncher.GemmBf16(runtime, a, b, c, aRows, aCols, bCols);
        else SilkLauncher.Gemm(runtime, a, b, c, aRows, aCols, bCols);
    }

    void GemmSwiGlu(nint a, nint wGate, nint wUp, nint c, int aRows, int aCols, int bCols)
    {
        if (bf16Weights) SilkLauncher.GemmSwiGluBf16(runtime, a, wGate, wUp, c, aRows, aCols, bCols);
        else SilkLauncher.GemmSwiGlu(runtime, a, wGate, wUp, c, aRows, aCols, bCols);
    }

    void GemmAdd(nint a, nint b, nint c, nint residual, int aRows, int aCols, int bCols)
    {
        if (bf16Weights) SilkLauncher.GemmAddBf16(runtime, a, b, c, residual, aRows, aCols, bCols);
        else SilkLauncher.GemmAdd(runtime, a, b, c, residual, aRows, aCols, bCols);
    }

    void GemmBias(nint a, nint b, nint c, nint bias, int aRows, int aCols, int bCols)
    {
        string kernel = bf16Weights ? SilkKernels.GemmBiasBf16 : SilkKernels.GemmBias;
        SilkLauncher.GemmEpilogue(runtime, kernel, a, b, c, bias, aRows, aCols, bCols);
    }

    void ProjectQkvPrefill(nint normed, LayerWeights w, int seqLen)
    {
        bool shapeCanFuseRope = headDim == SilkKernels.GemmTileCols
            && qDim % headDim == 0 && kvDim % headDim == 0;
        bool noQkLora = w.QLora is null && w.KLora is null;
        if (shapeCanFuseRope && noQkLora)
        {
            if (bf16Weights)
            {
                SilkLauncher.GemmBiasRopeBf16(runtime, normed, w.WqPrefill, q.Handle, w.QBias, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, seqLen, hiddenDim, qDim, numHeads, headDim, true);
                SilkLauncher.GemmBiasRopeBf16(runtime, normed, w.WkPrefill, k.Handle, w.KBias, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, seqLen, hiddenDim, kvDim, numKvHeads, headDim, true);
            }
            else if (f16Weights)
            {
                SilkLauncher.GemmBiasRopeF16(runtime, normed, w.Wq, q.Handle, w.QBias, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, seqLen, hiddenDim, qDim, numHeads, headDim, true);
                SilkLauncher.GemmBiasRopeF16(runtime, normed, w.Wk, k.Handle, w.KBias, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, seqLen, hiddenDim, kvDim, numKvHeads, headDim, true);
            }
            else
            {
                SilkLauncher.GemmBiasRope(runtime, normed, w.WqPrefill, q.Handle, w.QBias, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, seqLen, hiddenDim, qDim, numHeads, headDim, true);
                SilkLauncher.GemmBiasRope(runtime, normed, w.WkPrefill, k.Handle, w.KBias, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, seqLen, hiddenDim, kvDim, numKvHeads, headDim, true);
            }
            if (w.VLora is null)
            {
                GemmBias(normed, w.WvPrefill, v.Handle, w.VBias, seqLen, hiddenDim, kvDim);
            }
            else
            {
                GemmWithLora(normed, w.WvPrefill, w.WvScale, (int)((hiddenDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.VLora, v.Handle, seqLen, hiddenDim, kvDim);
                SilkLauncher.AddBias(runtime, v.Handle, w.VBias, v.Handle, seqLen, kvDim);
            }
            return;
        }

        if (shapeCanFuseRope)
        {
            // LoRA-composed RoPE (#1548): RoPE(base+bias+delta) = RoPE(base+bias) + RoPE(delta).
            ProjectQkLoRABiasRope(normed, w, seqLen);
            if (w.VLora is null)
            {
                GemmBias(normed, w.WvPrefill, v.Handle, w.VBias, seqLen, hiddenDim, kvDim);
            }
            else
            {
                GemmWithLora(normed, w.WvPrefill, w.WvScale, (int)((hiddenDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.VLora, v.Handle, seqLen, hiddenDim, kvDim);
                SilkLauncher.AddBias(runtime, v.Handle, w.VBias, v.Handle, seqLen, kvDim);
            }
            return;
        }

        GemmWithLora(normed, w.WqPrefill, w.WqScale, (int)((hiddenDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.QLora, q.Handle, seqLen, hiddenDim, qDim);
        GemmWithLora(normed, w.WkPrefill, w.WkScale, (int)((hiddenDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.KLora, k.Handle, seqLen, hiddenDim, kvDim);
        if (w.VLora is null)
        {
            GemmBias(normed, w.WvPrefill, v.Handle, w.VBias, seqLen, hiddenDim, kvDim);
        }
        else
        {
            GemmWithLora(normed, w.WvPrefill, w.WvScale, (int)((hiddenDim) + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize, w.VLora, v.Handle, seqLen, hiddenDim, kvDim);
            SilkLauncher.AddBias(runtime, v.Handle, w.VBias, v.Handle, seqLen, kvDim);
        }
        SilkLauncher.RotaryQkBias(runtime, q.Handle, k.Handle, w.QBias, w.KBias, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, seqLen, numHeads, numKvHeads, headDim, headDim / 2, true);
    }

    void ProjectQkLoRABiasRope(nint normed, LayerWeights w, int seqLen)
    {
        if ((w.QLora is not null || w.KLora is not null) && (loraTmpBuf == 0 || loraOutBuf == 0))
            throw new InvalidOperationException("LoRA scratch buffers are not allocated.");

        nint wqBase = f16Weights ? w.Wq : w.WqPrefill;
        nint wkBase = f16Weights ? w.Wk : w.WkPrefill;
        if (bf16Weights)
        {
            SilkLauncher.GemmBiasRopeBf16(runtime, normed, wqBase, q.Handle, w.QBias, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, seqLen, hiddenDim, qDim, numHeads, headDim, true);
            SilkLauncher.GemmBiasRopeBf16(runtime, normed, wkBase, k.Handle, w.KBias, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, seqLen, hiddenDim, kvDim, numKvHeads, headDim, true);
        }
        else if (f16Weights)
        {
            SilkLauncher.GemmBiasRopeF16(runtime, normed, wqBase, q.Handle, w.QBias, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, seqLen, hiddenDim, qDim, numHeads, headDim, true);
            SilkLauncher.GemmBiasRopeF16(runtime, normed, wkBase, k.Handle, w.KBias, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, seqLen, hiddenDim, kvDim, numKvHeads, headDim, true);
        }
        else
        {
            SilkLauncher.GemmBiasRope(runtime, normed, wqBase, q.Handle, w.QBias, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, seqLen, hiddenDim, qDim, numHeads, headDim, true);
            SilkLauncher.GemmBiasRope(runtime, normed, wkBase, k.Handle, w.KBias, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, seqLen, hiddenDim, kvDim, numKvHeads, headDim, true);
        }

        AddRoPELoraDelta(normed, w.QLora, q.Handle, seqLen, hiddenDim, qDim, numHeads);
        AddRoPELoraDelta(normed, w.KLora, k.Handle, seqLen, hiddenDim, kvDim, numKvHeads);
    }

    void AddRoPELoraDelta(nint input, LoraPair? lora, nint output, int seqLen, int inFeatures, int outFeatures, int heads)
    {
        if (lora is null) return;
        int n = seqLen * outFeatures;
        SilkLauncher.Gemm(runtime, input, lora.A, loraTmpBuf, seqLen, inFeatures, loraRank);
        SilkLauncher.Fill(runtime, loraOutBuf, 0f, n);
        SilkLauncher.GemmScaledAdd(runtime, loraTmpBuf, lora.B, loraOutBuf, loraScale, seqLen, loraRank, outFeatures);
        SilkLauncher.Rotary(runtime, loraOutBuf, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, seqLen, heads, headDim, headDim / 2);
        SilkLauncher.Add(runtime, output, loraOutBuf, output, n);
    }

    void GemmWithLora(nint input, nint baseWeight, nint baseScale, int baseNumBlocks, LoraPair? lora, nint output, int rows, int inFeatures, int outFeatures)
    {
        if (lora is not null && (loraTmpBuf == 0 || loraOutBuf == 0))
            throw new InvalidOperationException("LoRA scratch buffers are not allocated.");

        if (int4Weights && lora is null)
        {
            GemmBase(input, baseWeight, baseScale, output, rows, inFeatures, outFeatures, baseNumBlocks);
            return;
        }

        SilkLoraDecodeOps.GemmWithLora(runtime, GemmBase, input, baseWeight, baseScale, baseNumBlocks, lora?.A ?? 0, lora?.B ?? 0, loraRank, loraScale, loraTmpBuf, output, rows, inFeatures, outFeatures, bf16Weights, int8Weights, int4Weights);
    }

    void GemmWithLora(nint input, nint baseWeight, LoraPair? lora, nint output, int rows, int inFeatures, int outFeatures)
    {
        if (int8Weights)
            throw new InvalidOperationException("INT8 GemmWithLora requires base weight scale and numBlocks. Use the overload with baseScale/baseNumBlocks.");
        GemmWithLora(input, baseWeight, 0, 0, lora, output, rows, inFeatures, outFeatures);
    }

    void GatherTokEmb(nint table, nint ids, nint y, int n, int hidden)
    {
        if (bf16Weights) SilkLauncher.GatherBf16(runtime, table, ids, y, n, hidden);
        else SilkLauncher.Gather(runtime, table, ids, y, n, hidden);
    }

    void RmsNormLmHead(nint x, nint gamma, nint weight, nint logits, int aRows, int aCols, int bCols, float eps)
    {
        if (bf16Weights) SilkLauncher.RmsNormLmHeadBf16(runtime, x, gamma, weight, logits, aRows, aCols, bCols, eps);
        else SilkLauncher.RmsNormLmHead(runtime, x, gamma, weight, logits, aRows, aCols, bCols, eps);
    }
    void RmsNormGemv(nint x, nint gamma, ReadOnlySpan<SilkLauncher.GemvSlot> slots, bool hasBias, int aRows, int aCols, float eps)
    {
        if (int8Weights)
        {
            int numBlocks = (aCols + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
            SilkLauncher.RmsNormGemvSubgroupInt8(runtime, x, gamma, slots, hasBias, aRows, aCols, numBlocks, eps);
            return;
        }
        if (int4Weights)
        {
            int numBlocks = (aCols + SilkInt4Quantizer.BlockSize - 1) / SilkInt4Quantizer.BlockSize;
            SilkLauncher.RmsNormGemvInt4(runtime, x, gamma, slots, hasBias, aRows, aCols, numBlocks, eps);
            return;
        }
        if (bf16Weights) SilkLauncher.RmsNormGemvSubgroupBf16(runtime, x, gamma, slots, hasBias, aRows, aCols, eps);
        else SilkLauncher.RmsNormGemvSubgroup(runtime, x, gamma, slots, hasBias, aRows, aCols, eps);
    }

    void RmsNormGemv(nint x, nint gamma, ReadOnlySpan<SilkLauncher.GemvSlot> slots, ReadOnlySpan<LoraPair?> loras, bool hasBias, int aRows, int aCols, float eps)
    {
        Span<nint> loraA = stackalloc nint[loras.Length];
        Span<nint> loraB = stackalloc nint[loras.Length];
        bool anyLora = false;
        for (int i = 0; i < loras.Length; i++)
        {
            var lp = loras[i];
            if (lp is not null) { loraA[i] = lp.A; loraB[i] = lp.B; anyLora = true; }
        }

        if (!anyLora)
        {
            RmsNormGemv(x, gamma, slots, hasBias, aRows, aCols, eps);
            return;
        }

        if (loraTmpBuf == 0 || loraOutBuf == 0)
            throw new InvalidOperationException("LoRA scratch buffers are not allocated.");

        SilkLoraDecodeOps.RmsNormGemvWithLora(runtime, GemmBase, normed.Handle, x, gamma, slots, loraA, loraB, hasBias, aRows, aCols, eps, loraRank, loraScale, loraTmpBuf, bf16Weights, int8Weights, int4Weights);
    }

    bool TryRmsNormGemvQkvRope(
        nint x,
        nint gamma,
        ReadOnlySpan<SilkLauncher.GemvSlot> slots,
        ReadOnlySpan<LoraPair?> loras,
        bool hasBias,
        int aRows,
        int aCols,
        float eps,
        nint posIds,
        nint cosTab,
        nint sinTab,
        int nHeadsQ,
        int nHeadsK,
        int hDim)
    {
        bool anyLora = false;
        for (int i = 0; i < loras.Length; i++)
            if (loras[i] is not null) { anyLora = true; break; }

        if (!anyLora)
        {
            if (int8Weights)
            {
                int numBlocks = (aCols + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
                if (runtime.SupportsSubgroups && runtime.HasKernel(SilkKernels.RmsNormGemvSubgroupInt8Rope))
                    SilkLauncher.RmsNormGemvSubgroupInt8Rope(runtime, x, gamma, slots, hasBias, aRows, aCols, numBlocks, eps, posIds, cosTab, sinTab, nHeadsQ, nHeadsK, hDim);
                else if (runtime.HasKernel(SilkKernels.RmsNormGemvInt8Rope))
                    SilkLauncher.RmsNormGemvInt8Rope(runtime, x, gamma, slots, hasBias, aRows, aCols, numBlocks, eps, posIds, cosTab, sinTab, nHeadsQ, nHeadsK, hDim);
                else
                    return false;
                return true;
            }
            if (int4Weights)
            {
                int numBlocks = (aCols + SilkInt4Quantizer.BlockSize - 1) / SilkInt4Quantizer.BlockSize;
                if (runtime.HasKernel(SilkKernels.RmsNormGemvInt4Rope))
                {
                    SilkLauncher.RmsNormGemvInt4Rope(runtime, x, gamma, slots, hasBias, aRows, aCols, numBlocks, eps, posIds, cosTab, sinTab, nHeadsQ, nHeadsK, hDim);
                    return true;
                }
                return false;
            }

            if (bf16Weights)
            {
                if (runtime.SupportsSubgroups && runtime.HasKernel(SilkKernels.RmsNormGemvSubgroupBf16Rope))
                    SilkLauncher.RmsNormGemvSubgroupBf16Rope(runtime, x, gamma, slots, hasBias, aRows, aCols, eps, posIds, cosTab, sinTab, nHeadsQ, nHeadsK, hDim);
                else if (runtime.HasKernel(SilkKernels.RmsNormGemvBf16Rope))
                    SilkLauncher.RmsNormGemvBf16Rope(runtime, x, gamma, slots, hasBias, aRows, aCols, eps, posIds, cosTab, sinTab, nHeadsQ, nHeadsK, hDim);
                else
                    return false;
                return true;
            }

            SilkLauncher.RmsNormGemvSubgroupRope(runtime, x, gamma, slots, hasBias, aRows, aCols, eps, posIds, cosTab, sinTab, nHeadsQ, nHeadsK, hDim);
            return true;
        }

        // LoRA-active: RmsNorm once, base+LoRA projection per slot, then RoPE on Q/K.
        // RoPE is linear on Q/K, so applying it after (base+delta) is equivalent to RoPE(base)+RoPE(delta).
        SilkLauncher.RmsNorm(runtime, x, gamma, normed.Handle, aRows, aCols, eps);
        int baseNumBlocks = (aCols + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
        for (int i = 0; i < slots.Length; i++)
        {
            var s = slots[i];
            var lp = i < loras.Length ? loras[i] : null;
            GemmWithLora(normed.Handle, s.Weight, s.Scale, baseNumBlocks, lp, s.Output, aRows, aCols, s.Cols);
            if (hasBias && s.Bias != 0)
                SilkLauncher.AddBias(runtime, s.Output, s.Bias, s.Output, aRows, s.Cols);
        }

        SilkLauncher.RotaryQk(runtime, slots[0].Output, slots[1].Output, posIds, cosTab, sinTab, aRows, nHeadsQ, nHeadsK, hDim, hDim / 2);
        return true;
    }

    void MlpBlock(nint x, nint gamma, nint wg, nint wgScale, LoraPair? gateLora, nint wu, nint wuScale, LoraPair? upLora, nint wd, nint wdScale, LoraPair? downLora, nint outBuf, nint residual, int hidden, int inter, float eps2)
    {
        int blockSize = int4Weights ? SilkInt4Quantizer.BlockSize : SilkInt8Quantizer.BlockSize;
        int wgNumBlocks = (hidden + blockSize - 1) / blockSize;
        int wdNumBlocks = (inter + blockSize - 1) / blockSize;

        SilkLoraDecodeOps.MlpBlock(runtime, GemmBase, x, gamma, wg, wgScale, wgNumBlocks,
            gateLora?.A ?? 0, gateLora?.B ?? 0,
            wu, wuScale, wgNumBlocks,
            upLora?.A ?? 0, upLora?.B ?? 0,
            wd, wdScale, wdNumBlocks,
            downLora?.A ?? 0, downLora?.B ?? 0,
            normed.Handle, gate.Handle, up.Handle, mlp.Handle, projected.Handle,
            outBuf, residual, hidden, inter, eps2,
            bf16Weights, int8Weights, useSubgroupSwiGlu: true,
            loraRank, loraScale, loraTmpBuf, int4Weights);
    }

    void DecodeOproj(nint q, nint kCache, nint vCache, nint contextScratch, nint wo, nint woScale, LoraPair? oLora, nint residual, nint outBuf, int kvLen, int numHeads2, int numKvHeads2, int headDim2, int qDim2, int hiddenDim2, float scale2)
    {
        if (flashDecodeMode == SilkFlashDecodeMode.On)
            EnsureFlashDecodePartials(numHeads2, kvLen);

        int blockSize = int4Weights ? SilkInt4Quantizer.BlockSize : SilkInt8Quantizer.BlockSize;
        int woNumBlocks = (qDim2 + blockSize - 1) / blockSize;

        if (int4Weights)
        {
            if (oLora is not null)
                throw new NotSupportedException("INT4 LoRA decode is not implemented (probe path is no-LoRA).");
            if (flashDecodeMode == SilkFlashDecodeMode.On)
            {
                SilkLauncher.DecodeGqaAttention(runtime, q, kCache, vCache, contextScratch,
                    kvLen, numHeads2, numKvHeads2, headDim2, scale2,
                    flashDecodeMode, flashDecodeKvChunkSize,
                    flashPartialMx.Handle, flashPartialSum.Handle, flashPartialAccv.Handle);
            }
            else
            {
                SilkLauncher.DecodeGqaAttention(runtime, q, kCache, vCache, contextScratch, kvLen, numHeads2, numKvHeads2, headDim2, scale2);
            }
            SilkLauncher.GemmGemvAddSubgroupInt4(runtime, contextScratch, wo, woScale, outBuf, residual, qDim2, hiddenDim2, woNumBlocks);
            return;
        }

        SilkLoraDecodeOps.DecodeOproj(runtime, GemmBase, q, kCache, vCache, contextScratch, wo, woScale, woNumBlocks,
            oLora?.A ?? 0, oLora?.B ?? 0, residual, outBuf,
            kvLen, numHeads2, numKvHeads2, headDim2, qDim2, hiddenDim2, scale2,
            bf16Weights, int8Weights, flashDecodeMode, flashDecodeKvChunkSize,
            flashPartialMx.Handle, flashPartialSum.Handle, flashPartialAccv.Handle,
            loraRank, loraScale, loraTmpBuf);
    }

    void EnsureFlashDecodePartials(int numHeads2, int kvLen)
    {
        int numChunks = SilkLauncher.GetFlashDecodeChunkCount(kvLen, flashDecodeKvChunkSize);
        if (numChunks <= 0)
            throw new InvalidOperationException($"Flash-decode produced no kv chunks for kvLen={kvLen}, chunkSize={flashDecodeKvChunkSize}.");

        int partialCount = checked(numHeads2 * numChunks);
        int partialAccvCount = checked(partialCount * SilkKernels.MaxHeadDim);
        flashPartialMx = runtime.Ensure(flashPartialMx, partialCount);
        flashPartialSum = runtime.Ensure(flashPartialSum, partialCount);
        flashPartialAccv = runtime.Ensure(flashPartialAccv, partialAccvCount);
    }

    /// <summary>
    /// Releases resources used by this instance.
    /// </summary>
    public void Dispose()
    {
        if (disposed) return;
        disposed = true;

        foreach (var l in layers ?? Array.Empty<LayerWeights>()) l.Dispose(runtime);
        if (kCache != null) foreach (var b in kCache) if (b != 0) runtime.Release(b);
        if (vCache != null) foreach (var b in vCache) if (b != 0) runtime.Release(b);
        if (q4kRawBuffers != null)
        {
            foreach (var b in q4kRawBuffers.Values)
                if (b.Buffer != 0) runtime.Release(b.Buffer);
        }
        if (tokEmb != 0) runtime.Release(tokEmb);
        if (finalNormW != 0) runtime.Release(finalNormW);
        if (tokEmbTransposed != 0) runtime.Release(tokEmbTransposed);
        if (tokEmbInt8 != 0) runtime.Release(tokEmbInt8);
        if (tokEmbInt8Scale != 0) runtime.Release(tokEmbInt8Scale);
        if (tokEmbInt4 != 0) runtime.Release(tokEmbInt4);
        if (tokEmbInt4Scale != 0) runtime.Release(tokEmbInt4Scale);
        if (partialArgmaxIdx != 0) runtime.Release(partialArgmaxIdx);
        if (partialArgmaxVal != 0) runtime.Release(partialArgmaxVal);
        if (logitsBuf.Handle != 0) runtime.Release(logitsBuf.Handle);
        if (loraTmpBuf != 0) runtime.Release(loraTmpBuf);
        if (loraOutBuf != 0) runtime.Release(loraOutBuf);
        if (flashPartialMx.Handle != 0) runtime.Release(flashPartialMx.Handle);
        if (flashPartialSum.Handle != 0) runtime.Release(flashPartialSum.Handle);
        if (flashPartialAccv.Handle != 0) runtime.Release(flashPartialAccv.Handle);
    }

    // Need to upload tokEmb transposed for LM head. Do in constructor after tokEmb.
    // We'll handle by adding a field initializer via partial constructor? Use post-construction in constructor try block.

    /// <summary>
    /// Represents lora pair.
    /// </summary>
    public sealed class LoraPair
    {
        /// <summary>
        /// Executes a.
        /// </summary>
        public required nint A;
        /// <summary>
        /// Executes b.
        /// </summary>
        public required nint B;
        /// <summary>
        /// Executes in features.
        /// </summary>
        public required int InFeatures;
        /// <summary>
        /// Executes out features.
        /// </summary>
        public required int OutFeatures;
    }

    /// <summary>
    /// Represents layer weights.
    /// </summary>
    public sealed class LayerWeights
    {
        /// <summary>The int8.</summary>
        public readonly bool Int8;
        /// <summary>The int4.</summary>
        internal readonly bool Int4;
        /// <summary>The f16.</summary>
        public readonly bool F16;
        /// <summary>The input norm w.</summary>
        public nint InputNormW;
        /// <summary>The post norm w.</summary>
        public nint PostNormW;
        /// <summary>
        /// Executes wo.
        /// </summary>
        /// <summary>
        /// Executes wv.
        /// </summary>
        /// <summary>
        /// Executes wk.
        /// </summary>
        /// <summary>
        /// Executes wq.
        /// </summary>
        public nint Wq, Wk, Wv, Wo;
        /// <summary>
        /// Executes wo scale.
        /// </summary>
        /// <summary>
        /// Executes wv scale.
        /// </summary>
        /// <summary>
        /// Executes wk scale.
        /// </summary>
        /// <summary>
        /// Executes wq scale.
        /// </summary>
        public nint WqScale, WkScale, WvScale, WoScale;
        /// <summary>
        /// Executes wo f32.
        /// </summary>
        /// <summary>
        /// Executes wv f32.
        /// </summary>
        /// <summary>
        /// Executes wk f32.
        /// </summary>
        /// <summary>
        /// Executes wq f32.
        /// </summary>
        public nint WqF32, WkF32, WvF32, WoF32;
        /// <summary>
        /// Executes v bias.
        /// </summary>
        /// <summary>
        /// Executes k bias.
        /// </summary>
        /// <summary>
        /// Executes q bias.
        /// </summary>
        public nint QBias, KBias, VBias;
        /// <summary>
        /// Executes wdown.
        /// </summary>
        /// <summary>
        /// Executes wup.
        /// </summary>
        /// <summary>
        /// Executes wgate.
        /// </summary>
        public nint Wgate, Wup, Wdown;
        /// <summary>
        /// Executes wdown scale.
        /// </summary>
        /// <summary>
        /// Executes wup scale.
        /// </summary>
        /// <summary>
        /// Executes wgate scale.
        /// </summary>
        public nint WgateScale, WupScale, WdownScale;
        /// <summary>
        /// Executes wdown f32.
        /// </summary>
        /// <summary>
        /// Executes wup f32.
        /// </summary>
        /// <summary>
        /// Executes wgate f32.
        /// </summary>
        public nint WgateF32, WupF32, WdownF32;
        /// <summary>Gets wq prefill.</summary>
        public nint WqPrefill => (Int8 || Int4 || F16) ? WqF32 : Wq;
        /// <summary>Gets wk prefill.</summary>
        public nint WkPrefill => (Int8 || Int4 || F16) ? WkF32 : Wk;
        /// <summary>Gets wv prefill.</summary>
        public nint WvPrefill => (Int8 || Int4 || F16) ? WvF32 : Wv;
        /// <summary>Gets wo prefill.</summary>
        public nint WoPrefill => (Int8 || Int4 || F16) ? WoF32 : Wo;
        /// <summary>Gets wgate prefill.</summary>
        public nint WgatePrefill => (Int8 || Int4 || F16) ? WgateF32 : Wgate;
        /// <summary>Gets wup prefill.</summary>
        public nint WupPrefill => (Int8 || Int4 || F16) ? WupF32 : Wup;
        /// <summary>Gets wdown prefill.</summary>
        public nint WdownPrefill => (Int8 || Int4 || F16) ? WdownF32 : Wdown;
        /// <summary>
        /// Executes down lora.
        /// </summary>
        /// <summary>
        /// Executes up lora.
        /// </summary>
        /// <summary>
        /// Executes gate lora.
        /// </summary>
        /// <summary>
        /// Executes o lora.
        /// </summary>
        /// <summary>
        /// Executes v lora.
        /// </summary>
        /// <summary>
        /// Executes k lora.
        /// </summary>
        /// <summary>
        /// Executes q lora.
        /// </summary>
        public LoraPair? QLora, KLora, VLora, OLora, GateLora, UpLora, DownLora;

        /// <summary>
        /// Initializes a new instance of the <see cref="LayerWeights"/> class.
        /// </summary>
        /// <param name="owner">The owner.</param>
        /// <param name="tensors">The tensors.</param>
        /// <param name="i">The i.</param>
        public LayerWeights(SilkQwenGpuRunner owner, Dictionary<string, (float[] Data, int[] Shape)> tensors, int i)
        {
            Int8 = owner.int8Weights;
            Int4 = owner.int4Weights;
            string p = $"model.layers.{i}";
            InputNormW = Upload(owner, tensors, $"{p}.input_layernorm.weight");
            PostNormW = Upload(owner, tensors, $"{p}.post_attention_layernorm.weight");
            if (owner.int8Weights)
            {
                var (wq, sq) = UploadTInt8(owner, tensors, $"{p}.self_attn.q_proj.weight", owner.hiddenDim);
                Wq = wq; WqScale = sq; WqF32 = UploadT(owner, tensors, $"{p}.self_attn.q_proj.weight");
                var (wk, sk) = UploadTInt8(owner, tensors, $"{p}.self_attn.k_proj.weight", owner.hiddenDim);
                Wk = wk; WkScale = sk; WkF32 = UploadT(owner, tensors, $"{p}.self_attn.k_proj.weight");
                var (wv, sv) = UploadTInt8(owner, tensors, $"{p}.self_attn.v_proj.weight", owner.hiddenDim);
                Wv = wv; WvScale = sv; WvF32 = UploadT(owner, tensors, $"{p}.self_attn.v_proj.weight");
                var (wo, so) = UploadTInt8(owner, tensors, $"{p}.self_attn.o_proj.weight", owner.hiddenDim);
                Wo = wo; WoScale = so; WoF32 = UploadT(owner, tensors, $"{p}.self_attn.o_proj.weight");
            }
            else if (owner.int4Weights)
            {
                var (wq, sq) = UploadTInt4(owner, tensors, $"{p}.self_attn.q_proj.weight", owner.hiddenDim);
                Wq = wq; WqScale = sq; WqF32 = UploadT(owner, tensors, $"{p}.self_attn.q_proj.weight");
                var (wk, sk) = UploadTInt4(owner, tensors, $"{p}.self_attn.k_proj.weight", owner.hiddenDim);
                Wk = wk; WkScale = sk; WkF32 = UploadT(owner, tensors, $"{p}.self_attn.k_proj.weight");
                var (wv, sv) = UploadTInt4(owner, tensors, $"{p}.self_attn.v_proj.weight", owner.hiddenDim);
                Wv = wv; WvScale = sv; WvF32 = UploadT(owner, tensors, $"{p}.self_attn.v_proj.weight");
                var (wo, so) = UploadTInt4(owner, tensors, $"{p}.self_attn.o_proj.weight", owner.hiddenDim);
                Wo = wo; WoScale = so; WoF32 = UploadT(owner, tensors, $"{p}.self_attn.o_proj.weight");
            }
            else
            {
                Wq = UploadT(owner, tensors, $"{p}.self_attn.q_proj.weight");
                Wk = UploadT(owner, tensors, $"{p}.self_attn.k_proj.weight");
                Wv = UploadT(owner, tensors, $"{p}.self_attn.v_proj.weight");
                Wo = UploadT(owner, tensors, $"{p}.self_attn.o_proj.weight");
            }
            QBias = UploadBias(owner, tensors, $"{p}.self_attn.q_proj.bias");
            KBias = UploadBias(owner, tensors, $"{p}.self_attn.k_proj.bias");
            VBias = UploadBias(owner, tensors, $"{p}.self_attn.v_proj.bias");
            if (owner.int8Weights)
            {
                var (wg, sg) = UploadTInt8(owner, tensors, $"{p}.mlp.gate_proj.weight", owner.hiddenDim);
                Wgate = wg; WgateScale = sg; WgateF32 = UploadT(owner, tensors, $"{p}.mlp.gate_proj.weight");
                var (wu, su) = UploadTInt8(owner, tensors, $"{p}.mlp.up_proj.weight", owner.hiddenDim);
                Wup = wu; WupScale = su; WupF32 = UploadT(owner, tensors, $"{p}.mlp.up_proj.weight");
                var (wd, sd) = UploadTInt8(owner, tensors, $"{p}.mlp.down_proj.weight", owner.intermediateDim);
                Wdown = wd; WdownScale = sd; WdownF32 = UploadT(owner, tensors, $"{p}.mlp.down_proj.weight");
            }
            else if (owner.int4Weights)
            {
                var (wg, sg) = UploadTInt4(owner, tensors, $"{p}.mlp.gate_proj.weight", owner.hiddenDim);
                Wgate = wg; WgateScale = sg; WgateF32 = UploadT(owner, tensors, $"{p}.mlp.gate_proj.weight");
                var (wu, su) = UploadTInt4(owner, tensors, $"{p}.mlp.up_proj.weight", owner.hiddenDim);
                Wup = wu; WupScale = su; WupF32 = UploadT(owner, tensors, $"{p}.mlp.up_proj.weight");
                var (wd, sd) = UploadTInt4(owner, tensors, $"{p}.mlp.down_proj.weight", owner.intermediateDim);
                Wdown = wd; WdownScale = sd; WdownF32 = UploadT(owner, tensors, $"{p}.mlp.down_proj.weight");
            }
            else
            {
                Wgate = UploadT(owner, tensors, $"{p}.mlp.gate_proj.weight");
                Wup = UploadT(owner, tensors, $"{p}.mlp.up_proj.weight");
                Wdown = UploadT(owner, tensors, $"{p}.mlp.down_proj.weight");
            }
        }

        static nint UploadBias(SilkQwenGpuRunner owner, Dictionary<string, (float[] Data, int[] Shape)> tensors, string key)
        {
            var t = WeightLayout.Req(tensors, key, "Silk");
            nint buf = owner.runtime.Allocate(t.Data.Length);
            owner.runtime.Upload(buf, t.Data);
            return buf;
        }

        static nint Upload(SilkQwenGpuRunner owner, Dictionary<string, (float[] Data, int[] Shape)> tensors, string key)
        {
            var t = WeightLayout.Req(tensors, key, "Silk");
            nint buf = owner.runtime.Allocate(t.Data.Length);
            owner.runtime.Upload(buf, t.Data);
            return buf;
        }

        static nint UploadT(SilkQwenGpuRunner owner, Dictionary<string, (float[] Data, int[] Shape)> tensors, string key)
        {
            var data = WeightLayout.Transposed(tensors, key, "Silk");
            nint buf = owner.runtime.Allocate(data.Length);
            owner.runtime.Upload(buf, data);
            return buf;
        }

        static (nint, nint) UploadTInt8(SilkQwenGpuRunner owner, Dictionary<string, (float[] Data, int[] Shape)> tensors, string key, int inDim)
        {
            var data = WeightLayout.Transposed(tensors, key, "Silk");
            int outDim = data.Length / inDim;
            var (qw, sc) = SilkInt8Quantizer.Quantize(data.AsSpan(), inDim, outDim);
            nint wbuf = owner.runtime.Allocate(qw.Length);
            owner.runtime.Upload(wbuf, qw.AsSpan());
            nint sbuf = owner.runtime.Allocate(sc.Length);
            owner.runtime.Upload(sbuf, sc.AsSpan());
            return (wbuf, sbuf);
        }

        static (nint, nint) UploadTInt4(SilkQwenGpuRunner owner, Dictionary<string, (float[] Data, int[] Shape)> tensors, string key, int inDim)
        {
            var data = WeightLayout.Transposed(tensors, key, "Silk");
            int outDim = data.Length / inDim;
            var (qw, sc) = SilkInt4Quantizer.Quantize(data.AsSpan(), inDim, outDim);
            nint wbuf = owner.runtime.AllocateBytes((ulong)qw.Length);
            owner.runtime.Upload(wbuf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(qw.AsSpan()));
            nint sbuf = owner.runtime.Allocate(sc.Length);
            owner.runtime.Upload(sbuf, sc.AsSpan());
            return (wbuf, sbuf);
        }

        static (nint, nint) UploadTBf16Int8(SilkQwenGpuRunner owner, Dictionary<string, (System.Numerics.BFloat16[] Data, int[] Shape)> tensors, string key, int inDim)
        {
            var data = WeightLayout.Transposed(tensors, key, "Silk");
            int outDim = data.Length / inDim;
            var (qw, sc) = SilkInt8Quantizer.QuantizeFromBf16(
                System.Runtime.InteropServices.MemoryMarshal.Cast<System.Numerics.BFloat16, ushort>(data.AsSpan()),
                outDim, inDim);
            nint wbuf = owner.runtime.Allocate(qw.Length);
            owner.runtime.Upload(wbuf, qw.AsSpan());
            nint sbuf = owner.runtime.Allocate(sc.Length);
            owner.runtime.Upload(sbuf, sc.AsSpan());
            return (wbuf, sbuf);
        }

        static nint UploadTBf16AsF32(SilkQwenGpuRunner owner, Dictionary<string, (System.Numerics.BFloat16[] Data, int[] Shape)> tensors, string key)
        {
            var data = WeightLayout.Transposed(tensors, key, "Silk");
            var f = new float[data.Length];
            for (int i = 0; i < f.Length; i++) f[i] = (float)data[i];
            nint buf = owner.runtime.Allocate(f.Length);
            owner.runtime.Upload(buf, f);
            return buf;
        }

        static float Widen(System.Numerics.BFloat16 b) => (float)b;
        // helper not needed beyond below

        /// <summary>
        /// Initializes a new instance of the <see cref="LayerWeights"/> class.
        /// </summary>
        /// <param name="owner">The owner.</param>
        /// <param name="tensors">The tensors.</param>
        /// <param name="i">The i.</param>
        public LayerWeights(SilkQwenGpuRunner owner, Dictionary<string, (System.Numerics.BFloat16[] Data, int[] Shape)> tensors, int i)
        {
            Int8 = owner.int8Weights;
            string p = $"model.layers.{i}";
            InputNormW = UploadFloat(owner, tensors, $"{p}.input_layernorm.weight");
            PostNormW = UploadFloat(owner, tensors, $"{p}.post_attention_layernorm.weight");
            if (owner.int8Weights)
            {
                var (wq, sq) = UploadTBf16Int8(owner, tensors, $"{p}.self_attn.q_proj.weight", owner.hiddenDim);
                Wq = wq; WqScale = sq; WqF32 = UploadTBf16AsF32(owner, tensors, $"{p}.self_attn.q_proj.weight");
                var (wk, sk) = UploadTBf16Int8(owner, tensors, $"{p}.self_attn.k_proj.weight", owner.hiddenDim);
                Wk = wk; WkScale = sk; WkF32 = UploadTBf16AsF32(owner, tensors, $"{p}.self_attn.k_proj.weight");
                var (wv, sv) = UploadTBf16Int8(owner, tensors, $"{p}.self_attn.v_proj.weight", owner.hiddenDim);
                Wv = wv; WvScale = sv; WvF32 = UploadTBf16AsF32(owner, tensors, $"{p}.self_attn.v_proj.weight");
                var (wo, so) = UploadTBf16Int8(owner, tensors, $"{p}.self_attn.o_proj.weight", owner.hiddenDim);
                Wo = wo; WoScale = so; WoF32 = UploadTBf16AsF32(owner, tensors, $"{p}.self_attn.o_proj.weight");
            }
            else
            {
                Wq = UploadTBf16(owner, tensors, $"{p}.self_attn.q_proj.weight");
                Wk = UploadTBf16(owner, tensors, $"{p}.self_attn.k_proj.weight");
                Wv = UploadTBf16(owner, tensors, $"{p}.self_attn.v_proj.weight");
                Wo = UploadTBf16(owner, tensors, $"{p}.self_attn.o_proj.weight");
            }
            QBias = UploadBiasFloat(owner, tensors, $"{p}.self_attn.q_proj.bias");
            KBias = UploadBiasFloat(owner, tensors, $"{p}.self_attn.k_proj.bias");
            VBias = UploadBiasFloat(owner, tensors, $"{p}.self_attn.v_proj.bias");
            if (owner.int8Weights)
            {
                var (wg, sg) = UploadTBf16Int8(owner, tensors, $"{p}.mlp.gate_proj.weight", owner.hiddenDim);
                Wgate = wg; WgateScale = sg; WgateF32 = UploadTBf16AsF32(owner, tensors, $"{p}.mlp.gate_proj.weight");
                var (wu, su) = UploadTBf16Int8(owner, tensors, $"{p}.mlp.up_proj.weight", owner.hiddenDim);
                Wup = wu; WupScale = su; WupF32 = UploadTBf16AsF32(owner, tensors, $"{p}.mlp.up_proj.weight");
                var (wd, sd) = UploadTBf16Int8(owner, tensors, $"{p}.mlp.down_proj.weight", owner.intermediateDim);
                Wdown = wd; WdownScale = sd; WdownF32 = UploadTBf16AsF32(owner, tensors, $"{p}.mlp.down_proj.weight");
            }
            else
            {
                Wgate = UploadTBf16(owner, tensors, $"{p}.mlp.gate_proj.weight");
                Wup = UploadTBf16(owner, tensors, $"{p}.mlp.up_proj.weight");
                Wdown = UploadTBf16(owner, tensors, $"{p}.mlp.down_proj.weight");
            }
        }

        /// <summary>
        /// Initializes a new instance of the <see cref="LayerWeights"/> class.
        /// </summary>
        /// <param name="owner">The owner.</param>
        /// <param name="tensors">The tensors.</param>
        /// <param name="i">The i.</param>
        public LayerWeights(SilkQwenGpuRunner owner, Dictionary<string, (Half[] Data, int[] Shape)> tensors, int i)
        {
            Int8 = owner.int8Weights;
            F16 = owner.f16Weights;
            string p = $"model.layers.{i}";
            InputNormW = UploadFloat(owner, tensors, $"{p}.input_layernorm.weight");
            PostNormW = UploadFloat(owner, tensors, $"{p}.post_attention_layernorm.weight");
            if (owner.int8Weights)
            {
                var (wq, sq) = UploadTHalfInt8(owner, tensors, $"{p}.self_attn.q_proj.weight", owner.hiddenDim);
                Wq = wq; WqScale = sq; WqF32 = UploadTHalfAsF32(owner, tensors, $"{p}.self_attn.q_proj.weight");
                var (wk, sk) = UploadTHalfInt8(owner, tensors, $"{p}.self_attn.k_proj.weight", owner.hiddenDim);
                Wk = wk; WkScale = sk; WkF32 = UploadTHalfAsF32(owner, tensors, $"{p}.self_attn.k_proj.weight");
                var (wv, sv) = UploadTHalfInt8(owner, tensors, $"{p}.self_attn.v_proj.weight", owner.hiddenDim);
                Wv = wv; WvScale = sv; WvF32 = UploadTHalfAsF32(owner, tensors, $"{p}.self_attn.v_proj.weight");
                var (wo, so) = UploadTHalfInt8(owner, tensors, $"{p}.self_attn.o_proj.weight", owner.hiddenDim);
                Wo = wo; WoScale = so; WoF32 = UploadTHalfAsF32(owner, tensors, $"{p}.self_attn.o_proj.weight");
            }
            else
            {
                Wq = UploadTHalf(owner, tensors, $"{p}.self_attn.q_proj.weight");
                Wk = UploadTHalf(owner, tensors, $"{p}.self_attn.k_proj.weight");
                Wv = UploadTHalf(owner, tensors, $"{p}.self_attn.v_proj.weight");
                Wo = UploadTHalf(owner, tensors, $"{p}.self_attn.o_proj.weight");
                WqF32 = UploadTHalfAsF32(owner, tensors, $"{p}.self_attn.q_proj.weight");
                WkF32 = UploadTHalfAsF32(owner, tensors, $"{p}.self_attn.k_proj.weight");
                WvF32 = UploadTHalfAsF32(owner, tensors, $"{p}.self_attn.v_proj.weight");
                WoF32 = UploadTHalfAsF32(owner, tensors, $"{p}.self_attn.o_proj.weight");
            }
            QBias = UploadFloat(owner, tensors, $"{p}.self_attn.q_proj.bias");
            KBias = UploadFloat(owner, tensors, $"{p}.self_attn.k_proj.bias");
            VBias = UploadFloat(owner, tensors, $"{p}.self_attn.v_proj.bias");
            if (owner.int8Weights)
            {
                var (wg, sg) = UploadTHalfInt8(owner, tensors, $"{p}.mlp.gate_proj.weight", owner.hiddenDim);
                Wgate = wg; WgateScale = sg; WgateF32 = UploadTHalfAsF32(owner, tensors, $"{p}.mlp.gate_proj.weight");
                var (wu, su) = UploadTHalfInt8(owner, tensors, $"{p}.mlp.up_proj.weight", owner.hiddenDim);
                Wup = wu; WupScale = su; WupF32 = UploadTHalfAsF32(owner, tensors, $"{p}.mlp.up_proj.weight");
                var (wd, sd) = UploadTHalfInt8(owner, tensors, $"{p}.mlp.down_proj.weight", owner.intermediateDim);
                Wdown = wd; WdownScale = sd; WdownF32 = UploadTHalfAsF32(owner, tensors, $"{p}.mlp.down_proj.weight");
            }
            else
            {
                Wgate = UploadTHalf(owner, tensors, $"{p}.mlp.gate_proj.weight");
                Wup = UploadTHalf(owner, tensors, $"{p}.mlp.up_proj.weight");
                Wdown = UploadTHalf(owner, tensors, $"{p}.mlp.down_proj.weight");
                WgateF32 = UploadTHalfAsF32(owner, tensors, $"{p}.mlp.gate_proj.weight");
                WupF32 = UploadTHalfAsF32(owner, tensors, $"{p}.mlp.up_proj.weight");
                WdownF32 = UploadTHalfAsF32(owner, tensors, $"{p}.mlp.down_proj.weight");
            }
        }

        static nint UploadFloat(SilkQwenGpuRunner owner, Dictionary<string, (Half[] Data, int[] Shape)> tensors, string key)
        {
            var t = WeightLayout.Req(tensors, key, "Silk");
            var f = new float[t.Data.Length];
            for (int i = 0; i < f.Length; i++) f[i] = (float)t.Data[i];
            nint buf = owner.runtime.Allocate(f.Length);
            owner.runtime.Upload(buf, f);
            return buf;
        }

        static nint UploadTHalf(SilkQwenGpuRunner owner, Dictionary<string, (Half[] Data, int[] Shape)> tensors, string key)
        {
            var data = WeightLayout.Transposed(tensors, key, "Silk");
            var us = new ushort[data.Length];
            for (int i = 0; i < data.Length; i++) us[i] = BitConverter.HalfToUInt16Bits(data[i]);
            nint buf = owner.runtime.AllocateBytes((ulong)us.Length * sizeof(ushort));
            owner.runtime.Upload(buf, us.AsSpan());
            return buf;
        }

        static nint UploadTHalfAsF32(SilkQwenGpuRunner owner, Dictionary<string, (Half[] Data, int[] Shape)> tensors, string key)
        {
            var data = WeightLayout.Transposed(tensors, key, "Silk");
            var f = new float[data.Length];
            for (int i = 0; i < f.Length; i++) f[i] = (float)data[i];
            nint buf = owner.runtime.Allocate(f.Length);
            owner.runtime.Upload(buf, f);
            return buf;
        }

        static (nint, nint) UploadTHalfInt8(SilkQwenGpuRunner owner, Dictionary<string, (Half[] Data, int[] Shape)> tensors, string key, int inDim)
        {
            var data = WeightLayout.Transposed(tensors, key, "Silk");
            int outDim = data.Length / inDim;
            var f = new float[data.Length];
            for (int i = 0; i < f.Length; i++) f[i] = (float)data[i];
            var (qw, sc) = SilkInt8Quantizer.Quantize(f.AsSpan(), inDim, outDim);
            nint wbuf = owner.runtime.Allocate(qw.Length);
            owner.runtime.Upload(wbuf, qw.AsSpan());
            nint sbuf = owner.runtime.Allocate(sc.Length);
            owner.runtime.Upload(sbuf, sc.AsSpan());
            return (wbuf, sbuf);
        }

        static nint UploadFloat(SilkQwenGpuRunner owner, Dictionary<string, (System.Numerics.BFloat16[] Data, int[] Shape)> tensors, string key)
        {
            var t = WeightLayout.Req(tensors, key, "Silk");
            var f = new float[t.Data.Length];
            for (int i = 0; i < f.Length; i++) f[i] = (float)t.Data[i];
            nint buf = owner.runtime.Allocate(f.Length);
            owner.runtime.Upload(buf, f);
            return buf;
        }
        static nint UploadBiasFloat(SilkQwenGpuRunner owner, Dictionary<string, (System.Numerics.BFloat16[] Data, int[] Shape)> tensors, string key)
            => UploadFloat(owner, tensors, key);
        static nint UploadTBf16(SilkQwenGpuRunner owner, Dictionary<string, (System.Numerics.BFloat16[] Data, int[] Shape)> tensors, string key)
        {
            var data = WeightLayout.Transposed(tensors, key, "Silk");
            // Device storage is BF16 bit-pattern (ushort); bit-preserving reinterpretation.
            var us = System.Runtime.InteropServices.MemoryMarshal.Cast<System.Numerics.BFloat16, ushort>(data.AsSpan());
            var arr = new ushort[us.Length];
            us.CopyTo(arr);
            nint buf = owner.runtime.Allocate(arr.Length);
            owner.runtime.Upload(buf, arr.AsSpan());
            return buf;
        }

        /// <summary>
        /// Releases resources used by this instance.
        /// </summary>
        /// <param name="rt">The rt.</param>
        public void Dispose(SilkRuntime rt)
        {
            rt.Release(InputNormW); rt.Release(PostNormW);
            rt.Release(Wq); rt.Release(Wk); rt.Release(Wv); rt.Release(Wo);
            if (WqScale != 0) rt.Release(WqScale);
            if (WkScale != 0) rt.Release(WkScale);
            if (WvScale != 0) rt.Release(WvScale);
            if (WoScale != 0) rt.Release(WoScale);
            if (WqF32 != 0) rt.Release(WqF32);
            if (WkF32 != 0) rt.Release(WkF32);
            if (WvF32 != 0) rt.Release(WvF32);
            if (WoF32 != 0) rt.Release(WoF32);
            rt.Release(QBias); rt.Release(KBias); rt.Release(VBias);
            rt.Release(Wgate); rt.Release(Wup); rt.Release(Wdown);
            if (WgateScale != 0) rt.Release(WgateScale);
            if (WupScale != 0) rt.Release(WupScale);
            if (WdownScale != 0) rt.Release(WdownScale);
            if (WgateF32 != 0) rt.Release(WgateF32);
            if (WupF32 != 0) rt.Release(WupF32);
            if (WdownF32 != 0) rt.Release(WdownF32);
            ReleaseLora(rt, QLora); ReleaseLora(rt, KLora); ReleaseLora(rt, VLora); ReleaseLora(rt, OLora);
            ReleaseLora(rt, GateLora); ReleaseLora(rt, UpLora); ReleaseLora(rt, DownLora);
        }

        static void ReleaseLora(SilkRuntime rt, LoraPair? p)
        {
            if (p is null) return;
            if (p.A != 0) rt.Release(p.A);
            if (p.B != 0) rt.Release(p.B);
        }
    }
}

/// <summary>
/// Represents qwen silk config.
/// </summary>
public sealed record QwenSilkConfig
{
    /// <summary>Gets or sets hidden size.</summary>
    public int HiddenSize { get; init; } = 896;
    /// <summary>Gets or sets num hidden layers.</summary>
    public int NumHiddenLayers { get; init; } = 24;
    /// <summary>Gets or sets num attention heads.</summary>
    public int NumAttentionHeads { get; init; } = 14;
    /// <summary>Gets or sets num key value heads.</summary>
    public int NumKeyValueHeads { get; init; } = 2;
    /// <summary>Gets or sets intermediate size.</summary>
    public int IntermediateSize { get; init; } = 4864;
    /// <summary>Gets or sets vocab size.</summary>
    public int VocabSize { get; init; } = 151936;
    /// <summary>Gets or sets max position embeddings.</summary>
    public int MaxPositionEmbeddings { get; init; } = 32768;
    /// <summary>Gets or sets rms norm eps.</summary>
    public float RmsNormEps { get; init; } = 1e-6f;
    /// <summary>Gets or sets rope theta.</summary>
    public float RopeTheta { get; init; } = 1000000f;
}
