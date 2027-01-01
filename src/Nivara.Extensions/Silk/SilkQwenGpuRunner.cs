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
    readonly int slidingWindow;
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
    readonly bool ggufRawWeights;
    nint tokEmbQuantBuf;
    Nivara.AI.GgmlType tokEmbQuantType;
    // LM head projection weights. Aliased to tokEmb* when tie_word_embeddings is true.
    nint lmHeadTransposed;
    nint lmHeadQuantBuf;
    Nivara.AI.GgmlType lmHeadQuantType;
    nint lmHeadInt8;
    nint lmHeadInt8Scale;
    int lmHeadInt8NumBlocks;
    nint lmHeadInt4;
    nint lmHeadInt4Scale;
    int lmHeadInt4NumBlocks;
    bool separateLmHead;
    Nivara.AI.GgmlType lastLayerWoType;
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
    double profileAttentionMs;
    double profileOProjMs;
    double profileAttentionOProjMs;
    double profileMlpMs;
    double profileMlpGateUpMs;
    double profileMlpDownMs;
    double profileFinalNormLmHeadMs;
    double profileArgmaxMs;
    int profileQkvKernelDispatches;
    int profileQkvFusedPathCalls;
    int profileQkvFallbackPathCalls;
    int profileQkvRotaryDispatches;
    int profileMlpGateUpDispatches;
    int profileMlpDownDispatches;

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
        profileAttentionMs = 0;
        profileOProjMs = 0;
        profileAttentionOProjMs = 0;
        profileMlpMs = 0;
        profileMlpGateUpMs = 0;
        profileMlpDownMs = 0;
        profileFinalNormLmHeadMs = 0;
        profileArgmaxMs = 0;
        profileQkvKernelDispatches = 0;
        profileQkvFusedPathCalls = 0;
        profileQkvFallbackPathCalls = 0;
        profileQkvRotaryDispatches = 0;
        profileMlpGateUpDispatches = 0;
        profileMlpDownDispatches = 0;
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
        profileArgmaxMs)
    {
        AttentionMs = profileAttentionMs,
        OProjMs = profileOProjMs,
        MlpGateUpMs = profileMlpGateUpMs,
        MlpDownMs = profileMlpDownMs,
        MlpGateUpKernelDispatches = profileMlpGateUpDispatches,
        MlpDownKernelDispatches = profileMlpDownDispatches,
    };

    internal string GetQkvDispatchSummary()
    {
        if (profileTokens == 0) return "QKV dispatches/token: n/a (no profiled tokens)";
        return $"QKV dispatches/token: kernels={(double)profileQkvKernelDispatches / profileTokens:F2} (fused-rope layers/token={(double)profileQkvFusedPathCalls / profileTokens:F2}, fallback layers/token={(double)profileQkvFallbackPathCalls / profileTokens:F2}, rotary dispatches/token={(double)profileQkvRotaryDispatches / profileTokens:F2}; Q+K+V GEMV work is inside fused/fallback kernel dispatches; Q/K RoPE is fused in fused path, separate in fallback)";
    }

    internal string GetMlpDispatchSummary()
    {
        if (profileTokens == 0) return "MLP dispatches/token: n/a (no profiled tokens)";
        int total = profileMlpGateUpDispatches + profileMlpDownDispatches;
        return $"MLP dispatches/token: kernels={(double)total / profileTokens:F2} (gate+up dispatches/token={(double)profileMlpGateUpDispatches / profileTokens:F2}, down dispatches/token={(double)profileMlpDownDispatches / profileTokens:F2}; gate+up is fused RMSNorm+GEMV+SwiGLU, down is GEMV+residual add)";
    }

    bool disposed;

    /// <summary>
    /// Initializes a new instance of the <see cref="SilkQwenGpuRunner"/> class for native GGUF quantized weights.
    /// </summary>
    /// <remarks>
    /// Stores native GGUF buffers for Q4_K/Q5_0/Q6_K/Q8_0/Q4_0 and transposed F16/BF16 projections.
    /// F32 tensors are uploaded as F32. K-quant projections also keep a dequantized F32 prefill copy.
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
        ggufRawWeights = quantization == SilkWeightQuantization.GgufRawQuantized;
        if (!ggufRawWeights)
            throw new NotSupportedException($"GGUF raw-tensor constructor requires {nameof(SilkWeightQuantization.GgufRawQuantized)} quantization mode (raw GGUF path). Got '{quantization}'.");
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
        slidingWindow = config.SlidingWindow;
        seqCap = maxPos;
        vocabSize = config.VocabSize;
        runtime.EnsureAttentionLocalMemory(headDim);

        try
        {
            // Token embedding: keep raw quantized buffer for native LM head GEMV and also upload F32 for GatherRows.
            if (!tensors.TryGetValue("model.embed_tokens.weight", out var emb))
                throw new InvalidOperationException($"GGUF tensor 'model.embed_tokens.weight' not found in '{sourcePath}'.");
            var embDecoded = Nivara.AI.GgufTensorDecoder.Decode(emb.Info, emb.RawBytes, sourcePath);
            tokEmb = runtime.Allocate(embDecoded.Data.Length);
            runtime.Upload(tokEmb, embDecoded.Data);
            // Transposed F32 embedding not used for quantized LM head; keep 0.
            tokEmbTransposed = 0;
            tokEmbInt8 = 0; tokEmbInt8Scale = 0; tokEmbInt8NumBlocks = 0;
            tokEmbInt4 = 0; tokEmbInt4Scale = 0; tokEmbInt4NumBlocks = 0;

            // GatherRows uses the F32 table uploaded above. LM head uses a native buffer when the type has one.
            if (GgufRawWeightPolicy.KeepsNativeRawBuffer(emb.Info.Type))
            {
                tokEmbQuantBuf = runtime.AllocateBytes((ulong)emb.RawBytes.Length);
                runtime.Upload(tokEmbQuantBuf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(emb.RawBytes.AsSpan()));
                tokEmbQuantType = emb.Info.Type;
            }
            else if (GgufRawWeightPolicy.KeepsNativeNarrowBuffer(emb.Info.Type))
            {
                tokEmbQuantBuf = UploadTransposedNarrow(runtime, emb.RawBytes, embDecoded.Shape);
                tokEmbQuantType = emb.Info.Type;
            }
            else
            {
                GgufRawWeightPolicy.RequireF32BufferExecution(emb.Info.Type, "model.embed_tokens.weight");
                tokEmbQuantBuf = 0;
                tokEmbQuantType = Nivara.AI.GgmlType.F32;
                // Need transposed F32 for F32 lm head path.
                var transposed = Transpose2D(embDecoded.Data, embDecoded.Shape);
                tokEmbTransposed = runtime.Allocate(transposed.Length);
                runtime.Upload(tokEmbTransposed, transposed);
            }

            // Default LM head to tied embedding weights.
            lmHeadTransposed = tokEmbTransposed;
            lmHeadQuantBuf = tokEmbQuantBuf;
            lmHeadQuantType = tokEmbQuantType;
            lmHeadInt8 = 0; lmHeadInt8Scale = 0; lmHeadInt8NumBlocks = 0;
            lmHeadInt4 = 0; lmHeadInt4Scale = 0; lmHeadInt4NumBlocks = 0;
            separateLmHead = false;

            // Untied LM head: load model.lm_head.weight when present.
            if (tensors.TryGetValue("lm_head.weight", out var lmHead))
            {
                separateLmHead = true;
                if (GgufRawWeightPolicy.KeepsNativeRawBuffer(lmHead.Info.Type))
                {
                    lmHeadQuantBuf = runtime.AllocateBytes((ulong)lmHead.RawBytes.Length);
                    runtime.Upload(lmHeadQuantBuf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(lmHead.RawBytes.AsSpan()));
                    lmHeadQuantType = lmHead.Info.Type;
                    lmHeadTransposed = 0;
                }
                else if (GgufRawWeightPolicy.KeepsNativeNarrowBuffer(lmHead.Info.Type))
                {
                    lmHeadQuantBuf = UploadTransposedNarrow(runtime, lmHead.RawBytes, lmHead.Shape);
                    lmHeadQuantType = lmHead.Info.Type;
                    lmHeadTransposed = 0;
                }
                else
                {
                    GgufRawWeightPolicy.RequireF32BufferExecution(lmHead.Info.Type, "lm_head.weight");
                    var lmDecoded = Nivara.AI.GgufTensorDecoder.Decode(lmHead.Info, lmHead.RawBytes, sourcePath);
                    var lmTransposed = Transpose2D(lmDecoded.Data, lmDecoded.Shape);
                    lmHeadTransposed = runtime.Allocate(lmTransposed.Length);
                    runtime.Upload(lmHeadTransposed, lmTransposed);
                    lmHeadQuantBuf = 0;
                    lmHeadQuantType = Nivara.AI.GgmlType.F32;
                }
            }

            finalNormW = UploadF32TensorStatic(runtime, tensors, "model.norm.weight", sourcePath);

            layers = new LayerWeights[config.NumHiddenLayers];
            for (int i = 0; i < config.NumHiddenLayers; i++)
                layers[i] = new LayerWeights(this, tensors, i, sourcePath);

            rotary = new RotaryEmbedding<float>(headDim, maxPos, ropeTheta);
            kCache = new nint[config.NumHiddenLayers];
            vCache = new nint[config.NumHiddenLayers];
            for (int i = 0; i < config.NumHiddenLayers; i++)
            {
                kCache[i] = runtime.Allocate(seqCap * kvDim);
                vCache[i] = runtime.Allocate(seqCap * kvDim);
            }

            cosBuf = new SilkRuntime.SilkBuffer();
            sinBuf = new SilkRuntime.SilkBuffer();
            x = new SilkRuntime.SilkBuffer();
            normed = new SilkRuntime.SilkBuffer();
            q = new SilkRuntime.SilkBuffer();
            k = new SilkRuntime.SilkBuffer();
            v = new SilkRuntime.SilkBuffer();
            context = new SilkRuntime.SilkBuffer();
            projected = new SilkRuntime.SilkBuffer();
            gate = new SilkRuntime.SilkBuffer();
            up = new SilkRuntime.SilkBuffer();
            mlp = new SilkRuntime.SilkBuffer();
            idsBuf = new SilkRuntime.SilkBuffer();
            posIdsBuf = new SilkRuntime.SilkBuffer();
            logitsBuf = new SilkRuntime.SilkBuffer();
            flashPartialMx = new SilkRuntime.SilkBuffer();
            flashPartialSum = new SilkRuntime.SilkBuffer();
            flashPartialAccv = new SilkRuntime.SilkBuffer();

            argmaxGroups = (vocabSize + 255) / 256;
            partialArgmaxIdx = runtime.Allocate(argmaxGroups);
            partialArgmaxVal = runtime.Allocate(argmaxGroups);
            loraRank = 0;
            loraScale = 1f;
            loraTmpBuf = 0;
            loraOutBuf = 0;
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    static nint UploadF32TensorStatic(SilkRuntime runtime, Dictionary<string, (Nivara.AI.GgufTensorInfo Info, byte[] RawBytes, int[] Shape)> tensors, string key, string sourcePath)
    {
        if (!tensors.TryGetValue(key, out var t))
            throw new InvalidOperationException($"GGUF tensor '{key}' not found in '{sourcePath}'.");
        float[] data = t.Info.Type == Nivara.AI.GgmlType.F32
            ? (t.RawBytes.Length / sizeof(float)) == 0 ? Array.Empty<float>() : BytesToF32Static(t.RawBytes)
            : Nivara.AI.GgufTensorDecoder.Decode(t.Info, t.RawBytes, sourcePath).Data;
        nint buf = runtime.Allocate(data.Length);
        runtime.Upload(buf, data);
        return buf;
    }

    static float[] BytesToF32Static(byte[] bytes)
    {
        var data = new float[bytes.Length / sizeof(float)];
        System.Buffer.BlockCopy(bytes, 0, data, 0, bytes.Length);
        return data;
    }

    static nint UploadTransposedNarrow(SilkRuntime runtime, byte[] raw, int[] shape)
    {
        if (shape.Length != 2)
            throw new InvalidOperationException($"Expected 2D tensor shape, got [{string.Join(",", shape)}].");
        int rows = shape[0];
        int cols = shape[1];
        if (raw.Length != rows * cols * sizeof(ushort))
            throw new InvalidOperationException($"Narrow tensor byte length {raw.Length} does not match shape [{rows},{cols}].");
        var transposed = new ushort[rows * cols];
        for (int r = 0; r < rows; r++)
        {
            int rowOffset = r * cols;
            for (int c = 0; c < cols; c++)
                transposed[c * rows + r] = System.Buffers.Binary.BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan((rowOffset + c) * sizeof(ushort), sizeof(ushort)));
        }
        nint buf = runtime.AllocateBytes((ulong)transposed.Length * sizeof(ushort));
        runtime.Upload(buf, transposed);
        return buf;
    }

    static float[] Transpose2D(float[] data, int[] shape)
    {
        if (shape.Length != 2)
            throw new InvalidOperationException($"Expected 2D tensor shape, got [{string.Join(",", shape)}].");
        int rows = shape[0];
        int cols = shape[1];
        if (data.Length != rows * cols)
            throw new InvalidOperationException($"Tensor data length {data.Length} does not match shape [{rows},{cols}].");
        var transposed = new float[data.Length];
        for (int r = 0; r < rows; r++)
        {
            int rowOffset = r * cols;
            for (int c = 0; c < cols; c++)
                transposed[c * rows + r] = data[rowOffset + c];
        }
        return transposed;
    }

    internal static SilkQwenGpuRunner FromGguf(
        SilkRuntime runtime,
        QwenSilkConfig config,
        string ggufPath,
        SilkFlashDecodeMode flashDecodeMode = SilkFlashDecodeMode.Off,
        int flashDecodeKvChunkSize = 256)
    {
        var (_, tensors) = Nivara.AI.GgufQwenModelReader.LoadRawMapped(ggufPath);
        return new SilkQwenGpuRunner(runtime, config, tensors, ggufPath, SilkWeightQuantization.GgufRawQuantized, flashDecodeMode, flashDecodeKvChunkSize);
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
        ggufRawWeights = quantization == SilkWeightQuantization.GgufRawQuantized;
        if (quantization != SilkWeightQuantization.None && !int8Weights && !int4Weights && !ggufRawWeights)
            throw new NotSupportedException($"Quantization '{quantization}' is not supported by SilkQwenGpuRunner yet.");
        this.bf16Weights = false && !int8Weights && !int4Weights && !ggufRawWeights;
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
        slidingWindow = config.SlidingWindow;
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
                tokEmbInt8 = runtime.AllocateBytes((ulong)qw.Length);
                runtime.Upload(tokEmbInt8, qw.AsSpan());
                tokEmbInt8Scale = runtime.Allocate(sc.Length);
                runtime.Upload(tokEmbInt8Scale, sc.AsSpan());
                tokEmbInt8NumBlocks = (hiddenDim + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
            }
            if (int4Weights)
            {
                var (packed, scale, dequant) = SilkInt4Quantizer.Upload(runtime, tokEmbT, hiddenDim);
                tokEmbInt4 = packed;
                tokEmbInt4Scale = scale;
                runtime.Release(tokEmbTransposed);
                tokEmbTransposed = dequant;
                tokEmbInt4NumBlocks = (hiddenDim + SilkInt4Quantizer.BlockSize - 1) / SilkInt4Quantizer.BlockSize;
            }

            // Default LM head to tied embedding weights.
            lmHeadTransposed = tokEmbTransposed;
            lmHeadQuantBuf = 0;
            lmHeadQuantType = Nivara.AI.GgmlType.F32;
            lmHeadInt8 = tokEmbInt8;
            lmHeadInt8Scale = tokEmbInt8Scale;
            lmHeadInt8NumBlocks = tokEmbInt8NumBlocks;
            lmHeadInt4 = tokEmbInt4;
            lmHeadInt4Scale = tokEmbInt4Scale;
            lmHeadInt4NumBlocks = tokEmbInt4NumBlocks;
            separateLmHead = false;

            if (tensors.TryGetValue("lm_head.weight", out _))
            {
                var lmHeadT = WeightLayout.Transposed(tensors, "lm_head.weight", "Silk");
                lmHeadTransposed = runtime.Allocate(lmHeadT.Length);
                runtime.Upload(lmHeadTransposed, lmHeadT);
                lmHeadQuantBuf = 0;
                lmHeadQuantType = Nivara.AI.GgmlType.F32;
                lmHeadInt8 = 0; lmHeadInt8Scale = 0; lmHeadInt8NumBlocks = 0;
                lmHeadInt4 = 0; lmHeadInt4Scale = 0; lmHeadInt4NumBlocks = 0;
                if (int8Weights)
                {
                    var (qw, sc) = SilkInt8Quantizer.Quantize(lmHeadT.AsSpan(), hiddenDim, vocabSize);
                    lmHeadInt8 = runtime.AllocateBytes((ulong)qw.Length);
                    runtime.Upload(lmHeadInt8, qw.AsSpan());
                    lmHeadInt8Scale = runtime.Allocate(sc.Length);
                    runtime.Upload(lmHeadInt8Scale, sc.AsSpan());
                    lmHeadInt8NumBlocks = (hiddenDim + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
                }
                if (int4Weights)
                {
                    var (packed, scale, dequant) = SilkInt4Quantizer.Upload(runtime, lmHeadT, hiddenDim);
                    lmHeadInt4 = packed;
                    lmHeadInt4Scale = scale;
                    runtime.Release(lmHeadTransposed);
                    lmHeadTransposed = dequant;
                    lmHeadInt4NumBlocks = (hiddenDim + SilkInt4Quantizer.BlockSize - 1) / SilkInt4Quantizer.BlockSize;
                }
                separateLmHead = true;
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

    /// <summary>Gets whether the GGUF raw path is active. Native buffers cover Q4_K/Q5_0/Q6_K/Q8_0/Q4_0 and transposed F16/BF16.</summary>
    internal bool UsesF32PrefillFallback => ggufRawWeights;

    /// <summary>
    /// Runs the forward pass.
    /// </summary>
    /// <param name="tokenIds">The token ids.</param>
    /// <returns>The result.</returns>
    public float[] Forward(int[] tokenIds)
    {
        int seqLen = tokenIds.Length;
        if (seqLen <= 0) throw new ArgumentOutOfRangeException(nameof(tokenIds));
        if (seqLen > seqCap) throw new ArgumentOutOfRangeException(nameof(tokenIds), $"seqLen {seqLen} exceeds {seqCap}.");

        var lmHeadQBuf = separateLmHead ? lmHeadQuantBuf : tokEmbQuantBuf;
        var lmHeadT = separateLmHead ? lmHeadTransposed : tokEmbTransposed;
        if (ggufRawWeights && lmHeadQBuf != 0 && lmHeadT == 0)
            throw new NotSupportedException("Full-sequence Forward() is not supported for GGUF quantized-embedding mode because the transposed F32 LM head is not materialized. Use ForwardPrefill/ForwardCached or ForwardPrefillArgmax/ForwardCachedArgmax.");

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

            if (ggufRawWeights)
            {
                if (w.QLora is not null || w.KLora is not null || w.VLora is not null || w.OLora is not null || w.GateLora is not null || w.UpLora is not null || w.DownLora is not null)
                    throw new NotSupportedException("GGUF quantized prefill LoRA path is not supported.");
                GemmQuant(normed.Handle, w.Wq, w.WqType, w.WqF32, q.Handle, seqLen, hiddenDim, qDim);
                SilkLauncher.AddBias(runtime, q.Handle, w.QBias, q.Handle, seqLen, qDim);
                SilkLauncher.Rotary(runtime, q.Handle, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, seqLen, numHeads, headDim, headDim / 2);
                GemmQuant(normed.Handle, w.Wk, w.WkType, w.WkF32, k.Handle, seqLen, hiddenDim, kvDim);
                SilkLauncher.AddBias(runtime, k.Handle, w.KBias, k.Handle, seqLen, kvDim);
                SilkLauncher.Rotary(runtime, k.Handle, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, seqLen, numKvHeads, headDim, headDim / 2);
                GemmQuant(normed.Handle, w.Wv, w.WvType, w.WvF32, v.Handle, seqLen, hiddenDim, kvDim);
                SilkLauncher.AddBias(runtime, v.Handle, w.VBias, v.Handle, seqLen, kvDim);
            }
            else
            {
                // Q/K/V
                ProjectQkvPrefill(normed.Handle, w, seqLen);
            }

            // causal GQA attention -> context
            SilkLauncher.CausalGqaAttention(runtime, q.Handle, k.Handle, v.Handle, context.Handle, seqLen, numHeads, numKvHeads, headDim, scale, slidingWindow);

            if (ggufRawWeights)
            {
                GemmQuant(context.Handle, w.Wo, w.WoType, w.WoF32, projected.Handle, seqLen, qDim, hiddenDim);
                SilkLauncher.RmsNormResidual(runtime, x.Handle, projected.Handle, w.PostNormW, x.Handle, normed.Handle, seqLen, hiddenDim, eps);
                GemmQuant(normed.Handle, w.Wgate, w.WgateType, w.WgateF32, gate.Handle, seqLen, hiddenDim, intermediateDim);
                GemmQuant(normed.Handle, w.Wup, w.WupType, w.WupF32, up.Handle, seqLen, hiddenDim, intermediateDim);
                SilkLauncher.SwiGlu(runtime, gate.Handle, up.Handle, mlp.Handle, seqLen, intermediateDim);
                GemmQuant(mlp.Handle, w.Wdown, w.WdownType, w.WdownF32, projected.Handle, seqLen, intermediateDim, hiddenDim);
                SilkLauncher.Add(runtime, x.Handle, projected.Handle, x.Handle, seqLen * hiddenDim);
            }
            else
            {
                // O proj + residual
                PrefillGemm(context.Handle, w.WoPrefill, w.WoMatmulPrefill, w.WoScale, QuantNumBlocks(qDim), w.OLora, projected.Handle, seqLen, qDim, hiddenDim);
                SilkLauncher.RmsNormResidual(runtime, x.Handle, projected.Handle, w.PostNormW, x.Handle, normed.Handle, seqLen, hiddenDim, eps);
                // post norm (fused residual add + RMSNorm)

                // gate/up + swiglu
                if (w.GateLora is null && w.UpLora is null)
                {
                    GemmSwiGlu(normed.Handle, w.WgatePrefill, w.WupPrefill, mlp.Handle, seqLen, hiddenDim, intermediateDim);
                }
                else
                {
                    PrefillGemm(normed.Handle, w.WgatePrefill, w.WgateMatmulPrefill, w.WgateScale, QuantNumBlocks(hiddenDim), w.GateLora, gate.Handle, seqLen, hiddenDim, intermediateDim);
                    PrefillGemm(normed.Handle, w.WupPrefill, w.WupMatmulPrefill, w.WupScale, QuantNumBlocks(hiddenDim), w.UpLora, up.Handle, seqLen, hiddenDim, intermediateDim);
                    SilkLauncher.SwiGlu(runtime, gate.Handle, up.Handle, mlp.Handle, seqLen, intermediateDim);
                }

                // down + residual
                if (w.DownLora is null)
                {
                    GemmAdd(mlp.Handle, w.WdownPrefill, x.Handle, x.Handle, seqLen, intermediateDim, hiddenDim);
                }
                else
                {
                    PrefillGemm(mlp.Handle, w.WdownPrefill, w.WdownMatmulPrefill, w.WdownScale, QuantNumBlocks(intermediateDim), w.DownLora, projected.Handle, seqLen, intermediateDim, hiddenDim);
                    SilkLauncher.Add(runtime, x.Handle, projected.Handle, x.Handle, seqLen * hiddenDim);
                }
            }
        }

        // final norm
        SilkLauncher.RmsNorm(runtime, x.Handle, finalNormW, normed.Handle, seqLen, hiddenDim, eps);

        // LM head: logits = normed @ lmHead^T (tied to tokEmb when no separate lm_head.weight).
        nint logitsBuf = runtime.Allocate(seqLen * vocabSize);
        var lmHeadW = separateLmHead ? lmHeadTransposed : tokEmbTransposed;
        if (lmHeadW == 0)
            throw new NotSupportedException("Full-sequence Forward() is not supported when the LM head has no F32 transposed weights (quantized GGUF LM head). Use ForwardLastLogits/ForwardPrefill/ForwardCached.");
        Gemm(normed.Handle, lmHeadW, logitsBuf, seqLen, hiddenDim, vocabSize);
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

            SilkLauncher.CausalGqaAttention(runtime, q.Handle, k.Handle, v.Handle, context.Handle, seqLen, numHeads, numKvHeads, headDim, scale, slidingWindow);

            PrefillGemm(context.Handle, w.WoPrefill, w.WoMatmulPrefill, w.WoScale, QuantNumBlocks(qDim), w.OLora, projected.Handle, seqLen, qDim, hiddenDim);
            SilkLauncher.RmsNormResidual(runtime, x.Handle, projected.Handle, w.PostNormW, x.Handle, normed.Handle, seqLen, hiddenDim, eps);

            // gate/up + swiglu
            if (w.GateLora is null && w.UpLora is null)
            {
                GemmSwiGlu(normed.Handle, w.WgatePrefill, w.WupPrefill, mlp.Handle, seqLen, hiddenDim, intermediateDim);
            }
            else
            {
                PrefillGemm(normed.Handle, w.WgatePrefill, w.WgateMatmulPrefill, w.WgateScale, QuantNumBlocks(hiddenDim), w.GateLora, gate.Handle, seqLen, hiddenDim, intermediateDim);
                PrefillGemm(normed.Handle, w.WupPrefill, w.WupMatmulPrefill, w.WupScale, QuantNumBlocks(hiddenDim), w.UpLora, up.Handle, seqLen, hiddenDim, intermediateDim);
                SilkLauncher.SwiGlu(runtime, gate.Handle, up.Handle, mlp.Handle, seqLen, intermediateDim);
            }

            if (w.DownLora is null)
            {
                GemmAdd(mlp.Handle, w.WdownPrefill, x.Handle, x.Handle, seqLen, intermediateDim, hiddenDim);
            }
            else
            {
                PrefillGemm(mlp.Handle, w.WdownPrefill, w.WdownMatmulPrefill, w.WdownScale, QuantNumBlocks(intermediateDim), w.DownLora, projected.Handle, seqLen, intermediateDim, hiddenDim);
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

            if (ggufRawWeights)
            {
                if (w.QLora is not null || w.KLora is not null || w.VLora is not null || w.OLora is not null || w.GateLora is not null || w.UpLora is not null || w.DownLora is not null)
                    throw new NotSupportedException("GGUF quantized prefill LoRA path is not supported.");
                GemmQuant(normed.Handle, w.Wq, w.WqType, w.WqF32, q.Handle, seqLen, hiddenDim, qDim);
                SilkLauncher.AddBias(runtime, q.Handle, w.QBias, q.Handle, seqLen, qDim);
                SilkLauncher.Rotary(runtime, q.Handle, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, seqLen, numHeads, headDim, headDim / 2);
                GemmQuant(normed.Handle, w.Wk, w.WkType, w.WkF32, k.Handle, seqLen, hiddenDim, kvDim);
                SilkLauncher.AddBias(runtime, k.Handle, w.KBias, k.Handle, seqLen, kvDim);
                SilkLauncher.Rotary(runtime, k.Handle, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, seqLen, numKvHeads, headDim, headDim / 2);
                GemmQuant(normed.Handle, w.Wv, w.WvType, w.WvF32, v.Handle, seqLen, hiddenDim, kvDim);
                SilkLauncher.AddBias(runtime, v.Handle, w.VBias, v.Handle, seqLen, kvDim);
            }
            else
            {
                ProjectQkvPrefill(normed.Handle, w, seqLen);
            }

            runtime.CopyBuffer(k.Handle, kCache[li], 0, 0, seqLen * kvDim);
            runtime.CopyBuffer(v.Handle, vCache[li], 0, 0, seqLen * kvDim);

            SilkLauncher.CausalGqaAttention(runtime, q.Handle, k.Handle, v.Handle, context.Handle, seqLen, numHeads, numKvHeads, headDim, scale, slidingWindow);

            if (ggufRawWeights)
            {
                GemmQuant(context.Handle, w.Wo, w.WoType, w.WoF32, projected.Handle, seqLen, qDim, hiddenDim);
                SilkLauncher.RmsNormResidual(runtime, x.Handle, projected.Handle, w.PostNormW, x.Handle, normed.Handle, seqLen, hiddenDim, eps);
                GemmQuant(normed.Handle, w.Wgate, w.WgateType, w.WgateF32, gate.Handle, seqLen, hiddenDim, intermediateDim);
                GemmQuant(normed.Handle, w.Wup, w.WupType, w.WupF32, up.Handle, seqLen, hiddenDim, intermediateDim);
                SilkLauncher.SwiGlu(runtime, gate.Handle, up.Handle, mlp.Handle, seqLen, intermediateDim);
                GemmQuant(mlp.Handle, w.Wdown, w.WdownType, w.WdownF32, projected.Handle, seqLen, intermediateDim, hiddenDim);
                SilkLauncher.Add(runtime, x.Handle, projected.Handle, x.Handle, seqLen * hiddenDim);
            }
            else
            {
                PrefillGemm(context.Handle, w.WoPrefill, w.WoMatmulPrefill, w.WoScale, QuantNumBlocks(qDim), w.OLora, projected.Handle, seqLen, qDim, hiddenDim);
                SilkLauncher.RmsNormResidual(runtime, x.Handle, projected.Handle, w.PostNormW, x.Handle, normed.Handle, seqLen, hiddenDim, eps);

                // gate/up + swiglu
                if (w.GateLora is null && w.UpLora is null)
                {
                    GemmSwiGlu(normed.Handle, w.WgatePrefill, w.WupPrefill, mlp.Handle, seqLen, hiddenDim, intermediateDim);
                }
                else
                {
                    PrefillGemm(normed.Handle, w.WgatePrefill, w.WgateMatmulPrefill, w.WgateScale, QuantNumBlocks(hiddenDim), w.GateLora, gate.Handle, seqLen, hiddenDim, intermediateDim);
                    PrefillGemm(normed.Handle, w.WupPrefill, w.WupMatmulPrefill, w.WupScale, QuantNumBlocks(hiddenDim), w.UpLora, up.Handle, seqLen, hiddenDim, intermediateDim);
                    SilkLauncher.SwiGlu(runtime, gate.Handle, up.Handle, mlp.Handle, seqLen, intermediateDim);
                }

                if (w.DownLora is null)
                {
                    GemmAdd(mlp.Handle, w.WdownPrefill, x.Handle, x.Handle, seqLen, intermediateDim, hiddenDim);
                }
                else
                {
                    PrefillGemm(mlp.Handle, w.WdownPrefill, w.WdownMatmulPrefill, w.WdownScale, QuantNumBlocks(intermediateDim), w.DownLora, projected.Handle, seqLen, intermediateDim, hiddenDim);
                    SilkLauncher.Add(runtime, x.Handle, projected.Handle, x.Handle, seqLen * hiddenDim);
                }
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
        bool profile = ProfilingEnabled;
        Stopwatch? sw = profile ? Stopwatch.StartNew() : null;
        int d0 = profile ? runtime.KernelDispatchCount : 0;
        int c0 = profile ? runtime.QueueCopyCount : 0;

        DecodeCachedCore(tokenId, position, sw);

        int argmax = ArgMaxDevice(logitsBuf.Handle, vocabSize);
        if (profile) { runtime.Finish(); profileArgmaxMs += sw!.Elapsed.TotalMilliseconds; }

        if (profile)
        {
            profileTokens++;
            profileDispatches += runtime.KernelDispatchCount - d0;
            profileCopies += runtime.QueueCopyCount - c0;
        }

        return argmax;
    }

    /// <summary>
    /// Shared cached-decode body for <see cref="ForwardCached"/> and
    /// <see cref="ForwardCachedArgmax"/>. Runs the layer stack and the final norm + LM head,
    /// writing the full logit vector into <see cref="logitsBuf"/>. Phase timings are recorded only
    /// when <paramref name="sw"/> is non-null (i.e. <see cref="ProfilingEnabled"/> is true).
    /// </summary>
    void DecodeCachedCore(int tokenId, int position, Stopwatch? sw)
    {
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

        bool profile = sw is not null;

        GatherTokEmb(tokEmb, idsBuf.Handle, x.Handle, hiddenDim, hiddenDim);
        if (profile) { runtime.Finish(); profileEmbedMs += sw!.Elapsed.TotalMilliseconds; sw.Restart(); }

        for (int li = 0; li < layers.Length; li++)
        {
            LayerWeights w = layers[li];

            EnsureRopeTables(position + 1);
            int qkvDispatchBefore = profile ? runtime.KernelDispatchCount : 0;
            bool fusedRope;
            if (ggufRawWeights)
            {
                fusedRope = TryRmsNormGemvQkvRope(x.Handle, w.InputNormW,
                    [
                        new(w.Wq, w.QBias, q.Handle, qDim, 0),
                        new(w.Wk, w.KBias, k.Handle, kvDim, 0),
                        new(w.Wv, w.VBias, v.Handle, kvDim, 0),
                    ],
                    [w.QLora, w.KLora, w.VLora],
                    hasBias: true, aRows: 1, aCols: hiddenDim, eps: eps,
                    posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, numHeads, numKvHeads, headDim,
                    [w.WqType, w.WkType, w.WvType]);
                if (!fusedRope)
                {
                    RmsNormGemvQuant(x.Handle, w.InputNormW,
                        [new(w.Wq, w.QBias, q.Handle, qDim, 0), new(w.Wk, w.KBias, k.Handle, kvDim, 0), new(w.Wv, w.VBias, v.Handle, kvDim, 0)],
                        [w.WqType, w.WkType, w.WvType], hasBias: true, aCols: hiddenDim, eps: eps);
                }
            }
            else
            {
                fusedRope = TryRmsNormGemvQkvRope(x.Handle, w.InputNormW,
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
            }
            if (profile)
            {
                runtime.Finish();
                profileQkvMs += sw!.Elapsed.TotalMilliseconds;
                sw.Restart();
                profileQkvKernelDispatches += runtime.KernelDispatchCount - qkvDispatchBefore;
                if (fusedRope) profileQkvFusedPathCalls++;
                else profileQkvFallbackPathCalls++;
            }

            int rotaryDispatchBefore = profile && !fusedRope ? runtime.KernelDispatchCount : 0;
            if (!fusedRope)
                SilkLauncher.RotaryQk(runtime, q.Handle, k.Handle, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, 1, numHeads, numKvHeads, headDim, headDim / 2);
            if (profile)
            {
                runtime.Finish();
                profileRotaryMs += sw!.Elapsed.TotalMilliseconds;
                sw.Restart();
                if (!fusedRope)
                    profileQkvRotaryDispatches += runtime.KernelDispatchCount - rotaryDispatchBefore;
            }

            runtime.CopyBuffer(k.Handle, kCache[li], 0, position * kvDim, kvDim);
            runtime.CopyBuffer(v.Handle, vCache[li], 0, position * kvDim, kvDim);
            if (profile) { runtime.Finish(); profileCacheCopyMs += sw!.Elapsed.TotalMilliseconds; sw.Restart(); }

            int kvLen = position + 1;
            lastLayerWoType = w.WoType;
            if (ggufRawWeights)
            {
                if (w.OLora is not null)
                    throw new NotSupportedException("GGUF quantized decode LoRA path is not supported yet.");
                DecodeGqaAttention(q.Handle, kCache[li], vCache[li], context.Handle, kvLen, numHeads, numKvHeads, headDim, scale);
                if (profile) { runtime.Finish(); double a = sw!.Elapsed.TotalMilliseconds; profileAttentionMs += a; profileAttentionOProjMs += a; sw.Restart(); }
                GemmGemvAddQuant(context.Handle, w.Wo, x.Handle, x.Handle, qDim, hiddenDim, w.WoType);
                if (profile) { runtime.Finish(); double o = sw!.Elapsed.TotalMilliseconds; profileOProjMs += o; profileAttentionOProjMs += o; sw.Restart(); }
            }
            else
            {
                SilkDecodePhaseTimer? phaseTimer = profile ? new SilkDecodePhaseTimer(runtime, sw!) : null;
                DecodeOproj(q.Handle, kCache[li], vCache[li], context.Handle,
                    w.Wo, w.WoScale, w.OLora, x.Handle, x.Handle, kvLen, numHeads, numKvHeads, headDim, qDim, hiddenDim, scale, phaseTimer);
                if (profile)
                {
                    profileAttentionMs += phaseTimer!.AttentionMs;
                    profileOProjMs += phaseTimer.OProjMs;
                    profileAttentionOProjMs += phaseTimer.AttentionMs + phaseTimer.OProjMs + phaseTimer.UnsplitMs;
                }
            }

            if (ggufRawWeights)
            {
                if (w.GateLora is not null || w.UpLora is not null || w.DownLora is not null)
                    throw new NotSupportedException("GGUF quantized decode LoRA path is not supported yet.");
                int mlpGateUpDispatchBefore = profile ? runtime.KernelDispatchCount : 0;
                RmsNormGemvSwiGluQuant(x.Handle, w.PostNormW, w.Wgate, w.Wup, mlp.Handle, hiddenDim, intermediateDim, eps, w.WgateType, w.WupType);
                double gateUpMs = 0;
                if (profile)
                {
                    runtime.Finish();
                    gateUpMs = sw!.Elapsed.TotalMilliseconds;
                    profileMlpGateUpMs += gateUpMs;
                    profileMlpGateUpDispatches += runtime.KernelDispatchCount - mlpGateUpDispatchBefore;
                    sw.Restart();
                }

                int mlpDownDispatchBefore = profile ? runtime.KernelDispatchCount : 0;
                GemmGemvAddQuant(mlp.Handle, w.Wdown, x.Handle, x.Handle, intermediateDim, hiddenDim, w.WdownType);
                if (profile)
                {
                    runtime.Finish();
                    double downMs = sw!.Elapsed.TotalMilliseconds;
                    profileMlpDownMs += downMs;
                    profileMlpDownDispatches += runtime.KernelDispatchCount - mlpDownDispatchBefore;
                    profileMlpMs += gateUpMs + downMs;
                    sw.Restart();
                }
            }
            else
            {
                MlpBlock(x.Handle, w.PostNormW, w.Wgate, w.WgateScale, w.GateLora, w.Wup, w.WupScale, w.UpLora, w.Wdown, w.WdownScale, w.DownLora,
                    x.Handle, x.Handle, hiddenDim, intermediateDim, eps);
                if (profile) { runtime.Finish(); profileMlpMs += sw!.Elapsed.TotalMilliseconds; sw.Restart(); }
            }
        }

        logitsBuf = runtime.Ensure(logitsBuf, vocabSize);
        var lmQBuf = separateLmHead ? lmHeadQuantBuf : tokEmbQuantBuf;
        var lmQType = separateLmHead ? lmHeadQuantType : tokEmbQuantType;
        var lmT = separateLmHead ? lmHeadTransposed : tokEmbTransposed;
        var lmI8 = separateLmHead ? lmHeadInt8 : tokEmbInt8;
        var lmI8S = separateLmHead ? lmHeadInt8Scale : tokEmbInt8Scale;
        var lmI4 = separateLmHead ? lmHeadInt4 : tokEmbInt4;
        var lmI4S = separateLmHead ? lmHeadInt4Scale : tokEmbInt4Scale;
        if (ggufRawWeights)
        {
            if (lmQBuf != 0)
                RmsNormLmHeadQuant(x.Handle, finalNormW, lmQBuf, logitsBuf.Handle, hiddenDim, vocabSize, eps, lmQType);
            else
                SilkLauncher.RmsNormLmHead(runtime, x.Handle, finalNormW, lmT, logitsBuf.Handle, 1, hiddenDim, vocabSize, eps);
        }
        else if (int8Weights)
        {
            int nbH = (hiddenDim + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
            SilkLauncher.RmsNormLmHeadInt8(runtime, x.Handle, finalNormW, lmI8, lmI8S, logitsBuf.Handle, hiddenDim, vocabSize, nbH, eps);
        }
        else if (int4Weights)
        {
            int nbH = (hiddenDim + SilkInt4Quantizer.BlockSize - 1) / SilkInt4Quantizer.BlockSize;
            SilkLauncher.RmsNormLmHeadInt4(runtime, x.Handle, finalNormW, lmI4, lmI4S, logitsBuf.Handle, hiddenDim, vocabSize, nbH, eps);
        }
        else
        {
            RmsNormGemv(x.Handle, finalNormW,
                [new(lmT, 0, logitsBuf.Handle, vocabSize)],
                hasBias: false, aRows: 1, aCols: hiddenDim, eps: eps);
        }
        if (profile) { runtime.Finish(); profileFinalNormLmHeadMs += sw!.Elapsed.TotalMilliseconds; sw.Restart(); }

        if (position + 1 > cachedLen) cachedLen = position + 1;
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
                AData = data.A,
                BData = data.B,
            };
            runtime.Upload(pair.A, data.A);
            runtime.Upload(pair.B, data.B);
            AssignLora(slot.Layer, slot.Target, pair);
        }

    }

    /// <summary>
    /// Merges the currently loaded LoRA adapter into the base weight buffers in place and releases LoRA buffers.
    /// </summary>
    public void MergeLoadedAdapter()
    {
        if (loraRank <= 0)
            throw new InvalidOperationException("No LoRA adapter is loaded.");

        if (int8Weights || int4Weights)
            throw new NotSupportedException("Silk-native LoRA merge is not supported for INT8/INT4 quantized base weights. Use runtime --adapter (unmerged) or a non-quantized f32/f16/native path.");

        foreach (var layer in layers ?? Array.Empty<LayerWeights>())
        {
            MergePair(layer.Wq, layer.WqF32, layer.QLora);
            MergePair(layer.Wk, layer.WkF32, layer.KLora);
            MergePair(layer.Wv, layer.WvF32, layer.VLora);
            MergePair(layer.Wo, layer.WoF32, layer.OLora);
            MergePair(layer.Wgate, layer.WgateF32, layer.GateLora);
            MergePair(layer.Wup, layer.WupF32, layer.UpLora);
            MergePair(layer.Wdown, layer.WdownF32, layer.DownLora);
        }

        ReleaseAllLora();
    }

    void MergePair(nint primary, nint f32Copy, LoraPair? pair)
    {
        if (pair is null) return;
        if (f32Copy != 0)
            SilkLoraDecodeOps.MergeTransposedWeightF32(runtime, f32Copy, pair.InFeatures, pair.OutFeatures, pair.AData, pair.BData, loraRank, loraScale);

        if (f16Weights)
            SilkLoraDecodeOps.MergeTransposedWeightF16(runtime, primary, pair.InFeatures, pair.OutFeatures, pair.AData, pair.BData, loraRank, loraScale);
        else if (bf16Weights)
            SilkLoraDecodeOps.MergeTransposedWeightBf16(runtime, primary, pair.InFeatures, pair.OutFeatures, pair.AData, pair.BData, loraRank, loraScale);
        else
            SilkLoraDecodeOps.MergeTransposedWeightF32(runtime, primary, pair.InFeatures, pair.OutFeatures, pair.AData, pair.BData, loraRank, loraScale);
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

            if (ggufRawWeights)
            {
                if (w.QLora is not null || w.KLora is not null || w.VLora is not null || w.OLora is not null || w.GateLora is not null || w.UpLora is not null || w.DownLora is not null)
                    throw new NotSupportedException("GGUF quantized prefill LoRA path is not supported.");
                GemmQuant(normed.Handle, w.Wq, w.WqType, w.WqF32, q.Handle, seqLen, hiddenDim, qDim);
                SilkLauncher.AddBias(runtime, q.Handle, w.QBias, q.Handle, seqLen, qDim);
                SilkLauncher.Rotary(runtime, q.Handle, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, seqLen, numHeads, headDim, headDim / 2);
                GemmQuant(normed.Handle, w.Wk, w.WkType, w.WkF32, k.Handle, seqLen, hiddenDim, kvDim);
                SilkLauncher.AddBias(runtime, k.Handle, w.KBias, k.Handle, seqLen, kvDim);
                SilkLauncher.Rotary(runtime, k.Handle, posIdsBuf.Handle, cosBuf.Handle, sinBuf.Handle, seqLen, numKvHeads, headDim, headDim / 2);
                GemmQuant(normed.Handle, w.Wv, w.WvType, w.WvF32, v.Handle, seqLen, hiddenDim, kvDim);
                SilkLauncher.AddBias(runtime, v.Handle, w.VBias, v.Handle, seqLen, kvDim);
            }
            else
            {
                ProjectQkvPrefill(normed.Handle, w, seqLen);
            }

            // capture K/V (RoPE'd) into cache
            runtime.CopyBuffer(k.Handle, kCache[li], 0, 0, seqLen * kvDim);
            runtime.CopyBuffer(v.Handle, vCache[li], 0, 0, seqLen * kvDim);

            SilkLauncher.CausalGqaAttention(runtime, q.Handle, k.Handle, v.Handle, context.Handle, seqLen, numHeads, numKvHeads, headDim, scale, slidingWindow);

            if (ggufRawWeights)
            {
                GemmQuant(context.Handle, w.Wo, w.WoType, w.WoF32, projected.Handle, seqLen, qDim, hiddenDim);
                SilkLauncher.RmsNormResidual(runtime, x.Handle, projected.Handle, w.PostNormW, x.Handle, normed.Handle, seqLen, hiddenDim, eps);
                GemmQuant(normed.Handle, w.Wgate, w.WgateType, w.WgateF32, gate.Handle, seqLen, hiddenDim, intermediateDim);
                GemmQuant(normed.Handle, w.Wup, w.WupType, w.WupF32, up.Handle, seqLen, hiddenDim, intermediateDim);
                SilkLauncher.SwiGlu(runtime, gate.Handle, up.Handle, mlp.Handle, seqLen, intermediateDim);
                GemmQuant(mlp.Handle, w.Wdown, w.WdownType, w.WdownF32, projected.Handle, seqLen, intermediateDim, hiddenDim);
                SilkLauncher.Add(runtime, x.Handle, projected.Handle, x.Handle, seqLen * hiddenDim);
            }
            else
            {
                PrefillGemm(context.Handle, w.WoPrefill, w.WoMatmulPrefill, w.WoScale, QuantNumBlocks(qDim), w.OLora, projected.Handle, seqLen, qDim, hiddenDim);
                SilkLauncher.RmsNormResidual(runtime, x.Handle, projected.Handle, w.PostNormW, x.Handle, normed.Handle, seqLen, hiddenDim, eps);

                // gate/up + swiglu
                if (w.GateLora is null && w.UpLora is null)
                {
                    GemmSwiGlu(normed.Handle, w.WgatePrefill, w.WupPrefill, mlp.Handle, seqLen, hiddenDim, intermediateDim);
                }
                else
                {
                    PrefillGemm(normed.Handle, w.WgatePrefill, w.WgateMatmulPrefill, w.WgateScale, QuantNumBlocks(hiddenDim), w.GateLora, gate.Handle, seqLen, hiddenDim, intermediateDim);
                    PrefillGemm(normed.Handle, w.WupPrefill, w.WupMatmulPrefill, w.WupScale, QuantNumBlocks(hiddenDim), w.UpLora, up.Handle, seqLen, hiddenDim, intermediateDim);
                    SilkLauncher.SwiGlu(runtime, gate.Handle, up.Handle, mlp.Handle, seqLen, intermediateDim);
                }

                if (w.DownLora is null)
                {
                    GemmAdd(mlp.Handle, w.WdownPrefill, x.Handle, x.Handle, seqLen, intermediateDim, hiddenDim);
                }
                else
                {
                    PrefillGemm(mlp.Handle, w.WdownPrefill, w.WdownMatmulPrefill, w.WdownScale, QuantNumBlocks(intermediateDim), w.DownLora, projected.Handle, seqLen, intermediateDim, hiddenDim);
                    SilkLauncher.Add(runtime, x.Handle, projected.Handle, x.Handle, seqLen * hiddenDim);
                }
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
        bool profile = ProfilingEnabled;
        Stopwatch? sw = profile ? Stopwatch.StartNew() : null;
        int d0 = profile ? runtime.KernelDispatchCount : 0;
        int c0 = profile ? runtime.QueueCopyCount : 0;

        DecodeCachedCore(tokenId, position, sw);

        if (profile)
        {
            profileTokens++;
            profileDispatches += runtime.KernelDispatchCount - d0;
            profileCopies += runtime.QueueCopyCount - c0;
        }

        return runtime.Download(logitsBuf.Handle, vocabSize);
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

    int QuantNumBlocks(int cols)
    {
        int blockSize = int4Weights ? SilkInt4Quantizer.BlockSize : SilkInt8Quantizer.BlockSize;
        return (cols + blockSize - 1) / blockSize;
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

    void GemmQuant(nint a, nint bQuant, Nivara.AI.GgmlType bType, nint bF32, nint c, int aRows, int aCols, int bCols)
    {
        switch (bType)
        {
            case Nivara.AI.GgmlType.Q4_K:
                SilkLauncher.GemmQ4K(runtime, a, bQuant, c, aRows, aCols, bCols);
                return;
            case Nivara.AI.GgmlType.Q5_0:
                SilkLauncher.GemmQ5_0(runtime, a, bQuant, c, aRows, aCols, bCols);
                return;
            case Nivara.AI.GgmlType.Q6_K:
                SilkLauncher.GemmQ6K(runtime, a, bQuant, c, aRows, aCols, bCols);
                return;
            case Nivara.AI.GgmlType.Q8_0:
                SilkLauncher.GemmQ8_0(runtime, a, bQuant, c, aRows, aCols, bCols);
                return;
            case Nivara.AI.GgmlType.Q4_0:
                SilkLauncher.GemmQ4_0(runtime, a, bQuant, c, aRows, aCols, bCols);
                return;
            case Nivara.AI.GgmlType.F16:
                SilkLauncher.GemmF16(runtime, a, bQuant, c, aRows, aCols, bCols);
                return;
            case Nivara.AI.GgmlType.BF16:
                SilkLauncher.GemmBf16(runtime, a, bQuant, c, aRows, aCols, bCols);
                return;
            case Nivara.AI.GgmlType.F32:
                SilkLauncher.Gemm(runtime, a, bQuant != 0 ? bQuant : bF32, c, aRows, aCols, bCols);
                return;
            default:
                if (bF32 == 0)
                    throw new NotSupportedException($"No native prefill GEMM for GGUF tensor type {bType} and no F32 fallback buffer.");
                SilkLauncher.Gemm(runtime, a, bF32, c, aRows, aCols, bCols);
                return;
        }
    }

    void GemmSwiGlu(nint a, nint wGate, nint wUp, nint c, int aRows, int aCols, int bCols)
    {
        if (bf16Weights && !int8Weights && !int4Weights) SilkLauncher.GemmSwiGluBf16(runtime, a, wGate, wUp, c, aRows, aCols, bCols);
        else SilkLauncher.GemmSwiGlu(runtime, a, wGate, wUp, c, aRows, aCols, bCols);
    }

    void GemmAdd(nint a, nint b, nint c, nint residual, int aRows, int aCols, int bCols)
    {
        if (bf16Weights && !int8Weights && !int4Weights) SilkLauncher.GemmAddBf16(runtime, a, b, c, residual, aRows, aCols, bCols);
        else SilkLauncher.GemmAdd(runtime, a, b, c, residual, aRows, aCols, bCols);
    }

    void GemmBias(nint a, nint b, nint c, nint bias, int aRows, int aCols, int bCols)
    {
        string kernel = (bf16Weights && !int8Weights && !int4Weights) ? SilkKernels.GemmBiasBf16 : SilkKernels.GemmBias;
        SilkLauncher.GemmEpilogue(runtime, kernel, a, b, c, bias, aRows, aCols, bCols);
    }

    void ProjectQkvPrefill(nint normed, LayerWeights w, int seqLen)
    {
        bool shapeCanFuseRope = headDim == SilkKernels.GemmTileCols
            && qDim % headDim == 0 && kvDim % headDim == 0;
        bool noQkLora = w.QLora is null && w.KLora is null;
        if (shapeCanFuseRope && noQkLora)
        {
            if (bf16Weights && !int8Weights && !int4Weights)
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
                PrefillGemm(normed, w.WvPrefill, w.WvMatmulPrefill, w.WvScale, QuantNumBlocks(hiddenDim), w.VLora, v.Handle, seqLen, hiddenDim, kvDim);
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
                PrefillGemm(normed, w.WvPrefill, w.WvMatmulPrefill, w.WvScale, QuantNumBlocks(hiddenDim), w.VLora, v.Handle, seqLen, hiddenDim, kvDim);
                SilkLauncher.AddBias(runtime, v.Handle, w.VBias, v.Handle, seqLen, kvDim);
            }
            return;
        }

        PrefillGemm(normed, w.WqPrefill, w.WqMatmulPrefill, w.WqScale, QuantNumBlocks(hiddenDim), w.QLora, q.Handle, seqLen, hiddenDim, qDim);
        PrefillGemm(normed, w.WkPrefill, w.WkMatmulPrefill, w.WkScale, QuantNumBlocks(hiddenDim), w.KLora, k.Handle, seqLen, hiddenDim, kvDim);
        if (w.VLora is null)
        {
            GemmBias(normed, w.WvPrefill, v.Handle, w.VBias, seqLen, hiddenDim, kvDim);
        }
        else
        {
            PrefillGemm(normed, w.WvPrefill, w.WvMatmulPrefill, w.WvScale, QuantNumBlocks(hiddenDim), w.VLora, v.Handle, seqLen, hiddenDim, kvDim);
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
        if (bf16Weights && !int8Weights && !int4Weights)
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

    void PrefillGemm(nint input, nint dequantized, nint matmul, nint scale, int numBlocks, LoraPair? lora, nint output, int rows, int inFeatures, int outFeatures)
    {
        if (int4Weights && lora is null)
        {
            Gemm(input, dequantized, output, rows, inFeatures, outFeatures);
            return;
        }
        GemmWithLora(input, matmul, scale, numBlocks, lora, output, rows, inFeatures, outFeatures);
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
        var quantBuf = separateLmHead ? lmHeadQuantBuf : tokEmbQuantBuf;
        var quantType = separateLmHead ? lmHeadQuantType : tokEmbQuantType;
        var f32Weight = separateLmHead ? lmHeadTransposed : tokEmbTransposed;
        if (ggufRawWeights && quantBuf != 0)
        {
            RmsNormLmHeadQuant(x, gamma, quantBuf, logits, aCols, bCols, eps, quantType);
            return;
        }
        if (bf16Weights) SilkLauncher.RmsNormLmHeadBf16(runtime, x, gamma, f32Weight, logits, aRows, aCols, bCols, eps);
        else SilkLauncher.RmsNormLmHead(runtime, x, gamma, f32Weight, logits, aRows, aCols, bCols, eps);
    }
    void ProjectNativeGemmSlots(nint x, nint gamma, ReadOnlySpan<SilkLauncher.GemvSlot> slots, Nivara.AI.GgmlType type, bool hasBias, int aCols, float eps)
    {
        SilkLauncher.RmsNorm(runtime, x, gamma, normed.Handle, 1, aCols, eps);
        for (int i = 0; i < slots.Length; i++)
        {
            SilkLauncher.GemvSlot slot = slots[i];
            ProjectNativeGemm(normed.Handle, slot.Weight, slot.Output, 1, aCols, slot.Cols, type);
            if (hasBias && slot.Bias != 0)
                SilkLauncher.AddBias(runtime, slot.Output, slot.Bias, slot.Output, 1, slot.Cols);
        }
    }

    void ProjectNativeGemm(nint a, nint b, nint c, int aRows, int aCols, int bCols, Nivara.AI.GgmlType type)
    {
        switch (type)
        {
            case Nivara.AI.GgmlType.F16:
                SilkLauncher.GemmF16(runtime, a, b, c, aRows, aCols, bCols);
                return;
            case Nivara.AI.GgmlType.BF16:
                SilkLauncher.GemmBf16(runtime, a, b, c, aRows, aCols, bCols);
                return;
            case Nivara.AI.GgmlType.Q4_0:
                SilkLauncher.GemmQ4_0(runtime, a, b, c, aRows, aCols, bCols);
                return;
            default:
                throw new NotSupportedException($"No native GEMM composition for GGUF tensor type {type}.");
        }
    }

    void RmsNormGemvQuant(nint x, nint gamma, ReadOnlySpan<SilkLauncher.GemvSlot> slots, ReadOnlySpan<Nivara.AI.GgmlType> types, bool hasBias, int aCols, float eps)
    {
        if (slots.Length != types.Length) throw new ArgumentException("slots/types length mismatch");
        // Fast path: all same type and 3 slots => fused kernel.
        if (slots.Length == 3 && types[0] == types[1] && types[1] == types[2])
        {
            switch (types[0])
            {
                case Nivara.AI.GgmlType.Q8_0: SilkLauncher.RmsNormGemvQ8_0Subgroup(runtime, x, gamma, slots, hasBias, 1, aCols, eps); return;
                case Nivara.AI.GgmlType.Q5_0: SilkLauncher.RmsNormGemvQ5_0Subgroup(runtime, x, gamma, slots, hasBias, 1, aCols, eps); return;
                case Nivara.AI.GgmlType.Q4_K: SilkLauncher.RmsNormGemvQ4K(runtime, x, gamma, slots, hasBias, 1, aCols, eps); return;
                case Nivara.AI.GgmlType.Q6_K: SilkLauncher.RmsNormGemvQ6K(runtime, x, gamma, slots, hasBias, 1, aCols, eps); return;
                case Nivara.AI.GgmlType.F32: SilkLauncher.RmsNormGemv(runtime, x, gamma, slots, hasBias, 1, aCols, eps); return;
                case Nivara.AI.GgmlType.BF16: SilkLauncher.RmsNormGemvSubgroupBf16(runtime, x, gamma, slots, hasBias, 1, aCols, eps); return;
                case Nivara.AI.GgmlType.F16:
                case Nivara.AI.GgmlType.Q4_0:
                    ProjectNativeGemmSlots(x, gamma, slots, types[0], hasBias, aCols, eps);
                    return;
                default: throw new NotSupportedException($"Unsupported GGUF quant type for GEMV: {types[0]}");
            }
        }
        // Mixed types: group same-type slots to reduce dispatches (e.g. Q5_0/Q5_0/Q8_0 => 2 dispatches).
        for (int i = 0; i < slots.Length; i++)
        {
            int j = i + 1;
            while (j < slots.Length && types[j] == types[i]) j++;
            ReadOnlySpan<SilkLauncher.GemvSlot> group = slots.Slice(i, j - i);
            switch (types[i])
            {
                case Nivara.AI.GgmlType.Q8_0: SilkLauncher.RmsNormGemvQ8_0Subgroup(runtime, x, gamma, group, hasBias, 1, aCols, eps); break;
                case Nivara.AI.GgmlType.Q5_0: SilkLauncher.RmsNormGemvQ5_0Subgroup(runtime, x, gamma, group, hasBias, 1, aCols, eps); break;
                case Nivara.AI.GgmlType.Q4_K: SilkLauncher.RmsNormGemvQ4K(runtime, x, gamma, group, hasBias, 1, aCols, eps); break;
                case Nivara.AI.GgmlType.Q6_K: SilkLauncher.RmsNormGemvQ6K(runtime, x, gamma, group, hasBias, 1, aCols, eps); break;
                case Nivara.AI.GgmlType.F32: SilkLauncher.RmsNormGemv(runtime, x, gamma, group, hasBias, 1, aCols, eps); break;
                case Nivara.AI.GgmlType.BF16: SilkLauncher.RmsNormGemvSubgroupBf16(runtime, x, gamma, group, hasBias, 1, aCols, eps); break;
                case Nivara.AI.GgmlType.F16:
                case Nivara.AI.GgmlType.Q4_0:
                    ProjectNativeGemmSlots(x, gamma, group, types[i], hasBias, aCols, eps);
                    break;
                default: throw new NotSupportedException($"Unsupported GGUF quant type for GEMV: {types[i]}");
            }
            i = j - 1;
        }
    }

    void GemmGemvAddQuant(nint a, nint b, nint c, nint residual, int aCols, int bCols, Nivara.AI.GgmlType type)
    {
        switch (type)
        {
            case Nivara.AI.GgmlType.Q8_0: SilkLauncher.GemmGemvAddQ8_0Subgroup(runtime, a, b, c, residual, aCols, bCols); break;
            case Nivara.AI.GgmlType.Q5_0: SilkLauncher.GemmGemvAddQ5_0Subgroup(runtime, a, b, c, residual, aCols, bCols); break;
            case Nivara.AI.GgmlType.Q4_K: SilkLauncher.GemmGemvAddQ4KSubgroup(runtime, a, b, c, residual, aCols, bCols); break;
            case Nivara.AI.GgmlType.Q6_K: SilkLauncher.GemmGemvAddQ6KSubgroup(runtime, a, b, c, residual, aCols, bCols); break;
            case Nivara.AI.GgmlType.F32: SilkLauncher.GemmGemvAdd(runtime, a, b, c, residual, aCols, bCols); break;
            case Nivara.AI.GgmlType.BF16: SilkLauncher.GemmGemvAddSubgroupBf16(runtime, a, b, c, residual, aCols, bCols); break;
            case Nivara.AI.GgmlType.F16:
            case Nivara.AI.GgmlType.Q4_0:
                ProjectNativeGemm(a, b, projected.Handle, 1, aCols, bCols, type);
                SilkLauncher.Add(runtime, projected.Handle, residual, c, bCols);
                break;
            default: throw new NotSupportedException($"Unsupported GGUF quant type for GEMV add: {type}");
        }
    }

    void RmsNormGemvSwiGluQuant(nint x, nint gamma, nint wGate, nint wUp, nint outInter, int aCols, int interCols, float eps, Nivara.AI.GgmlType gateType, Nivara.AI.GgmlType upType)
    {
        if (gateType != upType)
        {
            // Fallback: run gate and up as separate GEMVs then SwiGlu? not implemented.
            throw new NotSupportedException($"Mixed gate/up GGUF quant types are not supported yet ({gateType}/{upType}).");
        }
        switch (gateType)
        {
            case Nivara.AI.GgmlType.Q8_0: SilkLauncher.RmsNormGemvSwiGluQ8_0(runtime, x, gamma, wGate, wUp, outInter, aCols, interCols, eps); break;
            case Nivara.AI.GgmlType.Q5_0: SilkLauncher.RmsNormGemvSwiGluQ5_0Subgroup(runtime, x, gamma, wGate, wUp, outInter, aCols, interCols, eps); break;
            case Nivara.AI.GgmlType.Q4_K: SilkLauncher.RmsNormGemvSwiGluQ4K(runtime, x, gamma, wGate, wUp, outInter, aCols, interCols, eps); break;
            case Nivara.AI.GgmlType.Q6_K: SilkLauncher.RmsNormGemvSwiGluQ6K(runtime, x, gamma, wGate, wUp, outInter, aCols, interCols, eps); break;
            case Nivara.AI.GgmlType.F32: SilkLauncher.RmsNormGemvSwiGlu(runtime, x, gamma, wGate, wUp, outInter, aCols, interCols, eps); break;
            case Nivara.AI.GgmlType.BF16: SilkLauncher.RmsNormGemvSwiGluSubgroupBf16(runtime, x, gamma, wGate, wUp, outInter, aCols, interCols, eps); break;
            case Nivara.AI.GgmlType.F16:
            case Nivara.AI.GgmlType.Q4_0:
                SilkLauncher.RmsNorm(runtime, x, gamma, normed.Handle, 1, aCols, eps);
                ProjectNativeGemm(normed.Handle, wGate, gate.Handle, 1, aCols, interCols, gateType);
                ProjectNativeGemm(normed.Handle, wUp, up.Handle, 1, aCols, interCols, gateType);
                SilkLauncher.SwiGlu(runtime, gate.Handle, up.Handle, outInter, 1, interCols);
                break;
            default: throw new NotSupportedException($"Unsupported GGUF quant type for SwiGLU GEMV: {gateType}");
        }
    }

    void RmsNormLmHeadQuant(nint x, nint gamma, nint weight, nint logits, int aCols, int bCols, float eps, Nivara.AI.GgmlType type)
    {
        switch (type)
        {
            case Nivara.AI.GgmlType.Q8_0: SilkLauncher.RmsNormLmHeadQ8_0Subgroup(runtime, x, gamma, weight, logits, aCols, bCols, eps); break;
            case Nivara.AI.GgmlType.Q5_0: SilkLauncher.RmsNormLmHeadQ5_0(runtime, x, gamma, weight, logits, aCols, bCols, eps); break;
            case Nivara.AI.GgmlType.Q4_K: SilkLauncher.RmsNormLmHeadQ4K(runtime, x, gamma, weight, logits, aCols, bCols, eps); break;
            case Nivara.AI.GgmlType.Q6_K: SilkLauncher.RmsNormLmHeadQ6K(runtime, x, gamma, weight, logits, aCols, bCols, eps); break;
            case Nivara.AI.GgmlType.F32: SilkLauncher.RmsNormLmHead(runtime, x, gamma, weight, logits, 1, aCols, bCols, eps); break;
            case Nivara.AI.GgmlType.F16: SilkLauncher.RmsNormLmHeadF16(runtime, x, gamma, weight, logits, 1, aCols, bCols, eps); break;
            case Nivara.AI.GgmlType.BF16: SilkLauncher.RmsNormLmHeadBf16(runtime, x, gamma, weight, logits, 1, aCols, bCols, eps); break;
            case Nivara.AI.GgmlType.Q4_0:
                SilkLauncher.RmsNorm(runtime, x, gamma, normed.Handle, 1, aCols, eps);
                SilkLauncher.GemmQ4_0(runtime, normed.Handle, weight, logits, 1, aCols, bCols);
                break;
            default: throw new NotSupportedException($"Unsupported GGUF quant type for LM head: {type}");
        }
    }

    void RmsNormGemv(nint x, nint gamma, ReadOnlySpan<SilkLauncher.GemvSlot> slots, bool hasBias, int aRows, int aCols, float eps)
    {
        if (ggufRawWeights)
        {
            // Mixed GGUF mode should dispatch per slot type via RmsNormGemvQuant.
            throw new InvalidOperationException("Mixed GGUF quantized runner requires typed dispatch (RmsNormGemvQuant).");
        }
        if (int8Weights)
        {
            int numBlocks = (aCols + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
            SilkLauncher.RmsNormGemvSubgroupInt8(runtime, x, gamma, slots, hasBias, aRows, aCols, numBlocks, eps);
            return;
        }
        if (int4Weights)
        {
            int numBlocks = (aCols + SilkInt4Quantizer.BlockSize - 1) / SilkInt4Quantizer.BlockSize;
            SilkLauncher.RmsNormGemvSubgroupInt4(runtime, x, gamma, slots, hasBias, aRows, aCols, numBlocks, eps);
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
        int hDim,
        ReadOnlySpan<Nivara.AI.GgmlType> types = default)
    {
        bool anyLora = false;
        for (int i = 0; i < loras.Length; i++)
            if (loras[i] is not null) { anyLora = true; break; }

        if (!anyLora)
        {
            if (ggufRawWeights)
            {
                // GGUF mixed-quant mode.
                if (aRows != 1) return false;
                if (slots.Length != 3 || types.Length != slots.Length) return false;

                // Uniform type: fused RMSNorm+GEMV+RoPE (subgroup where available).
                if (types[0] == types[1] && types[1] == types[2])
                {
                    switch (types[0])
                    {
                        case Nivara.AI.GgmlType.Q8_0:
                            if (!runtime.HasKernel(SilkKernels.RmsNormGemvQ8_0Rope)) return false;
                            SilkLauncher.RmsNormGemvQ8_0SubgroupRope(runtime, x, gamma, slots, hasBias, aRows, aCols, eps, posIds, cosTab, sinTab, nHeadsQ, nHeadsK, hDim);
                            return true;
                        case Nivara.AI.GgmlType.Q5_0:
                            if (!runtime.HasKernel(SilkKernels.RmsNormGemvQ5_0Rope)) return false;
                            SilkLauncher.RmsNormGemvQ5_0SubgroupRope(runtime, x, gamma, slots, hasBias, aRows, aCols, eps, posIds, cosTab, sinTab, nHeadsQ, nHeadsK, hDim);
                            return true;
                        case Nivara.AI.GgmlType.Q4_K:
                            if (!runtime.HasKernel(SilkKernels.RmsNormGemvQ4KRope)) return false;
                            SilkLauncher.RmsNormGemvQ4KRope(runtime, x, gamma, slots, hasBias, aRows, aCols, eps, posIds, cosTab, sinTab, nHeadsQ, nHeadsK, hDim);
                            return true;
                        case Nivara.AI.GgmlType.Q6_K:
                            if (!runtime.HasKernel(SilkKernels.RmsNormGemvQ6KRope)) return false;
                            SilkLauncher.RmsNormGemvQ6KRope(runtime, x, gamma, slots, hasBias, aRows, aCols, eps, posIds, cosTab, sinTab, nHeadsQ, nHeadsK, hDim);
                            return true;
                        case Nivara.AI.GgmlType.BF16:
                            if (runtime.SupportsSubgroups && runtime.HasKernel(SilkKernels.RmsNormGemvSubgroupBf16Rope))
                                SilkLauncher.RmsNormGemvSubgroupBf16Rope(runtime, x, gamma, slots, hasBias, aRows, aCols, eps, posIds, cosTab, sinTab, nHeadsQ, nHeadsK, hDim);
                            else if (runtime.HasKernel(SilkKernels.RmsNormGemvBf16Rope))
                                SilkLauncher.RmsNormGemvBf16Rope(runtime, x, gamma, slots, hasBias, aRows, aCols, eps, posIds, cosTab, sinTab, nHeadsQ, nHeadsK, hDim);
                            else
                                return false;
                            return true;
                        default:
                            return false;
                    }
                }

                // Mixed Q/K/V types: fuse Q+K RoPE when Q and K share a supported rope type, then
                // project V separately. This avoids 3 GEMVs + separate rotary (4 dispatches) for the
                // common Q5_0/Q5_0/Q8_0 case.
                if (types[0] == types[1])
                {
                    if (types[2] is not (Nivara.AI.GgmlType.Q8_0 or Nivara.AI.GgmlType.Q5_0 or Nivara.AI.GgmlType.Q4_K or Nivara.AI.GgmlType.Q6_K or Nivara.AI.GgmlType.BF16 or Nivara.AI.GgmlType.F32))
                        return false;

                    ReadOnlySpan<SilkLauncher.GemvSlot> qk = slots.Slice(0, 2);
                    ReadOnlySpan<SilkLauncher.GemvSlot> v = slots.Slice(2, 1);
                    switch (types[0])
                    {
                        case Nivara.AI.GgmlType.Q8_0:
                            if (!runtime.HasKernel(SilkKernels.RmsNormGemvQ8_0Rope)) return false;
                            SilkLauncher.RmsNormGemvQ8_0SubgroupRope(runtime, x, gamma, qk, hasBias, aRows, aCols, eps, posIds, cosTab, sinTab, nHeadsQ, nHeadsK, hDim);
                            RmsNormGemvQuant(x, gamma, v, types.Slice(2, 1), hasBias, aCols, eps);
                            return true;
                        case Nivara.AI.GgmlType.Q5_0:
                            if (!runtime.HasKernel(SilkKernels.RmsNormGemvQ5_0Rope)) return false;
                            SilkLauncher.RmsNormGemvQ5_0SubgroupRope(runtime, x, gamma, qk, hasBias, aRows, aCols, eps, posIds, cosTab, sinTab, nHeadsQ, nHeadsK, hDim);
                            RmsNormGemvQuant(x, gamma, v, types.Slice(2, 1), hasBias, aCols, eps);
                            return true;
                        case Nivara.AI.GgmlType.Q4_K:
                            if (!runtime.HasKernel(SilkKernels.RmsNormGemvQ4KRope)) return false;
                            SilkLauncher.RmsNormGemvQ4KRope(runtime, x, gamma, qk, hasBias, aRows, aCols, eps, posIds, cosTab, sinTab, nHeadsQ, nHeadsK, hDim);
                            RmsNormGemvQuant(x, gamma, v, types.Slice(2, 1), hasBias, aCols, eps);
                            return true;
                        case Nivara.AI.GgmlType.Q6_K:
                            if (!runtime.HasKernel(SilkKernels.RmsNormGemvQ6KRope)) return false;
                            SilkLauncher.RmsNormGemvQ6KRope(runtime, x, gamma, qk, hasBias, aRows, aCols, eps, posIds, cosTab, sinTab, nHeadsQ, nHeadsK, hDim);
                            RmsNormGemvQuant(x, gamma, v, types.Slice(2, 1), hasBias, aCols, eps);
                            return true;
                        case Nivara.AI.GgmlType.BF16:
                            if (runtime.SupportsSubgroups && runtime.HasKernel(SilkKernels.RmsNormGemvSubgroupBf16Rope))
                                SilkLauncher.RmsNormGemvSubgroupBf16Rope(runtime, x, gamma, qk, hasBias, aRows, aCols, eps, posIds, cosTab, sinTab, nHeadsQ, nHeadsK, hDim);
                            else if (runtime.HasKernel(SilkKernels.RmsNormGemvBf16Rope))
                                SilkLauncher.RmsNormGemvBf16Rope(runtime, x, gamma, qk, hasBias, aRows, aCols, eps, posIds, cosTab, sinTab, nHeadsQ, nHeadsK, hDim);
                            else
                                return false;
                            RmsNormGemvQuant(x, gamma, v, types.Slice(2, 1), hasBias, aCols, eps);
                            return true;
                        default:
                            return false;
                    }
                }

                return false;
            }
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
                if (runtime.SupportsSubgroups && runtime.HasKernel(SilkKernels.RmsNormGemvSubgroupInt4Rope))
                    SilkLauncher.RmsNormGemvSubgroupInt4Rope(runtime, x, gamma, slots, hasBias, aRows, aCols, numBlocks, eps, posIds, cosTab, sinTab, nHeadsQ, nHeadsK, hDim);
                else if (runtime.HasKernel(SilkKernels.RmsNormGemvInt4Rope))
                    SilkLauncher.RmsNormGemvInt4Rope(runtime, x, gamma, slots, hasBias, aRows, aCols, numBlocks, eps, posIds, cosTab, sinTab, nHeadsQ, nHeadsK, hDim);
                else
                    return false;
                return true;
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
        int baseNumBlocks = QuantNumBlocks(aCols);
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

    void DecodeOproj(nint q, nint kCache, nint vCache, nint contextScratch, nint wo, nint woScale, LoraPair? oLora, nint residual, nint outBuf, int kvLen, int numHeads2, int numKvHeads2, int headDim2, int qDim2, int hiddenDim2, float scale2, SilkDecodePhaseTimer? phaseTimer = null)
    {
        if (flashDecodeMode == SilkFlashDecodeMode.On)
            EnsureFlashDecodePartials(numHeads2, kvLen);

        int kvStart = slidingWindow > 0 ? Math.Max(0, kvLen - slidingWindow) : 0;
        int blockSize = int4Weights ? SilkInt4Quantizer.BlockSize : SilkInt8Quantizer.BlockSize;
        int woNumBlocks = (qDim2 + blockSize - 1) / blockSize;

        if (ggufRawWeights)
        {
            if (oLora is not null)
                throw new NotSupportedException("GGUF quantized decode LoRA path is not supported yet.");
            DecodeGqaAttention(q, kCache, vCache, contextScratch, kvLen, numHeads2, numKvHeads2, headDim2, scale2);
            phaseTimer?.MarkAttention();
            // wo type is carried by caller; use WoType from layer context via lastLayerWoType.
            GemmGemvAddQuant(contextScratch, wo, outBuf, residual, qDim2, hiddenDim2, lastLayerWoType);
            phaseTimer?.MarkOProj();
            return;
        }

        if (int4Weights && oLora is null)
        {
            if (flashDecodeMode == SilkFlashDecodeMode.On)
            {
                SilkLauncher.DecodeGqaAttention(runtime, q, kCache, vCache, contextScratch,
                    kvLen, kvStart, numHeads2, numKvHeads2, headDim2, scale2,
                    flashDecodeMode, flashDecodeKvChunkSize,
                    flashPartialMx.Handle, flashPartialSum.Handle, flashPartialAccv.Handle);
            }
            else
            {
                SilkLauncher.DecodeGqaAttention(runtime, q, kCache, vCache, contextScratch, kvLen, kvStart, numHeads2, numKvHeads2, headDim2, scale2);
            }
            phaseTimer?.MarkAttention();
            SilkLauncher.GemmGemvAddSubgroupInt4(runtime, contextScratch, wo, woScale, outBuf, residual, qDim2, hiddenDim2, woNumBlocks);
            phaseTimer?.MarkOProj();
            return;
        }

        SilkLoraDecodeOps.DecodeOproj(runtime, GemmBase, q, kCache, vCache, contextScratch, wo, woScale, woNumBlocks,
            oLora?.A ?? 0, oLora?.B ?? 0, residual, outBuf,
            kvLen, numHeads2, numKvHeads2, headDim2, qDim2, hiddenDim2, scale2,
            bf16Weights, int8Weights, int4Weights, flashDecodeMode, flashDecodeKvChunkSize,
            flashPartialMx.Handle, flashPartialSum.Handle, flashPartialAccv.Handle,
            loraRank, loraScale, loraTmpBuf,
            kvStart,
            phaseTimer);
    }

    void DecodeGqaAttention(nint q, nint kCache, nint vCache, nint contextScratch, int kvLen, int numHeads2, int numKvHeads2, int headDim2, float scale2)
    {
        if (flashDecodeMode == SilkFlashDecodeMode.On)
            EnsureFlashDecodePartials(numHeads2, kvLen);

        int kvStart = slidingWindow > 0 ? Math.Max(0, kvLen - slidingWindow) : 0;
        SilkLauncher.DecodeGqaAttention(runtime, q, kCache, vCache, contextScratch,
            kvLen, kvStart, numHeads2, numKvHeads2, headDim2, scale2,
            flashDecodeMode, flashDecodeKvChunkSize,
            flashPartialMx.Handle, flashPartialSum.Handle, flashPartialAccv.Handle);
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

        if (layers != null)
        {
            foreach (var l in layers)
                l?.Dispose(runtime);
        }
        if (kCache != null) foreach (var b in kCache) if (b != 0) runtime.Release(b);
        if (vCache != null) foreach (var b in vCache) if (b != 0) runtime.Release(b);
        if (tokEmb != 0) runtime.Release(tokEmb);
        if (finalNormW != 0) runtime.Release(finalNormW);
        if (tokEmbTransposed != 0) runtime.Release(tokEmbTransposed);
        if (tokEmbQuantBuf != 0) runtime.Release(tokEmbQuantBuf);
        if (tokEmbInt8 != 0) runtime.Release(tokEmbInt8);
        if (tokEmbInt8Scale != 0) runtime.Release(tokEmbInt8Scale);
        if (tokEmbInt4 != 0) runtime.Release(tokEmbInt4);
        if (tokEmbInt4Scale != 0) runtime.Release(tokEmbInt4Scale);
        if (separateLmHead)
        {
            if (lmHeadTransposed != 0) runtime.Release(lmHeadTransposed);
            if (lmHeadQuantBuf != 0) runtime.Release(lmHeadQuantBuf);
            if (lmHeadInt8 != 0) runtime.Release(lmHeadInt8);
            if (lmHeadInt8Scale != 0) runtime.Release(lmHeadInt8Scale);
            if (lmHeadInt4 != 0) runtime.Release(lmHeadInt4);
            if (lmHeadInt4Scale != 0) runtime.Release(lmHeadInt4Scale);
        }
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
        /// <summary>CPU copy of A [in, rank] for merge operations.</summary>
        public required float[] AData;
        /// <summary>CPU copy of B [rank, out] for merge operations.</summary>
        public required float[] BData;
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
        internal readonly Nivara.AI.GgmlType WqType;
        internal readonly Nivara.AI.GgmlType WkType;
        internal readonly Nivara.AI.GgmlType WvType;
        internal readonly Nivara.AI.GgmlType WoType;
        internal readonly Nivara.AI.GgmlType WgateType;
        internal readonly Nivara.AI.GgmlType WupType;
        internal readonly Nivara.AI.GgmlType WdownType;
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
        public nint WqPrefill => WqF32 != 0 ? WqF32 : Wq;
        /// <summary>Gets wk prefill.</summary>
        public nint WkPrefill => WkF32 != 0 ? WkF32 : Wk;
        /// <summary>Gets wv prefill.</summary>
        public nint WvPrefill => WvF32 != 0 ? WvF32 : Wv;
        /// <summary>Gets wo prefill.</summary>
        public nint WoPrefill => WoF32 != 0 ? WoF32 : Wo;
        /// <summary>Gets wgate prefill.</summary>
        public nint WgatePrefill => WgateF32 != 0 ? WgateF32 : Wgate;
        /// <summary>Gets wup prefill.</summary>
        public nint WupPrefill => WupF32 != 0 ? WupF32 : Wup;
        /// <summary>Gets wdown prefill.</summary>
        public nint WdownPrefill => WdownF32 != 0 ? WdownF32 : Wdown;
        /// <summary>Gets wq matmul prefill.</summary>
        internal nint WqMatmulPrefill => (F16 && !Int8) ? WqF32 : Wq;
        /// <summary>Gets wk matmul prefill.</summary>
        internal nint WkMatmulPrefill => (F16 && !Int8) ? WkF32 : Wk;
        /// <summary>Gets wv matmul prefill.</summary>
        internal nint WvMatmulPrefill => (F16 && !Int8) ? WvF32 : Wv;
        /// <summary>Gets wo matmul prefill.</summary>
        internal nint WoMatmulPrefill => (F16 && !Int8) ? WoF32 : Wo;
        /// <summary>Gets wgate matmul prefill.</summary>
        internal nint WgateMatmulPrefill => (F16 && !Int8) ? WgateF32 : Wgate;
        /// <summary>Gets wup matmul prefill.</summary>
        internal nint WupMatmulPrefill => (F16 && !Int8) ? WupF32 : Wup;
        /// <summary>Gets wdown matmul prefill.</summary>
        internal nint WdownMatmulPrefill => (F16 && !Int8) ? WdownF32 : Wdown;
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
                var (wq, sq, wqF32) = UploadTInt4(owner, tensors, $"{p}.self_attn.q_proj.weight", owner.hiddenDim);
                Wq = wq; WqScale = sq; WqF32 = wqF32;
                var (wk, sk, wkF32) = UploadTInt4(owner, tensors, $"{p}.self_attn.k_proj.weight", owner.hiddenDim);
                Wk = wk; WkScale = sk; WkF32 = wkF32;
                var (wv, sv, wvF32) = UploadTInt4(owner, tensors, $"{p}.self_attn.v_proj.weight", owner.hiddenDim);
                Wv = wv; WvScale = sv; WvF32 = wvF32;
                var (wo, so, woF32) = UploadTInt4(owner, tensors, $"{p}.self_attn.o_proj.weight", owner.hiddenDim);
                Wo = wo; WoScale = so; WoF32 = woF32;
            }
            else
            {
                Wq = UploadT(owner, tensors, $"{p}.self_attn.q_proj.weight");
                Wk = UploadT(owner, tensors, $"{p}.self_attn.k_proj.weight");
                Wv = UploadT(owner, tensors, $"{p}.self_attn.v_proj.weight");
                Wo = UploadT(owner, tensors, $"{p}.self_attn.o_proj.weight");
            }
            QBias = UploadBiasOptional(owner, tensors, $"{p}.self_attn.q_proj.bias", owner.qDim);
            KBias = UploadBiasOptional(owner, tensors, $"{p}.self_attn.k_proj.bias", owner.kvDim);
            VBias = UploadBiasOptional(owner, tensors, $"{p}.self_attn.v_proj.bias", owner.kvDim);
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
                var (wg, sg, wgF32) = UploadTInt4(owner, tensors, $"{p}.mlp.gate_proj.weight", owner.hiddenDim);
                Wgate = wg; WgateScale = sg; WgateF32 = wgF32;
                var (wu, su, wuF32) = UploadTInt4(owner, tensors, $"{p}.mlp.up_proj.weight", owner.hiddenDim);
                Wup = wu; WupScale = su; WupF32 = wuF32;
                var (wd, sd, wdF32) = UploadTInt4(owner, tensors, $"{p}.mlp.down_proj.weight", owner.intermediateDim);
                Wdown = wd; WdownScale = sd; WdownF32 = wdF32;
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

        static nint UploadBiasOptional(SilkQwenGpuRunner owner, Dictionary<string, (float[] Data, int[] Shape)> tensors, string key, int length)
        {
            if (!tensors.TryGetValue(key, out var t))
            {
                nint buf = owner.runtime.Allocate(length);
                owner.runtime.Upload(buf, new float[length]);
                return buf;
            }
            nint z = owner.runtime.Allocate(t.Data.Length);
            owner.runtime.Upload(z, t.Data);
            return z;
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
            nint wbuf = owner.runtime.AllocateBytes((ulong)qw.Length);
            owner.runtime.Upload(wbuf, qw.AsSpan());
            nint sbuf = owner.runtime.Allocate(sc.Length);
            owner.runtime.Upload(sbuf, sc.AsSpan());
            return (wbuf, sbuf);
        }

        static (nint Packed, nint Scale, nint Dequantized) UploadTInt4(SilkQwenGpuRunner owner, Dictionary<string, (float[] Data, int[] Shape)> tensors, string key, int inDim)
            => SilkInt4Quantizer.Upload(owner.runtime, WeightLayout.Transposed(tensors, key, "Silk"), inDim);

        static (nint Packed, nint Scale, nint Dequantized) UploadTBf16Int4(SilkQwenGpuRunner owner, Dictionary<string, (System.Numerics.BFloat16[] Data, int[] Shape)> tensors, string key, int inDim)
            => SilkInt4Quantizer.UploadWidened(owner.runtime, WeightLayout.Transposed(tensors, key, "Silk"), inDim, static v => (float)v);

        static (nint, nint) UploadTBf16Int8(SilkQwenGpuRunner owner, Dictionary<string, (System.Numerics.BFloat16[] Data, int[] Shape)> tensors, string key, int inDim)
        {
            var data = WeightLayout.Transposed(tensors, key, "Silk");
            int outDim = data.Length / inDim;
            var f = new float[data.Length];
            for (int i = 0; i < f.Length; i++) f[i] = (float)data[i];
            var (qw, sc) = SilkInt8Quantizer.Quantize(f.AsSpan(), inDim, outDim);
            nint wbuf = owner.runtime.AllocateBytes((ulong)qw.Length);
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
            Int4 = owner.int4Weights;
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
            else if (owner.int4Weights)
            {
                var (wq, sq, wqF32) = UploadTBf16Int4(owner, tensors, $"{p}.self_attn.q_proj.weight", owner.hiddenDim);
                Wq = wq; WqScale = sq; WqF32 = wqF32;
                var (wk, sk, wkF32) = UploadTBf16Int4(owner, tensors, $"{p}.self_attn.k_proj.weight", owner.hiddenDim);
                Wk = wk; WkScale = sk; WkF32 = wkF32;
                var (wv, sv, wvF32) = UploadTBf16Int4(owner, tensors, $"{p}.self_attn.v_proj.weight", owner.hiddenDim);
                Wv = wv; WvScale = sv; WvF32 = wvF32;
                var (wo, so, woF32) = UploadTBf16Int4(owner, tensors, $"{p}.self_attn.o_proj.weight", owner.hiddenDim);
                Wo = wo; WoScale = so; WoF32 = woF32;
            }
            else
            {
                Wq = UploadTBf16(owner, tensors, $"{p}.self_attn.q_proj.weight");
                Wk = UploadTBf16(owner, tensors, $"{p}.self_attn.k_proj.weight");
                Wv = UploadTBf16(owner, tensors, $"{p}.self_attn.v_proj.weight");
                Wo = UploadTBf16(owner, tensors, $"{p}.self_attn.o_proj.weight");
            }
            QBias = UploadBiasFloatOptional(owner, tensors, $"{p}.self_attn.q_proj.bias", owner.qDim);
            KBias = UploadBiasFloatOptional(owner, tensors, $"{p}.self_attn.k_proj.bias", owner.kvDim);
            VBias = UploadBiasFloatOptional(owner, tensors, $"{p}.self_attn.v_proj.bias", owner.kvDim);
            if (owner.int8Weights)
            {
                var (wg, sg) = UploadTBf16Int8(owner, tensors, $"{p}.mlp.gate_proj.weight", owner.hiddenDim);
                Wgate = wg; WgateScale = sg; WgateF32 = UploadTBf16AsF32(owner, tensors, $"{p}.mlp.gate_proj.weight");
                var (wu, su) = UploadTBf16Int8(owner, tensors, $"{p}.mlp.up_proj.weight", owner.hiddenDim);
                Wup = wu; WupScale = su; WupF32 = UploadTBf16AsF32(owner, tensors, $"{p}.mlp.up_proj.weight");
                var (wd, sd) = UploadTBf16Int8(owner, tensors, $"{p}.mlp.down_proj.weight", owner.intermediateDim);
                Wdown = wd; WdownScale = sd; WdownF32 = UploadTBf16AsF32(owner, tensors, $"{p}.mlp.down_proj.weight");
            }
            else if (owner.int4Weights)
            {
                var (wg, sg, wgF32) = UploadTBf16Int4(owner, tensors, $"{p}.mlp.gate_proj.weight", owner.hiddenDim);
                Wgate = wg; WgateScale = sg; WgateF32 = wgF32;
                var (wu, su, wuF32) = UploadTBf16Int4(owner, tensors, $"{p}.mlp.up_proj.weight", owner.hiddenDim);
                Wup = wu; WupScale = su; WupF32 = wuF32;
                var (wd, sd, wdF32) = UploadTBf16Int4(owner, tensors, $"{p}.mlp.down_proj.weight", owner.intermediateDim);
                Wdown = wd; WdownScale = sd; WdownF32 = wdF32;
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
            Int4 = owner.int4Weights;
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
            else if (owner.int4Weights)
            {
                var (wq, sq, wqF32) = UploadTHalfInt4(owner, tensors, $"{p}.self_attn.q_proj.weight", owner.hiddenDim);
                Wq = wq; WqScale = sq; WqF32 = wqF32;
                var (wk, sk, wkF32) = UploadTHalfInt4(owner, tensors, $"{p}.self_attn.k_proj.weight", owner.hiddenDim);
                Wk = wk; WkScale = sk; WkF32 = wkF32;
                var (wv, sv, wvF32) = UploadTHalfInt4(owner, tensors, $"{p}.self_attn.v_proj.weight", owner.hiddenDim);
                Wv = wv; WvScale = sv; WvF32 = wvF32;
                var (wo, so, woF32) = UploadTHalfInt4(owner, tensors, $"{p}.self_attn.o_proj.weight", owner.hiddenDim);
                Wo = wo; WoScale = so; WoF32 = woF32;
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
            QBias = UploadOptionalFloat(owner, tensors, $"{p}.self_attn.q_proj.bias", owner.qDim);
            KBias = UploadOptionalFloat(owner, tensors, $"{p}.self_attn.k_proj.bias", owner.kvDim);
            VBias = UploadOptionalFloat(owner, tensors, $"{p}.self_attn.v_proj.bias", owner.kvDim);
            if (owner.int8Weights)
            {
                var (wg, sg) = UploadTHalfInt8(owner, tensors, $"{p}.mlp.gate_proj.weight", owner.hiddenDim);
                Wgate = wg; WgateScale = sg; WgateF32 = UploadTHalfAsF32(owner, tensors, $"{p}.mlp.gate_proj.weight");
                var (wu, su) = UploadTHalfInt8(owner, tensors, $"{p}.mlp.up_proj.weight", owner.hiddenDim);
                Wup = wu; WupScale = su; WupF32 = UploadTHalfAsF32(owner, tensors, $"{p}.mlp.up_proj.weight");
                var (wd, sd) = UploadTHalfInt8(owner, tensors, $"{p}.mlp.down_proj.weight", owner.intermediateDim);
                Wdown = wd; WdownScale = sd; WdownF32 = UploadTHalfAsF32(owner, tensors, $"{p}.mlp.down_proj.weight");
            }
            else if (owner.int4Weights)
            {
                var (wg, sg, wgF32) = UploadTHalfInt4(owner, tensors, $"{p}.mlp.gate_proj.weight", owner.hiddenDim);
                Wgate = wg; WgateScale = sg; WgateF32 = wgF32;
                var (wu, su, wuF32) = UploadTHalfInt4(owner, tensors, $"{p}.mlp.up_proj.weight", owner.hiddenDim);
                Wup = wu; WupScale = su; WupF32 = wuF32;
                var (wd, sd, wdF32) = UploadTHalfInt4(owner, tensors, $"{p}.mlp.down_proj.weight", owner.intermediateDim);
                Wdown = wd; WdownScale = sd; WdownF32 = wdF32;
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

        static nint UploadOptionalFloat(SilkQwenGpuRunner owner, Dictionary<string, (Half[] Data, int[] Shape)> tensors, string key, int length)
        {
            if (!tensors.TryGetValue(key, out var t))
            {
                nint buf = owner.runtime.Allocate(length);
                owner.runtime.Upload(buf, new float[length]);
                return buf;
            }
            var f = new float[t.Data.Length];
            for (int i = 0; i < f.Length; i++) f[i] = (float)t.Data[i];
            nint z = owner.runtime.Allocate(f.Length);
            owner.runtime.Upload(z, f);
            return z;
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

        static (nint Packed, nint Scale, nint Dequantized) UploadTHalfInt4(SilkQwenGpuRunner owner, Dictionary<string, (Half[] Data, int[] Shape)> tensors, string key, int inDim)
            => SilkInt4Quantizer.UploadWidened(owner.runtime, WeightLayout.Transposed(tensors, key, "Silk"), inDim, static v => (float)v);

        static (nint, nint) UploadTHalfInt8(SilkQwenGpuRunner owner, Dictionary<string, (Half[] Data, int[] Shape)> tensors, string key, int inDim)
        {
            var data = WeightLayout.Transposed(tensors, key, "Silk");
            int outDim = data.Length / inDim;
            var f = new float[data.Length];
            for (int i = 0; i < f.Length; i++) f[i] = (float)data[i];
            var (qw, sc) = SilkInt8Quantizer.Quantize(f.AsSpan(), inDim, outDim);
            nint wbuf = owner.runtime.AllocateBytes((ulong)qw.Length);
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

        static nint UploadBiasFloatOptional(SilkQwenGpuRunner owner, Dictionary<string, (System.Numerics.BFloat16[] Data, int[] Shape)> tensors, string key, int length)
        {
            if (!tensors.TryGetValue(key, out var t))
            {
                nint buf = owner.runtime.Allocate(length);
                owner.runtime.Upload(buf, new float[length]);
                return buf;
            }
            var f = new float[t.Data.Length];
            for (int i = 0; i < f.Length; i++) f[i] = (float)t.Data[i];
            nint z = owner.runtime.Allocate(f.Length);
            owner.runtime.Upload(z, f);
            return z;
        }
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
        /// Initializes a new instance of the <see cref="LayerWeights"/> class from GGUF raw tensors.
        /// </summary>
        internal LayerWeights(SilkQwenGpuRunner owner, Dictionary<string, (Nivara.AI.GgufTensorInfo Info, byte[] RawBytes, int[] Shape)> tensors, int i, string sourcePath)
        {
            Int8 = false;
            Int4 = false;
            F16 = false;
            string pfx = $"model.layers.{i}";
            InputNormW = UploadF32Tensor(owner, tensors, $"{pfx}.input_layernorm.weight", sourcePath);
            PostNormW = UploadF32Tensor(owner, tensors, $"{pfx}.post_attention_layernorm.weight", sourcePath);

            (Wq, WqType, WqF32) = UploadQuantizedProjection(owner, tensors, $"{pfx}.self_attn.q_proj.weight", sourcePath);
            (Wk, WkType, WkF32) = UploadQuantizedProjection(owner, tensors, $"{pfx}.self_attn.k_proj.weight", sourcePath);
            (Wv, WvType, WvF32) = UploadQuantizedProjection(owner, tensors, $"{pfx}.self_attn.v_proj.weight", sourcePath);
            (Wo, WoType, WoF32) = UploadQuantizedProjection(owner, tensors, $"{pfx}.self_attn.o_proj.weight", sourcePath);

            QBias = UploadOptionalF32Tensor(owner, tensors, $"{pfx}.self_attn.q_proj.bias", owner.qDim, sourcePath);
            KBias = UploadOptionalF32Tensor(owner, tensors, $"{pfx}.self_attn.k_proj.bias", owner.kvDim, sourcePath);
            VBias = UploadOptionalF32Tensor(owner, tensors, $"{pfx}.self_attn.v_proj.bias", owner.kvDim, sourcePath);

            (Wgate, WgateType, WgateF32) = UploadQuantizedProjection(owner, tensors, $"{pfx}.mlp.gate_proj.weight", sourcePath);
            (Wup, WupType, WupF32) = UploadQuantizedProjection(owner, tensors, $"{pfx}.mlp.up_proj.weight", sourcePath);
            (Wdown, WdownType, WdownF32) = UploadQuantizedProjection(owner, tensors, $"{pfx}.mlp.down_proj.weight", sourcePath);
        }

        static nint UploadF32Tensor(SilkQwenGpuRunner owner, Dictionary<string, (Nivara.AI.GgufTensorInfo Info, byte[] RawBytes, int[] Shape)> tensors, string key, string sourcePath)
        {
            if (!tensors.TryGetValue(key, out var t))
                throw new InvalidOperationException($"GGUF tensor '{key}' not found in '{sourcePath}'.");
            float[] data = t.Info.Type == Nivara.AI.GgmlType.F32
                ? BytesToF32(t.RawBytes)
                : Nivara.AI.GgufTensorDecoder.Decode(t.Info, t.RawBytes, sourcePath).Data;
            nint buf = owner.runtime.Allocate(data.Length);
            owner.runtime.Upload(buf, data);
            return buf;
        }

        static nint UploadOptionalF32Tensor(SilkQwenGpuRunner owner, Dictionary<string, (Nivara.AI.GgufTensorInfo Info, byte[] RawBytes, int[] Shape)> tensors, string key, int length, string sourcePath)
        {
            if (!tensors.TryGetValue(key, out _))
            {
                nint buf = owner.runtime.Allocate(length);
                owner.runtime.Upload(buf, new float[length]);
                return buf;
            }
            return UploadF32Tensor(owner, tensors, key, sourcePath);
        }

        static float[] BytesToF32(byte[] bytes)
        {
            var data = new float[bytes.Length / sizeof(float)];
            System.Buffer.BlockCopy(bytes, 0, data, 0, bytes.Length);
            return data;
        }

        static (nint QuantBuf, Nivara.AI.GgmlType Type, nint F32Prefill) UploadQuantizedProjection(
            SilkQwenGpuRunner owner,
            Dictionary<string, (Nivara.AI.GgufTensorInfo Info, byte[] RawBytes, int[] Shape)> tensors,
            string key,
            string sourcePath)
        {
            if (!tensors.TryGetValue(key, out var t))
                throw new InvalidOperationException($"GGUF tensor '{key}' not found in '{sourcePath}'.");

            if (t.Info.Type == Nivara.AI.GgmlType.F32)
            {
                float[] data = BytesToF32(t.RawBytes);
                float[] transposed = Transpose2D(data, t.Shape);
                nint f32 = owner.runtime.Allocate(transposed.Length);
                owner.runtime.Upload(f32, transposed);
                return (f32, Nivara.AI.GgmlType.F32, 0);
            }

            if (GgufRawWeightPolicy.KeepsNativeQuantizedBuffer(t.Info.Type))
            {
                // Native quantized buffer (GGUF raw bytes) for decode GEMV kernels.
                nint qbuf = owner.runtime.AllocateBytes((ulong)t.RawBytes.Length);
                owner.runtime.Upload(qbuf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(t.RawBytes.AsSpan()));

                // F32 prefill copy (dequantized + transposed) for prefill matmul path.
                var decoded = Nivara.AI.GgufTensorDecoder.Decode(t.Info, t.RawBytes, sourcePath);
                float[] transposed = Transpose2D(decoded.Data, decoded.Shape);
                nint f32 = owner.runtime.Allocate(transposed.Length);
                owner.runtime.Upload(f32, transposed);
                return (qbuf, t.Info.Type, f32);
            }

            if (GgufRawWeightPolicy.KeepsNativeQ4_0Buffer(t.Info.Type))
            {
                nint qbuf = owner.runtime.AllocateBytes((ulong)t.RawBytes.Length);
                owner.runtime.Upload(qbuf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(t.RawBytes.AsSpan()));
                return (qbuf, t.Info.Type, 0);
            }

            if (GgufRawWeightPolicy.KeepsNativeNarrowBuffer(t.Info.Type))
            {
                nint narrow = UploadTransposedNarrow(owner.runtime, t.RawBytes, t.Shape);
                return (narrow, t.Info.Type, 0);
            }

            GgufRawWeightPolicy.RequireF32BufferExecution(t.Info.Type, key);
            throw new InvalidOperationException($"GGUF tensor '{key}' type {t.Info.Type} was not uploaded.");
        }

        static float[] Transpose2D(float[] data, int[] shape)
        {
            if (shape.Length != 2)
                throw new InvalidOperationException($"Expected 2D tensor shape, got [{string.Join(",", shape)}].");
            int rows = shape[0];
            int cols = shape[1];
            if (data.Length != rows * cols)
                throw new InvalidOperationException($"Tensor data length {data.Length} does not match shape [{rows},{cols}].");
            var transposed = new float[data.Length];
            for (int r = 0; r < rows; r++)
            {
                int rowOffset = r * cols;
                for (int c = 0; c < cols; c++)
                    transposed[c * rows + r] = data[rowOffset + c];
            }
            return transposed;
        }

        /// <summary>Releases device buffers owned by this layer.</summary>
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
    /// <summary>Gets or sets the uniform sliding-window size; 0 means full-context attention.</summary>
    public int SlidingWindow { get; init; }
}
