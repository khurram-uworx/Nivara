using System.Numerics;
using System.Runtime.InteropServices;

namespace Nivara.Silk;

/// <summary>
/// Linear text classifier (embedding → mean pool → FC1 → ReLU → FC2) trained on Silk/OpenCL.
/// The forward runs on the device. Backward runs on the device too (#900): the batch-averaged
/// softmax input gradient is computed on the host from the downloaded logits and uploaded, and
/// everything downstream — the transposed-operand GEMMs (<c>gemm_row4_tn</c>/<c>gemm_row4_nt</c>),
/// the ReLU mask, the bias reductions and the fused <c>adam_update</c> step — consumes and produces
/// device buffers, so FC1/FC2 are device-authoritative during training and the host mirrors are
/// refreshed when <c>Train</c> returns. The embedding is device-resident: gather and mean pool run on the device, the
/// backward scatter is a deterministic on-device reduction, and the table takes the fused
/// <c>adam_update</c> step. Host mirrors refresh when <c>Train</c> returns.
///
/// Precision: f32 only (decision, issue #1274). No bf16/fp16 partials: text classifiers are
/// trained and serialized as f32, Silk training is f32-only this release, and the CPU reference
/// (TextClassifierModel&lt;float&gt;) is f32. Narrow storage would require new device kernels and
/// weight loaders for no benefit at classifier scale and would break the f32 parity gate. The
/// f32 CPU&lt;-&gt;Silk parity tests are the assurance.
/// </summary>
public sealed class GpuTextLinearClassifier : IDisposable
{
    readonly SilkRuntime runtime;
    readonly int vocabSize;
    readonly int embeddingDim;
    readonly int hiddenDim;
    readonly int numClasses;
    readonly Random rng;
    readonly GpuTextClassifierPrecision precision;
    readonly GpuTextClassifierQuantization quantization;

    readonly float[] embedding;
    readonly float[] fc1Weight;   // [embeddingDim, hiddenDim] — the GPU layout; the CPU layout is its transpose
    readonly float[] fc1Bias;
    readonly float[] fc2Weight;   // [hiddenDim, 2]
    readonly float[] fc2Bias;

    nint fc1Buf, fc1BiasBuf, fc2Buf, fc2BiasBuf;
    nint fc1Int8Buf, fc1ScaleBuf, fc2Int8Buf, fc2ScaleBuf;
    int fc1NumBlocks, fc2NumBlocks;

    // Device Adam moments, one first/second pair per FC parameter tensor. Allocate returns
    // uninitialized memory, so they are zero-filled at construction and whenever a Train run
    // starts a fresh optimizer.
    nint fc1Wm, fc1Wv, fc1Bm, fc1Bv, fc2Wm, fc2Wv, fc2Bm, fc2Bv;

    // Workspace, grown to the largest batch seen (Ensure never shrinks).
    SilkRuntime.SilkBuffer pooledBuf = SilkRuntime.SilkBuffer.Empty;
    SilkRuntime.SilkBuffer hBuf = SilkRuntime.SilkBuffer.Empty;
    SilkRuntime.SilkBuffer logitsBuf = SilkRuntime.SilkBuffer.Empty;
    SilkRuntime.SilkBuffer dzBuf = SilkRuntime.SilkBuffer.Empty;
    SilkRuntime.SilkBuffer dHBuf = SilkRuntime.SilkBuffer.Empty;
    SilkRuntime.SilkBuffer dPooledBuf = SilkRuntime.SilkBuffer.Empty;
    SilkRuntime.SilkBuffer dW1Buf = SilkRuntime.SilkBuffer.Empty;
    SilkRuntime.SilkBuffer db1Buf = SilkRuntime.SilkBuffer.Empty;
    SilkRuntime.SilkBuffer dW2Buf = SilkRuntime.SilkBuffer.Empty;
    SilkRuntime.SilkBuffer db2Buf = SilkRuntime.SilkBuffer.Empty;

    // Device-resident embedding table (moments below) + token-id upload buffer.
    nint embBuf, embWm, embWv, dEmbBuf;
    nint tokenIdBuf;
    int tokenIdCap;

    // Host scratch for the pooled output and the (downloaded) embedding gradient.
    float[] pooled = [];
    internal float[] gradEmb = [];
    int[] batchTokens = [];
    int[] batchLabels = [];

    int adamStep;
    bool disposed;

    /// <summary>Gets selected precision.</summary>
    public GpuTextClassifierPrecision Precision => precision;
    /// <summary>Gets selected quantization.</summary>
    public GpuTextClassifierQuantization Quantization => quantization;

    /// <summary>Gets device name.</summary>
    public string DeviceName => runtime.DeviceName;

    /// <inheritdoc cref="SilkRuntime.DeviceDescription"/>
    public string DeviceDescription => runtime.DeviceDescription;

    /// <summary>
    /// Initializes a new instance of the <see cref="GpuTextLinearClassifier"/> class.
    /// </summary>
    /// <param name="vocabSize">The vocab size.</param>
    /// <param name="embeddingDim">The embedding dim.</param>
    /// <param name="hiddenDim">The hidden dim.</param>
    /// <param name="seed">The seed.</param>
    /// <param name="numClasses">The num classes.</param>
    public GpuTextLinearClassifier(int vocabSize, int embeddingDim, int hiddenDim, int seed = 42, int numClasses = 2)
        : this(vocabSize, embeddingDim, hiddenDim, seed, numClasses, GpuTextClassifierPrecision.F32, GpuTextClassifierQuantization.None) { }

    /// <summary>Initializes a new instance with selected precision/quantization.</summary>
    public GpuTextLinearClassifier(int vocabSize, int embeddingDim, int hiddenDim, int seed, int numClasses, GpuTextClassifierPrecision precision, GpuTextClassifierQuantization quantization = GpuTextClassifierQuantization.None)
    {
        if (numClasses < 2) throw new ArgumentOutOfRangeException(nameof(numClasses));
        this.vocabSize = vocabSize;
        this.embeddingDim = embeddingDim;
        this.hiddenDim = hiddenDim;
        this.numClasses = numClasses;
        rng = new Random(seed);
        this.precision = precision;
        this.quantization = quantization;
        if (quantization == GpuTextClassifierQuantization.Int8Block32 && precision != GpuTextClassifierPrecision.F32)
            throw new NotSupportedException("Int8Block32 weight-only runtime currently supports F32 activations/compute only (set precision=f32).");

        runtime = new SilkRuntime();
        embedding = new float[vocabSize * embeddingDim];
        fc1Weight = new float[embeddingDim * hiddenDim];
        fc1Bias = new float[hiddenDim];
        fc2Weight = new float[hiddenDim * numClasses];
        fc2Bias = new float[numClasses];

        InitWeights();

        fc1Buf = AllocWeight(fc1Weight.Length);
        fc2Buf = AllocWeight(fc2Weight.Length);
        if (quantization == GpuTextClassifierQuantization.Int8Block32)
        {
            fc1NumBlocks = (embeddingDim + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
            fc2NumBlocks = (hiddenDim + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
            fc1Int8Buf = runtime.AllocateBytes((ulong)fc1Weight.Length);
            fc1ScaleBuf = runtime.Allocate(fc1NumBlocks * hiddenDim);
            fc2Int8Buf = runtime.AllocateBytes((ulong)fc2Weight.Length);
            fc2ScaleBuf = runtime.Allocate(fc2NumBlocks * numClasses);
        }
        fc1BiasBuf = runtime.Allocate(fc1Bias.Length);
        fc2BiasBuf = runtime.Allocate(fc2Bias.Length);
        fc1Wm = runtime.Allocate(fc1Weight.Length);
        fc1Wv = runtime.Allocate(fc1Weight.Length);
        fc1Bm = runtime.Allocate(fc1Bias.Length);
        fc1Bv = runtime.Allocate(fc1Bias.Length);
        fc2Wm = runtime.Allocate(fc2Weight.Length);
        fc2Wv = runtime.Allocate(fc2Weight.Length);
        fc2Bm = runtime.Allocate(fc2Bias.Length);
        fc2Bv = runtime.Allocate(fc2Bias.Length);

        embBuf = AllocWeight(embedding.Length);
        embWm = runtime.Allocate(embedding.Length);
        embWv = runtime.Allocate(embedding.Length);
        dEmbBuf = runtime.Allocate(embedding.Length);

        ZeroMomentBuffers();

        UploadWeights();
    }

    void ThrowIfDisposed()
    {
        if (disposed) throw new ObjectDisposedException(nameof(GpuTextLinearClassifier));
    }

    void InitWeights()
    {
        for (int i = 0; i < embedding.Length; i++) embedding[i] = NextFloat(-0.05f, 0.05f);
        for (int i = 0; i < fc1Weight.Length; i++) fc1Weight[i] = NextFloat(-0.05f, 0.05f);
        for (int i = 0; i < fc2Weight.Length; i++) fc2Weight[i] = NextFloat(-0.05f, 0.05f);
    }

    float NextFloat(float min, float max) => min + (float)rng.NextDouble() * (max - min);

    /// <summary>
    /// Sets weights.
    /// </summary>
    public void SetWeights(float[] embeddingWeights, float[] fc1Weights, float[] fc1Biases,
        float[] fc2Weights, float[] fc2Biases)
    {
        ThrowIfDisposed();
        ValidateShapes(embeddingWeights, fc1Weights, fc1Biases, fc2Weights, fc2Biases);
        CopyWeights(embeddingWeights, fc1Weights, fc1Biases, fc2Weights, fc2Biases);
        UploadWeights();
    }

    /// <summary>
    /// Sets all weights from the CPU <c>Module</c> layout (FC weights row-major
    /// <c>[outFeatures, inFeatures]</c>) so callers need not hand-roll the transpose.
    /// </summary>
    public void SetWeightsCpuLayout(
        int vocabSize, int embeddingDim, int maxSeqLen,
        float[] embeddingWeights,
        float[] fc1WeightsCpu, float[] fc1Biases,
        float[] fc2WeightsCpu, float[] fc2Biases)
    {
        ThrowIfDisposed();
        if (vocabSize != this.vocabSize || embeddingDim != this.embeddingDim || maxSeqLen < 1)
            throw new ArgumentException("Shape mismatch with the classifier's configured dimensions.");
        if (fc1WeightsCpu is null || fc1WeightsCpu.Length != hiddenDim * embeddingDim)
            throw new ArgumentException("FC1 weight shape mismatch.", nameof(fc1WeightsCpu));
        if (fc2WeightsCpu is null || fc2WeightsCpu.Length != numClasses * hiddenDim)
            throw new ArgumentException("FC2 weight shape mismatch.", nameof(fc2WeightsCpu));

        var fc1Gpu = new float[embeddingDim * hiddenDim];
        for (int e = 0; e < embeddingDim; e++)
            for (int h = 0; h < hiddenDim; h++)
                fc1Gpu[e * hiddenDim + h] = fc1WeightsCpu[h * embeddingDim + e];
        var fc2Gpu = new float[hiddenDim * numClasses];
        for (int h = 0; h < hiddenDim; h++)
            for (int c = 0; c < numClasses; c++)
                fc2Gpu[h * numClasses + c] = fc2WeightsCpu[c * hiddenDim + h];

        ValidateShapes(embeddingWeights, fc1Gpu, fc1Biases, fc2Gpu, fc2Biases);
        CopyWeights(embeddingWeights, fc1Gpu, fc1Biases, fc2Gpu, fc2Biases);
        UploadWeights();
    }

    /// <summary>Sets weights from BF16 CPU-layout tensors (narrow ingest; converted to F32 master/compute).</summary>
    public void SetWeightsCpuLayout(int vocabSize, int embeddingDim, int maxSeqLen,
        BFloat16[] embeddingWeights, BFloat16[] fc1WeightsCpu, BFloat16[] fc1Biases, BFloat16[] fc2WeightsCpu, BFloat16[] fc2Biases)
        => SetWeightsCpuLayout(vocabSize, embeddingDim, maxSeqLen, ToF32(embeddingWeights), ToF32(fc1WeightsCpu), ToF32(fc1Biases), ToF32(fc2WeightsCpu), ToF32(fc2Biases));

    /// <summary>Sets weights from FP16 CPU-layout tensors (narrow ingest; converted to F32 master/compute).</summary>
    public void SetWeightsCpuLayout(int vocabSize, int embeddingDim, int maxSeqLen,
        Half[] embeddingWeights, Half[] fc1WeightsCpu, Half[] fc1Biases, Half[] fc2WeightsCpu, Half[] fc2Biases)
        => SetWeightsCpuLayout(vocabSize, embeddingDim, maxSeqLen, ToF32(embeddingWeights), ToF32(fc1WeightsCpu), ToF32(fc1Biases), ToF32(fc2WeightsCpu), ToF32(fc2Biases));

    /// <summary>Saves weights to a versioned native binary classifier bundle (.ntcw).</summary>
    public void SaveWeights(string path, GpuTextClassifierPrecision precision = GpuTextClassifierPrecision.F32, GpuTextClassifierQuantization quantization = GpuTextClassifierQuantization.None)
    {
        ThrowIfDisposed();
        // Int8Block32 supported (weight-only quantized storage).
        GpuTextClassifierWeightFormat.Tensor PackQ(string name, float[] values, int[] shape)
            => quantization == GpuTextClassifierQuantization.Int8Block32
                ? new(name, 100, shape, GpuTextClassifierWeightFormat.QuantizeInt8Block32(values))
                : Pack(name, precision, values, shape);
        var tensors = new List<GpuTextClassifierWeightFormat.Tensor>
        {
            PackQ("embedding.weight", embedding, [vocabSize, embeddingDim]),
            PackQ("fc1.weight", fc1Weight, [embeddingDim, hiddenDim]),
            PackQ("fc1.bias", fc1Bias, [hiddenDim]),
            PackQ("fc2.weight", fc2Weight, [hiddenDim, numClasses]),
            PackQ("fc2.bias", fc2Bias, [numClasses]),
        };
        var bundle = new GpuTextClassifierWeightFormat.Bundle(GpuTextClassifierWeightFormat.Kind.Linear, precision, quantization, vocabSize, embeddingDim, hiddenDim, 0, numClasses, tensors);
        GpuTextClassifierWeightFormat.Save(path, bundle);
    }

    /// <summary>Loads weights from a versioned native binary classifier bundle (.ntcw).</summary>
    public void LoadWeights(string path)
    {
        ThrowIfDisposed();
        var b = GpuTextClassifierWeightFormat.Load(path);
        if (b.ClassifierKind != GpuTextClassifierWeightFormat.Kind.Linear) throw new InvalidDataException($"Expected Linear bundle, got {b.ClassifierKind}.");
        if (b.VocabSize != vocabSize || b.EmbeddingDim != embeddingDim || b.HiddenDim != hiddenDim || b.NumClasses != numClasses)
            throw new InvalidDataException("Bundle shape does not match classifier.");
        // Int8Block32 supported (weight-only quantized storage).
        T Get<T>(string name, int expectedLen, Func<GpuTextClassifierWeightFormat.Tensor, T> decode)
        {
            var t = b.Tensors.FirstOrDefault(x => x.Name == name) ?? throw new InvalidDataException($"Missing tensor '{name}'.");
            var v = decode(t);
            return v;
        }
        var emb = Get("embedding.weight", embedding.Length, t => Unpack(t, embedding.Length));
        var w1 = Get("fc1.weight", fc1Weight.Length, t => Unpack(t, fc1Weight.Length));
        var b1 = Get("fc1.bias", fc1Bias.Length, t => Unpack(t, fc1Bias.Length));
        var w2 = Get("fc2.weight", fc2Weight.Length, t => Unpack(t, fc2Weight.Length));
        var b2 = Get("fc2.bias", fc2Bias.Length, t => Unpack(t, fc2Bias.Length));
        CopyWeights(emb, w1, b1, w2, b2);
        UploadWeights();
    }

    static GpuTextClassifierWeightFormat.Tensor Pack(string name, GpuTextClassifierPrecision precision, float[] values, int[] shape)
    {
        return precision switch
        {
            GpuTextClassifierPrecision.F32 => new(name, 0, shape, MemoryMarshal.AsBytes(values.AsSpan()).ToArray()),
            GpuTextClassifierPrecision.F16 => new(name, 1, shape, MemoryMarshal.AsBytes(Array.ConvertAll(values, x => (Half)x).AsSpan()).ToArray()),
            GpuTextClassifierPrecision.BF16 => new(name, 2, shape, MemoryMarshal.AsBytes(Array.ConvertAll(values, x => (BFloat16)x).AsSpan()).ToArray()),
            _ => throw new ArgumentOutOfRangeException(nameof(precision))
        };
    }

    static float[] Unpack(GpuTextClassifierWeightFormat.Tensor t, int expectedLen)
    {
        float[] r = t.DType switch
        {
            0 => MemoryMarshal.Cast<byte, float>(t.Payload.AsSpan()).ToArray(),
            1 => Array.ConvertAll(MemoryMarshal.Cast<byte, Half>(t.Payload.AsSpan()).ToArray(), x => (float)x),
            2 => Array.ConvertAll(MemoryMarshal.Cast<byte, BFloat16>(t.Payload.AsSpan()).ToArray(), x => (float)x),
            100 => GpuTextClassifierWeightFormat.DequantizeInt8Block32(t.Payload),
            _ => throw new InvalidDataException($"Unsupported tensor dtype {t.DType} for '{t.Name}'.")
        };
        if (r.Length != expectedLen) throw new InvalidDataException($"Tensor '{t.Name}' length mismatch: {r.Length} != {expectedLen}.");
        return r;
    }

    static float[] ToF32(BFloat16[] values) { var r = new float[values.Length]; for (int i = 0; i < values.Length; i++) r[i] = (float)values[i]; return r; }
    static float[] ToF32(Half[] values) { var r = new float[values.Length]; for (int i = 0; i < values.Length; i++) r[i] = (float)values[i]; return r; }

    void ValidateShapes(float[] embeddingWeights, float[] fc1Weights, float[] fc1Biases,
        float[] fc2Weights, float[] fc2Biases)
    {
        if (embeddingWeights is null || embeddingWeights.Length != embedding.Length)
            throw new ArgumentException("Embedding weight shape mismatch.", nameof(embeddingWeights));
        if (fc1Weights is null || fc1Weights.Length != fc1Weight.Length)
            throw new ArgumentException("FC1 weight shape mismatch.", nameof(fc1Weights));
        if (fc1Biases is null || fc1Biases.Length != fc1Bias.Length)
            throw new ArgumentException("FC1 bias shape mismatch.", nameof(fc1Biases));
        if (fc2Weights is null || fc2Weights.Length != fc2Weight.Length)
            throw new ArgumentException("FC2 weight shape mismatch.", nameof(fc2Weights));
        if (fc2Biases is null || fc2Biases.Length != fc2Bias.Length)
            throw new ArgumentException("FC2 bias shape mismatch.", nameof(fc2Biases));
    }

    void CopyWeights(float[] embeddingWeights, float[] fc1Weights, float[] fc1Biases,
        float[] fc2Weights, float[] fc2Biases)
    {
        Array.Copy(embeddingWeights, embedding, embedding.Length);
        Array.Copy(fc1Weights, fc1Weight, fc1Weight.Length);
        Array.Copy(fc1Biases, fc1Bias, fc1Bias.Length);
        Array.Copy(fc2Weights, fc2Weight, fc2Weight.Length);
        Array.Copy(fc2Biases, fc2Bias, fc2Bias.Length);
    }

    /// <summary>
    /// Executes export embedding.
    /// </summary>
    /// <returns>The result.</returns>
    public float[] ExportEmbedding() { ThrowIfDisposed(); var emb = runtime.Download(embBuf, embedding.Length); emb.CopyTo(embedding, 0); var a = new float[embedding.Length]; Array.Copy(embedding, a, a.Length); return a; }
    /// <summary>
    /// Executes export fc1 weight.
    /// </summary>
    /// <returns>The result.</returns>
    public float[] ExportFc1Weight() { ThrowIfDisposed(); var a = new float[fc1Weight.Length]; Array.Copy(fc1Weight, a, a.Length); return a; }
    /// <summary>
    /// Executes export fc1 bias.
    /// </summary>
    /// <returns>The result.</returns>
    public float[] ExportFc1Bias() { ThrowIfDisposed(); var a = new float[fc1Bias.Length]; Array.Copy(fc1Bias, a, a.Length); return a; }
    /// <summary>
    /// Executes export fc2 weight.
    /// </summary>
    /// <returns>The result.</returns>
    public float[] ExportFc2Weight() { ThrowIfDisposed(); var a = new float[fc2Weight.Length]; Array.Copy(fc2Weight, a, a.Length); return a; }
    /// <summary>
    /// Executes export fc2 bias.
    /// </summary>
    /// <returns>The result.</returns>
    public float[] ExportFc2Bias() { ThrowIfDisposed(); var a = new float[fc2Bias.Length]; Array.Copy(fc2Bias, a, a.Length); return a; }

    /// <summary>All weights transposed into the CPU <c>Module</c> layout.</summary>
    public (float[] Embedding, float[] Fc1W, float[] Fc1B, float[] Fc2W, float[] Fc2B) ExportCpuLayout()
    {
        ThrowIfDisposed();
        var fc1Cpu = new float[hiddenDim * embeddingDim];
        for (int e = 0; e < embeddingDim; e++)
            for (int h = 0; h < hiddenDim; h++)
                fc1Cpu[h * embeddingDim + e] = fc1Weight[e * hiddenDim + h];
        var fc2Cpu = new float[numClasses * hiddenDim];
        for (int h = 0; h < hiddenDim; h++)
            for (int c = 0; c < numClasses; c++)
                fc2Cpu[c * hiddenDim + h] = fc2Weight[h * numClasses + c];
        return (ExportEmbedding(), fc1Cpu, ExportFc1Bias(), fc2Cpu, ExportFc2Bias());
    }

    /// <summary>Downloads the trained FC weights back into the host mirrors. Called when
    /// <c>Train</c> returns; while training runs the device buffers are authoritative.</summary>
    nint AllocWeight(int count) => precision == GpuTextClassifierPrecision.F32 ? runtime.Allocate(count) : runtime.AllocateUshort(count);
    void UploadWeight(nint buf, float[] values)
    {
        switch (precision)
        {
            case GpuTextClassifierPrecision.F32: runtime.Upload(buf, values.AsSpan()); break;
            case GpuTextClassifierPrecision.BF16: runtime.Upload(buf, Array.ConvertAll(values, x => (BFloat16)x)); break;
            case GpuTextClassifierPrecision.F16: { var h = Array.ConvertAll(values, x => (Half)x); runtime.Upload(buf, MemoryMarshal.Cast<Half, ushort>(h.AsSpan())); break; }
        }
    }
    float[] DownloadWeight(nint buf, int count)
    {
        return precision switch
        {
            GpuTextClassifierPrecision.F32 => runtime.Download(buf, count),
            GpuTextClassifierPrecision.BF16 => Array.ConvertAll(runtime.DownloadUshort(buf, count), x => (float)MemoryMarshal.Cast<ushort, BFloat16>(MemoryMarshal.CreateSpan(ref x, 1))[0]),
            GpuTextClassifierPrecision.F16 => Array.ConvertAll(runtime.DownloadUshort(buf, count), x => (float)BitConverter.UInt16BitsToHalf(x)),
            _ => runtime.Download(buf, count)
        };
    }

    void RefreshHostMirrors()
    {
        DownloadWeight(embBuf, embedding.Length).CopyTo(embedding, 0);
        DownloadWeight(fc1Buf, fc1Weight.Length).CopyTo(fc1Weight, 0);
        runtime.Download(fc1BiasBuf, fc1Bias.Length).CopyTo(fc1Bias, 0);
        DownloadWeight(fc2Buf, fc2Weight.Length).CopyTo(fc2Weight, 0);
        runtime.Download(fc2BiasBuf, fc2Bias.Length).CopyTo(fc2Bias, 0);
    }

    void ForwardCore(int[] tokenIds, int batchSize, int seqLen)
    {
        if (tokenIds is null || tokenIds.Length != batchSize * seqLen)
            throw new ArgumentException("Token array size mismatch.", nameof(tokenIds));

        if (tokenIds is null || tokenIds.Length != batchSize * seqLen)
            throw new ArgumentException("Token array size mismatch.", nameof(tokenIds));
        for (int i = 0; i < tokenIds.Length; i++)
            if (tokenIds[i] < 0 || tokenIds[i] >= vocabSize) throw new ArgumentOutOfRangeException(nameof(tokenIds));

        pooledBuf = runtime.Ensure(pooledBuf, batchSize * embeddingDim);
        hBuf = runtime.Ensure(hBuf, batchSize * hiddenDim);
        logitsBuf = runtime.Ensure(logitsBuf, batchSize * numClasses);

        EnsureTokenBuffer(batchSize * seqLen);
        runtime.Upload(tokenIdBuf, tokenIds.AsSpan());

        if (precision == GpuTextClassifierPrecision.F32)
        {
            SilkLauncher.EmbeddingGatherPool(runtime, tokenIdBuf, embBuf, pooledBuf.Handle, batchSize, seqLen, embeddingDim);
        }
        else
        {
            var k = precision == GpuTextClassifierPrecision.BF16 ? SilkKernels.EmbedSumBf16 : SilkKernels.EmbedSumF16;
            int total = batchSize * embeddingDim;
            runtime.SetBuffer(k, 0, tokenIdBuf);
            runtime.SetBuffer(k, 1, embBuf);
            runtime.SetBuffer(k, 2, pooledBuf.Handle);
            runtime.SetUInt32(k, 3, (uint)batchSize);
            runtime.SetUInt32(k, 4, (uint)seqLen);
            runtime.SetUInt32(k, 5, (uint)embeddingDim);
            runtime.Run(k, [(nuint)SilkKernels.LinearGlobal(total)], [(nuint)SilkKernels.LinearGroupSize]);
        }

        if (quantization == GpuTextClassifierQuantization.Int8Block32)
        {
            SilkLauncher.GemmEpilogueInt8(runtime, SilkKernels.GemmReluInt8,
                pooledBuf.Handle, fc1Int8Buf, fc1ScaleBuf, hBuf.Handle, fc1BiasBuf,
                batchSize, embeddingDim, hiddenDim, fc1NumBlocks);
            SilkLauncher.GemmEpilogueInt8(runtime, SilkKernels.GemmBiasInt8,
                hBuf.Handle, fc2Int8Buf, fc2ScaleBuf, logitsBuf.Handle, fc2BiasBuf,
                batchSize, hiddenDim, numClasses, fc2NumBlocks);
        }
        else
        {
            var reluK = precision switch { GpuTextClassifierPrecision.BF16 => SilkKernels.GemmReluBf16, GpuTextClassifierPrecision.F16 => SilkKernels.GemmReluF16, _ => SilkKernels.GemmRelu };
            var biasK = precision switch { GpuTextClassifierPrecision.BF16 => SilkKernels.GemmBiasBf16, GpuTextClassifierPrecision.F16 => SilkKernels.GemmBiasF16, _ => SilkKernels.GemmBias };
            SilkLauncher.GemmEpilogue(runtime, reluK,
                pooledBuf.Handle, fc1Buf, hBuf.Handle, fc1BiasBuf,
                batchSize, embeddingDim, hiddenDim);
            SilkLauncher.GemmEpilogue(runtime, biasK,
                hBuf.Handle, fc2Buf, logitsBuf.Handle, fc2BiasBuf,
                batchSize, hiddenDim, numClasses);
        }
    }

    /// <summary>
    /// Runs the forward pass.
    /// </summary>
    /// <returns>The result.</returns>
    public float[] Forward(int[] tokenIds, int batchSize, int seqLen,
        out float[] pooledOut, out float[] hiddenOut)
    {
        ThrowIfDisposed();
        ForwardCore(tokenIds, batchSize, seqLen);
        pooledOut = runtime.Download(pooledBuf.Handle, batchSize * embeddingDim);
        pooled = pooledOut;
        hiddenOut = runtime.Download(hBuf.Handle, batchSize * hiddenDim);
        return runtime.Download(logitsBuf.Handle, batchSize * numClasses);
    }

    /// <summary>
    /// Runs the forward pass.
    /// </summary>
    /// <param name="tokenIds">The token ids.</param>
    /// <param name="batchSize">The batch size.</param>
    /// <param name="seqLen">The seq len.</param>
    /// <returns>The result.</returns>
    public float[] Forward(int[] tokenIds, int batchSize, int seqLen)
    {
        ThrowIfDisposed();
        ForwardCore(tokenIds, batchSize, seqLen);
        return runtime.Download(logitsBuf.Handle, batchSize * numClasses);
    }

    /// <summary>
    /// Executes predict.
    /// </summary>
    /// <param name="tokenIds">The token ids.</param>
    /// <param name="seqLen">The seq len.</param>
    /// <returns>The result.</returns>
    public int[] Predict(int[] tokenIds, int seqLen)
    {
        ThrowIfDisposed();
        if (tokenIds is null || tokenIds.Length % seqLen != 0)
            throw new ArgumentException("Token array size mismatch.", nameof(tokenIds));
        int batch = tokenIds.Length / seqLen;
        var logits = Forward(tokenIds, batch, seqLen);
        int numClasses = logits.Length / batch;
        var result = new int[batch];
        for (int b = 0; b < batch; b++)
        {
            int best = 0; float bestVal = logits[b * numClasses];
            for (int c = 1; c < numClasses; c++)
                if (logits[b * numClasses + c] > bestVal) { bestVal = logits[b * numClasses + c]; best = c; }
            result[b] = best;
        }
        return result;
    }

    /// <summary>
    /// Trains in place against the device forward and the device backward (#900), with the fused
    /// <c>adam_update</c> step for FC1/FC2 and the host Adam step for the host-resident embedding.
    /// Each call starts a fresh optimizer (moments zeroed, step counter reset), mirroring the conv
    /// classifier's per-call <c>AdamState</c> construction.
    /// </summary>
    public IReadOnlyList<SilkTrainEpoch> Train(int[] tokens, int[] labels, int batchSize, int seqLen, int epochs, float learningRate, int seed)
    {
        ThrowIfDisposed();
        if (tokens is null || labels is null) throw new ArgumentNullException();
        if (tokens.Length % seqLen != 0) throw new ArgumentException("Token shape mismatch.");
        int sampleCount = tokens.Length / seqLen;
        if (labels.Length != sampleCount) throw new ArgumentException("Label count mismatch.");
        if (batchSize <= 0) throw new ArgumentOutOfRangeException(nameof(batchSize));
        if (epochs <= 0) throw new ArgumentOutOfRangeException(nameof(epochs));

        adamStep = 0;
        ZeroMomentBuffers();

        var results = new List<SilkTrainEpoch>(epochs);
        int batchesPerEpoch = (sampleCount + batchSize - 1) / batchSize;
        var shuffle = new Random(seed);

        for (int epoch = 0; epoch < epochs; epoch++)
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            int[] indices = Enumerable.Range(0, sampleCount).ToArray();
            for (int i = indices.Length - 1; i > 0; i--)
            {
                int j = shuffle.Next(i + 1);
                (indices[i], indices[j]) = (indices[j], indices[i]);
            }

            float lossSum = 0f;
            int lossBatches = 0;
            for (int b = 0; b < batchesPerEpoch; b++)
            {
                int start = b * batchSize;
                int n = Math.Min(start + batchSize, sampleCount) - start;
                if (n <= 0) continue;

                if (batchTokens is null || batchTokens.Length != n * seqLen) batchTokens = new int[n * seqLen];
                if (batchLabels is null || batchLabels.Length != n) batchLabels = new int[n];
                for (int i = 0; i < n; i++)
                {
                    int src = indices[start + i];
                    Array.Copy(tokens, src * seqLen, batchTokens, i * seqLen, seqLen);
                    batchLabels[i] = labels[src];
                }

                ForwardCore(batchTokens, n, seqLen);
                var logits = runtime.Download(logitsBuf.Handle, n * numClasses);
                Backward(logits, batchTokens, batchLabels, n, seqLen);
                AdamUpdateAll(learningRate);
                if (quantization == GpuTextClassifierQuantization.Int8Block32)
                {
                    RefreshHostMirrors();
                    UploadInt8Weights();
                }

                lossSum += SilkLoss.CrossEntropy(logits, batchLabels, n, numClasses);
                lossBatches++;
            }

            sw.Stop();
            results.Add(new SilkTrainEpoch(epoch, lossBatches > 0 ? lossSum / lossBatches : 0f, sw.Elapsed));
        }

        RefreshHostMirrors();
        return results;
    }

    /// <summary>
    /// One backward pass over the device activations the last forward left resident: uploads the
    /// batch-averaged dZ, runs the device GEMM/ReLU/bias-reduction chain, and scatters the mean-pool
    /// gradient into <see cref="gradEmb"/> on the host. No optimizer step — gradients stay in the
    /// device gradient buffers and <see cref="gradEmb"/> until <see cref="AdamUpdateAll"/>.
    /// </summary>
    internal void Backward(float[] logits, int[] tokens, int[] labels, int batch, int seqLen)
    {
        ThrowIfDisposed();
        if (logits is null || logits.Length != batch * numClasses)
            throw new ArgumentException("Logit count mismatch.", nameof(logits));
        if (tokens is null || tokens.Length != batch * seqLen)
            throw new ArgumentException("Token array size mismatch.", nameof(tokens));
        if (labels is null || labels.Length != batch)
            throw new ArgumentException("Label count mismatch.", nameof(labels));

        int hidLen = batch * hiddenDim;

        dzBuf = runtime.Ensure(dzBuf, batch * numClasses);
        dHBuf = runtime.Ensure(dHBuf, hidLen);
        dPooledBuf = runtime.Ensure(dPooledBuf, batch * embeddingDim);
        dW1Buf = runtime.Ensure(dW1Buf, fc1Weight.Length);
        db1Buf = runtime.Ensure(db1Buf, fc1Bias.Length);
        dW2Buf = runtime.Ensure(dW2Buf, fc2Weight.Length);
        db2Buf = runtime.Ensure(db2Buf, fc2Bias.Length);

        var dz = new float[batch * numClasses];
        SilkLoss.InputGradient(logits, labels, batch, numClasses, 1f / batch, dz);
        runtime.Upload(dzBuf.Handle, dz);

        SilkLauncher.ColSum(runtime, dzBuf.Handle, db2Buf.Handle, batch, numClasses, 1f);
        SilkLauncher.GemmTn(runtime, hBuf.Handle, dzBuf.Handle, dW2Buf.Handle,
            aRows: hiddenDim, aCols: batch, bCols: numClasses);
        void GemmNtDispatch(nint a, nint bW, nint bScale, int numBlocks, nint c, int aRows, int aCols, int bCols)
        {
            if (quantization == GpuTextClassifierQuantization.Int8Block32)
                SilkLauncher.GemmNtInt8(runtime, a, bW, bScale, c, aRows, aCols, bCols, numBlocks);
            else if (precision == GpuTextClassifierPrecision.BF16) SilkLauncher.GemmNtBf16(runtime, a, bW, c, aRows, aCols, bCols);
            else if (precision == GpuTextClassifierPrecision.F16)
            {
                // F16 variant: same layout as NT but kernel name differs
                runtime.SetBuffer(SilkKernels.GemmNtF16, 0, a); runtime.SetBuffer(SilkKernels.GemmNtF16, 1, bW); runtime.SetBuffer(SilkKernels.GemmNtF16, 2, c);
                runtime.SetUInt32(SilkKernels.GemmNtF16, 3, (uint)aRows); runtime.SetUInt32(SilkKernels.GemmNtF16, 4, (uint)aCols); runtime.SetUInt32(SilkKernels.GemmNtF16, 5, (uint)bCols);
                runtime.Run(SilkKernels.GemmNtF16, [(nuint)aRows, (nuint)((bCols + 3) / 4)], [(nuint)1, (nuint)1]);
            }
            else SilkLauncher.GemmNt(runtime, a, bW, c, aRows, aCols, bCols);
        }
        GemmNtDispatch(dzBuf.Handle, quantization == GpuTextClassifierQuantization.Int8Block32 ? fc2Int8Buf : fc2Buf, fc2ScaleBuf, fc2NumBlocks, dHBuf.Handle, batch, numClasses, hiddenDim);
        SilkLauncher.ReluBackward(runtime, dHBuf.Handle, hBuf.Handle, dHBuf.Handle, hidLen);
        SilkLauncher.ColSum(runtime, dHBuf.Handle, db1Buf.Handle, batch, hiddenDim, 1f);
        SilkLauncher.GemmTn(runtime, pooledBuf.Handle, dHBuf.Handle, dW1Buf.Handle,
            aRows: embeddingDim, aCols: batch, bCols: hiddenDim);
        GemmNtDispatch(dHBuf.Handle, quantization == GpuTextClassifierQuantization.Int8Block32 ? fc1Int8Buf : fc1Buf, fc1ScaleBuf, fc1NumBlocks, dPooledBuf.Handle, batch, hiddenDim, embeddingDim);

        EnsureTokenBuffer(batch * seqLen);
        runtime.Upload(tokenIdBuf, tokens.AsSpan());

        float poolScale = 1f / Math.Max(1, seqLen);
        SilkLauncher.Fill(runtime, dEmbBuf, 0f, embedding.Length);
        SilkLauncher.EmbeddingBackwardPool(runtime, tokenIdBuf, dPooledBuf.Handle, dEmbBuf,
            batch, seqLen, embeddingDim, poolScale);

        gradEmb = SilkLoss.Obtain(ref gradEmb, embedding.Length);
        var dEmb = runtime.Download(dEmbBuf, embedding.Length);
        dEmb.CopyTo(gradEmb, 0);
    }

    /// <summary>Applies one Adam step: the fused device kernel to FC1/FC2 (weights and biases) and
    /// <see cref="SilkLoss.AdamStep"/> to the host-resident embedding. One step counter is shared;
    /// every parameter takes the same bias correction.</summary>
    internal void AdamUpdateAll(float learningRate)
    {
        adamStep++;
        float bc1 = 1f - MathF.Pow(0.9f, adamStep);
        float bc2 = 1f - MathF.Pow(0.999f, adamStep);

        void AdamW(nint w, nint g, nint m, nint v, int n)
        {
            if (precision == GpuTextClassifierPrecision.BF16)
                SilkLauncher.AdamUpdateBf16(runtime, w, g, m, v, learningRate, bc1, bc2, 1e-8f, 0f, n);
            else if (precision == GpuTextClassifierPrecision.F16)
            {
                runtime.SetBuffer(SilkKernels.AdamUpdateF16, 0, w); runtime.SetBuffer(SilkKernels.AdamUpdateF16, 1, g); runtime.SetBuffer(SilkKernels.AdamUpdateF16, 2, m); runtime.SetBuffer(SilkKernels.AdamUpdateF16, 3, v);
                runtime.SetFloat32(SilkKernels.AdamUpdateF16, 4, learningRate); runtime.SetFloat32(SilkKernels.AdamUpdateF16, 5, bc1); runtime.SetFloat32(SilkKernels.AdamUpdateF16, 6, bc2); runtime.SetFloat32(SilkKernels.AdamUpdateF16, 7, 1e-8f); runtime.SetFloat32(SilkKernels.AdamUpdateF16, 8, 0f); runtime.SetUInt32(SilkKernels.AdamUpdateF16, 9, (uint)n);
                runtime.Run(SilkKernels.AdamUpdateF16, [(nuint)SilkKernels.LinearGlobal(n)], [(nuint)SilkKernels.LinearGroupSize]);
            }
            else
                SilkLauncher.AdamUpdate(runtime, w, g, m, v, learningRate, bc1, bc2, 1e-8f, 0f, n);
        }
        AdamW(fc1Buf, dW1Buf.Handle, fc1Wm, fc1Wv, fc1Weight.Length);
        SilkLauncher.AdamUpdate(runtime, fc1BiasBuf, db1Buf.Handle, fc1Bm, fc1Bv, learningRate, bc1, bc2, 1e-8f, 0f, fc1Bias.Length);
        AdamW(fc2Buf, dW2Buf.Handle, fc2Wm, fc2Wv, fc2Weight.Length);
        SilkLauncher.AdamUpdate(runtime, fc2BiasBuf, db2Buf.Handle, fc2Bm, fc2Bv, learningRate, bc1, bc2, 1e-8f, 0f, fc2Bias.Length);

        AdamW(embBuf, dEmbBuf, embWm, embWv, embedding.Length);
    }

    internal (float[] Fc1W, float[] Fc1B, float[] Fc2W, float[] Fc2B) DownloadGradients()
    {
        ThrowIfDisposed();
        return (
            runtime.Download(dW1Buf.Handle, fc1Weight.Length),
            runtime.Download(db1Buf.Handle, fc1Bias.Length),
            runtime.Download(dW2Buf.Handle, fc2Weight.Length),
            runtime.Download(db2Buf.Handle, fc2Bias.Length));
    }

    void ZeroMomentBuffers()
    {
        SilkLauncher.Fill(runtime, embWm, 0f, embedding.Length);
        SilkLauncher.Fill(runtime, embWv, 0f, embedding.Length);
        SilkLauncher.Fill(runtime, fc1Wm, 0f, fc1Weight.Length);
        SilkLauncher.Fill(runtime, fc1Wv, 0f, fc1Weight.Length);
        SilkLauncher.Fill(runtime, fc1Bm, 0f, fc1Bias.Length);
        SilkLauncher.Fill(runtime, fc1Bv, 0f, fc1Bias.Length);
        SilkLauncher.Fill(runtime, fc2Wm, 0f, fc2Weight.Length);
        SilkLauncher.Fill(runtime, fc2Wv, 0f, fc2Weight.Length);
        SilkLauncher.Fill(runtime, fc2Bm, 0f, fc2Bias.Length);
        SilkLauncher.Fill(runtime, fc2Bv, 0f, fc2Bias.Length);
    }

    void UploadWeights()
    {
        UploadWeight(embBuf, embedding);
        UploadWeight(fc1Buf, fc1Weight);
        runtime.Upload(fc1BiasBuf, fc1Bias.AsSpan());
        UploadWeight(fc2Buf, fc2Weight);
        runtime.Upload(fc2BiasBuf, fc2Bias.AsSpan());
        if (quantization == GpuTextClassifierQuantization.Int8Block32)
            UploadInt8Weights();
    }

    void UploadInt8Weights()
    {
        var (fc1Q, fc1S) = SilkInt8Quantizer.Quantize(fc1Weight, embeddingDim, hiddenDim);
        runtime.Upload(fc1Int8Buf, fc1Q.AsSpan());
        runtime.Upload(fc1ScaleBuf, fc1S.AsSpan());
        var (fc2Q, fc2S) = SilkInt8Quantizer.Quantize(fc2Weight, hiddenDim, numClasses);
        runtime.Upload(fc2Int8Buf, fc2Q.AsSpan());
        runtime.Upload(fc2ScaleBuf, fc2S.AsSpan());
    }

    void EnsureTokenBuffer(int count)
    {
        if (tokenIdBuf != 0 && tokenIdCap >= count) return;
        if (tokenIdBuf != 0) runtime.Release(tokenIdBuf);
        tokenIdBuf = runtime.AllocateBytes((ulong)count * sizeof(int));
        tokenIdCap = count;
    }

    /// <summary>
    /// Releases resources used by this instance.
    /// </summary>
    public void Dispose()
    {
        if (disposed) return;
        runtime.Release(fc1Buf);
        runtime.Release(fc1BiasBuf);
        runtime.Release(fc2Buf);
        runtime.Release(fc2BiasBuf);
        if (fc1Int8Buf != 0) runtime.Release(fc1Int8Buf);
        if (fc1ScaleBuf != 0) runtime.Release(fc1ScaleBuf);
        if (fc2Int8Buf != 0) runtime.Release(fc2Int8Buf);
        if (fc2ScaleBuf != 0) runtime.Release(fc2ScaleBuf);
        runtime.Release(fc1Wm);
        runtime.Release(fc1Wv);
        runtime.Release(fc1Bm);
        runtime.Release(fc1Bv);
        runtime.Release(fc2Wm);
        runtime.Release(fc2Wv);
        runtime.Release(fc2Bm);
        runtime.Release(fc2Bv);
        runtime.Release(embBuf);
        runtime.Release(embWm);
        runtime.Release(embWv);
        runtime.Release(dEmbBuf);
        if (tokenIdBuf != 0) runtime.Release(tokenIdBuf);
        runtime.Release(pooledBuf.Handle);
        runtime.Release(hBuf.Handle);
        runtime.Release(logitsBuf.Handle);
        runtime.Release(dzBuf.Handle);
        runtime.Release(dHBuf.Handle);
        runtime.Release(dPooledBuf.Handle);
        runtime.Release(dW1Buf.Handle);
        runtime.Release(db1Buf.Handle);
        runtime.Release(dW2Buf.Handle);
        runtime.Release(db2Buf.Handle);
        runtime.Dispose();
        disposed = true;
    }
}
