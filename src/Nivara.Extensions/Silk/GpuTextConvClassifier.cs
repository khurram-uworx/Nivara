using System.Numerics;
using System.Runtime.InteropServices;

namespace Nivara.Silk;

/// <summary>
/// TextCNN classifier (embedding → conv branches → FC1 → ReLU → FC2) on Silk/OpenCL. The whole
/// forward executes on the device: the three conv branches run through the existing NCHW
/// <c>Conv2d</c> kernel with H=1 into disjoint sub-buffers of one flat workspace, and the branch
/// outputs stay branch-major so FC1 accumulates as three GEMMs without a concat copy. Backward is
/// device-side too (#900): the batch-averaged dZ is computed on the host from the downloaded
/// logits and uploaded, then the transposed-operand GEMMs, the ReLU masks, the conv backward
/// kernels and the fused <c>adam_update</c> step all run against device buffers — every parameter
/// except the embedding is device-authoritative during training, and the host mirrors refresh
/// when <c>Train</c> returns. The embedding is device-resident: gather into the channel-major
/// input runs on the device, the backward scatter is a deterministic on-device reduction,
/// and the table takes the fused <c>adam_update</c> step.
///
/// Precision: f32 only (decision, issue #1274). No bf16/fp16 partials: text classifiers are
/// trained and serialized as f32, Silk training is f32-only this release, and the CPU reference
/// (ConvTextClassifierModel&lt;float&gt;) is f32. Narrow storage would require new device kernels and
/// weight loaders for no benefit at classifier scale and would break the f32 parity gate. The
/// f32 CPU&lt;-&gt;Silk parity tests are the assurance.
/// </summary>
public sealed class GpuTextConvClassifier : IDisposable
{
    readonly SilkRuntime runtime;
    readonly int vocabSize;
    readonly int embeddingDim;
    readonly int hiddenDim;
    readonly int seqLen;
    readonly int numClasses;
    readonly GpuTextClassifierPrecision precision;
    readonly GpuTextClassifierQuantization quantization;

    const int BranchChannels = 64;
    const int BranchCount = 3;
    int convHidden => BranchChannels * seqLen * BranchCount;
    int branchFIn => BranchChannels * seqLen;

    // The embedding is host-only (see the class remark); every other weight lives on the device
    // during training and the host arrays are the export surface, refreshed after Train.
    readonly float[] embedding;

    nint embBuf, embWm, embWv, dEmbBuf;
    nint tokenIdBuf;
    int tokenIdCap;
    readonly int[] kernelSizes = [3, 5, 7];
    readonly float[] conv1W, conv1B;
    readonly float[] conv2W, conv2B;
    readonly float[] conv3W, conv3B;
    readonly float[] fc1W, fc1B;
    readonly float[] fc2W, fc2B;

    nint conv1Buf, conv1BiasBuf, conv2Buf, conv2BiasBuf, conv3Buf, conv3BiasBuf;
    nint fc1Buf, fc1BiasBuf, fc2Buf, fc2BiasBuf;
    nint conv1Int8Buf, conv1ScaleBuf, conv2Int8Buf, conv2ScaleBuf, conv3Int8Buf, conv3ScaleBuf;
    nint fc1Int8Buf, fc1ScaleBuf, fc2Int8Buf, fc2ScaleBuf;
    int conv1Blocks, conv2Blocks, conv3Blocks, fc1NumBlocks, fc2NumBlocks;

    // FC1 weight row blocks for the three branches, read-only sub-buffers of fc1Buf.
    nint[] fc1BranchBufs = [];
    nint[] fc1BranchInt8Bufs = [];
    nint[] fc1BranchScaleBufs = [];

    // Gradient buffers, one per device parameter tensor — the packed layout the host backward
    // used (#903) is gone; each tensor's gradient feeds its own fused Adam step.
    nint dConv1WBuf, dConv1BBuf, dConv2WBuf, dConv2BBuf, dConv3WBuf, dConv3BBuf;
    nint dFc1Buf, dFc1BBuf, dFc2Buf, dFc2BBuf;

    // Device Adam moments, one first/second pair per device parameter tensor. Allocate returns
    // uninitialized memory, so they are zero-filled at construction and whenever a Train run
    // starts a fresh optimizer.
    nint[] momentBufs = [];

    SilkRuntime.SilkBuffer inputBuf = SilkRuntime.SilkBuffer.Empty;
    SilkRuntime.SilkBuffer convOutBuf = SilkRuntime.SilkBuffer.Empty;
    SilkRuntime.SilkBuffer hBuf = SilkRuntime.SilkBuffer.Empty;
    SilkRuntime.SilkBuffer logitsBuf = SilkRuntime.SilkBuffer.Empty;
    SilkRuntime.SilkBuffer dzBuf = SilkRuntime.SilkBuffer.Empty;
    SilkRuntime.SilkBuffer dHBuf = SilkRuntime.SilkBuffer.Empty;
    SilkRuntime.SilkBuffer dABuf = SilkRuntime.SilkBuffer.Empty;
    SilkRuntime.SilkBuffer dXBuf = SilkRuntime.SilkBuffer.Empty;

    // Host scratch: the pooling/gather input, the embedding scatter and the embedding's Adam step.
    float[] hostInput = [];
    internal float[] gradEmb = [];
    int[] batchTokens = [];
    int[] batchLabels = [];

    List<nint> activeSubviews = [];

    int adamStep;
    bool disposed;

    /// <summary>Gets device name.</summary>
    public string DeviceName => runtime.DeviceName;

    /// <inheritdoc cref="SilkRuntime.DeviceDescription"/>
    public string DeviceDescription => runtime.DeviceDescription;

    int KernelSize(int branch) => kernelSizes[branch];
    int ConvWeightLen(int k) => BranchChannels * embeddingDim * k;

    /// <summary>
    /// Initializes a new instance of the <see cref="GpuTextConvClassifier"/> class.
    /// </summary>
    /// <param name="vocabSize">The vocab size.</param>
    /// <param name="embeddingDim">The embedding dim.</param>
    /// <param name="hiddenDim">The hidden dim.</param>
    /// <param name="seqLen">The seq len.</param>
    /// <param name="seed">The seed.</param>
    /// <param name="numClasses">The num classes.</param>
    public GpuTextConvClassifier(int vocabSize, int embeddingDim, int hiddenDim, int seqLen, int seed = 42, int numClasses = 2)
        : this(vocabSize, embeddingDim, hiddenDim, seqLen, seed, numClasses, GpuTextClassifierPrecision.F32, GpuTextClassifierQuantization.None) { }

    /// <summary>Initializes a new instance with selected precision/quantization.</summary>
    public GpuTextConvClassifier(int vocabSize, int embeddingDim, int hiddenDim, int seqLen, int seed, int numClasses, GpuTextClassifierPrecision precision, GpuTextClassifierQuantization quantization = GpuTextClassifierQuantization.None)
    {
        if (numClasses < 2) throw new ArgumentOutOfRangeException(nameof(numClasses));
        this.vocabSize = vocabSize;
        this.embeddingDim = embeddingDim;
        this.hiddenDim = hiddenDim;
        this.seqLen = seqLen;
        this.numClasses = numClasses;
        this.precision = precision;
        this.quantization = quantization;
        if (quantization == GpuTextClassifierQuantization.Int8Block32 && precision != GpuTextClassifierPrecision.F32)
            throw new NotSupportedException("Int8Block32 weight-only runtime currently supports F32 activations/compute only (set precision=f32).");

        runtime = new SilkRuntime();
        var rng = new Random(seed);

        embedding = new float[vocabSize * embeddingDim];
        conv1W = new float[ConvWeightLen(3)]; conv1B = new float[BranchChannels];
        conv2W = new float[ConvWeightLen(5)]; conv2B = new float[BranchChannels];
        conv3W = new float[ConvWeightLen(7)]; conv3B = new float[BranchChannels];
        fc1W = new float[embeddingDim == 0 ? 0 : convHidden * hiddenDim];
        fc1B = new float[hiddenDim];
        fc2W = new float[hiddenDim * numClasses];
        fc2B = new float[numClasses];

        for (int i = 0; i < embedding.Length; i++) embedding[i] = (float)(rng.NextDouble() * 0.1 - 0.05);
        for (int i = 0; i < conv1W.Length; i++) conv1W[i] = (float)(rng.NextDouble() * 0.1 - 0.05);
        for (int i = 0; i < conv2W.Length; i++) conv2W[i] = (float)(rng.NextDouble() * 0.1 - 0.05);
        for (int i = 0; i < conv3W.Length; i++) conv3W[i] = (float)(rng.NextDouble() * 0.1 - 0.05);
        for (int i = 0; i < fc1W.Length; i++) fc1W[i] = (float)(rng.NextDouble() * 0.1 - 0.05);
        for (int i = 0; i < fc2W.Length; i++) fc2W[i] = (float)(rng.NextDouble() * 0.1 - 0.05);

        conv1Buf = AllocWeight(conv1W.Length);
        conv1BiasBuf = runtime.Allocate(conv1B.Length);
        conv2Buf = AllocWeight(conv2W.Length);
        conv2BiasBuf = runtime.Allocate(conv2B.Length);
        conv3Buf = AllocWeight(conv3W.Length);
        conv3BiasBuf = runtime.Allocate(conv3B.Length);
        fc1Buf = AllocWeight(fc1W.Length);
        fc1BiasBuf = runtime.Allocate(fc1B.Length);
        fc2Buf = AllocWeight(fc2W.Length);
        fc2BiasBuf = runtime.Allocate(fc2B.Length);
        if (quantization == GpuTextClassifierQuantization.Int8Block32)
        {
            conv1Blocks = (conv1W.Length + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
            conv2Blocks = (conv2W.Length + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
            conv3Blocks = (conv3W.Length + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
            conv1Int8Buf = runtime.AllocateBytes((ulong)conv1W.Length); conv1ScaleBuf = runtime.Allocate(conv1Blocks);
            conv2Int8Buf = runtime.AllocateBytes((ulong)conv2W.Length); conv2ScaleBuf = runtime.Allocate(conv2Blocks);
            conv3Int8Buf = runtime.AllocateBytes((ulong)conv3W.Length); conv3ScaleBuf = runtime.Allocate(conv3Blocks);
            fc1NumBlocks = (branchFIn + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
            fc2NumBlocks = (hiddenDim + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
            fc1Int8Buf = runtime.AllocateBytes((ulong)fc1W.Length);
            fc1ScaleBuf = runtime.Allocate(fc1NumBlocks * hiddenDim * BranchCount); // per-branch scales packed sequentially
            fc2Int8Buf = runtime.AllocateBytes((ulong)fc2W.Length);
            fc2ScaleBuf = runtime.Allocate(fc2NumBlocks * numClasses);
        }
        dConv1WBuf = runtime.Allocate(conv1W.Length);
        dConv1BBuf = runtime.Allocate(conv1B.Length);
        dConv2WBuf = runtime.Allocate(conv2W.Length);
        dConv2BBuf = runtime.Allocate(conv2B.Length);
        dConv3WBuf = runtime.Allocate(conv3W.Length);
        dConv3BBuf = runtime.Allocate(conv3B.Length);
        dFc1Buf = runtime.Allocate(fc1W.Length);
        dFc1BBuf = runtime.Allocate(fc1B.Length);
        dFc2Buf = runtime.Allocate(fc2W.Length);
        dFc2BBuf = runtime.Allocate(fc2B.Length);

        embBuf = AllocWeight(embedding.Length);
        embWm = runtime.Allocate(embedding.Length);
        embWv = runtime.Allocate(embedding.Length);
        dEmbBuf = runtime.Allocate(embedding.Length);

        momentBufs = new nint[20];
        for (int i = 0; i < momentBufs.Length; i++)
        {
            int len = i switch
            {
                0 or 1 => conv1W.Length,
                2 or 3 => conv1B.Length,
                4 or 5 => conv2W.Length,
                6 or 7 => conv2B.Length,
                8 or 9 => conv3W.Length,
                10 or 11 => conv3B.Length,
                12 or 13 => fc1W.Length,
                14 or 15 => fc1B.Length,
                16 or 17 => fc2W.Length,
                _ => fc2B.Length,
            };
            momentBufs[i] = runtime.Allocate(len);
        }
        ZeroMomentBuffers();

        fc1BranchBufs = new nint[BranchCount];
        for (int br = 0; br < BranchCount; br++)
            fc1BranchBufs[br] = CreateWeightSubview(fc1Buf, br * branchFIn * hiddenDim, branchFIn * hiddenDim);
        fc1BranchInt8Bufs = new nint[BranchCount];
        fc1BranchScaleBufs = new nint[BranchCount];
        if (quantization == GpuTextClassifierQuantization.Int8Block32)
        {
            for (int br = 0; br < BranchCount; br++)
            {
                fc1BranchInt8Bufs[br] = runtime.AllocateBytes((ulong)(branchFIn * hiddenDim));
                fc1BranchScaleBufs[br] = runtime.Allocate(fc1NumBlocks * hiddenDim);
            }
        }

        UploadWeights();
    }

    /// <summary>Gets selected precision.</summary>
    public GpuTextClassifierPrecision Precision => precision;
    /// <summary>Gets selected quantization.</summary>
    public GpuTextClassifierQuantization Quantization => quantization;
    void ThrowIfDisposed()
    {
        if (disposed) throw new ObjectDisposedException(nameof(GpuTextConvClassifier));
    }
    static float[] ToF32(BFloat16[] v) { var r = new float[v.Length]; for (int i = 0; i < v.Length; i++) r[i] = (float)v[i]; return r; }
    static float[] ToF32(Half[] v) { var r = new float[v.Length]; for (int i = 0; i < v.Length; i++) r[i] = (float)v[i]; return r; }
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
    nint CreateWeightSubview(nint parent, int elementOffset, int elementCount)
        => precision == GpuTextClassifierPrecision.F32 ? runtime.CreateSubview(parent, elementOffset, elementCount) : runtime.CreateSubviewUshort(parent, elementOffset, elementCount);

    static GpuTextClassifierWeightFormat.Tensor Pack(string name, GpuTextClassifierPrecision precision, float[] values, int[] shape) => precision switch
    {
        GpuTextClassifierPrecision.F32 => new(name, 0, shape, MemoryMarshal.AsBytes(values.AsSpan()).ToArray()),
        GpuTextClassifierPrecision.F16 => new(name, 1, shape, MemoryMarshal.AsBytes(Array.ConvertAll(values, x => (Half)x).AsSpan()).ToArray()),
        GpuTextClassifierPrecision.BF16 => new(name, 2, shape, MemoryMarshal.AsBytes(Array.ConvertAll(values, x => (BFloat16)x).AsSpan()).ToArray()),
        _ => throw new ArgumentOutOfRangeException(nameof(precision))
    };
    static float[] Unpack(GpuTextClassifierWeightFormat.Tensor t, int expectedLen) { float[] r = t.DType switch { 0 => MemoryMarshal.Cast<byte, float>(t.Payload.AsSpan()).ToArray(), 1 => Array.ConvertAll(MemoryMarshal.Cast<byte, Half>(t.Payload.AsSpan()).ToArray(), x => (float)x), 2 => Array.ConvertAll(MemoryMarshal.Cast<byte, BFloat16>(t.Payload.AsSpan()).ToArray(), x => (float)x), _ => throw new InvalidDataException($"Unsupported tensor dtype {t.DType} for '{t.Name}'.") }; if (r.Length != expectedLen) throw new InvalidDataException($"Tensor '{t.Name}' length mismatch: {r.Length} != {expectedLen}."); return r; }

    void ZeroMomentBuffers()
    {
        SilkLauncher.Fill(runtime, embWm, 0f, embedding.Length);
        SilkLauncher.Fill(runtime, embWv, 0f, embedding.Length);
        for (int i = 0; i < momentBufs.Length; i++)
        {
            int len = i switch
            {
                0 or 1 => conv1W.Length,
                2 or 3 => conv1B.Length,
                4 or 5 => conv2W.Length,
                6 or 7 => conv2B.Length,
                8 or 9 => conv3W.Length,
                10 or 11 => conv3B.Length,
                12 or 13 => fc1W.Length,
                14 or 15 => fc1B.Length,
                16 or 17 => fc2W.Length,
                _ => fc2B.Length,
            };
            SilkLauncher.Fill(runtime, momentBufs[i], 0f, len);
        }
    }

    void UploadWeights()
    {
        UploadWeight(embBuf, embedding);
        UploadWeight(conv1Buf, conv1W);
        runtime.Upload(conv1BiasBuf, conv1B.AsSpan());
        UploadWeight(conv2Buf, conv2W);
        runtime.Upload(conv2BiasBuf, conv2B.AsSpan());
        UploadWeight(conv3Buf, conv3W);
        runtime.Upload(conv3BiasBuf, conv3B.AsSpan());
        UploadWeight(fc1Buf, fc1W);
        runtime.Upload(fc1BiasBuf, fc1B.AsSpan());
        UploadWeight(fc2Buf, fc2W);
        runtime.Upload(fc2BiasBuf, fc2B.AsSpan());
        if (quantization == GpuTextClassifierQuantization.Int8Block32)
            UploadInt8Weights();
    }

    void UploadInt8Weights()
    {
        // Conv weights: flat block32 layout (wIdx >> 5) matching conv2d_int8 kernel.
        UploadFlatInt8(conv1W, conv1Int8Buf, conv1ScaleBuf);
        UploadFlatInt8(conv2W, conv2Int8Buf, conv2ScaleBuf);
        UploadFlatInt8(conv3W, conv3Int8Buf, conv3ScaleBuf);
        // FC2: GEMM layout [inDim=hiddenDim, outDim=numClasses].
        var (fc2Q, fc2S) = SilkInt8Quantizer.Quantize(fc2W, hiddenDim, numClasses);
        runtime.Upload(fc2Int8Buf, fc2Q.AsSpan());
        runtime.Upload(fc2ScaleBuf, fc2S.AsSpan());
        // FC1: three branch sub-matrices, each [inDim=branchFIn, outDim=hiddenDim].
        for (int br = 0; br < BranchCount; br++)
        {
            var branch = new float[branchFIn * hiddenDim];
            Array.Copy(fc1W, br * branch.Length, branch, 0, branch.Length);
            var (q, s) = SilkInt8Quantizer.Quantize(branch, branchFIn, hiddenDim);
            runtime.Upload(fc1BranchInt8Bufs[br], q.AsSpan());
            runtime.Upload(fc1BranchScaleBufs[br], s.AsSpan());
        }
    }

    void UploadFlatInt8(float[] weights, nint int8Buf, nint scaleBuf)
    {
        var (q, s) = GpuTextClassifierWeightFormat.QuantizeInt8Block32Flat(weights);
        runtime.Upload(int8Buf, q.AsSpan());
        runtime.Upload(scaleBuf, s.AsSpan());
    }

    /// <summary>Downloads the trained weights back into the host mirrors. Called when
    /// <c>Train</c> returns; while training runs the device buffers are authoritative.</summary>
    void RefreshHostMirrors()
    {
        runtime.Download(embBuf, embedding.Length).CopyTo(embedding, 0);
        runtime.Download(conv1Buf, conv1W.Length).CopyTo(conv1W, 0);
        runtime.Download(conv1BiasBuf, conv1B.Length).CopyTo(conv1B, 0);
        runtime.Download(conv2Buf, conv2W.Length).CopyTo(conv2W, 0);
        runtime.Download(conv2BiasBuf, conv2B.Length).CopyTo(conv2B, 0);
        runtime.Download(conv3Buf, conv3W.Length).CopyTo(conv3W, 0);
        runtime.Download(conv3BiasBuf, conv3B.Length).CopyTo(conv3B, 0);
        runtime.Download(fc1Buf, fc1W.Length).CopyTo(fc1W, 0);
        runtime.Download(fc1BiasBuf, fc1B.Length).CopyTo(fc1B, 0);
        runtime.Download(fc2Buf, fc2W.Length).CopyTo(fc2W, 0);
        runtime.Download(fc2BiasBuf, fc2B.Length).CopyTo(fc2B, 0);
    }

    /// <summary>Sets all weights; FC and conv arrays use the GPU layout (same as Export*).</summary>
    public void SetWeights(
        float[] embeddingWeights,
        float[] conv1Weights, float[] conv1Biases,
        float[] conv2Weights, float[] conv2Biases,
        float[] conv3Weights, float[] conv3Biases,
        float[] fc1Weights, float[] fc1Biases,
        float[] fc2Weights, float[] fc2Biases)
    {
        ThrowIfDisposed();
        ValidateAndCopy(embeddingWeights, conv1Weights, conv1Biases, conv2Weights, conv2Biases,
            conv3Weights, conv3Biases, fc1Weights, fc1Biases, fc2Weights, fc2Biases);
        UploadWeights();
    }

    /// <summary>
    /// Sets all weights from the CPU <c>Module</c> layout (FC weights row-major
    /// <c>[outFeatures, inFeatures]</c>) so callers need not hand-roll the transpose.
    /// </summary>
    public void SetWeightsCpuLayout(
        int vocabSize, int embeddingDim, int maxSeqLen,
        float[] embeddingWeights,
        float[] conv1Weights, float[] conv1Biases,
        float[] conv2Weights, float[] conv2Biases,
        float[] conv3Weights, float[] conv3Biases,
        float[] fc1WeightsCpu, float[] fc1Biases,
        float[] fc2WeightsCpu, float[] fc2Biases)
    {
        ThrowIfDisposed();
        if (vocabSize != this.vocabSize || embeddingDim != this.embeddingDim || maxSeqLen != this.seqLen)
            throw new ArgumentException("Shape mismatch with the classifier's configured dimensions.");
        if (fc1WeightsCpu is null || fc1WeightsCpu.Length != hiddenDim * convHidden)
            throw new ArgumentException("FC1 weight shape mismatch.", nameof(fc1WeightsCpu));
        if (fc2WeightsCpu is null || fc2WeightsCpu.Length != numClasses * hiddenDim)
            throw new ArgumentException("FC2 weight shape mismatch.", nameof(fc2WeightsCpu));

        var fc1Gpu = new float[convHidden * hiddenDim];
        for (int h = 0; h < hiddenDim; h++)
            for (int j = 0; j < convHidden; j++)
                fc1Gpu[j * hiddenDim + h] = fc1WeightsCpu[h * convHidden + j];
        var fc2Gpu = new float[hiddenDim * numClasses];
        for (int h = 0; h < hiddenDim; h++)
            for (int c = 0; c < numClasses; c++)
                fc2Gpu[h * numClasses + c] = fc2WeightsCpu[c * hiddenDim + h];

        ValidateAndCopy(embeddingWeights, conv1Weights, conv1Biases, conv2Weights, conv2Biases,
            conv3Weights, conv3Biases, fc1Gpu, fc1Biases, fc2Gpu, fc2Biases);
        UploadWeights();
    }


    /// <summary>Sets weights from BF16 CPU-layout tensors (narrow ingest; converted to F32 master/compute).</summary>
    public void SetWeightsCpuLayout(int vocabSize, int embeddingDim, int maxSeqLen, BFloat16[] embeddingWeights, BFloat16[] conv1Weights, BFloat16[] conv1Biases, BFloat16[] conv2Weights, BFloat16[] conv2Biases, BFloat16[] conv3Weights, BFloat16[] conv3Biases, BFloat16[] fc1WeightsCpu, BFloat16[] fc1Biases, BFloat16[] fc2WeightsCpu, BFloat16[] fc2Biases)
        => SetWeightsCpuLayout(vocabSize, embeddingDim, maxSeqLen, ToF32(embeddingWeights), ToF32(conv1Weights), ToF32(conv1Biases), ToF32(conv2Weights), ToF32(conv2Biases), ToF32(conv3Weights), ToF32(conv3Biases), ToF32(fc1WeightsCpu), ToF32(fc1Biases), ToF32(fc2WeightsCpu), ToF32(fc2Biases));
    /// <summary>Sets weights from FP16 CPU-layout tensors (narrow ingest; converted to F32 master/compute).</summary>
    public void SetWeightsCpuLayout(int vocabSize, int embeddingDim, int maxSeqLen, Half[] embeddingWeights, Half[] conv1Weights, Half[] conv1Biases, Half[] conv2Weights, Half[] conv2Biases, Half[] conv3Weights, Half[] conv3Biases, Half[] fc1WeightsCpu, Half[] fc1Biases, Half[] fc2WeightsCpu, Half[] fc2Biases)
        => SetWeightsCpuLayout(vocabSize, embeddingDim, maxSeqLen, ToF32(embeddingWeights), ToF32(conv1Weights), ToF32(conv1Biases), ToF32(conv2Weights), ToF32(conv2Biases), ToF32(conv3Weights), ToF32(conv3Biases), ToF32(fc1WeightsCpu), ToF32(fc1Biases), ToF32(fc2WeightsCpu), ToF32(fc2Biases));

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
            PackQ("conv1.weight", conv1W, [64, embeddingDim * 3]),
            PackQ("conv1.bias", conv1B, [64]),
            PackQ("conv2.weight", conv2W, [64, embeddingDim * 5]),
            PackQ("conv2.bias", conv2B, [64]),
            PackQ("conv3.weight", conv3W, [64, embeddingDim * 7]),
            PackQ("conv3.bias", conv3B, [64]),
            PackQ("fc1.weight", fc1W, [convHidden, hiddenDim]),
            PackQ("fc1.bias", fc1B, [hiddenDim]),
            PackQ("fc2.weight", fc2W, [hiddenDim, numClasses]),
            PackQ("fc2.bias", fc2B, [numClasses]),
        };
        var bundle = new GpuTextClassifierWeightFormat.Bundle(GpuTextClassifierWeightFormat.Kind.Conv, precision, quantization, vocabSize, embeddingDim, hiddenDim, seqLen, numClasses, tensors);
        GpuTextClassifierWeightFormat.Save(path, bundle);
    }

    /// <summary>Loads weights from a versioned native binary classifier bundle (.ntcw).</summary>
    public void LoadWeights(string path)
    {
        ThrowIfDisposed();
        var b = GpuTextClassifierWeightFormat.Load(path);
        if (b.ClassifierKind != GpuTextClassifierWeightFormat.Kind.Conv) throw new InvalidDataException($"Expected Conv bundle, got {b.ClassifierKind}.");
        if (b.VocabSize != vocabSize || b.EmbeddingDim != embeddingDim || b.HiddenDim != hiddenDim || b.NumClasses != numClasses || b.MaxSeqLen != seqLen)
            throw new InvalidDataException("Bundle shape does not match classifier.");
        // Int8Block32 supported (weight-only quantized storage).
        float[] G(string name, int len) => Unpack(b.Tensors.First(x => x.Name == name), len);
        ValidateAndCopy(G("embedding.weight", embedding.Length), G("conv1.weight", conv1W.Length), G("conv1.bias", conv1B.Length), G("conv2.weight", conv2W.Length), G("conv2.bias", conv2B.Length), G("conv3.weight", conv3W.Length), G("conv3.bias", conv3B.Length), G("fc1.weight", fc1W.Length), G("fc1.bias", fc1B.Length), G("fc2.weight", fc2W.Length), G("fc2.bias", fc2B.Length));
        UploadWeights();
    }
    void ValidateAndCopy(
        float[] embeddingWeights,
        float[] conv1Weights, float[] conv1Biases,
        float[] conv2Weights, float[] conv2Biases,
        float[] conv3Weights, float[] conv3Biases,
        float[] fc1Weights, float[] fc1Biases,
        float[] fc2Weights, float[] fc2Biases)
    {
        if (embeddingWeights is null || embeddingWeights.Length != embedding.Length) throw new ArgumentException("embedding");
        if (conv1Weights is null || conv1Weights.Length != conv1W.Length) throw new ArgumentException("conv1 weights");
        if (conv1Biases is null || conv1Biases.Length != conv1B.Length) throw new ArgumentException("conv1 biases");
        if (conv2Weights is null || conv2Weights.Length != conv2W.Length) throw new ArgumentException("conv2 weights");
        if (conv2Biases is null || conv2Biases.Length != conv2B.Length) throw new ArgumentException("conv2 biases");
        if (conv3Weights is null || conv3Weights.Length != conv3W.Length) throw new ArgumentException("conv3 weights");
        if (conv3Biases is null || conv3Biases.Length != conv3B.Length) throw new ArgumentException("conv3 biases");
        if (fc1Weights is null || fc1Weights.Length != fc1W.Length) throw new ArgumentException("fc1 weights");
        if (fc1Biases is null || fc1Biases.Length != fc1B.Length) throw new ArgumentException("fc1 biases");
        if (fc2Weights is null || fc2Weights.Length != fc2W.Length) throw new ArgumentException("fc2 weights");
        if (fc2Biases is null || fc2Biases.Length != fc2B.Length) throw new ArgumentException("fc2 biases");

        Array.Copy(embeddingWeights, embedding, embedding.Length);
        Array.Copy(conv1Weights, conv1W, conv1W.Length);
        Array.Copy(conv1Biases, conv1B, conv1B.Length);
        Array.Copy(conv2Weights, conv2W, conv2W.Length);
        Array.Copy(conv2Biases, conv2B, conv2B.Length);
        Array.Copy(conv3Weights, conv3W, conv3W.Length);
        Array.Copy(conv3Biases, conv3B, conv3B.Length);
        Array.Copy(fc1Weights, fc1W, fc1W.Length);
        Array.Copy(fc1Biases, fc1B, fc1B.Length);
        Array.Copy(fc2Weights, fc2W, fc2W.Length);
        Array.Copy(fc2Biases, fc2B, fc2B.Length);
    }

    /// <summary>
    /// Executes export embedding.
    /// </summary>
    /// <returns>The result.</returns>
    public float[] ExportEmbedding() { ThrowIfDisposed(); DownloadWeight(embBuf, embedding.Length).CopyTo(embedding, 0); var a = new float[embedding.Length]; Array.Copy(embedding, a, a.Length); return a; }
    /// <summary>
    /// Executes export conv1 weight.
    /// </summary>
    /// <returns>The result.</returns>
    public float[] ExportConv1Weight() { ThrowIfDisposed(); var a = new float[conv1W.Length]; Array.Copy(conv1W, a, a.Length); return a; }
    /// <summary>
    /// Executes export conv1 bias.
    /// </summary>
    /// <returns>The result.</returns>
    public float[] ExportConv1Bias() { ThrowIfDisposed(); var a = new float[conv1B.Length]; Array.Copy(conv1B, a, a.Length); return a; }
    /// <summary>
    /// Executes export conv2 weight.
    /// </summary>
    /// <returns>The result.</returns>
    public float[] ExportConv2Weight() { ThrowIfDisposed(); var a = new float[conv2W.Length]; Array.Copy(conv2W, a, a.Length); return a; }
    /// <summary>
    /// Executes export conv2 bias.
    /// </summary>
    /// <returns>The result.</returns>
    public float[] ExportConv2Bias() { ThrowIfDisposed(); var a = new float[conv2B.Length]; Array.Copy(conv2B, a, a.Length); return a; }
    /// <summary>
    /// Executes export conv3 weight.
    /// </summary>
    /// <returns>The result.</returns>
    public float[] ExportConv3Weight() { ThrowIfDisposed(); var a = new float[conv3W.Length]; Array.Copy(conv3W, a, a.Length); return a; }
    /// <summary>
    /// Executes export conv3 bias.
    /// </summary>
    /// <returns>The result.</returns>
    public float[] ExportConv3Bias() { ThrowIfDisposed(); var a = new float[conv3B.Length]; Array.Copy(conv3B, a, a.Length); return a; }
    /// <summary>
    /// Executes export fc1 weight.
    /// </summary>
    /// <returns>The result.</returns>
    public float[] ExportFc1Weight() { ThrowIfDisposed(); var a = new float[fc1W.Length]; Array.Copy(fc1W, a, a.Length); return a; }
    /// <summary>
    /// Executes export fc1 bias.
    /// </summary>
    /// <returns>The result.</returns>
    public float[] ExportFc1Bias() { ThrowIfDisposed(); var a = new float[fc1B.Length]; Array.Copy(fc1B, a, a.Length); return a; }
    /// <summary>
    /// Executes export fc2 weight.
    /// </summary>
    /// <returns>The result.</returns>
    public float[] ExportFc2Weight() { ThrowIfDisposed(); var a = new float[fc2W.Length]; Array.Copy(fc2W, a, a.Length); return a; }
    /// <summary>
    /// Executes export fc2 bias.
    /// </summary>
    /// <returns>The result.</returns>
    public float[] ExportFc2Bias() { ThrowIfDisposed(); var a = new float[fc2B.Length]; Array.Copy(fc2B, a, a.Length); return a; }

    /// <summary>All weights transposed into the CPU <c>Module</c> layout.</summary>
    public (float[] Embedding, float[] Conv1W, float[] Conv1B, float[] Conv2W, float[] Conv2B,
        float[] Conv3W, float[] Conv3B, float[] Fc1W, float[] Fc1B, float[] Fc2W, float[] Fc2B)
        ExportCpuLayout()
    {
        ThrowIfDisposed();
        var fc1Cpu = new float[hiddenDim * convHidden];
        for (int h = 0; h < hiddenDim; h++)
            for (int j = 0; j < convHidden; j++)
                fc1Cpu[h * convHidden + j] = fc1W[j * hiddenDim + h];
        var fc2Cpu = new float[numClasses * hiddenDim];
        for (int h = 0; h < hiddenDim; h++)
            for (int c = 0; c < numClasses; c++)
                fc2Cpu[c * hiddenDim + h] = fc2W[h * numClasses + c];
        return (ExportEmbedding(), ExportConv1Weight(), ExportConv1Bias(), ExportConv2Weight(),
            ExportConv2Bias(), ExportConv3Weight(), ExportConv3Bias(), fc1Cpu, ExportFc1Bias(),
            fc2Cpu, ExportFc2Bias());
    }

    /// <summary>
    /// Runs the forward pass.
    /// </summary>
    /// <param name="tokenIds">The token ids.</param>
    /// <param name="batchSize">The batch size.</param>
    /// <returns>The result.</returns>
    public float[] Forward(int[] tokenIds, int batchSize)
    {
        ThrowIfDisposed();
        return ForwardBatch(tokenIds, batchSize);
    }

    internal float[] ForwardBatch(int[] tokenIds, int batchSize)
    {
        ThrowIfDisposed();
        if (tokenIds is null || tokenIds.Length != batchSize * seqLen)
            throw new ArgumentException("Batched token ids must be exactly batchSize × seqLen.");

        int inputLen = batchSize * embeddingDim * seqLen;
        int outLen = batchSize * convHidden;
        int hidLen = batchSize * hiddenDim;
        int branchBatch = batchSize * branchFIn;

        if (tokenIds is null || tokenIds.Length != batchSize * seqLen)
            throw new ArgumentException("Token array size mismatch.", nameof(tokenIds));
        for (int i = 0; i < tokenIds.Length; i++)
            if (tokenIds[i] < 0 || tokenIds[i] >= vocabSize) throw new ArgumentOutOfRangeException(nameof(tokenIds));

        convOutBuf = runtime.Ensure(convOutBuf, outLen);
        hBuf = runtime.Ensure(hBuf, hidLen);
        logitsBuf = runtime.Ensure(logitsBuf, batchSize * numClasses);
        inputBuf = runtime.Ensure(inputBuf, inputLen);

        EnsureTokenBuffer(batchSize * seqLen);
        runtime.Upload(tokenIdBuf, tokenIds.AsSpan());

        if (precision == GpuTextClassifierPrecision.F32)
        {
            SilkLauncher.EmbeddingGatherInput(runtime, tokenIdBuf, embBuf, inputBuf.Handle, batchSize, seqLen, embeddingDim);
        }
        else
        {
            var kEmb = precision == GpuTextClassifierPrecision.BF16 ? SilkKernels.EmbedGatherInputBf16 : SilkKernels.EmbedGatherInputF16;
            int totalEmb = batchSize * embeddingDim * seqLen;
            runtime.SetBuffer(kEmb, 0, tokenIdBuf); runtime.SetBuffer(kEmb, 1, embBuf); runtime.SetBuffer(kEmb, 2, inputBuf.Handle);
            runtime.SetUInt32(kEmb, 3, (uint)batchSize); runtime.SetUInt32(kEmb, 4, (uint)seqLen); runtime.SetUInt32(kEmb, 5, (uint)embeddingDim);
            runtime.Run(kEmb, [(nuint)SilkKernels.LinearGlobal(totalEmb)], [(nuint)SilkKernels.LinearGroupSize]);
        }

        activeSubviews.Clear();
        try
        {
            for (int br = 0; br < BranchCount; br++)
            {
                int k = KernelSize(br);
                int pad = k / 2;
                nint outView = runtime.CreateSubview(convOutBuf.Handle, br * branchBatch, branchBatch, readOnly: false);
                activeSubviews.Add(outView);
                nint weightBuf = br switch { 0 => conv1Buf, 1 => conv2Buf, _ => conv3Buf };
                nint biasBuf = br switch { 0 => conv1BiasBuf, 1 => conv2BiasBuf, _ => conv3BiasBuf };
                if (quantization == GpuTextClassifierQuantization.Int8Block32)
                {
                    nint wBuf = br switch { 0 => conv1Int8Buf, 1 => conv2Int8Buf, _ => conv3Int8Buf };
                    nint sBuf = br switch { 0 => conv1ScaleBuf, 1 => conv2ScaleBuf, _ => conv3ScaleBuf };
                    SilkLauncher.Conv2dInt8(runtime, inputBuf.Handle, wBuf, sBuf, biasBuf, outView,
                        N: batchSize, C: embeddingDim, H: 1, W: seqLen,
                        outC: BranchChannels, kH: 1, kW: k,
                        strideH: 1, strideW: 1, padTop: 0, padBottom: 0, padLeft: pad, padRight: k - pad - 1,
                        groups: 1, hasBias: true, oH: 1, oW: seqLen);
                }
                else
                {
                    switch (precision)
                    {
                        case GpuTextClassifierPrecision.BF16:
                            SilkLauncher.Conv2dBf16(runtime, inputBuf.Handle, weightBuf, biasBuf, outView,
                                N: batchSize, C: embeddingDim, H: 1, W: seqLen,
                                outC: BranchChannels, kH: 1, kW: k,
                                strideH: 1, strideW: 1, padTop: 0, padBottom: 0, padLeft: pad, padRight: k - pad - 1,
                                groups: 1, hasBias: true, oH: 1, oW: seqLen);
                            break;
                        case GpuTextClassifierPrecision.F16:
                            SilkLauncher.Conv2dF16(runtime, inputBuf.Handle, weightBuf, biasBuf, outView,
                                N: batchSize, C: embeddingDim, H: 1, W: seqLen,
                                outC: BranchChannels, kH: 1, kW: k,
                                strideH: 1, strideW: 1, padTop: 0, padBottom: 0, padLeft: pad, padRight: k - pad - 1,
                                groups: 1, hasBias: true, oH: 1, oW: seqLen);
                            break;
                        default:
                            SilkLauncher.Conv2d(runtime, inputBuf.Handle, weightBuf, biasBuf, outView,
                                N: batchSize, C: embeddingDim, H: 1, W: seqLen,
                                outC: BranchChannels, kH: 1, kW: k,
                                strideH: 1, strideW: 1, padTop: 0, padBottom: 0, padLeft: pad, padRight: k - pad - 1,
                                groups: 1, hasBias: true, oH: 1, oW: seqLen);
                            break;
                    }
                }
            }

            SilkLauncher.Relu(runtime, convOutBuf.Handle, convOutBuf.Handle, outLen);

            // h = ReLU(FC1 · concat) computed branch-wise: branch 0 seeds h with its GEMM plus
            // the FC1 bias, branches 1 and 2 accumulate, then one element-wise ReLU.
            if (quantization == GpuTextClassifierQuantization.Int8Block32)
            {
                SilkLauncher.GemmEpilogueInt8(runtime, SilkKernels.GemmBiasInt8,
                    activeSubviews[0], fc1BranchInt8Bufs[0], fc1BranchScaleBufs[0], hBuf.Handle, fc1BiasBuf,
                    batchSize, branchFIn, hiddenDim, fc1NumBlocks);
                for (int br = 1; br < BranchCount; br++)
                {
                    SilkLauncher.GemmAddInt8(runtime, activeSubviews[br], fc1BranchInt8Bufs[br], fc1BranchScaleBufs[br], hBuf.Handle, hBuf.Handle, batchSize, branchFIn, hiddenDim, fc1NumBlocks);
                }
                SilkLauncher.Relu(runtime, hBuf.Handle, hBuf.Handle, hidLen);
                SilkLauncher.GemmEpilogueInt8(runtime, SilkKernels.GemmBiasInt8,
                    hBuf.Handle, fc2Int8Buf, fc2ScaleBuf, logitsBuf.Handle, fc2BiasBuf,
                    batchSize, hiddenDim, numClasses, fc2NumBlocks);
            }
            else
            {
                var biasK = precision switch { GpuTextClassifierPrecision.BF16 => SilkKernels.GemmBiasBf16, GpuTextClassifierPrecision.F16 => SilkKernels.GemmBiasF16, _ => SilkKernels.GemmBias };
                SilkLauncher.GemmEpilogue(runtime, biasK,
                    activeSubviews[0], fc1BranchBufs[0], hBuf.Handle, fc1BiasBuf,
                    batchSize, branchFIn, hiddenDim);
                for (int br = 1; br < BranchCount; br++)
                {
                    switch (precision)
                    {
                        case GpuTextClassifierPrecision.BF16:
                            SilkLauncher.GemmAddBf16(runtime, activeSubviews[br], fc1BranchBufs[br], hBuf.Handle, hBuf.Handle, batchSize, branchFIn, hiddenDim); break;
                        case GpuTextClassifierPrecision.F16:
                            SilkLauncher.GemmAddF16(runtime, activeSubviews[br], fc1BranchBufs[br], hBuf.Handle, hBuf.Handle, batchSize, branchFIn, hiddenDim); break;
                        default:
                            SilkLauncher.GemmAdd(runtime, activeSubviews[br], fc1BranchBufs[br], hBuf.Handle, hBuf.Handle, batchSize, branchFIn, hiddenDim); break;
                    }
                }
                SilkLauncher.Relu(runtime, hBuf.Handle, hBuf.Handle, hidLen);

                SilkLauncher.GemmEpilogue(runtime, biasK,
                    hBuf.Handle, fc2Buf, logitsBuf.Handle, fc2BiasBuf,
                    batchSize, hiddenDim, numClasses);
            }

            return runtime.Download(logitsBuf.Handle, batchSize * numClasses);
        }
        finally
        {
            foreach (var view in activeSubviews) runtime.Release(view);
            activeSubviews.Clear();
        }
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
        if (seqLen != this.seqLen)
            throw new ArgumentException("seqLen does not match the configured sequence length.", nameof(seqLen));
        if (tokenIds is null || tokenIds.Length % seqLen != 0)
            throw new ArgumentException("Token array size mismatch.", nameof(tokenIds));
        int batch = tokenIds.Length / seqLen;
        var logits = Forward(tokenIds, batch);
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
    /// <c>adam_update</c> step for every device parameter and the host Adam step for the
    /// host-resident embedding. Each call starts a fresh optimizer (moments zeroed, step counter
    /// reset).
    /// </summary>
    public IReadOnlyList<SilkTrainEpoch> Train(int[] tokens, int[] labels, int batchSize, int seqLen, int epochs, float learningRate, int seed)
    {
        ThrowIfDisposed();
        if (tokens is null || labels is null) throw new ArgumentNullException();
        if (tokens.Length % seqLen != 0) throw new ArgumentException("Token shape mismatch.");
        if (seqLen != this.seqLen) throw new ArgumentException("seqLen does not match the configured sequence length.");
        int sampleCount = tokens.Length / seqLen;
        if (labels.Length != sampleCount) throw new ArgumentException("Label count mismatch.");
        if (batchSize <= 0) throw new ArgumentOutOfRangeException(nameof(batchSize));
        if (epochs <= 0) throw new ArgumentOutOfRangeException(nameof(epochs));

        adamStep = 0;
        ZeroMomentBuffers();
        batchTokens = [];
        batchLabels = [];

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

                var logits = ForwardBatch(batchTokens, n);
                Backward(logits, batchTokens, batchLabels, n);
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
    /// batch-averaged dZ, runs the FC/conv backward chain on the device, and scatters the input
    /// gradient into <see cref="gradEmb"/> on the host (the conv forward is a plain lookup, so no
    /// pooling factor applies). No optimizer step — gradients stay in the device gradient buffers
    /// and <see cref="gradEmb"/> until <see cref="AdamUpdateAll"/>.
    /// </summary>
    internal void Backward(float[] logits, int[] tokens, int[] labels, int batch)
    {
        ThrowIfDisposed();
        if (logits is null || logits.Length != batch * numClasses)
            throw new ArgumentException("Logit count mismatch.", nameof(logits));
        if (tokens is null || tokens.Length != batch * seqLen)
            throw new ArgumentException("Token array size mismatch.", nameof(tokens));
        if (labels is null || labels.Length != batch)
            throw new ArgumentException("Label count mismatch.", nameof(labels));

        int outLen = batch * convHidden;
        int hidLen = batch * hiddenDim;
        int inputLen = batch * embeddingDim * seqLen;
        int branchBatch = batch * branchFIn;

        dzBuf = runtime.Ensure(dzBuf, batch * numClasses);
        dHBuf = runtime.Ensure(dHBuf, hidLen);
        dABuf = runtime.Ensure(dABuf, outLen);
        dXBuf = runtime.Ensure(dXBuf, inputLen);

        var dz = new float[batch * numClasses];
        SilkLoss.InputGradient(logits, labels, batch, numClasses, 1f / batch, dz);
        runtime.Upload(dzBuf.Handle, dz);

        SilkLauncher.ColSum(runtime, dzBuf.Handle, dFc2BBuf, batch, numClasses, 1f);
        SilkLauncher.GemmTn(runtime, hBuf.Handle, dzBuf.Handle, dFc2Buf,
            aRows: hiddenDim, aCols: batch, bCols: numClasses);
        if (quantization == GpuTextClassifierQuantization.Int8Block32)
            SilkLauncher.GemmNtInt8(runtime, dzBuf.Handle, fc2Int8Buf, fc2ScaleBuf, dHBuf.Handle, batch, numClasses, hiddenDim, fc2NumBlocks);
        else if (precision == GpuTextClassifierPrecision.BF16)
            SilkLauncher.GemmNtBf16(runtime, dzBuf.Handle, fc2Buf, dHBuf.Handle, aRows: batch, aCols: numClasses, bCols: hiddenDim);
        else
            SilkLauncher.GemmNt(runtime, dzBuf.Handle, fc2Buf, dHBuf.Handle, aRows: batch, aCols: numClasses, bCols: hiddenDim);
        SilkLauncher.ReluBackward(runtime, dHBuf.Handle, hBuf.Handle, dHBuf.Handle, hidLen);
        SilkLauncher.ColSum(runtime, dHBuf.Handle, dFc1BBuf, batch, hiddenDim, 1f);

        activeSubviews.Clear();
        try
        {
            for (int br = 0; br < BranchCount; br++)
            {
                int k = KernelSize(br);
                int pad = k / 2;

                // dW1 branch block = convOut(branch)ᵀ·dH, written into a writable row block of
                // the dFc1 buffer; dA branch block = dH·W1ᵀ(branch), written into a writable
                // branch block of the flat dA workspace.
                nint convOutView = runtime.CreateSubview(convOutBuf.Handle, br * branchBatch, branchBatch, readOnly: false);
                activeSubviews.Add(convOutView);
                nint dW1View = runtime.CreateSubview(dFc1Buf, br * branchFIn * hiddenDim, branchFIn * hiddenDim, readOnly: false);
                activeSubviews.Add(dW1View);
                nint dAView = runtime.CreateSubview(dABuf.Handle, br * branchBatch, branchBatch, readOnly: false);
                activeSubviews.Add(dAView);

                SilkLauncher.GemmTn(runtime, convOutView, dHBuf.Handle, dW1View,
                    aRows: branchFIn, aCols: batch, bCols: hiddenDim);
                if (quantization == GpuTextClassifierQuantization.Int8Block32)
                    SilkLauncher.GemmNtInt8(runtime, dHBuf.Handle, fc1BranchInt8Bufs[br], fc1BranchScaleBufs[br], dAView, batch, hiddenDim, branchFIn, fc1NumBlocks);
                else
                    SilkLauncher.GemmNt(runtime, dHBuf.Handle, fc1BranchBufs[br], dAView,
                        aRows: batch, aCols: hiddenDim, bCols: branchFIn);
                SilkLauncher.ReluBackward(runtime, dAView, convOutView, dAView, branchBatch);

                nint weightBuf = br switch { 0 => conv1Buf, 1 => conv2Buf, _ => conv3Buf };
                nint dWeightBuf = br switch { 0 => dConv1WBuf, 1 => dConv2WBuf, _ => dConv3WBuf };
                nint dBiasBuf = br switch { 0 => dConv1BBuf, 1 => dConv2BBuf, _ => dConv3BBuf };
                SilkLauncher.Conv2dBackwardWeight(runtime, dAView, inputBuf.Handle, dWeightBuf,
                    N: batch, C: embeddingDim, H: 1, W: seqLen,
                    outC: BranchChannels, kH: 1, kW: k,
                    strideH: 1, strideW: 1, padTop: 0, padLeft: pad, groups: 1, oH: 1, oW: seqLen);
                SilkLauncher.Conv2dBackwardBias(runtime, dAView, dBiasBuf,
                    N: batch, outC: BranchChannels, oH: 1, oW: seqLen);
            }

            // dX accumulates the three branches: zero first, then one launch per branch.
            SilkLauncher.Fill(runtime, dXBuf.Handle, 0f, inputLen);
            for (int br = 0; br < BranchCount; br++)
            {
                int k = KernelSize(br);
                int pad = k / 2;
                nint weightBuf = br switch { 0 => conv1Buf, 1 => conv2Buf, _ => conv3Buf };
                nint dAView = runtime.CreateSubview(dABuf.Handle, br * branchBatch, branchBatch, readOnly: false);
                activeSubviews.Add(dAView);
                if (quantization == GpuTextClassifierQuantization.Int8Block32)
                {
                    nint wBuf = br switch { 0 => conv1Int8Buf, 1 => conv2Int8Buf, _ => conv3Int8Buf };
                    nint sBuf = br switch { 0 => conv1ScaleBuf, 1 => conv2ScaleBuf, _ => conv3ScaleBuf };
                    SilkLauncher.Conv2dBackwardInputInt8(runtime, dAView, wBuf, sBuf, dXBuf.Handle,
                        N: batch, C: embeddingDim, H: 1, W: seqLen,
                        outC: BranchChannels, kH: 1, kW: k,
                        strideH: 1, strideW: 1, padTop: 0, padLeft: pad, groups: 1, oH: 1, oW: seqLen);
                }
                else
                {
                    switch (precision)
                    {
                        case GpuTextClassifierPrecision.BF16:
                            SilkLauncher.Conv2dBackwardInputBf16(runtime, dAView, weightBuf, dXBuf.Handle,
                                N: batch, C: embeddingDim, H: 1, W: seqLen,
                                outC: BranchChannels, kH: 1, kW: k,
                                strideH: 1, strideW: 1, padTop: 0, padLeft: pad, groups: 1, oH: 1, oW: seqLen);
                            break;
                        case GpuTextClassifierPrecision.F16:
                            SilkLauncher.Conv2dBackwardInputF16(runtime, dAView, weightBuf, dXBuf.Handle,
                                N: batch, C: embeddingDim, H: 1, W: seqLen,
                                outC: BranchChannels, kH: 1, kW: k,
                                strideH: 1, strideW: 1, padTop: 0, padLeft: pad, groups: 1, oH: 1, oW: seqLen);
                            break;
                        default:
                            SilkLauncher.Conv2dBackwardInput(runtime, dAView, weightBuf, dXBuf.Handle,
                                N: batch, C: embeddingDim, H: 1, W: seqLen,
                                outC: BranchChannels, kH: 1, kW: k,
                                strideH: 1, strideW: 1, padTop: 0, padLeft: pad, groups: 1, oH: 1, oW: seqLen);
                            break;
                    }
                }
            }
        }
        finally
        {
            foreach (var view in activeSubviews) runtime.Release(view);
            activeSubviews.Clear();
        }

        EnsureTokenBuffer(batch * seqLen);
        runtime.Upload(tokenIdBuf, tokens.AsSpan());

        SilkLauncher.Fill(runtime, dEmbBuf, 0f, embedding.Length);
        SilkLauncher.EmbeddingBackwardInput(runtime, tokenIdBuf, dXBuf.Handle, dEmbBuf,
            batch, seqLen, embeddingDim);

        gradEmb = SilkLoss.Obtain(ref gradEmb, embedding.Length);
        var dEmb = runtime.Download(dEmbBuf, embedding.Length);
        dEmb.CopyTo(gradEmb, 0);
    }

    /// <summary>Applies one Adam step: the fused device kernel to every device parameter (conv
    /// weights/biases, FC1/FC2 weights/biases) and <see cref="SilkLoss.AdamStep"/> to the
    /// host-resident embedding. One step counter is shared; every parameter takes the same bias
    /// correction.</summary>
    internal void AdamUpdateAll(float learningRate)
    {
        adamStep++;
        float bc1 = 1f - MathF.Pow(0.9f, adamStep);
        float bc2 = 1f - MathF.Pow(0.999f, adamStep);

        void Step(nint weight, nint grad, nint first, nint second, int count, bool narrowWeight)
        {
            if (narrowWeight && precision == GpuTextClassifierPrecision.BF16)
                SilkLauncher.AdamUpdateBf16(runtime, weight, grad, first, second, learningRate, bc1, bc2, 1e-8f, 0f, count);
            else if (narrowWeight && precision == GpuTextClassifierPrecision.F16)
                SilkLauncher.AdamUpdateF16(runtime, weight, grad, first, second, learningRate, bc1, bc2, 1e-8f, 0f, count);
            else
                SilkLauncher.AdamUpdate(runtime, weight, grad, first, second, learningRate, bc1, bc2, 1e-8f, 0f, count);
        }

        Step(conv1Buf, dConv1WBuf, momentBufs[0], momentBufs[1], conv1W.Length, narrowWeight: precision != GpuTextClassifierPrecision.F32);
        Step(conv1BiasBuf, dConv1BBuf, momentBufs[2], momentBufs[3], conv1B.Length, narrowWeight: false);
        Step(conv2Buf, dConv2WBuf, momentBufs[4], momentBufs[5], conv2W.Length, narrowWeight: precision != GpuTextClassifierPrecision.F32);
        Step(conv2BiasBuf, dConv2BBuf, momentBufs[6], momentBufs[7], conv2B.Length, narrowWeight: false);
        Step(conv3Buf, dConv3WBuf, momentBufs[8], momentBufs[9], conv3W.Length, narrowWeight: precision != GpuTextClassifierPrecision.F32);
        Step(conv3BiasBuf, dConv3BBuf, momentBufs[10], momentBufs[11], conv3B.Length, narrowWeight: false);
        Step(fc1Buf, dFc1Buf, momentBufs[12], momentBufs[13], fc1W.Length, narrowWeight: precision != GpuTextClassifierPrecision.F32);
        Step(fc1BiasBuf, dFc1BBuf, momentBufs[14], momentBufs[15], fc1B.Length, narrowWeight: false);
        Step(fc2Buf, dFc2Buf, momentBufs[16], momentBufs[17], fc2W.Length, narrowWeight: precision != GpuTextClassifierPrecision.F32);
        Step(fc2BiasBuf, dFc2BBuf, momentBufs[18], momentBufs[19], fc2B.Length, narrowWeight: false);
        Step(embBuf, dEmbBuf, embWm, embWv, embedding.Length, narrowWeight: precision != GpuTextClassifierPrecision.F32);
    }

    /// <summary>Downloads every device gradient; the FC weights arrive in the GPU layout (the
    /// CPU layout is their transpose). Used by the parity fixture.</summary>
    internal (float[] Conv1W, float[] Conv1B, float[] Conv2W, float[] Conv2B,
        float[] Conv3W, float[] Conv3B, float[] Fc1W, float[] Fc1B, float[] Fc2W, float[] Fc2B)
        DownloadGradients()
    {
        ThrowIfDisposed();
        return (
            runtime.Download(dConv1WBuf, conv1W.Length),
            runtime.Download(dConv1BBuf, conv1B.Length),
            runtime.Download(dConv2WBuf, conv2W.Length),
            runtime.Download(dConv2BBuf, conv2B.Length),
            runtime.Download(dConv3WBuf, conv3W.Length),
            runtime.Download(dConv3BBuf, conv3B.Length),
            runtime.Download(dFc1Buf, fc1W.Length),
            runtime.Download(dFc1BBuf, fc1B.Length),
            runtime.Download(dFc2Buf, fc2W.Length),
            runtime.Download(dFc2BBuf, fc2B.Length));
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
        foreach (var view in activeSubviews) runtime.Release(view);
        activeSubviews.Clear();
        ReleaseWeights();
        runtime.Release(inputBuf.Handle);
        runtime.Release(convOutBuf.Handle);
        runtime.Release(hBuf.Handle);
        runtime.Release(logitsBuf.Handle);
        runtime.Release(dzBuf.Handle);
        runtime.Release(dHBuf.Handle);
        runtime.Release(dABuf.Handle);
        runtime.Release(dXBuf.Handle);
        if (tokenIdBuf != 0) runtime.Release(tokenIdBuf);
        runtime.Dispose();
        disposed = true;
    }

    void ReleaseWeights()
    {
        runtime.Release(embBuf);
        runtime.Release(embWm);
        runtime.Release(embWv);
        runtime.Release(dEmbBuf);
        runtime.Release(conv1Buf);
        runtime.Release(conv1BiasBuf);
        runtime.Release(conv2Buf);
        runtime.Release(conv2BiasBuf);
        runtime.Release(conv3Buf);
        runtime.Release(conv3BiasBuf);
        if (conv1Int8Buf != 0) runtime.Release(conv1Int8Buf);
        if (conv1ScaleBuf != 0) runtime.Release(conv1ScaleBuf);
        if (conv2Int8Buf != 0) runtime.Release(conv2Int8Buf);
        if (conv2ScaleBuf != 0) runtime.Release(conv2ScaleBuf);
        if (conv3Int8Buf != 0) runtime.Release(conv3Int8Buf);
        if (conv3ScaleBuf != 0) runtime.Release(conv3ScaleBuf);
        foreach (var block in fc1BranchBufs) runtime.Release(block);
        if (fc1BranchInt8Bufs is not null) foreach (var b in fc1BranchInt8Bufs) if (b != 0) runtime.Release(b);
        if (fc1BranchScaleBufs is not null) foreach (var b in fc1BranchScaleBufs) if (b != 0) runtime.Release(b);
        runtime.Release(fc1Buf);
        runtime.Release(fc1BiasBuf);
        runtime.Release(fc2Buf);
        runtime.Release(fc2BiasBuf);
        if (fc1Int8Buf != 0) runtime.Release(fc1Int8Buf);
        if (fc1ScaleBuf != 0) runtime.Release(fc1ScaleBuf);
        if (fc2Int8Buf != 0) runtime.Release(fc2Int8Buf);
        if (fc2ScaleBuf != 0) runtime.Release(fc2ScaleBuf);
        runtime.Release(dConv1WBuf);
        runtime.Release(dConv1BBuf);
        runtime.Release(dConv2WBuf);
        runtime.Release(dConv2BBuf);
        runtime.Release(dConv3WBuf);
        runtime.Release(dConv3BBuf);
        runtime.Release(dFc1Buf);
        runtime.Release(dFc1BBuf);
        runtime.Release(dFc2Buf);
        runtime.Release(dFc2BBuf);
        foreach (var moment in momentBufs) runtime.Release(moment);
    }
}
