using Nivara.AI;

namespace Nivara.Silk;

/// <summary>
/// BERT-family encoder forward on the Silk.NET OpenCL backend (<see cref="SilkKernels"/>): the
/// Silk counterpart of <c>BertEncoderGpuRunner</c>. Same weight layout, same operation order and
/// the same fused epilogues, so the two backends are elementwise comparable — the kernel gate
/// holds their GEMMs to byte-identity and the remaining kernels to the model's numeric bound.
///
/// <para>
/// <b>Scope.</b> The BERT-family encoders the ILGPU runner covers — MiniLM and DistilBERT — selected
/// by the <see cref="BertGpuNaming"/> passed to the constructor, which resolves the checkpoint's key
/// style (<see cref="BertGpuKeys"/>). A checkpoint that ships the classifier head
/// (<c>pre_classifier</c>/<c>classifier</c> keys) runs it too, through the <c>gather_rows</c> and
/// <c>gemm_row4_relu</c> kernels, and returns the <c>[batch, numClasses]</c> logits.
/// </para>
///
/// <para>
/// The workspace is cap-sized (batch ≤ 8, seqLen ≤ 128 — the scenario's actual maxima) and every
/// layer intermediate stays on the device, mirroring <c>BertEncoderGpuRunner</c>; only the
/// final hidden state is read back. Every dispatch finishes the queue, so the readback needs no
/// further sync.
/// </para>
/// </summary>
public sealed partial class SilkBertEncoderRunner : IBertEncoderRunner
{
    /// <summary>Workspace cap, matching the ILGPU runner's (the scenario's actual maxima).</summary>
    const int MaxBatch = 8;
    const int MaxSeqLen = 128;
    const int NumClasses = 2;
    const string Backend = "Silk";

    readonly SilkRuntime runtime;
    readonly bool ownsWeights;
    readonly SilkBertWeights weights;
    readonly int hiddenDim;
    readonly int intermediateDim;
    readonly int numHeads;
    readonly int headDim;
    readonly int numLayers;
    readonly float eps;
    readonly float scale;

    readonly bool narrowBf16;
    readonly bool narrowFp16;

    readonly nint x;
    readonly nint qkv;
    readonly nint attn;
    readonly nint h;
    readonly nint f1;
    readonly nint zeroResidual;
    readonly nint clsOut;
    readonly nint logits;
    readonly nint maskBuf;
    readonly nint idsBuf;
    readonly nint posIdsBuf;
    readonly nint clsIdsBuf;

    readonly List<nint> owned = [];
    int cachedPosSeqLen = -1;
    nint cachedQ;
    nint cachedK;
    nint cachedV;
    int cachedQkvRows = -1;
    int cachedClsBatch = -1;
    int cachedClsSeqLen = -1;

    /// <summary>
    /// Uploads every weight — GEMM weights transposed once and q/k/v packed through
    /// <see cref="WeightLayout"/>, the same arithmetic the ILGPU runner uses, so the two backends
    /// cannot drift — and sizes the cap workspace. <paramref name="naming"/> selects the checkpoint's
    /// weight-key style. Throws if a required encoder key is missing or if the device's local memory
    /// cannot hold the attention tile. The classifier-head weights are optional: when the checkpoint
    /// ships <c>pre_classifier</c>/<c>classifier</c> keys they are uploaded and the head runs in
    /// <see cref="Forward"/>.
    /// </summary>
    public SilkBertEncoderRunner(
        SilkRuntime runtime,
        BertConfig config,
        Dictionary<string, (float[] Data, int[] Shape)> tensors,
        BertGpuNaming naming)
        : this(runtime, config, new SilkBertWeights(runtime, config, tensors, naming, trainable: false), ownsWeights: true)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="SilkBertEncoderRunner"/> class.
    /// </summary>
    public SilkBertEncoderRunner(
        SilkRuntime runtime,
        BertConfig config,
        Dictionary<string, (ushort[] Data, int[] Shape)> tensors,
        BertGpuNaming naming,
        bool isBf16 = false,
        bool isFp16 = false)
        : this(runtime, config, new SilkBertWeights(runtime, config, tensors, naming, trainable: false, isBf16, isFp16), ownsWeights: true)
    {
    }

    internal SilkBertEncoderRunner(
        SilkRuntime runtime,
        BertConfig config,
        SilkBertWeights weights,
        bool ownsWeights)
    {
        this.runtime = runtime;
        this.weights = weights;
        this.ownsWeights = ownsWeights;
        this.narrowBf16 = weights.IsNarrowBf16;
        this.narrowFp16 = weights.IsNarrowFp16;
        hiddenDim = config.HiddenSize;
        intermediateDim = config.IntermediateSize;
        numHeads = config.NumAttentionHeads;
        headDim = hiddenDim / numHeads;
        numLayers = config.NumHiddenLayers;
        eps = config.LayerNormEps;
        scale = (float)(1.0 / Math.Sqrt(headDim));

        runtime.EnsureAttentionLocalMemory(headDim);

        int rowsCap = MaxBatch * MaxSeqLen;
        x = Register(runtime.Allocate(rowsCap * hiddenDim));
        qkv = Register(runtime.Allocate(rowsCap * 3 * hiddenDim));
        attn = Register(runtime.Allocate(rowsCap * hiddenDim));
        h = Register(runtime.Allocate(rowsCap * hiddenDim));
        f1 = Register(runtime.Allocate(rowsCap * intermediateDim));
        zeroResidual = Register(runtime.Allocate(rowsCap * hiddenDim));
        clsOut = Register(runtime.Allocate(MaxBatch * hiddenDim));
        logits = Register(runtime.Allocate(MaxBatch * NumClasses));
        maskBuf = Register(runtime.Allocate(rowsCap));
        idsBuf = Register(runtime.Allocate(rowsCap));
        posIdsBuf = Register(runtime.Allocate(rowsCap));
        clsIdsBuf = Register(runtime.Allocate(MaxBatch));

        // The embedding LayerNorm is the encoder's one non-residual layer norm, and
        // layer_norm_residual reproduces it exactly with a zero residual (a + 0.0f == a), which is
        // why the kernel set has no dedicated embedding-norm kernel.
        runtime.Upload(zeroResidual, new float[rowsCap * hiddenDim]);
    }

    /// <summary>Gets device name.</summary>
    public string DeviceName => runtime.DeviceName;

    /// <inheritdoc cref="SilkRuntime.DeviceDescription"/>
    public string DeviceDescription => runtime.DeviceDescription;

    /// <inheritdoc/>
    public BertEncoderGpuResult Forward(int[] tokenIds, float[] attentionMask, int batch, int seqLen)
    {
        int rows = RunEncoder(tokenIds, attentionMask, batch, seqLen);

        float[]? logitsArr = null;
        if (weights.HasHead)
        {
            // The CLS row of each batch row is row b*seqLen (position 0), matching the CPU/ILGPU
            // head: gather it, then pre_classifier (ReLU) → classifier (bias only).
            UploadClsIds(batch, seqLen);
            LaunchGather(clsOut, x, clsIdsBuf, hiddenDim, batch * hiddenDim);
            LaunchGemm(SilkKernels.GemmRelu, clsOut, weights.PreW.Handle, h, weights.PreB.Handle, batch, hiddenDim, hiddenDim);
            LaunchGemm(SilkKernels.GemmBias, h, weights.ClsW.Handle, logits, weights.ClsB.Handle, batch, hiddenDim, NumClasses);
            logitsArr = runtime.Download(logits, batch * NumClasses);
        }

        return new BertEncoderGpuResult(runtime.Download(x, rows * hiddenDim), logitsArr);
    }

    /// <summary>
    /// Runs the encoder and returns CLS-pooled hidden states ([batch, hiddenDim]) without downloading
    /// the full [batch*seqLen, hiddenDim] hidden tensor. The CLS row is position 0 of each batch row,
    /// gathered on device via the existing <c>gather_rows</c> kernel.
    /// </summary>
    public float[] ForwardClsPooled(int[] tokenIds, float[] attentionMask, int batch, int seqLen)
    {
        RunEncoder(tokenIds, attentionMask, batch, seqLen);
        UploadClsIds(batch, seqLen);
        LaunchGather(clsOut, x, clsIdsBuf, hiddenDim, batch * hiddenDim);
        return runtime.Download(clsOut, batch * hiddenDim);
    }

    int RunEncoder(int[] tokenIds, float[] attentionMask, int batch, int seqLen)
    {
        int rows = batch * seqLen;
        if (tokenIds.Length != rows)
            throw new ArgumentException($"tokenIds.Length ({tokenIds.Length}) must equal batch*seqLen ({rows}).", nameof(tokenIds));
        if (attentionMask.Length != rows)
            throw new ArgumentException($"attentionMask.Length ({attentionMask.Length}) must equal batch*seqLen ({rows}).", nameof(attentionMask));
        if (batch > MaxBatch || seqLen > MaxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(batch),
                $"The Silk encoder workspace caps at batch<=8, seqLen<=128 (the scenario's actual maxima: batch 1, seqLen 128); got batch={batch}, seqLen={seqLen}.");

        runtime.Upload(maskBuf, attentionMask.AsSpan(0, rows));
        runtime.Upload(idsBuf, tokenIds.AsSpan(0, rows));

        // posIds are seqLen-deterministic (row % seqLen), so the host->device copy is skipped when
        // seqLen has not changed — the repeat-forward benchmark path reuses one shape.
        if (cachedPosSeqLen != seqLen)
        {
            var posIds = new int[rows];
            for (int i = 0; i < rows; i++)
                posIds[i] = i % seqLen;
            runtime.Upload(posIdsBuf, posIds);
            cachedPosSeqLen = seqLen;
        }

        // embeddings: one fused word/pos (+ token-type row 0) gather/sum, then the embedding
        // LayerNorm as a zero-residual layer norm.
        LaunchEmbedSum(rows * hiddenDim, weights.HasTokenType ? 1 : 0);
        LaunchLayerNormResidual(x, zeroResidual, weights.EmbLnW.Handle, weights.EmbLnB.Handle, x, rows, hiddenDim);

        // q/k/v are the three contiguous blocks of the packed qkv result; attention reads them as
        // read-only sub-buffer views (the OpenCL analogue of the ILGPU runner's qkv SubViews).
        // They depend only on `rows`, so one set covers the whole layer stack / repeated forwards.
        EnsureQkvSubviews(rows);
        for (int i = 0; i < numLayers; i++)
        {
            var w = weights.Layers[i];

            LaunchGemm(SilkKernels.GemmQkv, x, w.Wqkv.Handle, qkv, w.Bqkv.Handle, rows, hiddenDim, 3 * hiddenDim, hiddenDim);
            LaunchAttention(cachedQ, cachedK, cachedV, maskBuf, attn, batch, seqLen);

            LaunchGemmBiasResidualLayerNorm(attn, w.O.Handle, w.Bo.Handle, x, w.Ln1W.Handle, w.Ln1B.Handle, h, rows, hiddenDim, hiddenDim);
            LaunchGemm(SilkKernels.GemmGelu, h, w.W1.Handle, f1, w.B1.Handle, rows, hiddenDim, intermediateDim);
            LaunchGemmBiasResidualLayerNorm(f1, w.W2.Handle, w.B2.Handle, h, w.Ln2W.Handle, w.Ln2B.Handle, x, rows, intermediateDim, hiddenDim);
        }

        return rows;
    }

    void UploadClsIds(int batch, int seqLen)
    {
        if (cachedClsBatch == batch && cachedClsSeqLen == seqLen)
            return;

        var clsIds = new int[batch];
        for (int b = 0; b < batch; b++)
            clsIds[b] = b * seqLen;

        runtime.Upload(clsIdsBuf, clsIds.AsSpan(0, batch));
        cachedClsBatch = batch;
        cachedClsSeqLen = seqLen;
    }

    void EnsureQkvSubviews(int rows)
    {
        if (cachedQkvRows == rows && cachedQ != 0)
            return;

        if (cachedQ != 0)
        {
            runtime.Release(cachedQ);
            runtime.Release(cachedK);
            runtime.Release(cachedV);
        }

        cachedQ = runtime.CreateSubview(qkv, 0, rows * hiddenDim);
        cachedK = runtime.CreateSubview(qkv, rows * hiddenDim, rows * hiddenDim);
        cachedV = runtime.CreateSubview(qkv, 2 * rows * hiddenDim, rows * hiddenDim);
        cachedQkvRows = rows;
    }

    /// <summary>
    /// Releases resources used by this instance.
    /// </summary>
    public void Dispose()
    {
        if (cachedQ != 0)
        {
            runtime.Release(cachedQ);
            runtime.Release(cachedK);
            runtime.Release(cachedV);
            cachedQ = cachedK = cachedV = 0;
            cachedQkvRows = -1;
        }

        foreach (nint buffer in owned)
            runtime.Release(buffer);
        owned.Clear();
        if (ownsWeights)
            weights.Dispose();
    }

    // ── launch helpers ────────────────────────────────────────────

    void LaunchEmbedSum(int total, int includeTokenType)
        => SilkLauncher.EmbedSum(
            runtime, idsBuf, posIdsBuf,
            weights.WordEmb.Handle, weights.PosEmb.Handle, weights.TokenTypeEmb.Handle,
            x, total, hiddenDim, includeTokenType);

    void LaunchLayerNormResidual(nint a, nint b, nint gamma, nint beta, nint y, int rows, int cols)
        => SilkLauncher.LayerNormResidual(runtime, a, b, gamma, beta, y, rows, cols, eps);

    void LaunchGemmBiasResidualLayerNorm(nint a, nint b, nint bias, nint residual, nint gamma, nint beta, nint y, int aRows, int aCols, int bCols)
        => SilkLauncher.GemmBiasResidualLayerNorm(runtime, ChooseKernel(SilkKernels.GemmBiasResidualLayerNorm), a, b, bias, residual, gamma, beta, y, aRows, aCols, bCols, eps);

    /// <summary>
    /// Dispatches a Row4 epilogue GEMM over the <c>(ceil(aRows/16), ceil(bCols/64))</c> grid of
    /// 16×16 groups. <paramref name="qkvBlockWidth"/> is <c>gemm_row4_qkv</c>'s extra argument:
    /// it is <c>null</c> for <c>gemm_row4_bias</c> and <c>gemm_row4_gelu</c>, which take six.
    /// </summary>
    void LaunchGemm(string kernel, nint a, nint b, nint c, nint bias, int aRows, int aCols, int bCols, int? qkvBlockWidth = null)
        => SilkLauncher.GemmEpilogue(runtime, ChooseKernel(kernel), a, b, c, bias, aRows, aCols, bCols, qkvBlockWidth);

    string ChooseKernel(string kernel) => kernel switch
    {
        SilkKernels.GemmQkv => narrowBf16 ? SilkKernels.GemmQkvBf16 : narrowFp16 ? SilkKernels.GemmQkvF16 : kernel,
        SilkKernels.GemmBias => narrowBf16 ? SilkKernels.GemmBiasBf16 : narrowFp16 ? SilkKernels.GemmBiasF16 : kernel,
        SilkKernels.GemmGelu => narrowBf16 ? SilkKernels.GemmGeluBf16 : narrowFp16 ? SilkKernels.GemmGeluF16 : kernel,
        SilkKernels.GemmRelu => narrowBf16 ? SilkKernels.GemmReluBf16 : narrowFp16 ? SilkKernels.GemmReluF16 : kernel,
        SilkKernels.GemmBiasResidualLayerNorm => narrowBf16 ? SilkKernels.GemmBiasResidualLayerNormBf16 : narrowFp16 ? SilkKernels.GemmBiasResidualLayerNormF16 : kernel,
        _ => kernel,
    };

    void LaunchAttention(nint q, nint k, nint v, nint mask, nint output, int batch, int seqLen)
        => SilkLauncher.Attention(
            runtime, q, k, v, mask, output, batch, seqLen, numHeads, headDim, SilkKernels.GlobalAttentionBand, scale);

    void LaunchGather(nint output, nint table, nint ids, int hidden, int total)
        => SilkLauncher.Gather(runtime, table, ids, output, total, hidden);

    /// <summary>Allocates and registers a buffer for release in <see cref="Dispose"/>. The element
    /// count is bytes/4, so it is the same call for float and int payloads.</summary>
    nint Register(nint buffer)
    {
        owned.Add(buffer);
        return buffer;
    }
}
