namespace Nivara.Silk;

/// <summary>
/// NivaraGpt batched causal transformer forward through Silk/OpenCL kernels (F32).
/// Mirrors NivaraGptModel: learned token+position embeddings, no-bias Q/K/V/O and MLP projections,
/// GELU MLP, RMSNorm or LayerNorm-no-affine per block, final RMSNorm, tied or untied LM head.
/// </summary>
sealed class SilkNivaraGptGpuRunner : IDisposable
{
    readonly SilkRuntime runtime;
    readonly NivaraGptConfig config;
    readonly int hiddenDim;
    readonly int intermediateDim;
    readonly int numHeads;
    readonly int headDim;
    readonly int vocabSize;
    readonly int seqCap;
    readonly float eps;
    readonly float scale;
    readonly bool useRmsNorm;
    readonly bool weightTying;

    readonly nint tokEmb;
    readonly nint posEmb;
    readonly nint lmHeadW;
    readonly nint normGamma;
    readonly nint normBeta;
    readonly LayerWeights[] layers;

    readonly nint[] kCache;
    readonly nint[] vCache;
    int cachedLen;

    SilkRuntime.SilkBuffer x;
    SilkRuntime.SilkBuffer normed;
    SilkRuntime.SilkBuffer q;
    SilkRuntime.SilkBuffer k;
    SilkRuntime.SilkBuffer v;
    SilkRuntime.SilkBuffer context;
    SilkRuntime.SilkBuffer projected;
    SilkRuntime.SilkBuffer gate;
    SilkRuntime.SilkBuffer posBuf;
    SilkRuntime.SilkBuffer idsBuf;
    SilkRuntime.SilkBuffer posIdsBuf;

    int[]? posIdHost;

    public SilkNivaraGptGpuRunner(
        SilkRuntime runtime,
        NivaraGptConfig config,
        Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(tensors);

        this.runtime = runtime;
        this.config = config;
        hiddenDim = config.HiddenSize;
        intermediateDim = 4 * hiddenDim;
        numHeads = config.NumAttentionHeads;
        headDim = hiddenDim / numHeads;
        vocabSize = config.VocabSize;
        seqCap = config.MaxSeqLen;
        eps = config.NormEps;
        scale = 1f / MathF.Sqrt(headDim);
        useRmsNorm = config.NormType == NivaraGptNormType.RMSNorm;
        weightTying = config.WeightTying;

        runtime.EnsureAttentionLocalMemory(headDim);

        try
        {
            tokEmb = UploadPlain(tensors, "tok_emb.weight");
            posEmb = UploadPlain(tensors, "pos_emb.weight");

            lmHeadW = runtime.Allocate(hiddenDim * vocabSize);
            runtime.Upload(lmHeadW, WeightLayout.Transposed(tensors, weightTying ? "tok_emb.weight" : "lm_head.weight", "NivaraGpt"));

            var ones = new float[hiddenDim];
            Array.Fill(ones, 1f);
            normGamma = runtime.Allocate(hiddenDim);
            runtime.Upload(normGamma, ones);
            normBeta = runtime.Allocate(hiddenDim);
            runtime.Upload(normBeta, new float[hiddenDim]);

            layers = new LayerWeights[config.NumHiddenLayers];
            for (int i = 0; i < layers.Length; i++)
                layers[i] = new LayerWeights(this, tensors, i);

            kCache = new nint[config.NumHiddenLayers];
            vCache = new nint[config.NumHiddenLayers];
            for (int i = 0; i < config.NumHiddenLayers; i++)
            {
                kCache[i] = runtime.Allocate(seqCap * hiddenDim);
                vCache[i] = runtime.Allocate(seqCap * hiddenDim);
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public string DeviceName => runtime.DeviceName;
    public string DeviceDescription => runtime.DeviceDescription;

    public float[] ForwardPrefill(int[] tokenIds)
    {
        int seqLen = tokenIds.Length;
        if (seqLen <= 0) throw new ArgumentOutOfRangeException(nameof(tokenIds));
        if (seqLen > seqCap) throw new ArgumentOutOfRangeException(nameof(tokenIds), $"seqLen {seqLen} exceeds {seqCap}.");
        cachedLen = 0;
        EnsureWorkspace(seqLen);

        if (posIdHost is null || posIdHost.Length < seqLen) posIdHost = new int[seqLen];
        for (int p = 0; p < seqLen; p++) posIdHost[p] = p;

        runtime.Upload(idsBuf.Handle, tokenIds.AsSpan(0, seqLen));
        runtime.Upload(posIdsBuf.Handle, posIdHost.AsSpan(0, seqLen));

        SilkLauncher.Gather(runtime, tokEmb, idsBuf.Handle, x.Handle, seqLen * hiddenDim, hiddenDim);
        SilkLauncher.Gather(runtime, posEmb, posIdsBuf.Handle, posBuf.Handle, seqLen * hiddenDim, hiddenDim);
        SilkLauncher.Add(runtime, x.Handle, posBuf.Handle, x.Handle, seqLen * hiddenDim);

        for (int li = 0; li < layers.Length; li++)
        {
            LayerWeights w = layers[li];
            Norm(x.Handle, normed.Handle, seqLen);

            SilkLauncher.Gemm(runtime, normed.Handle, w.Wq, q.Handle, seqLen, hiddenDim, hiddenDim);
            SilkLauncher.Gemm(runtime, normed.Handle, w.Wk, k.Handle, seqLen, hiddenDim, hiddenDim);
            SilkLauncher.Gemm(runtime, normed.Handle, w.Wv, v.Handle, seqLen, hiddenDim, hiddenDim);

            runtime.CopyBuffer(k.Handle, kCache[li], 0, 0, seqLen * hiddenDim);
            runtime.CopyBuffer(v.Handle, vCache[li], 0, 0, seqLen * hiddenDim);

            SilkLauncher.CausalGqaAttention(runtime, q.Handle, k.Handle, v.Handle, context.Handle, seqLen, numHeads, numHeads, headDim, scale);
            SilkLauncher.Gemm(runtime, context.Handle, w.Wo, projected.Handle, seqLen, hiddenDim, hiddenDim);
            SilkLauncher.Add(runtime, x.Handle, projected.Handle, x.Handle, seqLen * hiddenDim);

            Norm(x.Handle, normed.Handle, seqLen);
            SilkLauncher.GemmEpilogue(runtime, SilkKernels.GemmGelu, normed.Handle, w.Wfc1, gate.Handle, w.ZeroBiasIntermediate, seqLen, hiddenDim, intermediateDim);
            SilkLauncher.GemmEpilogue(runtime, SilkKernels.GemmBias, gate.Handle, w.Wfc2, projected.Handle, w.ZeroBiasHidden, seqLen, intermediateDim, hiddenDim);
            SilkLauncher.Add(runtime, x.Handle, projected.Handle, x.Handle, seqLen * hiddenDim);
        }

        SilkLauncher.RmsNorm(runtime, x.Handle, normGamma, normed.Handle, seqLen, hiddenDim, eps);

        nint lastRowView = runtime.CreateSubview(normed.Handle, (seqLen - 1) * hiddenDim, hiddenDim);
        nint logitsBuf = runtime.Allocate(vocabSize);
        SilkLauncher.Gemm(runtime, lastRowView, lmHeadW, logitsBuf, 1, hiddenDim, vocabSize);
        var logits = runtime.Download(logitsBuf, vocabSize);
        runtime.Release(logitsBuf);
        runtime.Release(lastRowView);

        cachedLen = seqLen;
        return logits;
    }

    public float[] ForwardCached(int tokenId, int position)
    {
        if (position < 0) throw new ArgumentOutOfRangeException(nameof(position));
        if (position + 1 > seqCap) throw new ArgumentOutOfRangeException(nameof(position));
        EnsureWorkspace(1);

        if (posIdHost is null || posIdHost.Length < 1) posIdHost = new int[1];
        posIdHost[0] = position;

        runtime.Upload(idsBuf.Handle, new int[] { tokenId });
        runtime.Upload(posIdsBuf.Handle, posIdHost.AsSpan(0, 1));

        SilkLauncher.Gather(runtime, tokEmb, idsBuf.Handle, x.Handle, hiddenDim, hiddenDim);
        SilkLauncher.Gather(runtime, posEmb, posIdsBuf.Handle, posBuf.Handle, hiddenDim, hiddenDim);
        SilkLauncher.Add(runtime, x.Handle, posBuf.Handle, x.Handle, hiddenDim);

        for (int li = 0; li < layers.Length; li++)
        {
            LayerWeights w = layers[li];
            Norm(x.Handle, normed.Handle, 1);

            SilkLauncher.Gemm(runtime, normed.Handle, w.Wq, q.Handle, 1, hiddenDim, hiddenDim);
            SilkLauncher.Gemm(runtime, normed.Handle, w.Wk, k.Handle, 1, hiddenDim, hiddenDim);
            SilkLauncher.Gemm(runtime, normed.Handle, w.Wv, v.Handle, 1, hiddenDim, hiddenDim);

            runtime.CopyBuffer(k.Handle, kCache[li], 0, position * hiddenDim, hiddenDim);
            runtime.CopyBuffer(v.Handle, vCache[li], 0, position * hiddenDim, hiddenDim);

            int kvLen = position + 1;
            SilkLauncher.DecodeGqaAttentionOproj(runtime, q.Handle, kCache[li], vCache[li], context.Handle, w.Wo, x.Handle, x.Handle, kvLen, numHeads, numHeads, headDim, hiddenDim, hiddenDim, scale);

            Norm(x.Handle, normed.Handle, 1);
            SilkLauncher.GemmEpilogue(runtime, SilkKernels.GemmGelu, normed.Handle, w.Wfc1, gate.Handle, w.ZeroBiasIntermediate, 1, hiddenDim, intermediateDim);
            SilkLauncher.GemmEpilogue(runtime, SilkKernels.GemmBias, gate.Handle, w.Wfc2, projected.Handle, w.ZeroBiasHidden, 1, intermediateDim, hiddenDim);
            SilkLauncher.Add(runtime, x.Handle, projected.Handle, x.Handle, hiddenDim);
        }

        SilkLauncher.RmsNorm(runtime, x.Handle, normGamma, normed.Handle, 1, hiddenDim, eps);
        nint logitsBuf = runtime.Allocate(vocabSize);
        SilkLauncher.Gemm(runtime, normed.Handle, lmHeadW, logitsBuf, 1, hiddenDim, vocabSize);
        var logits = runtime.Download(logitsBuf, vocabSize);
        runtime.Release(logitsBuf);
        if (position + 1 > cachedLen) cachedLen = position + 1;
        return logits;
    }

    public void ResetCache() => cachedLen = 0;
    public int CachedLength => cachedLen;

    void Norm(nint src, nint dst, int rows)
    {
        if (useRmsNorm)
            SilkLauncher.RmsNorm(runtime, src, normGamma, dst, rows, hiddenDim, eps);
        else
            SilkLauncher.LayerNorm(runtime, src, normGamma, normBeta, dst, rows, hiddenDim, eps);
    }

    void EnsureWorkspace(int seqLen)
    {
        int rows = seqLen;
        x = runtime.Ensure(x, rows * hiddenDim);
        normed = runtime.Ensure(normed, rows * hiddenDim);
        q = runtime.Ensure(q, rows * hiddenDim);
        k = runtime.Ensure(k, rows * hiddenDim);
        v = runtime.Ensure(v, rows * hiddenDim);
        context = runtime.Ensure(context, rows * hiddenDim);
        projected = runtime.Ensure(projected, rows * hiddenDim);
        gate = runtime.Ensure(gate, rows * intermediateDim);
        posBuf = runtime.Ensure(posBuf, rows * hiddenDim);
        idsBuf = runtime.Ensure(idsBuf, rows);
        posIdsBuf = runtime.Ensure(posIdsBuf, rows);
    }

    nint UploadPlain(Dictionary<string, (float[] Data, int[] Shape)> tensors, string key)
    {
        var t = WeightLayout.Req(tensors, key, "NivaraGpt");
        nint buf = runtime.Allocate(t.Data.Length);
        runtime.Upload(buf, t.Data);
        return buf;
    }

    public void Dispose()
    {
        foreach (var l in layers ?? Array.Empty<LayerWeights>()) l.Dispose(runtime);
        if (kCache != null) foreach (var b in kCache) runtime.Release(b);
        if (vCache != null) foreach (var b in vCache) runtime.Release(b);
        if (tokEmb != 0) runtime.Release(tokEmb);
        if (posEmb != 0) runtime.Release(posEmb);
        if (lmHeadW != 0) runtime.Release(lmHeadW);
        if (normGamma != 0) runtime.Release(normGamma);
        if (normBeta != 0) runtime.Release(normBeta);
    }

    sealed class LayerWeights
    {
        public readonly nint Wq, Wk, Wv, Wo;
        public readonly nint Wfc1, Wfc2;
        public readonly nint ZeroBiasIntermediate;
        public readonly nint ZeroBiasHidden;

        public LayerWeights(SilkNivaraGptGpuRunner owner, Dictionary<string, (float[] Data, int[] Shape)> tensors, int i)
        {
            string p = $"layers.{i}.";
            Wq = UploadT(owner, tensors, p + "q_proj.weight");
            Wk = UploadT(owner, tensors, p + "k_proj.weight");
            Wv = UploadT(owner, tensors, p + "v_proj.weight");
            Wo = UploadT(owner, tensors, p + "o_proj.weight");
            Wfc1 = UploadT(owner, tensors, p + "mlp_fc1.weight");
            Wfc2 = UploadT(owner, tensors, p + "mlp_fc2.weight");

            ZeroBiasIntermediate = owner.runtime.Allocate(owner.intermediateDim);
            owner.runtime.Upload(ZeroBiasIntermediate, new float[owner.intermediateDim]);
            ZeroBiasHidden = owner.runtime.Allocate(owner.hiddenDim);
            owner.runtime.Upload(ZeroBiasHidden, new float[owner.hiddenDim]);
        }

        static nint UploadT(SilkNivaraGptGpuRunner owner, Dictionary<string, (float[] Data, int[] Shape)> tensors, string key)
        {
            var data = WeightLayout.Transposed(tensors, key, "NivaraGpt");
            nint buf = owner.runtime.Allocate(data.Length);
            owner.runtime.Upload(buf, data);
            return buf;
        }

        public void Dispose(SilkRuntime rt)
        {
            rt.Release(Wq); rt.Release(Wk); rt.Release(Wv); rt.Release(Wo);
            rt.Release(Wfc1); rt.Release(Wfc2);
            rt.Release(ZeroBiasIntermediate); rt.Release(ZeroBiasHidden);
        }
    }
}

/// <summary>
/// Config for the NivaraGpt-native Silk runner.
/// </summary>
public sealed record NivaraGptConfig
{
    /// <summary>Gets or sets hidden size.</summary>
    public int HiddenSize { get; init; } = 96;
    /// <summary>Gets or sets number of hidden layers.</summary>
    public int NumHiddenLayers { get; init; } = 2;
    /// <summary>Gets or sets number of attention heads.</summary>
    public int NumAttentionHeads { get; init; } = 4;
    /// <summary>Gets or sets vocabulary size.</summary>
    public int VocabSize { get; init; } = 256;
    /// <summary>Gets or sets max sequence length.</summary>
    public int MaxSeqLen { get; init; } = 64;
    /// <summary>Gets or sets norm epsilon.</summary>
    public float NormEps { get; init; } = 1e-5f;
    /// <summary>Gets or sets block norm type.</summary>
    public NivaraGptNormType NormType { get; init; } = NivaraGptNormType.RMSNorm;
    /// <summary>Gets or sets whether token embedding and LM head weights are tied.</summary>
    public bool WeightTying { get; init; } = true;
    /// <summary>Gets or sets dropout (informational for native runner; training path may be CPU).</summary>
    public float Dropout { get; init; }
}

/// <summary>Normalization type for NivaraGpt-native Silk path.</summary>
public enum NivaraGptNormType
{
    /// <summary>RMSNorm.</summary>
    RMSNorm,
    /// <summary>LayerNorm (no affine).</summary>
    LayerNorm
}
