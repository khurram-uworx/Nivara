using Nivara.AI;

namespace Nivara.Silk;

/// <summary>
/// EmbeddingGemma-2 text-only (270M) forward on Silk/OpenCL.
/// Default (<see cref="EmbeddingGemma2EmbeddingTableResidency.DeviceResident"/>) is full Silk:
/// GEMM, RMSNorm, RoPE, GQA attention, GELU-tanh, PLE slice/norm, per-head RMSNorm, multiply/scale,
/// masked mean-pool, embedding lookup + embed scale, and final L2 normalization run on device kernels.
/// The embedding table is uploaded to device at init (~vocab*hidden*4 bytes; ~768 MB f32 for the 270M
/// 262k-vocab model) so this mode trades higher device memory for a fully device-side forward path.
/// <see cref="EmbeddingGemma2EmbeddingTableResidency.HostResident"/> keeps the embedding table on host
/// and runs embedding lookup + embed scale and final L2 normalization on CPU (explicit memory-saving hybrid).
/// RoPE cos/sin tables are built once on CPU at init for maxSeqLen and uploaded/cached as device buffers.
/// Returns pooled 768-dim vectors only (no full hidden download API).
/// </summary>
internal sealed class SilkEmbeddingGemma2TextRunner : IDisposable
{
    readonly SilkRuntime? runtime;
    readonly EmbeddingGemma2CpuTextEncoder? cpu;
    readonly EmbeddingGemma2TextConfig config;
    readonly int maxSeqLen;
    readonly EmbeddingGemma2EmbeddingTableResidency residency;

    // Device weights/buffers (null when runtime unavailable)
    readonly DeviceWeights? dev;

    public SilkEmbeddingGemma2TextRunner(
        SilkRuntime? runtime,
        EmbeddingGemma2TextConfig config,
        Dictionary<string, (float[] Data, int[] Shape)> tensors,
        int maxSeqLen,
        EmbeddingGemma2EmbeddingTableResidency residency = EmbeddingGemma2EmbeddingTableResidency.DeviceResident)
    {
        this.runtime = runtime;
        this.config = config;
        this.maxSeqLen = maxSeqLen;
        this.residency = residency;

        if (runtime is null)
        {
            cpu = new EmbeddingGemma2CpuTextEncoder(config, tensors, maxSeqLen);
            return;
        }

        try
        {
            dev = new DeviceWeights(runtime, config, tensors, maxSeqLen, residency);
        }
        catch
        {
            dev?.Dispose();
            dev = null;
            throw;
        }
    }

    /// <summary>Returns pooled embeddings (batch * embeddingDim).</summary>
    public float[] ForwardPooled(int[] inputIds, float[] attentionMask, int batch, int seqLen)
    {
        ArgumentNullException.ThrowIfNull(inputIds);
        ArgumentNullException.ThrowIfNull(attentionMask);
        if (batch != 1)
            throw new NotSupportedException("EmbeddingGemma2 Silk runner currently supports batch=1 (pooled embedding path).");

        if (runtime is null || dev is null)
        {
            if (cpu is null)
                throw new InvalidOperationException("CPU reference encoder is unavailable for the no-runtime fallback path.");
            return cpu.ForwardPooled(inputIds, attentionMask, batch, seqLen);
        }

        return ForwardPooledDevice(inputIds, attentionMask, seqLen);
    }

    float[] ForwardPooledDevice(int[] inputIds, float[] attentionMask, int seqLen)
    {
        var rt = runtime!;
        var d = dev!;
        if (seqLen <= 0 || seqLen > maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(seqLen), $"seqLen must be in 1..{maxSeqLen}.");
        int hidden = config.HiddenSize;
        int rows = seqLen;
        float scale = MathF.Sqrt(hidden);

        // 1) Embedding lookup + embed scale.
        if (residency == EmbeddingGemma2EmbeddingTableResidency.DeviceResident)
        {
            rt.Upload(d.InputIds, inputIds.AsSpan(0, rows));
            SilkLauncher.Gather(rt, d.EmbedTokensTable, d.InputIds, d.X, rows * hidden, hidden);
            SilkLauncher.Scale(rt, d.X, d.X, scale, rows * hidden);
        }
        else
        {
            var x = new float[rows * hidden];
            for (int r = 0; r < rows; r++)
            {
                int token = inputIds[r];
                Array.Copy(d.EmbedTokensHost!, token * hidden, x, r * hidden, hidden);
                for (int i = 0; i < hidden; i++) x[r * hidden + i] *= scale;
            }
            rt.Upload(d.X, x);
        }

        // 2) PLE per-layer inputs: GEMM x(rows,hidden) @ pleProjT(hidden, layers*pleDim) = (rows,layers*pleDim)
        int pleDim = config.HiddenSizePerLayerInput;
        SilkLauncher.Gemm(rt, d.X, d.PleProjT, d.PleBuf, rows, hidden, config.NumHiddenLayers * pleDim);
        // Normalize each (row,layer) slice in place, then extract per-layer contiguous buffers.
        SilkLauncher.RmsNorm(rt, d.PleBuf, d.PleProjectionNorm, d.PleBuf, rows * config.NumHiddenLayers, pleDim, config.RmsNormEps);
        for (int layer = 0; layer < config.NumHiddenLayers; layer++)
            SilkLauncher.ExtractPleLayer(rt, d.PleBuf, d.PerLayerInputs[layer], rows, pleDim, config.NumHiddenLayers, layer);

        // 3) Transformer layers
        var posIds = new int[rows];
        for (int i = 0; i < rows; i++) posIds[i] = i;
        rt.Upload(d.PosIds, posIds);
        var maskF = attentionMask.Select(v => v > 0 ? 1f : 0f).ToArray();
        rt.Upload(d.Mask, maskF);

        for (int i = 0; i < config.NumHiddenLayers; i++)
        {
            RunLayer(d, i, rows);
        }

        // 4) Final norm
        SilkLauncher.RmsNorm(rt, d.X, d.FinalNorm, d.Tmp, rows, hidden, config.RmsNormEps);
        var finalHiddenBuf = d.Tmp;

        // 5) Mean pool on device over non-pad tokens.
        SilkLauncher.MaskedMeanPool(rt, finalHiddenBuf, d.Mask, d.PoolIn, rows, hidden);

        // 6) Embedding projection on device (1 x hidden) @ (hidden x embedDim)
        SilkLauncher.Gemm(rt, d.PoolIn, d.EmbeddingProjT, d.PoolOut, 1, hidden, config.EmbeddingDim);

        if (residency == EmbeddingGemma2EmbeddingTableResidency.DeviceResident)
        {
            SilkLauncher.L2Normalize(rt, d.PoolOut, d.PoolOut, 1, config.EmbeddingDim);
            return rt.Download(d.PoolOut, config.EmbeddingDim);
        }

        var projected = rt.Download(d.PoolOut, config.EmbeddingDim);
        double norm = 0;
        for (int i = 0; i < projected.Length; i++) norm += (double)projected[i] * projected[i];
        norm = Math.Sqrt(norm);
        if (norm > 0)
            for (int i = 0; i < projected.Length; i++) projected[i] = (float)(projected[i] / norm);
        return projected;
    }

    void RunLayer(DeviceWeights d, int layer, int rows)
    {
        var rt = runtime!;
        var w = d.Layers[layer];
        int hidden = config.HiddenSize;
        int qDim = config.NumAttentionHeads * config.HeadDimForLayer(layer);
        int kvDim = config.KvHeadsForLayer(layer) * config.HeadDimForLayer(layer);
        int headDim = config.HeadDimForLayer(layer);
        int qHeads = config.NumAttentionHeads;
        int kvHeads = config.KvHeadsForLayer(layer);

        // normed = RMSNorm(x)
        SilkLauncher.RmsNorm(rt, d.X, w.InputNorm, d.Normed, rows, hidden, config.RmsNormEps);

        // Q/K/V projections
        SilkLauncher.Gemm(rt, d.Normed, w.QProjT, d.Q, rows, hidden, qDim);
        SilkLauncher.Gemm(rt, d.Normed, w.KProjT, d.K, rows, hidden, kvDim);
        SilkLauncher.Gemm(rt, d.Normed, w.VProjT, d.V, rows, hidden, kvDim);

        // Per-head RMSNorm for Q and K (with scale). V norm no scale.
        ApplyPerHeadRmsNorm(rt, d.Q, w.QNorm, rows * qHeads, headDim, config.RmsNormEps);
        ApplyPerHeadRmsNorm(rt, d.K, w.KNorm, rows * kvHeads, headDim, config.RmsNormEps);
        ApplyPerHeadRmsNorm(rt, d.V, d.OnesHeadDim, rows * kvHeads, headDim, config.RmsNormEps);

        // RoPE on Q/K
        var (cos, sin) = GetRope(d, layer, rows, headDim);
        SilkLauncher.RotaryQk(rt, d.Q, d.K, d.PosIds, cos, sin, rows, qHeads, kvHeads, headDim, headDim / 2);

        // Attention (bidirectional GQA, sliding band for non-full layers)
        int band = config.IsFullAttention(layer) ? -1 : config.SlidingWindow;
        float attnScale = 1f; // EmbeddingGemma2 uses scaling=1.0 (no /sqrt(headDim) factor).
        SilkLauncher.BatchedGqaAttention(rt, d.Q, d.K, d.V, d.Mask, d.AttnOut, 1, rows, qHeads, kvHeads, headDim, band, attnScale);

        // O projection
        SilkLauncher.Gemm(rt, d.AttnOut, w.OProjT, d.AttnProj, rows, qDim, hidden);

        // post-attention norm + residual
        SilkLauncher.RmsNorm(rt, d.AttnProj, w.PostAttnNorm, d.Tmp, rows, hidden, config.RmsNormEps);
        SilkLauncher.Add(rt, d.X, d.Tmp, d.X, rows * hidden);

        // pre-ffn norm
        SilkLauncher.RmsNorm(rt, d.X, w.PreFfnNorm, d.Normed, rows, hidden, config.RmsNormEps);

        // MLP: gate/up -> gelu_tanh(gate)*up -> down
        SilkLauncher.Gemm(rt, d.Normed, w.GateProjT, d.Gate, rows, hidden, config.IntermediateSize);
        SilkLauncher.Gemm(rt, d.Normed, w.UpProjT, d.Up, rows, hidden, config.IntermediateSize);
        // gelu_tanh in-place on gate buffer via out=tmp2 then multiply
        SilkLauncher.GeluTanh(rt, d.Gate, d.Tmp2, rows * config.IntermediateSize);
        // multiply tmp2 * up -> gate (reuse gate as mul output) on CPU for now (small)
        MultiplyInPlaceDevice(rt, d.Tmp2, d.Up, d.Gate, rows * config.IntermediateSize);
        SilkLauncher.Gemm(rt, d.Gate, w.DownProjT, d.Down, rows, config.IntermediateSize, hidden);

        // post-ffn norm + residual
        SilkLauncher.RmsNorm(rt, d.Down, w.PostFfnNorm, d.Tmp, rows, hidden, config.RmsNormEps);
        SilkLauncher.Add(rt, d.X, d.Tmp, d.X, rows * hidden);

        // PLE block: gate_proj(x) -> gelu_tanh -> * per_layer_input -> proj_down -> norm -> residual
        SilkLauncher.Gemm(rt, d.X, w.PleGateProjT, d.PleGate, rows, hidden, pleDim());
        SilkLauncher.GeluTanh(rt, d.PleGate, d.Tmp2, rows * pleDim());
        MultiplyInPlaceDevice(rt, d.Tmp2, d.PerLayerInputs[layer], d.PleGate, rows * pleDim());
        SilkLauncher.Gemm(rt, d.PleGate, w.PleProjDownT, d.PleProjected, rows, pleDim(), hidden);
        SilkLauncher.RmsNorm(rt, d.PleProjected, w.PlePostNorm, d.Tmp, rows, hidden, config.RmsNormEps);
        SilkLauncher.Add(rt, d.X, d.Tmp, d.X, rows * hidden);

        // layer scalar
        if (MathF.Abs(w.LayerScalar - 1f) > 1e-6f)
            ScaleInPlaceDevice(rt, d.X, w.LayerScalar, rows * hidden);
    }

    int pleDim() => config.HiddenSizePerLayerInput;

    static void ApplyPerHeadRmsNorm(SilkRuntime rt, nint buffer, nint gamma, int rows, int cols, float eps)
    {
        // Per-head norm maps to the existing row-wise RMSNorm kernel: rows*heads rows of width headDim.
        // gamma is a device buffer of length headDim (ones for no-scale / V).
        SilkLauncher.RmsNorm(rt, buffer, gamma, buffer, rows, cols, eps);
    }

    static void MultiplyInPlaceDevice(SilkRuntime rt, nint a, nint b, nint dst, int n)
    {
        SilkLauncher.Mul(rt, a, b, dst, n);
    }

    static void ScaleInPlaceDevice(SilkRuntime rt, nint x, float scalar, int n)
    {
        SilkLauncher.Scale(rt, x, x, scalar, n);
    }

    (nint Cos, nint Sin) GetRope(DeviceWeights d, int layer, int rows, int headDim)
    {
        // RoPE tables are precomputed at init for maxSeqLen per (layer,headDim). The kernel indexes by
        // posIds[row] * (headDim/2) + i, so a maxSeqLen-sized table is valid for any rows <= maxSeqLen.
        if (rows > maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(rows), $"rows must be <= maxSeqLen ({maxSeqLen}).");

        var key = (layer, headDim);
        if (d.RopeCache.TryGetValue(key, out var cached))
            return cached;

        throw new InvalidOperationException($"Missing precomputed RoPE table for layer {layer}, headDim {headDim}.");
    }

    public void Dispose()
    {
        dev?.Dispose();
    }

    sealed class DeviceWeights : IDisposable
    {
        internal readonly SilkRuntime Rt;
        internal readonly float[]? EmbedTokensHost;
        internal readonly nint EmbedTokensTable;
        internal readonly nint InputIds;
        internal readonly nint X;
        internal readonly nint Tmp;
        internal readonly nint Tmp2;
        internal readonly nint Normed;
        internal readonly nint Q;
        internal readonly nint K;
        internal readonly nint V;
        internal readonly nint AttnOut;
        internal readonly nint AttnProj;
        internal readonly nint Gate;
        internal readonly nint Up;
        internal readonly nint Down;
        internal readonly nint PleBuf;
        internal readonly nint PleProjT;
        internal readonly nint PleProjectionNorm;
        internal readonly nint PleGate;
        internal readonly nint PleProjected;
        internal readonly nint PoolIn;
        internal readonly nint PoolOut;
        internal readonly nint EmbeddingProjT;
        internal readonly nint FinalNorm;
        internal readonly nint Mask;
        internal readonly nint PosIds;
        internal readonly nint OnesHeadDim;
        internal readonly nint[] PerLayerInputs;
        internal readonly LayerDevice[] Layers;
        internal readonly Dictionary<(int Layer, int HeadDim), (nint Cos, nint Sin)> RopeCache = new();
        internal readonly List<nint> Owned = new();

        public DeviceWeights(SilkRuntime rt, EmbeddingGemma2TextConfig config, Dictionary<string, (float[] Data, int[] Shape)> tensors, int maxSeqLen, EmbeddingGemma2EmbeddingTableResidency residency)
        {
            Rt = rt;
            var embedTokens = Req(tensors, "language_model.embed_tokens.weight").Data;
            if (residency == EmbeddingGemma2EmbeddingTableResidency.DeviceResident)
            {
                EmbedTokensTable = Upload(rt, embedTokens, Owned);
                EmbedTokensHost = null;
            }
            else
            {
                EmbedTokensHost = embedTokens;
                EmbedTokensTable = 0;
            }

            var perLayerProjectionNorm = Req(tensors, "language_model.ple.per_layer_projection_norm.weight").Data;

            int hidden = config.HiddenSize;
            int seq = maxSeqLen;
            int qMax = config.NumAttentionHeads * Enumerable.Range(0, config.NumHiddenLayers).Max(l => config.HeadDimForLayer(l));
            int kvMax = Enumerable.Range(0, config.NumHiddenLayers).Max(l => config.KvHeadsForLayer(l) * config.HeadDimForLayer(l));
            int inter = config.IntermediateSize;
            int ple = config.HiddenSizePerLayerInput;

            X = Alloc(rt, seq * hidden);
            Tmp = Alloc(rt, seq * Math.Max(hidden, inter));
            Tmp2 = Alloc(rt, seq * Math.Max(hidden, inter));
            Normed = Alloc(rt, seq * hidden);
            Q = Alloc(rt, seq * qMax);
            K = Alloc(rt, seq * kvMax);
            V = Alloc(rt, seq * kvMax);
            AttnOut = Alloc(rt, seq * qMax);
            AttnProj = Alloc(rt, seq * hidden);
            Gate = Alloc(rt, seq * inter);
            Up = Alloc(rt, seq * inter);
            Down = Alloc(rt, seq * hidden);
            PleBuf = Alloc(rt, seq * config.NumHiddenLayers * ple);
            PleProjT = Upload(rt, Transpose(Req(tensors, "language_model.ple.per_layer_model_projection.weight").Data, config.NumHiddenLayers * ple, hidden), Owned);
            PleProjectionNorm = Upload(rt, perLayerProjectionNorm, Owned);
            PleGate = Alloc(rt, seq * ple);
            PleProjected = Alloc(rt, seq * hidden);
            PoolIn = Alloc(rt, hidden);
            PoolOut = Alloc(rt, config.EmbeddingDim);
            EmbeddingProjT = Upload(rt, Transpose(Req(tensors, "language_model.embedding_projection.weight").Data, config.EmbeddingDim, hidden), Owned);
            FinalNorm = Upload(rt, Req(tensors, "language_model.norm.weight").Data, Owned);
            Mask = Alloc(rt, seq);
            PosIds = AllocInt(rt, seq);
            InputIds = residency == EmbeddingGemma2EmbeddingTableResidency.DeviceResident ? AllocInt(rt, seq) : 0;

            int maxHeadDim = Enumerable.Range(0, config.NumHiddenLayers).Max(l => config.HeadDimForLayer(l));
            var ones = new float[maxHeadDim];
            Array.Fill(ones, 1f);
            OnesHeadDim = Upload(rt, ones, Owned);

            PerLayerInputs = new nint[config.NumHiddenLayers];
            for (int i = 0; i < config.NumHiddenLayers; i++)
                PerLayerInputs[i] = Alloc(rt, seq * ple);

            Layers = new LayerDevice[config.NumHiddenLayers];
            for (int i = 0; i < config.NumHiddenLayers; i++)
                Layers[i] = new LayerDevice(rt, config, tensors, i, Owned);

            PrecomputeRope(rt, config, maxSeqLen);
        }

        void PrecomputeRope(SilkRuntime rt, EmbeddingGemma2TextConfig config, int maxSeqLen)
        {
            // Build cos/sin for positions 0..maxSeqLen-1 once per distinct (layer, headDim). The rotary kernel
            // indexes by posIds[row] * (headDim/2) + i, so this table is valid for any seqLen <= maxSeqLen.
            for (int layer = 0; layer < config.NumHiddenLayers; layer++)
            {
                int headDim = config.HeadDimForLayer(layer);
                var key = (layer, headDim);
                if (RopeCache.ContainsKey(key))
                    continue;

                int half = headDim / 2;
                var cos = new float[maxSeqLen * half];
                var sin = new float[maxSeqLen * half];
                double theta = config.RopeTheta(layer);
                for (int pos = 0; pos < maxSeqLen; pos++)
                {
                    for (int i = 0; i < half; i++)
                    {
                        float freq = 1f / MathF.Pow((float)theta, (2f * i) / headDim);
                        float angle = pos * freq;
                        cos[pos * half + i] = MathF.Cos(angle);
                        sin[pos * half + i] = MathF.Sin(angle);
                    }
                }

                var cosBuf = rt.Allocate(cos.Length);
                var sinBuf = rt.Allocate(sin.Length);
                rt.Upload(cosBuf, cos);
                rt.Upload(sinBuf, sin);
                RopeCache[key] = (cosBuf, sinBuf);
                Owned.Add(cosBuf);
                Owned.Add(sinBuf);
            }
        }

        nint Alloc(SilkRuntime rt, int floats) { var h = rt.Allocate(floats); Owned.Add(h); return h; }
        nint AllocInt(SilkRuntime rt, int count) { var h = rt.Allocate(count); Owned.Add(h); return h; }
        static nint Upload(SilkRuntime rt, float[] data, List<nint> owned) { var h = rt.Allocate(data.Length); rt.Upload(h, data); owned.Add(h); return h; }

        static (float[] Data, int[] Shape) Req(Dictionary<string, (float[] Data, int[] Shape)> tensors, string key)
        {
            if (!tensors.TryGetValue(key, out var t))
                throw new InvalidOperationException($"Missing tensor '{key}'.");
            return t;
        }

        static float[] Transpose(float[] src, int rows, int cols)
        {
            var dst = new float[src.Length];
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < cols; c++)
                    dst[c * rows + r] = src[r * cols + c];
            return dst;
        }

        public void Dispose()
        {
            foreach (var h in Owned) Rt.Release(h);
            Owned.Clear();
        }
    }

    sealed class LayerDevice
    {
        internal readonly nint InputNorm;
        internal readonly nint PostAttnNorm;
        internal readonly nint PreFfnNorm;
        internal readonly nint PostFfnNorm;
        internal readonly nint QNorm;
        internal readonly nint KNorm;
        internal readonly nint QProjT;
        internal readonly nint KProjT;
        internal readonly nint VProjT;
        internal readonly nint OProjT;
        internal readonly nint GateProjT;
        internal readonly nint UpProjT;
        internal readonly nint DownProjT;
        internal readonly nint PleGateProjT;
        internal readonly nint PleProjDownT;
        internal readonly nint PlePostNorm;
        internal readonly float LayerScalar;

        public LayerDevice(SilkRuntime rt, EmbeddingGemma2TextConfig config, Dictionary<string, (float[] Data, int[] Shape)> tensors, int layer, List<nint> owned)
        {
            string p = $"language_model.layers.{layer}.";
            InputNorm = Up(rt, tensors, p + "input_layernorm.weight", owned);
            PostAttnNorm = Up(rt, tensors, p + "post_attention_layernorm.weight", owned);
            PreFfnNorm = Up(rt, tensors, p + "pre_feedforward_layernorm.weight", owned);
            PostFfnNorm = Up(rt, tensors, p + "post_feedforward_layernorm.weight", owned);
            QNorm = Up(rt, tensors, p + "self_attn.q_norm.weight", owned);
            KNorm = Up(rt, tensors, p + "self_attn.k_norm.weight", owned);
            QProjT = UpT(rt, tensors, p + "self_attn.q_proj.weight", owned);
            KProjT = UpT(rt, tensors, p + "self_attn.k_proj.weight", owned);
            VProjT = UpT(rt, tensors, p + "self_attn.v_proj.weight", owned);
            OProjT = UpT(rt, tensors, p + "self_attn.o_proj.weight", owned);
            GateProjT = UpT(rt, tensors, p + "mlp.gate_proj.weight", owned);
            UpProjT = UpT(rt, tensors, p + "mlp.up_proj.weight", owned);
            DownProjT = UpT(rt, tensors, p + "mlp.down_proj.weight", owned);
            PleGateProjT = UpT(rt, tensors, p + "ple_block.per_layer_input_gate.weight", owned);
            PleProjDownT = UpT(rt, tensors, p + "ple_block.per_layer_projection.weight", owned);
            PlePostNorm = Up(rt, tensors, p + "ple_block.post_per_layer_input_norm.weight", owned);
            LayerScalar = Req(tensors, p + "layer_scalar").Data[0];
        }

        static nint Up(SilkRuntime rt, Dictionary<string, (float[] Data, int[] Shape)> tensors, string key, List<nint> owned)
        { var d = Req(tensors, key).Data; var h = rt.Allocate(d.Length); rt.Upload(h, d); owned.Add(h); return h; }
        static nint UpT(SilkRuntime rt, Dictionary<string, (float[] Data, int[] Shape)> tensors, string key, List<nint> owned)
        {
            var t = Req(tensors, key);
            int rows = t.Shape[0]; int cols = t.Shape[1];
            var tr = new float[t.Data.Length];
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < cols; c++)
                    tr[c * rows + r] = t.Data[r * cols + c];
            var h = rt.Allocate(tr.Length); rt.Upload(h, tr); owned.Add(h); return h;
        }
        static (float[] Data, int[] Shape) Req(Dictionary<string, (float[] Data, int[] Shape)> tensors, string key)
        {
            if (!tensors.TryGetValue(key, out var t)) throw new InvalidOperationException($"Missing tensor '{key}'.");
            return t;
        }
    }

    static (float[] Data, int[] Shape) Req(Dictionary<string, (float[] Data, int[] Shape)> tensors, string key)
    {
        if (!tensors.TryGetValue(key, out var t)) throw new InvalidOperationException($"Missing tensor '{key}'.");
        return t;
    }
}
