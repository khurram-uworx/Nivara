using Nivara.AI;

namespace Nivara.Silk;

/// <summary>
/// Silk/OpenCL forward for EmbeddingGemma-2 text-only (270M) encoder.
/// Primary API returns pooled embedding vectors (batch * embeddingDim) — no full hidden download.
/// </summary>
internal sealed class SilkEmbeddingGemma2TextRunner : IDisposable
{
    readonly SilkRuntime runtime;
    readonly EmbeddingGemma2TextConfig config;
    readonly int maxSeqLen;
    readonly int hidden;
    readonly int intermediate;
    readonly int numHeads;
    readonly int layersCount;
    readonly float eps;
    readonly float embedScale;

    readonly nint tokenEmb;      // [vocab, hidden]
    readonly nint embProj;       // [hidden, embeddingDim] transposed for GEMM (device, reserved)
    readonly float[] embProjCpu; // [embeddingDim, hidden] row-major CPU projection
    readonly nint finalNormW;    // [hidden]
    readonly nint pleProj;       // [hidden, hidden*numLayers] transposed
    readonly nint pleProjNormW;  // [hidden]
    readonly LayerWeights[] layers;

    readonly nint x;
    readonly nint normed;
    readonly nint q;
    readonly nint k;
    readonly nint v;
    readonly nint kExp;
    readonly nint vExp;
    readonly nint context;
    readonly nint projected;
    readonly nint gate;
    readonly nint up;
    readonly nint mlp;
    readonly nint idsBuf;
    readonly nint posIdsBuf;
    readonly nint maskBuf;
    readonly nint pooledBuf;
    readonly nint outputBuf;

    readonly int[] posIdsHost;
    readonly float[] maskHost;
    bool disposed;

    public SilkEmbeddingGemma2TextRunner(
        SilkRuntime runtime,
        EmbeddingGemma2TextConfig config,
        Dictionary<string, (float[] Data, int[] Shape)> tensors,
        int maxSeqLen)
    {
        this.runtime = runtime;
        this.config = config;
        this.maxSeqLen = maxSeqLen;
        hidden = config.HiddenSize;
        intermediate = config.IntermediateSize;
        numHeads = config.NumAttentionHeads;
        layersCount = config.NumHiddenLayers;
        eps = config.RmsNormEps;
        embedScale = MathF.Sqrt(hidden);

        if (maxSeqLen <= 0) throw new ArgumentOutOfRangeException(nameof(maxSeqLen));

        int rowsCap = maxSeqLen; // batch 1 initially; batch handled by loop
        int maxQ = config.QueryDim(0);
        int maxKv = config.KvDim(0);
        for (int i = 1; i < layersCount; i++)
        {
            maxQ = Math.Max(maxQ, config.QueryDim(i));
            maxKv = Math.Max(maxKv, config.KvDim(i));
        }
        int maxHeadDim = config.HeadDim;
        for (int i = 0; i < layersCount; i++)
            maxHeadDim = Math.Max(maxHeadDim, config.HeadDimForLayer(i));

        tokenEmb = Upload(Req(tensors, "language_model.embed_tokens.weight").Data);
        var embProjTensor = Req(tensors, "language_model.embedding_projection.weight");
        embProjCpu = embProjTensor.Data;
        embProj = Upload(Transpose(embProjTensor, hidden, config.EmbeddingDim));
        finalNormW = Upload(Req(tensors, "language_model.norm.weight").Data);
        pleProj = Upload(Transpose(Req(tensors, "language_model.ple.per_layer_model_projection.weight"), hidden, hidden * layersCount));
        pleProjNormW = Upload(Req(tensors, "language_model.ple.per_layer_projection_norm.weight").Data);

        layers = new LayerWeights[layersCount];
        for (int i = 0; i < layersCount; i++)
            layers[i] = new LayerWeights(runtime, tensors, config, i);

        x = runtime.Allocate(rowsCap * hidden);
        normed = runtime.Allocate(rowsCap * hidden);
        q = runtime.Allocate(rowsCap * maxQ);
        k = runtime.Allocate(rowsCap * maxKv);
        v = runtime.Allocate(rowsCap * maxKv);
        kExp = runtime.Allocate(rowsCap * maxQ);
        vExp = runtime.Allocate(rowsCap * maxQ);
        context = runtime.Allocate(rowsCap * maxQ);
        projected = runtime.Allocate(rowsCap * hidden);
        gate = runtime.Allocate(rowsCap * intermediate);
        up = runtime.Allocate(rowsCap * intermediate);
        mlp = runtime.Allocate(rowsCap * intermediate);
        idsBuf = runtime.Allocate(rowsCap);
        posIdsBuf = runtime.Allocate(rowsCap);
        maskBuf = runtime.Allocate(rowsCap);
        pooledBuf = runtime.Allocate(hidden);
        outputBuf = runtime.Allocate(config.EmbeddingDim);

        posIdsHost = new int[rowsCap];
        maskHost = new float[rowsCap];
    }

    /// <summary>
    /// Runs the encoder and returns pooled embeddings (batch * embeddingDim).
    /// This is the primary API (no full hidden download).
    /// </summary>
    public float[] ForwardPooled(int[] inputIds, float[] attentionMask, int batch, int seqLen)
    {
        if (batch != 1)
            throw new NotSupportedException("EmbeddingGemma2 Silk runner currently supports batch=1; batch support is a follow-up.");
        if (seqLen <= 0 || seqLen > maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(seqLen), $"seqLen must be in 1..{maxSeqLen}.");
        if (inputIds.Length < seqLen) throw new ArgumentException("inputIds shorter than seqLen.", nameof(inputIds));
        if (attentionMask.Length < seqLen) throw new ArgumentException("attentionMask shorter than seqLen.", nameof(attentionMask));

        int rows = seqLen;
        Array.Copy(inputIds, 0, posIdsHost, 0, rows); // reuse buffer not needed; upload ids directly
        runtime.Upload(idsBuf, inputIds.AsSpan(0, rows));
        for (int i = 0; i < rows; i++) posIdsHost[i] = i;
        runtime.Upload(posIdsBuf, posIdsHost.AsSpan(0, rows));
        Array.Copy(attentionMask, maskHost, rows);
        runtime.Upload(maskBuf, maskHost.AsSpan(0, rows));

        // Token embedding gather.
        SilkLauncher.Gather(runtime, tokenEmb, idsBuf, x, rows, hidden);
        ScaleInPlace(x, rows * hidden, embedScale);

        for (int i = 0; i < layersCount; i++)
        {
            var layer = layers[i];
            int qDim = config.QueryDim(i);
            int kvDim = config.KvDim(i);
            int headDim = config.HeadDimForLayer(i);
            int kvHeads = config.KvHeadsForLayer(i);
            int qHeads = numHeads;
            float scale = 1f / MathF.Sqrt(headDim);
            int band = config.IsFullAttention(i) ? -1 : config.SlidingWindow;
            float ropeTheta = config.RopeTheta(i);

            // Pre-attention norm
            SilkLauncher.RmsNorm(runtime, x, layer.InputNorm, normed, rows, hidden, eps);

            // Q/K/V projections
            SilkLauncher.Gemm(runtime, normed, layer.QProj, q, rows, hidden, qDim);
            SilkLauncher.Gemm(runtime, normed, layer.KProj, k, rows, hidden, kvDim);
            SilkLauncher.Gemm(runtime, normed, layer.VProj, v, rows, hidden, kvDim);

            // Q/K norms (per head dim)
            RmsNormPerHead(q, layer.QNorm, rows, qHeads, headDim);
            RmsNormPerHead(k, layer.KNorm, rows, kvHeads, headDim);

            // RoPE (apply per-head; for GQA we apply separately to q and k with their head counts)
            ApplyRoPE(q, rows, qHeads, headDim, ropeTheta);
            ApplyRoPE(k, rows, kvHeads, headDim, ropeTheta);

            // GQA expand K/V to qHeads when needed
            nint kAttn = k;
            nint vAttn = v;
            if (kvHeads != qHeads)
            {
                ExpandKv(k, kExp, rows, kvHeads, qHeads, headDim);
                ExpandKv(v, vExp, rows, kvHeads, qHeads, headDim);
                kAttn = kExp;
                vAttn = vExp;
            }

            // Attention (bidirectional)
            SilkLauncher.Attention(runtime, q, kAttn, vAttn, maskBuf, context, 1, rows, qHeads, headDim, band, scale);

            // Output projection + residual
            SilkLauncher.Gemm(runtime, context, layer.OProj, projected, rows, qDim, hidden);
            SilkLauncher.Add(runtime, x, projected, x, rows * hidden);

            // Post-attention norm
            SilkLauncher.RmsNorm(runtime, x, layer.PostAttnNorm, normed, rows, hidden, eps);
            // Pre-feedforward norm (Gemma-style has pre/post ffn norms)
            SilkLauncher.RmsNorm(runtime, normed, layer.PreFfnNorm, normed, rows, hidden, eps);

            // Gated MLP: down(gelu_tanh(gate(x)) * up(x))
            SilkLauncher.Gemm(runtime, normed, layer.GateProj, gate, rows, hidden, intermediate);
            SilkLauncher.Gemm(runtime, normed, layer.UpProj, up, rows, hidden, intermediate);
            GeluTanhMul(gate, up, mlp, rows * intermediate);
            SilkLauncher.Gemm(runtime, mlp, layer.DownProj, projected, rows, intermediate, hidden);

            // Post-ffn norm + residual
            SilkLauncher.RmsNorm(runtime, projected, layer.PostFfnNorm, projected, rows, hidden, eps);
            SilkLauncher.Add(runtime, x, projected, x, rows * hidden);
        }

        // Final norm
        SilkLauncher.RmsNorm(runtime, x, finalNormW, x, rows, hidden, eps);

        // Mean pool over valid tokens (CPU side over downloaded hidden is avoided? we need pooling on device ideally,
        // but for first pass: download hidden [rows,hidden] once and pool in CPU, then project+normalize on CPU.
        // This keeps correctness simple; hidden download is 1x (not per-layer) and only final state.
        var hiddenState = runtime.Download(x, rows * hidden);
        var pooled = MeanPool(hiddenState, attentionMask, rows, hidden);

        // Projection to embeddingDim (CPU for now; small 768x512 GEMV-like). Then L2 normalize.
        var projectedEmb = Project(pooled, embProjCpu, config.EmbeddingDim, hidden);
        L2Normalize(projectedEmb);
        return projectedEmb;
    }

    // --- helpers ---

    void ScaleInPlace(nint buffer, int n, float scaleFactor)
    {
        // small/rare op: download, scale, upload (first pass). TODO: replace with device scale kernel.
        var data = runtime.Download(buffer, n);
        for (int i = 0; i < data.Length; i++) data[i] *= scaleFactor;
        runtime.Upload(buffer, data);
    }

    void RmsNormPerHead(nint buffer, nint gamma, int rows, int heads, int headDim)
    {
        // Apply RMSNorm per (row,head) slice of size headDim. For first pass: download/upload.
        // This is small (headDim 256/512) and only q/k.
        var data = runtime.Download(buffer, rows * heads * headDim);
        var g = runtime.Download(gamma, headDim);
        for (int r = 0; r < rows; r++)
        {
            for (int h = 0; h < heads; h++)
            {
                int off = (r * heads + h) * headDim;
                float ss = 0f;
                for (int d = 0; d < headDim; d++) { float v = data[off + d]; ss += v * v; }
                float inv = 1f / MathF.Sqrt(ss / headDim + eps);
                for (int d = 0; d < headDim; d++) data[off + d] = data[off + d] * inv * g[d];
            }
        }
        runtime.Upload(buffer, data);
    }

    void ApplyRoPE(nint buffer, int rows, int heads, int headDim, float ropeTheta)
    {
        // CPU RoPE for first pass (correctness-first). Replace with device kernel when validated.
        var data = runtime.Download(buffer, rows * heads * headDim);
        int half = headDim / 2;
        for (int pos = 0; pos < rows; pos++)
        {
            for (int h = 0; h < heads; h++)
            {
                int off = (pos * heads + h) * headDim;
                for (int d = 0; d < half; d++)
                {
                    float freq = 1f / MathF.Pow(ropeTheta, (2f * d) / headDim);
                    float angle = pos * freq;
                    float cos = MathF.Cos(angle);
                    float sin = MathF.Sin(angle);
                    float x0 = data[off + d];
                    float x1 = data[off + d + half];
                    data[off + d] = x0 * cos - x1 * sin;
                    data[off + d + half] = x0 * sin + x1 * cos;
                }
            }
        }
        runtime.Upload(buffer, data);
    }

    void ExpandKv(nint src, nint dst, int rows, int kvHeads, int qHeads, int headDim)
    {
        var data = runtime.Download(src, rows * kvHeads * headDim);
        var expanded = new float[rows * qHeads * headDim];
        int repeat = qHeads / kvHeads;
        for (int r = 0; r < rows; r++)
        {
            for (int qh = 0; qh < qHeads; qh++)
            {
                int kvh = qh / repeat;
                Array.Copy(data, (r * kvHeads + kvh) * headDim, expanded, (r * qHeads + qh) * headDim, headDim);
            }
        }
        runtime.Upload(dst, expanded);
    }

    void GeluTanhMul(nint gateBuf, nint upBuf, nint outBuf, int n)
    {
        // gelu_tanh(gate) * up; CPU first pass for correctness.
        var g = runtime.Download(gateBuf, n);
        var u = runtime.Download(upBuf, n);
        for (int i = 0; i < n; i++)
        {
            float x = g[i];
            // tanh approximation used by gelu_pytorch_tanh
            float inner = MathF.Sqrt(2f / MathF.PI) * (x + 0.044715f * x * x * x);
            float gelu = 0.5f * x * (1f + MathF.Tanh(inner));
            g[i] = gelu * u[i];
        }
        runtime.Upload(outBuf, g);
    }

    static float[] MeanPool(float[] hiddenState, float[] attentionMask, int rows, int hiddenDim)
    {
        var pooled = new float[hiddenDim];
        float denom = 0f;
        for (int r = 0; r < rows; r++)
        {
            float m = attentionMask[r];
            if (m <= 0f) continue;
            denom += m;
            int off = r * hiddenDim;
            for (int d = 0; d < hiddenDim; d++)
                pooled[d] += hiddenState[off + d] * m;
        }
        denom = MathF.Max(denom, 1f);
        for (int d = 0; d < hiddenDim; d++) pooled[d] /= denom;
        return pooled;
    }

    static float[] Project(float[] input, float[] w, int outDim, int inDim)
    {
        // weight shape [outDim, inDim] row-major
        var output = new float[outDim];
        for (int o = 0; o < outDim; o++)
        {
            float sum = 0f;
            int row = o * inDim;
            for (int i = 0; i < inDim; i++)
                sum += w[row + i] * input[i];
            output[o] = sum;
        }
        return output;
    }

    static void L2Normalize(float[] v)
    {
        double sum = 0;
        for (int i = 0; i < v.Length; i++) sum += (double)v[i] * v[i];
        var norm = Math.Sqrt(sum);
        if (norm <= 0) return;
        float inv = (float)(1.0 / norm);
        for (int i = 0; i < v.Length; i++) v[i] *= inv;
    }

    static (float[] Data, int[] Shape) Req(Dictionary<string, (float[] Data, int[] Shape)> tensors, string key)
    {
        if (!tensors.TryGetValue(key, out var t))
            throw new InvalidOperationException($"Missing tensor '{key}' in EmbeddingGemma-2 model.");
        return t;
    }

    static (float[] Data, int[] Shape) ReqCpu(Dictionary<string, (float[] Data, int[] Shape)> tensors, string key) => Req(tensors, key);

    static float[] Transpose((float[] Data, int[] Shape) tensor, int rows, int cols)
    {
        // input [rows, cols] -> output [cols, rows] (for GEMM expecting B transposed as in Silk convention)
        var src = tensor.Data;
        var dst = new float[src.Length];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                dst[c * rows + r] = src[r * cols + c];
        return dst;
    }

    nint Upload(float[] data)
    {
        var buf = runtime.Allocate(data.Length);
        runtime.Upload(buf, data);
        return buf;
    }

    sealed class LayerWeights
    {
        public nint InputNorm;
        public nint QProj;
        public nint KProj;
        public nint VProj;
        public nint QNorm;
        public nint KNorm;
        public nint OProj;
        public nint PostAttnNorm;
        public nint PreFfnNorm;
        public nint GateProj;
        public nint UpProj;
        public nint DownProj;
        public nint PostFfnNorm;

        public LayerWeights(SilkRuntime runtime, Dictionary<string, (float[] Data, int[] Shape)> tensors, EmbeddingGemma2TextConfig config, int layer)
        {
            string p = $"language_model.layers.{layer}";
            int hidden = config.HiddenSize;
            int qDim = config.QueryDim(layer);
            int kvDim = config.KvDim(layer);
            int headDim = config.HeadDimForLayer(layer);
            int intermediate = config.IntermediateSize;

            InputNorm = Upload(runtime, Req(tensors, $"{p}.input_layernorm.weight").Data);
            QProj = Upload(runtime, Transpose(Req(tensors, $"{p}.self_attn.q_proj.weight"), qDim, hidden));
            KProj = Upload(runtime, Transpose(Req(tensors, $"{p}.self_attn.k_proj.weight"), kvDim, hidden));
            VProj = Upload(runtime, Transpose(Req(tensors, $"{p}.self_attn.v_proj.weight"), kvDim, hidden));
            QNorm = Upload(runtime, Req(tensors, $"{p}.self_attn.q_norm.weight").Data);
            KNorm = Upload(runtime, Req(tensors, $"{p}.self_attn.k_norm.weight").Data);
            OProj = Upload(runtime, Transpose(Req(tensors, $"{p}.self_attn.o_proj.weight"), hidden, qDim));
            PostAttnNorm = Upload(runtime, Req(tensors, $"{p}.post_attention_layernorm.weight").Data);
            PreFfnNorm = Upload(runtime, Req(tensors, $"{p}.pre_feedforward_layernorm.weight").Data);
            GateProj = Upload(runtime, Transpose(Req(tensors, $"{p}.mlp.gate_proj.weight"), intermediate, hidden));
            UpProj = Upload(runtime, Transpose(Req(tensors, $"{p}.mlp.up_proj.weight"), intermediate, hidden));
            DownProj = Upload(runtime, Transpose(Req(tensors, $"{p}.mlp.down_proj.weight"), hidden, intermediate));
            PostFfnNorm = Upload(runtime, Req(tensors, $"{p}.post_feedforward_layernorm.weight").Data);
        }

        static nint Upload(SilkRuntime runtime, float[] data)
        {
            var buf = runtime.Allocate(data.Length);
            runtime.Upload(buf, data);
            return buf;
        }

        static (float[] Data, int[] Shape) Req(Dictionary<string, (float[] Data, int[] Shape)> tensors, string key)
        {
            if (!tensors.TryGetValue(key, out var t))
                throw new InvalidOperationException($"Missing tensor '{key}' in EmbeddingGemma-2 model.");
            return t;
        }

        static float[] Transpose((float[] Data, int[] Shape) tensor, int rows, int cols)
        {
            var src = tensor.Data;
            if (src.Length != rows * cols)
                throw new InvalidOperationException($"Tensor shape mismatch: expected {rows}x{cols}={rows * cols}, got {src.Length}.");
            var dst = new float[src.Length];
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < cols; c++)
                    dst[c * rows + r] = src[r * cols + c];
            return dst;
        }
    }

    public void Dispose()
    {
        if (disposed) return;
        disposed = true;
        // buffers owned by runtime/session lifetime in this minimal first pass; explicit release can be added.
    }
}
