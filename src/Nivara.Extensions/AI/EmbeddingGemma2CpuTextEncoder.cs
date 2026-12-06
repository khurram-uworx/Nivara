namespace Nivara.AI;

/// <summary>
/// CPU reference forward for EmbeddingGemma-2 text-only (270M) encoder.
/// Preserves correctness-first math; used as reference/fallback while Silk kernels are brought up.
/// </summary>
internal sealed class EmbeddingGemma2CpuTextEncoder
{
    readonly EmbeddingGemma2TextConfig config;
    readonly int maxSeqLen;
    readonly int hidden;
    readonly int intermediate;
    readonly int numHeads;
    readonly int layersCount;
    readonly float eps;
    readonly float embedScale;

    readonly float[] tokenEmb;
    readonly float[] embProj;
    readonly float[] finalNormW;
    readonly float[] pleProj;
    readonly float[] pleProjNormW;
    readonly LayerWeights[] layers;

    public EmbeddingGemma2CpuTextEncoder(
        EmbeddingGemma2TextConfig config,
        Dictionary<string, (float[] Data, int[] Shape)> tensors,
        int maxSeqLen)
    {
        this.config = config;
        this.maxSeqLen = maxSeqLen;
        hidden = config.HiddenSize;
        intermediate = config.IntermediateSize;
        numHeads = config.NumAttentionHeads;
        layersCount = config.NumHiddenLayers;
        eps = config.RmsNormEps;
        embedScale = MathF.Sqrt(hidden);

        if (maxSeqLen <= 0) throw new ArgumentOutOfRangeException(nameof(maxSeqLen));

        tokenEmb = Req(tensors, "language_model.embed_tokens.weight").Data;
        embProj = Req(tensors, "language_model.embedding_projection.weight").Data;
        finalNormW = Req(tensors, "language_model.norm.weight").Data;
        pleProj = Req(tensors, "language_model.ple.per_layer_model_projection.weight").Data;
        pleProjNormW = Req(tensors, "language_model.ple.per_layer_projection_norm.weight").Data;

        layers = new LayerWeights[layersCount];
        for (int i = 0; i < layersCount; i++)
            layers[i] = new LayerWeights(tensors, config, i);
    }

    public int EmbeddingDimension => config.EmbeddingDim;
    public int MaxSeqLen => maxSeqLen;

    public float[] ForwardPooled(int[] inputIds, float[] attentionMask, int batch, int seqLen)
    {
        if (batch != 1)
            throw new NotSupportedException("EmbeddingGemma2 CPU encoder currently supports batch=1; batch support is a follow-up.");
        if (seqLen <= 0 || seqLen > maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(seqLen), $"seqLen must be in 1..{maxSeqLen}.");
        if (inputIds.Length < seqLen) throw new ArgumentException("inputIds shorter than seqLen.", nameof(inputIds));
        if (attentionMask.Length < seqLen) throw new ArgumentException("attentionMask shorter than seqLen.", nameof(attentionMask));

        int rows = seqLen;
        int pleDim = config.HiddenSizePerLayerInput;

        var x = new float[rows * hidden];
        for (int r = 0; r < rows; r++)
        {
            int tok = inputIds[r];
            Array.Copy(tokenEmb, tok * hidden, x, r * hidden, hidden);
            for (int d = 0; d < hidden; d++) x[r * hidden + d] *= embedScale;
        }

        var perLayerInputs = ComputePle(x, rows, pleDim);

        for (int i = 0; i < layersCount; i++)
        {
            var layer = layers[i];
            int qDim = config.QueryDim(i);
            int kvDim = config.KvDim(i);
            int headDim = config.HeadDimForLayer(i);
            int kvHeads = config.KvHeadsForLayer(i);
            int qHeads = numHeads;
            float ropeTheta = config.RopeTheta(i);
            bool fullAttn = config.IsFullAttention(i);
            int slidingWindow = config.SlidingWindow;

            var normed = RmsNorm(x, layer.InputNorm, rows, hidden);
            var q = MatMul(normed, layer.QProj, rows, hidden, qDim);
            var k = MatMul(normed, layer.KProj, rows, hidden, kvDim);
            var v = MatMul(normed, layer.VProj, rows, hidden, kvDim);

            RmsNormPerHead(q, layer.QNorm, rows, qHeads, headDim, withScale: true);
            RmsNormPerHead(k, layer.KNorm, rows, kvHeads, headDim, withScale: true);
            RmsNormPerHead(v, null, rows, kvHeads, headDim, withScale: false);

            ApplyRoPE(q, rows, qHeads, headDim, ropeTheta);
            ApplyRoPE(k, rows, kvHeads, headDim, ropeTheta);

            var attn = Attention(q, k, v, attentionMask, rows, qHeads, kvHeads, headDim, fullAttn, slidingWindow);
            var projected = MatMul(attn, layer.OProj, rows, qDim, hidden);
            var postAttn = RmsNorm(projected, layer.PostAttnNorm, rows, hidden);
            for (int n = 0; n < x.Length; n++) x[n] = x[n] + postAttn[n];

            var ffnNorm = RmsNorm(x, layer.PreFfnNorm, rows, hidden);
            var gateOut = MatMul(ffnNorm, layer.GateProj, rows, hidden, intermediate);
            var upOut = MatMul(ffnNorm, layer.UpProj, rows, hidden, intermediate);
            for (int n = 0; n < gateOut.Length; n++) gateOut[n] = GeluTanh(gateOut[n]) * upOut[n];
            var down = MatMul(gateOut, layer.DownProj, rows, intermediate, hidden);
            var postFfn = RmsNorm(down, layer.PostFfnNorm, rows, hidden);
            for (int n = 0; n < x.Length; n++) x[n] = x[n] + postFfn[n];

            ApplyPleBlock(x, perLayerInputs, i, rows, pleDim, layer);

            float layerScalar = layer.LayerScalar;
            if (layerScalar != 1f)
            {
                for (int n = 0; n < x.Length; n++) x[n] *= layerScalar;
            }
        }

        x = RmsNorm(x, finalNormW, rows, hidden);
        var pooled = MeanPool(x, attentionMask, rows, hidden);
        var projectedEmb = Project(pooled, embProj, config.EmbeddingDim, hidden);
        L2Normalize(projectedEmb);
        return projectedEmb;
    }

    float[] ComputePle(float[] inputsEmbeds, int rows, int pleDim)
    {
        // HF: project -> reshape [rows, numLayers, pleDim] -> RMSNorm over pleDim -> permute to [numLayers, rows, pleDim]
        int total = layersCount * pleDim;
        var projected = MatMul(inputsEmbeds, pleProj, rows, hidden, total);
        var result = new float[layersCount * rows * pleDim];
        for (int r = 0; r < rows; r++)
        {
            for (int l = 0; l < layersCount; l++)
            {
                int srcOff = r * total + l * pleDim;
                int dstOff = l * rows * pleDim + r * pleDim; // [layer, row, dim]
                float ss = 0f;
                for (int d = 0; d < pleDim; d++) { float v = projected[srcOff + d]; ss += v * v; }
                float inv = 1f / MathF.Sqrt(ss / pleDim + eps);
                for (int d = 0; d < pleDim; d++)
                    result[dstOff + d] = projected[srcOff + d] * inv * pleProjNormW[d];
            }
        }
        return result;
    }

    void ApplyPleBlock(float[] hiddenStates, float[] perLayerInputs, int layerIdx, int rows, int pleDim, LayerWeights layer)
    {
        var gate = MatMul(hiddenStates, layer.PleGateProj, rows, hidden, pleDim);
        for (int i = 0; i < gate.Length; i++) gate[i] = GeluTanh(gate[i]);
        for (int r = 0; r < rows; r++)
        {
            int pliOff = layerIdx * rows * pleDim + r * pleDim; // [layer, row, dim]
            int gOff = r * pleDim;
            for (int d = 0; d < pleDim; d++)
                gate[gOff + d] *= perLayerInputs[pliOff + d];
        }
        var projected = MatMul(gate, layer.PleProjDown, rows, pleDim, hidden);
        var normed = RmsNorm(projected, layer.PlePostNorm, rows, hidden);
        for (int i = 0; i < hiddenStates.Length; i++) hiddenStates[i] += normed[i];
    }

    float[] RmsNorm(float[] input, float[] weight, int rows, int dim)
    {
        var output = new float[rows * dim];
        for (int r = 0; r < rows; r++)
        {
            int off = r * dim;
            float ss = 0f;
            for (int d = 0; d < dim; d++) { float v = input[off + d]; ss += v * v; }
            float inv = 1f / MathF.Sqrt(ss / dim + eps);
            for (int d = 0; d < dim; d++)
                output[off + d] = input[off + d] * inv * weight[d];
        }
        return output;
    }

    void RmsNormPerHead(float[] data, float[]? weight, int rows, int heads, int headDim, bool withScale)
    {
        for (int r = 0; r < rows; r++)
        {
            for (int h = 0; h < heads; h++)
            {
                int off = (r * heads + h) * headDim;
                float ss = 0f;
                for (int d = 0; d < headDim; d++) { float v = data[off + d]; ss += v * v; }
                float inv = 1f / MathF.Sqrt(ss / headDim + eps);
                for (int d = 0; d < headDim; d++)
                {
                    float v = data[off + d] * inv;
                    if (withScale) v *= weight![d];
                    data[off + d] = v;
                }
            }
        }
    }

    static void ApplyRoPE(float[] data, int rows, int heads, int headDim, float ropeTheta)
    {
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
    }

    static float[] Attention(float[] q, float[] k, float[] v, float[] attentionMask, int rows, int qHeads, int kvHeads, int headDim, bool fullAttention, int slidingWindow)
    {
        var output = new float[rows * qHeads * headDim];
        int repeat = qHeads / kvHeads;
        float scale = 1f;

        for (int h = 0; h < qHeads; h++)
        {
            int kvh = h / repeat;
            for (int qi = 0; qi < rows; qi++)
            {
                if (attentionMask[qi] <= 0f) continue;
                var scores = new float[rows];
                float max = float.NegativeInfinity;
                for (int kj = 0; kj < rows; kj++)
                {
                    bool masked = attentionMask[kj] <= 0f;
                    if (!masked && !fullAttention)
                    {
                        int dist = Math.Abs(qi - kj);
                        if (dist > slidingWindow) masked = true;
                    }
                    if (masked) { scores[kj] = float.NegativeInfinity; continue; }

                    int qOff = (qi * qHeads + h) * headDim;
                    int kOff = (kj * kvHeads + kvh) * headDim;
                    float dot = 0f;
                    for (int d = 0; d < headDim; d++) dot += q[qOff + d] * k[kOff + d];
                    dot *= scale;
                    scores[kj] = dot;
                    if (dot > max) max = dot;
                }

                float sum = 0f;
                for (int j = 0; j < rows; j++)
                {
                    float e = float.IsNegativeInfinity(scores[j]) ? 0f : MathF.Exp(scores[j] - max);
                    scores[j] = e;
                    sum += e;
                }
                float inv = sum > 0f ? 1f / sum : 0f;
                int outOff = (qi * qHeads + h) * headDim;
                for (int j = 0; j < rows; j++)
                {
                    float w = scores[j] * inv;
                    if (w == 0f) continue;
                    int vOff = (j * kvHeads + kvh) * headDim;
                    for (int d = 0; d < headDim; d++) output[outOff + d] += w * v[vOff + d];
                }
            }
        }

        return output;
    }

    static float[] MatMul(float[] input, float[] weight, int rows, int inDim, int outDim)
    {
        var output = new float[rows * outDim];
        for (int r = 0; r < rows; r++)
        {
            int inOff = r * inDim;
            int outOff = r * outDim;
            for (int o = 0; o < outDim; o++)
            {
                float sum = 0f;
                int wOff = o * inDim;
                for (int i = 0; i < inDim; i++) sum += input[inOff + i] * weight[wOff + i];
                output[outOff + o] = sum;
            }
        }
        return output;
    }

    static float GeluTanh(float x)
    {
        float inner = MathF.Sqrt(2f / MathF.PI) * (x + 0.044715f * x * x * x);
        return 0.5f * x * (1f + MathF.Tanh(inner));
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
            for (int d = 0; d < hiddenDim; d++) pooled[d] += hiddenState[off + d] * m;
        }
        denom = MathF.Max(denom, 1f);
        for (int d = 0; d < hiddenDim; d++) pooled[d] /= denom;
        return pooled;
    }

    static float[] Project(float[] input, float[] w, int outDim, int inDim)
    {
        var output = new float[outDim];
        for (int o = 0; o < outDim; o++)
        {
            float sum = 0f;
            int row = o * inDim;
            for (int i = 0; i < inDim; i++) sum += w[row + i] * input[i];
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

    sealed class LayerWeights
    {
        public float[] InputNorm { get; }
        public float[] PostAttnNorm { get; }
        public float[] PreFfnNorm { get; }
        public float[] PostFfnNorm { get; }
        public float[] QNorm { get; }
        public float[] KNorm { get; }
        public float[] QProj { get; }
        public float[] KProj { get; }
        public float[] VProj { get; }
        public float[] OProj { get; }
        public float[] GateProj { get; }
        public float[] UpProj { get; }
        public float[] DownProj { get; }
        public float[] PleGateProj { get; }
        public float[] PleProjDown { get; }
        public float[] PlePostNorm { get; }
        public float LayerScalar { get; }

        public LayerWeights(Dictionary<string, (float[] Data, int[] Shape)> tensors, EmbeddingGemma2TextConfig config, int layer)
        {
            string p = $"language_model.layers.{layer}.";
            InputNorm = Req(tensors, p + "input_layernorm.weight").Data;
            PostAttnNorm = Req(tensors, p + "post_attention_layernorm.weight").Data;
            PreFfnNorm = Req(tensors, p + "pre_feedforward_layernorm.weight").Data;
            PostFfnNorm = Req(tensors, p + "post_feedforward_layernorm.weight").Data;
            QNorm = Req(tensors, p + "self_attn.q_norm.weight").Data;
            KNorm = Req(tensors, p + "self_attn.k_norm.weight").Data;
            QProj = Req(tensors, p + "self_attn.q_proj.weight").Data;
            KProj = Req(tensors, p + "self_attn.k_proj.weight").Data;
            VProj = Req(tensors, p + "self_attn.v_proj.weight").Data;
            OProj = Req(tensors, p + "self_attn.o_proj.weight").Data;
            GateProj = Req(tensors, p + "mlp.gate_proj.weight").Data;
            UpProj = Req(tensors, p + "mlp.up_proj.weight").Data;
            DownProj = Req(tensors, p + "mlp.down_proj.weight").Data;
            PleGateProj = Req(tensors, p + "ple_block.per_layer_input_gate.weight").Data;
            PleProjDown = Req(tensors, p + "ple_block.per_layer_projection.weight").Data;
            PlePostNorm = Req(tensors, p + "ple_block.post_per_layer_input_norm.weight").Data;
            LayerScalar = ReadScalar(tensors, p + "layer_scalar", 1f);
        }

        static float ReadScalar(Dictionary<string, (float[] Data, int[] Shape)> tensors, string key, float fallback)
        {
            if (tensors.TryGetValue(key, out var t) && t.Data.Length > 0)
                return t.Data[0];
            return fallback;
        }
    }
}
