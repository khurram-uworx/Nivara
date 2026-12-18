using Nivara.AutoDiff.Nn;

namespace Nivara.Silk;

/// <summary>
/// Specifies silk llama lo ra target values.
/// </summary>
[Flags]
public enum SilkLlamaLoRATarget
{
    /// <summary>
    /// Executes none.
    /// </summary>
    None = 0,
    /// <summary>
    /// Executes q.
    /// </summary>
    Q = 1,
    /// <summary>
    /// Executes k.
    /// </summary>
    K = 2,
    /// <summary>
    /// Executes v.
    /// </summary>
    V = 4,
    /// <summary>
    /// Executes o.
    /// </summary>
    O = 8,
    /// <summary>
    /// Executes gate.
    /// </summary>
    Gate = 16,
    /// <summary>
    /// Executes up.
    /// </summary>
    Up = 32,
    /// <summary>
    /// Executes down.
    /// </summary>
    Down = 64,
    /// <summary>
    /// Executes ffn.
    /// </summary>
    FFN = Gate | Up | Down,
}

/// <summary>
/// Silk/OpenCL LoRA trainer for Llama-family causal LMs (Qwen2.5/SmolLM).
/// Supports LoRA forward, prompt-masked cross-entropy backward, transformer
/// backward, Adam update, and adapter bundle save/load. CPU/Silk parity is
/// confirmed by controlled synthetic GPU-gated tests.
/// </summary>
public sealed class SilkLlamaLoRATrainer : IDisposable
{
    /// <summary>
    /// Configuration options for <see cref="SilkLlamaLoRATrainer"/>.
    /// </summary>
    /// <param name="VocabSize">Vocabulary size.</param>
    /// <param name="HiddenDim">Hidden dimension.</param>
    /// <param name="IntermediateDim">Intermediate feed-forward dimension.</param>
    /// <param name="NumLayers">Number of transformer layers.</param>
    /// <param name="NumHeads">Number of attention heads.</param>
    /// <param name="NumKvHeads">Number of key/value heads.</param>
    /// <param name="MaxSeqLen">Maximum sequence length.</param>
    /// <param name="RmsNormEps">RMS normalization epsilon.</param>
    /// <param name="RopeTheta">RoPE theta.</param>
    /// <param name="Rank">LoRA rank.</param>
    /// <param name="Alpha">LoRA alpha.</param>
    /// <param name="Targets">LoRA target modules.</param>
    /// <param name="ChunkVocab">Vocabulary chunk size.</param>
    /// <param name="Quantization">Base-weight quantization mode. None keeps float weights; Int8Block32 quantizes frozen base projection weights (explicit opt-in; may be slower on some iGPUs).</param>
    /// <param name="HonorEnvQuantizationFallback">When true (default), NIVARA_QUANT_INT8=1|true promotes None to Int8Block32 for backward compat. Samples that already resolved quantization should pass false.</param>
    public sealed record Options(
        int VocabSize,
        int HiddenDim,
        int IntermediateDim,
        int NumLayers,
        int NumHeads,
        int NumKvHeads,
        int MaxSeqLen,
        float RmsNormEps = 1e-6f,
        float RopeTheta = 10000f,
        int Rank = 8,
        float Alpha = 16f,
        SilkLlamaLoRATarget Targets = SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V,
        int ChunkVocab = 8192,
        SilkWeightQuantization Quantization = SilkWeightQuantization.None,
        bool HonorEnvQuantizationFallback = true);

    /// <summary>
    /// Represents lora pair.
    /// </summary>
    public sealed class LoraPair
    {
        /// <summary>
        /// Executes a.
        /// </summary>
        public required nint A; // [in, rank]
        /// <summary>
        /// Executes b.
        /// </summary>
        public required nint B; // [rank, out]
        /// <summary>
        /// Executes grad a.
        /// </summary>
        public required nint GradA;
        /// <summary>
        /// Executes grad b.
        /// </summary>
        public required nint GradB;
        /// <summary>
        /// Executes ma.
        /// </summary>
        public required nint MA;
        /// <summary>
        /// Executes va.
        /// </summary>
        public required nint VA;
        /// <summary>
        /// Executes mb.
        /// </summary>
        public required nint MB;
        /// <summary>
        /// Executes vb.
        /// </summary>
        public required nint VB;
        /// <summary>
        /// Executes in features.
        /// </summary>
        public required int InFeatures;
        /// <summary>
        /// Executes out features.
        /// </summary>
        public required int OutFeatures;
    }

    internal struct QuantizedMatrix
    {
        public nint Int8;
        public nint Scale;
        public int NumBlocks;
    }

    /// <summary>
    /// Represents layer weights.
    /// </summary>
    public sealed class LayerWeights
    {
        /// <summary>
        /// Executes input norm w.
        /// </summary>
        public required nint InputNormW;
        /// <summary>
        /// Executes post norm w.
        /// </summary>
        public required nint PostNormW;
        /// <summary>
        /// Executes qw.
        /// </summary>
        public required nint QW;
        /// <summary>
        /// Executes kw.
        /// </summary>
        public required nint KW;
        /// <summary>
        /// Executes vw.
        /// </summary>
        public required nint VW;
        /// <summary>
        /// Executes ow.
        /// </summary>
        public required nint OW;
        /// <summary>
        /// Executes gate w.
        /// </summary>
        public required nint GateW;
        /// <summary>
        /// Executes up w.
        /// </summary>
        public required nint UpW;
        /// <summary>
        /// Executes down w.
        /// </summary>
        public required nint DownW;
        internal QuantizedMatrix QWQ;
        internal QuantizedMatrix KWQ;
        internal QuantizedMatrix VWQ;
        internal QuantizedMatrix OWQ;
        internal QuantizedMatrix GateWQ;
        internal QuantizedMatrix UpWQ;
        internal QuantizedMatrix DownWQ;
        /// <summary>The q bias.</summary>
        public nint QBias;
        /// <summary>The k bias.</summary>
        public nint KBias;
        /// <summary>The v bias.</summary>
        public nint VBias;
        /// <summary>The has qkv bias.</summary>
        public bool HasQkvBias;
        /// <summary>The q lora.</summary>
        public LoraPair? QLora;
        /// <summary>The k lora.</summary>
        public LoraPair? KLora;
        /// <summary>The v lora.</summary>
        public LoraPair? VLora;
        /// <summary>The o lora.</summary>
        public LoraPair? OLora;
        /// <summary>The gate lora.</summary>
        public LoraPair? GateLora;
        /// <summary>The up lora.</summary>
        public LoraPair? UpLora;
        /// <summary>The down lora.</summary>
        public LoraPair? DownLora;
    }

    sealed class LayerActivations
    {
        public required nint Input;
        public required nint Normed1;
        public required nint Q;
        public required nint K;
        public required nint V;
        public required nint AttnOut;
        public required nint AttnProj;
        public required nint PostAttn;
        public required nint Normed2;
        public required nint Gate;
        public required nint Up;
        public required nint Mlp;
    }

    readonly SilkRuntime runtime;
    readonly Options options;
    readonly int headDim;
    readonly int qDim;
    readonly int kvDim;
    readonly float loraScale;
    readonly float attnScale;
    readonly int effectiveChunkVocab;
    readonly List<nint> ownedBuffers = new();
    readonly LayerWeights[] layers;
    readonly LayerActivations[] activations;
    readonly RotaryEmbedding<float> rotary;
    readonly SilkWeightQuantization quantization;
    readonly bool int8Weights;

    nint tokEmb;
    nint tokEmbTransposed;
    nint finalNormW;
    nint xBuf;
    nint normedBuf;
    nint finalNormInputBuf;
    nint logitsChunkBuf;
    nint dLogitsChunkBuf;
    nint ceRowMaxBuf;
    nint ceRowSumBuf;
    nint ceRowLossBuf;
    nint dCurBuf;
    nint dTmpBuf;
    nint dLnAccBuf; // [maxSeqLen, hiddenDim] for dgamma accumulation
    nint targetIdsBuf;
    nint cosBuf;
    nint sinBuf;
    nint posIdsBuf;
    nint loraTmpBuf; // [maxSeqLen, rank]
    nint loraOutBuf; // [maxSeqLen, max(outDim)]
    nint loraDxBuf;  // [maxSeqLen, max(inDim)] scratch for LoRA backward
    nint dQBuf;
    nint dKBuf;
    nint dVBuf;
    nint dAttnOutBuf;
    nint attnLseBuf;
    nint attnDeltaBuf;
    nint dGateBuf;
    nint dUpBuf;
    nint dMlpBuf;
    nint loraGradABuf; // [max(in,rank)] scratch
    nint loraGradBBuf; // [max(rank,out)] scratch
    int ropeTableRows;
    int adamStep;
    int[]? posIdHost;

    bool disposed;

    /// <summary>Gets the resolved base-weight quantization mode (after env-hook resolution).</summary>
    public SilkWeightQuantization Quantization => quantization;

    /// <summary>
    /// Initializes a new instance of the <see cref="SilkLlamaLoRATrainer"/> class.
    /// </summary>
    /// <param name="runtime">The runtime.</param>
    /// <param name="options">The options.</param>
    public SilkLlamaLoRATrainer(SilkRuntime runtime, Options options)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        ArgumentNullException.ThrowIfNull(options);
        if (options.Rank <= 0) throw new ArgumentOutOfRangeException(nameof(options.Rank));
        if (options.ChunkVocab <= 0) throw new ArgumentOutOfRangeException(nameof(options.ChunkVocab));

        var resolvedQuantization = options.Quantization;
        if (options.HonorEnvQuantizationFallback && resolvedQuantization == SilkWeightQuantization.None)
        {
            string? env = Environment.GetEnvironmentVariable("NIVARA_QUANT_INT8");
            if (env is not null && (env == "1" || env.Equals("true", StringComparison.OrdinalIgnoreCase)))
                resolvedQuantization = SilkWeightQuantization.Int8Block32;
        }

        if (resolvedQuantization is not (SilkWeightQuantization.None or SilkWeightQuantization.Int8Block32))
            throw new ArgumentOutOfRangeException(nameof(options), options.Quantization, "Unsupported SilkWeightQuantization value.");

        this.runtime = runtime;
        this.options = options;
        quantization = resolvedQuantization;
        int8Weights = resolvedQuantization == SilkWeightQuantization.Int8Block32;
        headDim = options.HiddenDim / options.NumHeads;
        qDim = options.NumHeads * headDim;
        kvDim = options.NumKvHeads * headDim;
        loraScale = options.Alpha / options.Rank;
        attnScale = 1f / MathF.Sqrt(headDim);
        effectiveChunkVocab = Math.Min(options.ChunkVocab, options.VocabSize);
        rotary = new RotaryEmbedding<float>(headDim, options.MaxSeqLen, options.RopeTheta);
        layers = new LayerWeights[options.NumLayers];
        activations = new LayerActivations[options.NumLayers];
        for (int i = 0; i < layers.Length; i++)
            layers[i] = new LayerWeights { InputNormW = 0, PostNormW = 0, QW = 0, KW = 0, VW = 0, OW = 0, GateW = 0, UpW = 0, DownW = 0 };

        AllocateCommonBuffers();
        AllocateLayerActivations();
    }

    /// <summary>Gets max seq len.</summary>
    public int MaxSeqLen => options.MaxSeqLen;

    /// <summary>
    /// Sets lora weights.
    /// </summary>
    /// <param name="layerIndex">The layer index.</param>
    /// <param name="target">The target.</param>
    /// <param name="aData">The a data.</param>
    /// <param name="bData">The b data.</param>
    public void SetLoraWeights(int layerIndex, SilkLlamaLoRATarget target, float[] aData, float[] bData)
    {
        ThrowIfDisposed();
        var layer = layers[layerIndex];
        var pair = GetLoraPair(layer, target) ?? throw new ArgumentException($"No LoRA for {target} on layer {layerIndex}.");
        if (aData.Length != pair.InFeatures * options.Rank) throw new ArgumentException("A size mismatch.", nameof(aData));
        if (bData.Length != options.Rank * pair.OutFeatures) throw new ArgumentException("B size mismatch.", nameof(bData));
        runtime.Upload(pair.A, aData);
        runtime.Upload(pair.B, bData);
    }

    /// <summary>
    /// Downloads LoRA weights for a target layer.
    /// </summary>
    /// <param name="layerIndex">Layer index.</param>
    /// <param name="target">LoRA target.</param>
    /// <returns>The LoRA A and B weight arrays.</returns>
    public (float[] A, float[] B) DownloadLoraWeights(int layerIndex, SilkLlamaLoRATarget target)
    {
        ThrowIfDisposed();
        var layer = layers[layerIndex];
        var pair = GetLoraPair(layer, target) ?? throw new ArgumentException($"No LoRA for {target} on layer {layerIndex}.");
        return (runtime.Download(pair.A, pair.InFeatures * options.Rank), runtime.Download(pair.B, options.Rank * pair.OutFeatures));
    }

    /// <summary>
    /// Downloads LoRA gradients for a target layer.
    /// </summary>
    /// <param name="layerIndex">Layer index.</param>
    /// <param name="target">LoRA target.</param>
    /// <returns>The LoRA A and B gradient arrays.</returns>
    public (float[] GradA, float[] GradB) DownloadLoraGrads(int layerIndex, SilkLlamaLoRATarget target)
    {
        ThrowIfDisposed();
        var layer = layers[layerIndex];
        var pair = GetLoraPair(layer, target) ?? throw new ArgumentException($"No LoRA for {target} on layer {layerIndex}.");
        return (runtime.Download(pair.GradA, pair.InFeatures * options.Rank), runtime.Download(pair.GradB, options.Rank * pair.OutFeatures));
    }

    /// <summary>
    /// Saves adapter bundle.
    /// </summary>
    /// <param name="path">The path.</param>
    /// <param name="baseModelId">The base model id.</param>
    /// <param name="template">The template.</param>
    public void SaveAdapterBundle(string path, string baseModelId, string template)
    {
        ThrowIfDisposed();
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        if (string.IsNullOrWhiteSpace(baseModelId))
            baseModelId = "unknown";
        var slots = EnumerateLoraPairs().Select((p, i) => new Nivara.AI.LoraAdapterSlotData(
            Index: i,
            Layer: p.LayerIndex,
            Target: p.Target.ToLowerInvariant(),
            InFeatures: p.Pair.InFeatures,
            OutFeatures: p.Pair.OutFeatures,
            A: runtime.Download(p.Pair.A, p.Pair.InFeatures * options.Rank),
            B: runtime.Download(p.Pair.B, options.Rank * p.Pair.OutFeatures))).ToList();

        var targets = options.Targets.ToString()
            .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

        Nivara.AI.LoraAdapterIO.Save(
            path,
            baseModelId: baseModelId,
            rank: options.Rank,
            alpha: options.Alpha,
            targets: targets,
            slots: slots,
            template: template,
            trainableParams: slots.Sum(s => s.A.Length + s.B.Length));
    }

    /// <summary>
    /// Loads adapter bundle.
    /// </summary>
    /// <param name="path">The path.</param>
    public void LoadAdapterBundle(string path)
    {
        ThrowIfDisposed();
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        var artifact = Nivara.AI.LoraAdapterIO.Load(path);
        if (artifact.Manifest.Rank != options.Rank)
            throw new InvalidOperationException("Rank mismatch.");
        if (MathF.Abs(artifact.Manifest.Alpha - options.Alpha) > 1e-6f)
            throw new InvalidOperationException("Alpha mismatch.");

        var adapters = EnumerateLoraPairs().ToList();
        var slots = artifact.Slots;
        if (slots.Count != adapters.Count)
            throw new InvalidOperationException($"Adapter count mismatch: file has {slots.Count}, trainer has {adapters.Count}.");

        for (int i = 0; i < adapters.Count; i++)
        {
            var slot = slots[i];
            var pair = adapters[i].Pair;
            if (slot.A.Length != pair.InFeatures * options.Rank || slot.B.Length != options.Rank * pair.OutFeatures)
                throw new InvalidOperationException($"Adapter {i} shape mismatch.");
            runtime.Upload(pair.A, slot.A);
            runtime.Upload(pair.B, slot.B);
        }
    }

    IEnumerable<(int LayerIndex, string Target, LoraPair Pair)> EnumerateLoraPairs()
    {
        for (int i = 0; i < options.NumLayers; i++)
        {
            var layer = layers[i];
            if (layer.QLora is not null) yield return (i, "Q", layer.QLora);
            if (layer.KLora is not null) yield return (i, "K", layer.KLora);
            if (layer.VLora is not null) yield return (i, "V", layer.VLora);
            if (layer.OLora is not null) yield return (i, "O", layer.OLora);
            if (layer.GateLora is not null) yield return (i, "Gate", layer.GateLora);
            if (layer.UpLora is not null) yield return (i, "Up", layer.UpLora);
            if (layer.DownLora is not null) yield return (i, "Down", layer.DownLora);
        }
    }

    static LoraPair? GetLoraPair(LayerWeights layer, SilkLlamaLoRATarget target) => target switch
    {
        SilkLlamaLoRATarget.Q => layer.QLora,
        SilkLlamaLoRATarget.K => layer.KLora,
        SilkLlamaLoRATarget.V => layer.VLora,
        SilkLlamaLoRATarget.O => layer.OLora,
        SilkLlamaLoRATarget.Gate => layer.GateLora,
        SilkLlamaLoRATarget.Up => layer.UpLora,
        SilkLlamaLoRATarget.Down => layer.DownLora,
        _ => throw new ArgumentException($"Single target expected, got {target}.", nameof(target)),
    };

    /// <summary>
    /// Executes upload base weights.
    /// </summary>
    /// <param name="tensors">The tensors.</param>
    public void UploadBaseWeights(Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        ThrowIfDisposed();
        tokEmb = Upload(tensors, "model.embed_tokens.weight");
        tokEmbTransposed = UploadTransposed(tensors, "model.embed_tokens.weight");
        finalNormW = Upload(tensors, "model.norm.weight");

        for (int i = 0; i < options.NumLayers; i++)
        {
            string p = $"model.layers.{i}";
            var layer = layers[i];
            layer.InputNormW = Upload(tensors, $"{p}.input_layernorm.weight");
            layer.PostNormW = Upload(tensors, $"{p}.post_attention_layernorm.weight");
            if (int8Weights)
            {
                layer.QWQ = UploadQuantizedTransposed(tensors, $"{p}.self_attn.q_proj.weight", options.HiddenDim, qDim);
                layer.KWQ = UploadQuantizedTransposed(tensors, $"{p}.self_attn.k_proj.weight", options.HiddenDim, kvDim);
                layer.VWQ = UploadQuantizedTransposed(tensors, $"{p}.self_attn.v_proj.weight", options.HiddenDim, kvDim);
                layer.OWQ = UploadQuantizedTransposed(tensors, $"{p}.self_attn.o_proj.weight", qDim, options.HiddenDim);
                layer.GateWQ = UploadQuantizedTransposed(tensors, $"{p}.mlp.gate_proj.weight", options.HiddenDim, options.IntermediateDim);
                layer.UpWQ = UploadQuantizedTransposed(tensors, $"{p}.mlp.up_proj.weight", options.HiddenDim, options.IntermediateDim);
                layer.DownWQ = UploadQuantizedTransposed(tensors, $"{p}.mlp.down_proj.weight", options.IntermediateDim, options.HiddenDim);
            }
            else
            {
                layer.QW = UploadTransposed(tensors, $"{p}.self_attn.q_proj.weight");
                layer.KW = UploadTransposed(tensors, $"{p}.self_attn.k_proj.weight");
                layer.VW = UploadTransposed(tensors, $"{p}.self_attn.v_proj.weight");
                layer.OW = UploadTransposed(tensors, $"{p}.self_attn.o_proj.weight");
                layer.GateW = UploadTransposed(tensors, $"{p}.mlp.gate_proj.weight");
                layer.UpW = UploadTransposed(tensors, $"{p}.mlp.up_proj.weight");
                layer.DownW = UploadTransposed(tensors, $"{p}.mlp.down_proj.weight");
            }

            if (tensors.TryGetValue($"{p}.self_attn.q_proj.bias", out var qb))
            {
                layer.QBias = UploadRaw(qb.Data);
                layer.KBias = UploadRaw(tensors[$"{p}.self_attn.k_proj.bias"].Data);
                layer.VBias = UploadRaw(tensors[$"{p}.self_attn.v_proj.bias"].Data);
                layer.HasQkvBias = true;
            }

            AttachLoraIfRequested(layer);
        }
    }

    /// <summary>Runs forward pass and returns logits [seqLen, vocabSize].</summary>
    public float[] Forward(int[] tokenIds)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(tokenIds);
        int seqLen = tokenIds.Length;
        if (seqLen <= 0) throw new ArgumentOutOfRangeException(nameof(tokenIds));
        if (seqLen > options.MaxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(tokenIds), $"seqLen {seqLen} exceeds MaxSeqLen {options.MaxSeqLen}.");

        ForwardDevice(tokenIds, seqLen);
        return ProjectLogitsToHost(seqLen);
    }

    /// <summary>Runs forward pass and returns last-token logits [vocabSize].</summary>
    public float[] ForwardLastLogits(int[] tokenIds)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(tokenIds);
        int seqLen = tokenIds.Length;
        if (seqLen <= 0) throw new ArgumentOutOfRangeException(nameof(tokenIds));
        if (seqLen > options.MaxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(tokenIds), $"seqLen {seqLen} exceeds MaxSeqLen {options.MaxSeqLen}.");

        ForwardDevice(tokenIds, seqLen);
        return ProjectLastLogitsToHost(seqLen);
    }

    float[] ProjectLogitsToHost(int seqLen)
    {
        int vocab = options.VocabSize;
        int hidden = options.HiddenDim;
        var logits = new float[seqLen * vocab];
        for (int vStart = 0; vStart < vocab; vStart += effectiveChunkVocab)
        {
            int chunkSize = Math.Min(effectiveChunkVocab, vocab - vStart);
            nint tokEmbChunk = runtime.CreateSubview(tokEmb, vStart * hidden, chunkSize * hidden, readOnly: true);
            try
            {
                SilkLauncher.GemmNt(runtime, normedBuf, tokEmbChunk, logitsChunkBuf, seqLen, hidden, chunkSize);
                var chunk = runtime.Download(logitsChunkBuf, seqLen * chunkSize);
                for (int r = 0; r < seqLen; r++)
                    Array.Copy(chunk, r * chunkSize, logits, r * vocab + vStart, chunkSize);
            }
            finally
            {
                runtime.Release(tokEmbChunk);
            }
        }

        return logits;
    }

    float[] ProjectLastLogitsToHost(int seqLen)
    {
        int vocab = options.VocabSize;
        int hidden = options.HiddenDim;
        var logits = new float[vocab];
        nint normedRow = runtime.CreateSubview(normedBuf, (seqLen - 1) * hidden, hidden, readOnly: true);
        try
        {
            for (int vStart = 0; vStart < vocab; vStart += effectiveChunkVocab)
            {
                int chunkSize = Math.Min(effectiveChunkVocab, vocab - vStart);
                nint tokEmbChunk = runtime.CreateSubview(tokEmb, vStart * hidden, chunkSize * hidden, readOnly: true);
                try
                {
                    SilkLauncher.GemmNt(runtime, normedRow, tokEmbChunk, logitsChunkBuf, 1, hidden, chunkSize);
                    var chunk = runtime.Download(logitsChunkBuf, chunkSize);
                    Array.Copy(chunk, 0, logits, vStart, chunkSize);
                }
                finally
                {
                    runtime.Release(tokEmbChunk);
                }
            }
        }
        finally
        {
            runtime.Release(normedRow);
        }

        return logits;
    }

    /// <summary>
    /// Computes prompt-masked cross-entropy loss and runs backward through LM head
    /// and final RMSNorm. Returns (loss, validTokenCount). dCurBuf holds dX at finalNorm input.
    /// </summary>
    public (float Loss, int ValidCount) BackwardPromptMaskedCrossEntropy(int[] labels, int seqLen)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(labels);
        if (seqLen <= 0 || seqLen > options.MaxSeqLen) throw new ArgumentOutOfRangeException(nameof(seqLen));
        if (labels.Length < seqLen) throw new ArgumentException("labels too short.", nameof(labels));

        int valid = 0;
        for (int i = 0; i < seqLen; i++)
            if (labels[i] != -100) valid++;
        if (valid == 0) throw new ArgumentException("No valid labels (all -100).", nameof(labels));

        float scale = 1f / valid;
        runtime.Upload(targetIdsBuf, labels.AsSpan(0, seqLen));
        SilkLauncher.Fill(runtime, ceRowMaxBuf, float.NegativeInfinity, seqLen);
        SilkLauncher.Fill(runtime, ceRowSumBuf, 0f, seqLen);
        SilkLauncher.Fill(runtime, ceRowLossBuf, 0f, seqLen);

        int vocab = options.VocabSize;
        int hidden = options.HiddenDim;

        // Pass 1: global max/sumexp over vocab chunks (online merge).
        for (int vStart = 0; vStart < vocab; vStart += effectiveChunkVocab)
        {
            int chunkSize = Math.Min(effectiveChunkVocab, vocab - vStart);
            nint tokEmbChunk = runtime.CreateSubview(tokEmb, vStart * hidden, chunkSize * hidden, readOnly: true);
            try
            {
                SilkLauncher.GemmNt(runtime, normedBuf, tokEmbChunk, logitsChunkBuf, seqLen, hidden, chunkSize);
                SilkLauncher.ChunkedCrossEntropyMaxSumExp(runtime, logitsChunkBuf, targetIdsBuf, ceRowMaxBuf, ceRowSumBuf, seqLen, chunkSize, -100);
            }
            finally
            {
                runtime.Release(tokEmbChunk);
            }
        }

        // Pass 2: recompute logits chunks, emit dLogits/loss, accumulate dNormed = dLogits @ tokEmb.
        bool firstChunk = true;
        for (int vStart = 0; vStart < vocab; vStart += effectiveChunkVocab)
        {
            int chunkSize = Math.Min(effectiveChunkVocab, vocab - vStart);
            nint tokEmbChunk = runtime.CreateSubview(tokEmb, vStart * hidden, chunkSize * hidden, readOnly: true);
            try
            {
                SilkLauncher.GemmNt(runtime, normedBuf, tokEmbChunk, logitsChunkBuf, seqLen, hidden, chunkSize);
                SilkLauncher.ChunkedCrossEntropyBackwardChunk(runtime, logitsChunkBuf, targetIdsBuf, dLogitsChunkBuf,
                    ceRowMaxBuf, ceRowSumBuf, ceRowLossBuf, seqLen, vStart, chunkSize, scale, -100);

                if (firstChunk)
                {
                    SilkLauncher.Gemm(runtime, dLogitsChunkBuf, tokEmbChunk, dTmpBuf, seqLen, chunkSize, hidden);
                    firstChunk = false;
                }
                else
                {
                    SilkLauncher.GemmAdd(runtime, dLogitsChunkBuf, tokEmbChunk, dTmpBuf, dTmpBuf, seqLen, chunkSize, hidden);
                }
            }
            finally
            {
                runtime.Release(tokEmbChunk);
            }
        }

        var rowLoss = runtime.Download(ceRowLossBuf, seqLen);
        float loss = 0f;
        for (int i = 0; i < seqLen; i++)
            loss += rowLoss[i];
        loss /= valid;

        // Final RMSNorm backward: dTmpBuf is dNormed, finalNormInputBuf is x, finalNormW is gamma
        // dCurBuf = dX, dLnAccBuf = dGammaAcc (ignored; base frozen)
        SilkLauncher.RmsNormBackward(runtime, dTmpBuf, finalNormInputBuf, finalNormW, dCurBuf, dLnAccBuf,
            seqLen, options.HiddenDim, options.RmsNormEps);

        return (loss, valid);
    }

    /// <summary>
    /// Runs the forward pass and computes prompt-masked cross-entropy loss without backward/gradient side effects.
    /// </summary>
    /// <param name="inputIds">Token ids for the sequence.</param>
    /// <param name="labels">Per-token labels aligned to <paramref name="inputIds"/>; use -100 for masked positions.</param>
    /// <returns>The averaged loss over valid labels and the valid label count.</returns>
    public (float Loss, int ValidCount) EvaluatePromptMaskedCrossEntropyLoss(int[] inputIds, int[] labels)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(inputIds);
        ArgumentNullException.ThrowIfNull(labels);
        int seqLen = inputIds.Length;
        if (seqLen <= 0 || seqLen > options.MaxSeqLen) throw new ArgumentOutOfRangeException(nameof(inputIds));
        if (labels.Length < seqLen) throw new ArgumentException("labels too short.", nameof(labels));

        ForwardDevice(inputIds, seqLen);
        return ComputePromptMaskedCrossEntropyLoss(labels, seqLen);
    }

    (float Loss, int ValidCount) ComputePromptMaskedCrossEntropyLoss(int[] labels, int seqLen)
    {
        int valid = 0;
        for (int i = 0; i < seqLen; i++)
            if (labels[i] != -100) valid++;
        if (valid == 0) throw new ArgumentException("No valid labels (all -100).", nameof(labels));

        runtime.Upload(targetIdsBuf, labels.AsSpan(0, seqLen));
        SilkLauncher.Fill(runtime, ceRowMaxBuf, float.NegativeInfinity, seqLen);
        SilkLauncher.Fill(runtime, ceRowSumBuf, 0f, seqLen);
        SilkLauncher.Fill(runtime, ceRowLossBuf, 0f, seqLen);

        int vocab = options.VocabSize;
        int hidden = options.HiddenDim;

        // Pass 1: global max/sumexp over vocab chunks (online merge).
        for (int vStart = 0; vStart < vocab; vStart += effectiveChunkVocab)
        {
            int chunkSize = Math.Min(effectiveChunkVocab, vocab - vStart);
            nint tokEmbChunk = runtime.CreateSubview(tokEmb, vStart * hidden, chunkSize * hidden, readOnly: true);
            try
            {
                SilkLauncher.GemmNt(runtime, normedBuf, tokEmbChunk, logitsChunkBuf, seqLen, hidden, chunkSize);
                SilkLauncher.ChunkedCrossEntropyMaxSumExp(runtime, logitsChunkBuf, targetIdsBuf, ceRowMaxBuf, ceRowSumBuf, seqLen, chunkSize, -100);
            }
            finally
            {
                runtime.Release(tokEmbChunk);
            }
        }

        // Pass 2: loss-only (no dLogits, no dNormed, no RMSNorm backward).
        for (int vStart = 0; vStart < vocab; vStart += effectiveChunkVocab)
        {
            int chunkSize = Math.Min(effectiveChunkVocab, vocab - vStart);
            nint tokEmbChunk = runtime.CreateSubview(tokEmb, vStart * hidden, chunkSize * hidden, readOnly: true);
            try
            {
                SilkLauncher.GemmNt(runtime, normedBuf, tokEmbChunk, logitsChunkBuf, seqLen, hidden, chunkSize);
                SilkLauncher.ChunkedCrossEntropyLossChunk(runtime, logitsChunkBuf, targetIdsBuf,
                    ceRowMaxBuf, ceRowSumBuf, ceRowLossBuf, seqLen, vStart, chunkSize, -100);
            }
            finally
            {
                runtime.Release(tokEmbChunk);
            }
        }

        var rowLoss = runtime.Download(ceRowLossBuf, seqLen);
        float loss = 0f;
        for (int i = 0; i < seqLen; i++)
            loss += rowLoss[i];
        loss /= valid;
        return (loss, valid);
    }

    /// <summary>
    /// Executes zero lora gradients.
    /// </summary>
    public void ZeroLoraGradients()
    {
        ThrowIfDisposed();
        for (int i = 0; i < options.NumLayers; i++)
            ZeroLayerLoraGrads(layers[i]);
    }

    /// <summary>
    /// Executes adam update lora.
    /// </summary>
    /// <param name="learningRate">The learning rate.</param>
    /// <param name="weightDecay">The weight decay.</param>
    /// <param name="beta1">The beta1.</param>
    /// <param name="beta2">The beta2.</param>
    public void AdamUpdateLora(float learningRate, float weightDecay = 0f, float beta1 = 0.9f, float beta2 = 0.999f)
    {
        ThrowIfDisposed();
        adamStep++;
        float c1 = 1f - MathF.Pow(beta1, adamStep);
        float c2 = 1f - MathF.Pow(beta2, adamStep);
        for (int i = 0; i < options.NumLayers; i++)
            AdamLayerLora(layers[i], learningRate, c1, c2, weightDecay);
    }

    /// <summary>Runs forward, prompt-masked CE backward, full transformer backward, and LoRA Adam update.</summary>
    public float TrainStep(int[] inputIds, int[] labels, float learningRate)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(inputIds);
        ArgumentNullException.ThrowIfNull(labels);
        int seqLen = inputIds.Length;
        if (seqLen <= 0 || seqLen > options.MaxSeqLen) throw new ArgumentOutOfRangeException(nameof(inputIds));
        if (labels.Length < seqLen) throw new ArgumentException("labels too short.", nameof(labels));

        ZeroLoraGradients();
        ForwardDevice(inputIds, seqLen);
        var (loss, _) = BackwardPromptMaskedCrossEntropy(labels, seqLen);
        BackwardTransformerBlocks(seqLen);
        AdamUpdateLora(learningRate);
        return loss;
    }

    /// <summary>Backward through all transformer blocks. Assumes dCurBuf holds grad at finalNorm input.</summary>
    public void BackwardTransformerBlocks(int seqLen)
    {
        ThrowIfDisposed();
        int h = options.HiddenDim;
        int inter = options.IntermediateDim;

        for (int li = options.NumLayers - 1; li >= 0; li--)
        {
            var layer = layers[li];
            var act = activations[li];

            // dCurBuf = dOut (grad into block output). Residual: dPostAttn += dOut, dMlpProj = dOut.
            // Save dOut in dTmpBuf as dMlpProj source; dPostAttn starts as copy of dOut.
            runtime.CopyBuffer(dCurBuf, dTmpBuf, 0, 0, seqLen * h); // dTmpBuf = dMlpProj/dOut

            // Backward through down proj: dMlp = dOut @ DownW^T (+ LoRA)
            BackwardLinearWithLora(act.Mlp, layer.DownW, layer.DownWQ, layer.DownLora, dTmpBuf, dMlpBuf, seqLen, inter, h, addToDx: false);

            // SwiGLU backward: gate,up -> dGate,dUp
            // When INT8 base weights are active, use decomposed path (no fused SwiGLU backward for float weights).
            if (!int8Weights && layer.GateLora is null && layer.UpLora is null)
            {
                SilkLauncher.GemmSwiGluBackward(runtime, dMlpBuf, act.Normed2, layer.GateW, layer.UpW, dGateBuf, dUpBuf, seqLen, h, inter);
            }
            else
            {
                SilkLauncher.SwiGluBackward(runtime, dMlpBuf, act.Gate, act.Up, dGateBuf, dUpBuf, seqLen, inter);
            }

            // Backward through up/gate projs into normed2 grad. Accumulate both into dTmpBuf(normed2-grad).
            BackwardLinearWithLora(act.Normed2, layer.UpW, layer.UpWQ, layer.UpLora, dUpBuf, dTmpBuf, seqLen, h, inter, addToDx: false);
            BackwardLinearWithLora(act.Normed2, layer.GateW, layer.GateWQ, layer.GateLora, dGateBuf, dTmpBuf, seqLen, h, inter, addToDx: true);

            // RMSNorm backward on post-attention norm + residual dOut
            SilkLauncher.RmsNormBackwardResidual(runtime, dTmpBuf, act.PostAttn, layer.PostNormW, dCurBuf, dMlpBuf, dLnAccBuf, seqLen, h, options.RmsNormEps);

            // Attention residual split: dMlpBuf is dPostAttn total. dX_in_attn_res = dPostAttn, dAttnProj = dPostAttn.
            runtime.CopyBuffer(dMlpBuf, dTmpBuf, 0, 0, seqLen * h); // dTmpBuf = dAttnProj

            // Backward through O proj
            BackwardLinearWithLora(act.AttnOut, layer.OW, layer.OWQ, layer.OLora, dTmpBuf, dAttnOutBuf, seqLen, qDim, h, addToDx: false);

            // Attention backward: dAttnOutBuf is [seq,qDim]
            SilkLauncher.CausalGqaAttentionBackwardPrep(runtime, act.Q, act.K, act.V, dAttnOutBuf, attnLseBuf, attnDeltaBuf,
                seqLen, options.NumHeads, options.NumKvHeads, headDim, attnScale);
            SilkLauncher.CausalGqaAttentionBackwardDq(runtime, act.Q, act.K, act.V, dAttnOutBuf, attnLseBuf, attnDeltaBuf, dQBuf,
                seqLen, options.NumHeads, options.NumKvHeads, headDim, attnScale);
            SilkLauncher.CausalGqaAttentionBackwardDkv(runtime, act.Q, act.K, act.V, dAttnOutBuf, attnLseBuf, attnDeltaBuf, dKBuf, dVBuf,
                seqLen, options.NumHeads, options.NumKvHeads, headDim, attnScale);

            // RoPE backward (inverse rotation)
            SilkLauncher.RotaryBackward(runtime, dQBuf, posIdsBuf, cosBuf, sinBuf, dQBuf, seqLen, options.NumHeads, headDim, headDim / 2);
            SilkLauncher.RotaryBackward(runtime, dKBuf, posIdsBuf, cosBuf, sinBuf, dKBuf, seqLen, options.NumKvHeads, headDim, headDim / 2);

            // Backward through Q/K/V projs into normed1 grad
            BackwardLinearWithLora(act.Normed1, layer.QW, layer.QWQ, layer.QLora, dQBuf, dTmpBuf, seqLen, h, qDim, addToDx: false);
            BackwardLinearWithLora(act.Normed1, layer.KW, layer.KWQ, layer.KLora, dKBuf, dTmpBuf, seqLen, h, kvDim, addToDx: true);
            BackwardLinearWithLora(act.Normed1, layer.VW, layer.VWQ, layer.VLora, dVBuf, dTmpBuf, seqLen, h, kvDim, addToDx: true);

            // Input RMSNorm backward + residual from post-attn total
            SilkLauncher.RmsNormBackwardResidual(runtime, dTmpBuf, act.Input, layer.InputNormW, dMlpBuf, dCurBuf, dLnAccBuf, seqLen, h, options.RmsNormEps);
        }
    }

    void BackwardLinearWithLora(nint x, nint baseW, QuantizedMatrix baseQ, LoraPair? lora, nint dY, nint dX, int rows, int inFeatures, int outFeatures, bool addToDx)
    {
        // Base path dX contribution: dY @ W^T
        if (int8Weights)
        {
            if (addToDx)
                SilkLauncher.GemmNtResidualInt8(runtime, dY, baseQ.Int8, baseQ.Scale, dX, dX, rows, outFeatures, inFeatures, baseQ.NumBlocks);
            else
                SilkLauncher.GemmNtInt8(runtime, dY, baseQ.Int8, baseQ.Scale, dX, rows, outFeatures, inFeatures, baseQ.NumBlocks);
        }
        else
        {
            if (addToDx)
                SilkLauncher.GemmNtResidual(runtime, dY, baseW, dX, dX, rows, outFeatures, inFeatures);
            else
                SilkLauncher.GemmNt(runtime, dY, baseW, dX, rows, outFeatures, inFeatures);
        }

        if (lora is null) return;

        // dLoraOut = loraScale * dY
        SilkLauncher.Scale(runtime, dY, loraOutBuf, loraScale, rows * outFeatures);

        // dB += loraTmp^T @ dLoraOut, loraTmp = x @ A
        SilkLauncher.Gemm(runtime, x, lora.A, loraTmpBuf, rows, inFeatures, options.Rank);
        SilkLauncher.GemmTn(runtime, loraTmpBuf, loraOutBuf, loraGradBBuf, options.Rank, rows, outFeatures);
        SilkLauncher.Add(runtime, lora.GradB, loraGradBBuf, lora.GradB, options.Rank * outFeatures);

        // dLoraTmp = dLoraOut @ B^T
        SilkLauncher.GemmNt(runtime, loraOutBuf, lora.B, loraTmpBuf, rows, outFeatures, options.Rank);

        // dA += x^T @ dLoraTmp
        SilkLauncher.GemmTn(runtime, x, loraTmpBuf, loraGradABuf, inFeatures, rows, options.Rank);
        SilkLauncher.Add(runtime, lora.GradA, loraGradABuf, lora.GradA, inFeatures * options.Rank);

        // dX += dLoraTmp @ A^T
        SilkLauncher.GemmNtResidual(runtime, loraTmpBuf, lora.A, dX, dX, rows, options.Rank, inFeatures);
    }

    void ZeroLayerLoraGrads(LayerWeights layer)
    {
        ZeroLoraPair(layer.QLora);
        ZeroLoraPair(layer.KLora);
        ZeroLoraPair(layer.VLora);
        ZeroLoraPair(layer.OLora);
        ZeroLoraPair(layer.GateLora);
        ZeroLoraPair(layer.UpLora);
        ZeroLoraPair(layer.DownLora);
    }

    void ZeroLoraPair(LoraPair? p)
    {
        if (p is null) return;
        SilkLauncher.Fill(runtime, p.GradA, 0f, p.InFeatures * options.Rank);
        SilkLauncher.Fill(runtime, p.GradB, 0f, options.Rank * p.OutFeatures);
    }

    void AdamLayerLora(LayerWeights layer, float lr, float c1, float c2, float weightDecay)
    {
        AdamLoraPair(layer.QLora, lr, c1, c2, weightDecay);
        AdamLoraPair(layer.KLora, lr, c1, c2, weightDecay);
        AdamLoraPair(layer.VLora, lr, c1, c2, weightDecay);
        AdamLoraPair(layer.OLora, lr, c1, c2, weightDecay);
        AdamLoraPair(layer.GateLora, lr, c1, c2, weightDecay);
        AdamLoraPair(layer.UpLora, lr, c1, c2, weightDecay);
        AdamLoraPair(layer.DownLora, lr, c1, c2, weightDecay);
    }

    void AdamLoraPair(LoraPair? p, float lr, float c1, float c2, float weightDecay)
    {
        if (p is null) return;
        SilkLauncher.AdamUpdate(runtime, p.A, p.GradA, p.MA, p.VA, lr, c1, c2, 1e-8f, weightDecay, p.InFeatures * options.Rank);
        SilkLauncher.AdamUpdate(runtime, p.B, p.GradB, p.MB, p.VB, lr, c1, c2, 1e-8f, weightDecay, options.Rank * p.OutFeatures);
    }

    /// <summary>
    /// Releases resources used by this instance.
    /// </summary>
    public void Dispose()
    {
        if (disposed) return;
        disposed = true;
        foreach (var buf in ownedBuffers)
        {
            if (buf != 0)
                runtime.Release(buf);
        }
        ownedBuffers.Clear();
    }

    void ForwardDevice(int[] tokenIds, int seqLen)
    {
        EnsureRopeTables(seqLen);
        EnsurePosIds(seqLen);
        runtime.Upload(posIdsBuf, posIdHost.AsSpan(0, seqLen));
        runtime.Upload(targetIdsBuf, tokenIds.AsSpan(0, seqLen)); // reuse as id buffer
        SilkLauncher.Gather(runtime, tokEmb, targetIdsBuf, xBuf, seqLen * options.HiddenDim, options.HiddenDim);

        for (int li = 0; li < options.NumLayers; li++)
        {
            var layer = layers[li];
            var act = activations[li];

            runtime.CopyBuffer(xBuf, act.Input, 0, 0, seqLen * options.HiddenDim);

            SilkLauncher.RmsNorm(runtime, xBuf, layer.InputNormW, act.Normed1, seqLen, options.HiddenDim, options.RmsNormEps);

            GemmWithLora(act.Normed1, layer.QW, layer.QWQ, layer.QLora, act.Q, seqLen, options.HiddenDim, qDim);
            GemmWithLora(act.Normed1, layer.KW, layer.KWQ, layer.KLora, act.K, seqLen, options.HiddenDim, kvDim);
            GemmWithLora(act.Normed1, layer.VW, layer.VWQ, layer.VLora, act.V, seqLen, options.HiddenDim, kvDim);
            if (layer.HasQkvBias)
            {
                SilkLauncher.AddBias(runtime, act.Q, layer.QBias, act.Q, seqLen, qDim);
                SilkLauncher.AddBias(runtime, act.K, layer.KBias, act.K, seqLen, kvDim);
                SilkLauncher.AddBias(runtime, act.V, layer.VBias, act.V, seqLen, kvDim);
            }

            SilkLauncher.Rotary(runtime, act.Q, posIdsBuf, cosBuf, sinBuf, seqLen, options.NumHeads, headDim, headDim / 2);
            SilkLauncher.Rotary(runtime, act.K, posIdsBuf, cosBuf, sinBuf, seqLen, options.NumKvHeads, headDim, headDim / 2);

            SilkLauncher.CausalGqaAttention(runtime, act.Q, act.K, act.V, act.AttnOut, seqLen, options.NumHeads, options.NumKvHeads, headDim, attnScale);

            GemmWithLora(act.AttnOut, layer.OW, layer.OWQ, layer.OLora, act.AttnProj, seqLen, qDim, options.HiddenDim);
            SilkLauncher.RmsNormResidual(runtime, xBuf, act.AttnProj, layer.PostNormW, xBuf, act.Normed2, seqLen, options.HiddenDim, options.RmsNormEps);

            runtime.CopyBuffer(xBuf, act.PostAttn, 0, 0, seqLen * options.HiddenDim);

            // When INT8 base weights are active, use decomposed gate/up path (GemmInt8 + SwiGlu)
            // because batched fused GemmSwiGlu is float-only. This is explicit (no silent fallback).
            if (!int8Weights && layer.GateLora is null && layer.UpLora is null)
            {
                SilkLauncher.GemmSwiGlu(runtime, act.Normed2, layer.GateW, layer.UpW, act.Mlp, seqLen, options.HiddenDim, options.IntermediateDim);
            }
            else
            {
                GemmWithLora(act.Normed2, layer.GateW, layer.GateWQ, layer.GateLora, act.Gate, seqLen, options.HiddenDim, options.IntermediateDim);
                GemmWithLora(act.Normed2, layer.UpW, layer.UpWQ, layer.UpLora, act.Up, seqLen, options.HiddenDim, options.IntermediateDim);
                SilkLauncher.SwiGlu(runtime, act.Gate, act.Up, act.Mlp, seqLen, options.IntermediateDim);
            }

            GemmWithLora(act.Mlp, layer.DownW, layer.DownWQ, layer.DownLora, act.AttnProj, seqLen, options.IntermediateDim, options.HiddenDim);
            SilkLauncher.Add(runtime, xBuf, act.AttnProj, xBuf, seqLen * options.HiddenDim);
        }

        runtime.CopyBuffer(xBuf, finalNormInputBuf, 0, 0, seqLen * options.HiddenDim);
        SilkLauncher.RmsNorm(runtime, xBuf, finalNormW, normedBuf, seqLen, options.HiddenDim, options.RmsNormEps);
    }

    void GemmWithLora(nint input, nint baseWeight, QuantizedMatrix baseQ, LoraPair? lora, nint output, int rows, int inFeatures, int outFeatures)
    {
        if (int8Weights)
        {
            if (lora is null)
            {
                SilkLauncher.GemmInt8(runtime, input, baseQ.Int8, baseQ.Scale, output, rows, inFeatures, outFeatures, baseQ.NumBlocks);
                return;
            }

            SilkLoraDecodeOps.GemmWithLora(runtime,
                (a, b, bScale, c, aRows, aCols, bCols, numBlocks) => SilkLauncher.GemmInt8(runtime, a, b, bScale, c, aRows, aCols, bCols, numBlocks),
                input, baseQ.Int8, baseQ.Scale, baseQ.NumBlocks, lora.A, lora.B, options.Rank, loraScale, loraTmpBuf, output, rows, inFeatures, outFeatures, bf16Weights: false, int8Weights: true);
            return;
        }

        if (lora is null)
        {
            SilkLauncher.Gemm(runtime, input, baseWeight, output, rows, inFeatures, outFeatures);
            return;
        }

        // True single-kernel base+LoRA GEMV fusion (#1546) for decode rows==1.
        if (rows == 1 && options.Rank <= SilkKernels.MaxLoraRank)
        {
            SilkLauncher.GemmGemvLora(runtime, input, baseWeight, lora.A, lora.B, output, loraScale, inFeatures, outFeatures, options.Rank);
            return;
        }

        SilkLauncher.Gemm(runtime, input, baseWeight, output, rows, inFeatures, outFeatures);
        SilkLauncher.Gemm(runtime, input, lora.A, loraTmpBuf, rows, inFeatures, options.Rank);
        if (rows == 1)
            SilkLauncher.GemmGemvScaledAdd(runtime, loraTmpBuf, lora.B, output, loraScale, options.Rank, outFeatures);
        else
            SilkLauncher.GemmScaledAdd(runtime, loraTmpBuf, lora.B, output, loraScale, rows, options.Rank, outFeatures);
    }

    void AllocateCommonBuffers()
    {
        int cap = options.MaxSeqLen;
        int h = options.HiddenDim;
        xBuf = Alloc(cap * h);
        normedBuf = Alloc(cap * h);
        finalNormInputBuf = Alloc(cap * h);
        logitsChunkBuf = Alloc(cap * effectiveChunkVocab);
        dLogitsChunkBuf = Alloc(cap * effectiveChunkVocab);
        ceRowMaxBuf = Alloc(cap);
        ceRowSumBuf = Alloc(cap);
        ceRowLossBuf = Alloc(cap);
        dCurBuf = Alloc(cap * h);
        dTmpBuf = Alloc(cap * h);
        dLnAccBuf = Alloc(cap * h);
        targetIdsBuf = Alloc(cap);
        posIdsBuf = Alloc(cap);
        cosBuf = Alloc(cap * headDim / 2);
        sinBuf = Alloc(cap * headDim / 2);
        loraTmpBuf = Alloc(cap * options.Rank);
        int maxOut = Math.Max(h, Math.Max(qDim, Math.Max(kvDim, options.IntermediateDim)));
        loraOutBuf = Alloc(cap * maxOut);
        loraDxBuf = Alloc(cap * maxOut);
        dQBuf = Alloc(cap * qDim);
        dKBuf = Alloc(cap * kvDim);
        dVBuf = Alloc(cap * kvDim);
        dAttnOutBuf = Alloc(cap * qDim);
        attnLseBuf = Alloc(cap * options.NumHeads);
        attnDeltaBuf = Alloc(cap * options.NumHeads);
        dGateBuf = Alloc(cap * options.IntermediateDim);
        dUpBuf = Alloc(cap * options.IntermediateDim);
        dMlpBuf = Alloc(cap * options.IntermediateDim);
        int maxIn = Math.Max(h, Math.Max(qDim, Math.Max(kvDim, options.IntermediateDim)));
        loraGradABuf = Alloc(maxIn * options.Rank);
        loraGradBBuf = Alloc(options.Rank * Math.Max(maxOut, maxIn));
    }

    void AllocateLayerActivations()
    {
        int cap = options.MaxSeqLen;
        int h = options.HiddenDim;
        for (int i = 0; i < options.NumLayers; i++)
        {
            activations[i] = new LayerActivations
            {
                Input = Alloc(cap * h),
                Normed1 = Alloc(cap * h),
                Q = Alloc(cap * qDim),
                K = Alloc(cap * kvDim),
                V = Alloc(cap * kvDim),
                AttnOut = Alloc(cap * qDim),
                AttnProj = Alloc(cap * h),
                PostAttn = Alloc(cap * h),
                Normed2 = Alloc(cap * h),
                Gate = Alloc(cap * options.IntermediateDim),
                Up = Alloc(cap * options.IntermediateDim),
                Mlp = Alloc(cap * options.IntermediateDim),
            };
        }
    }

    void AttachLoraIfRequested(LayerWeights layer)
    {
        if (options.Targets.HasFlag(SilkLlamaLoRATarget.Q)) layer.QLora = CreateLora(options.HiddenDim, qDim);
        if (options.Targets.HasFlag(SilkLlamaLoRATarget.K)) layer.KLora = CreateLora(options.HiddenDim, kvDim);
        if (options.Targets.HasFlag(SilkLlamaLoRATarget.V)) layer.VLora = CreateLora(options.HiddenDim, kvDim);
        if (options.Targets.HasFlag(SilkLlamaLoRATarget.O)) layer.OLora = CreateLora(qDim, options.HiddenDim);
        if (options.Targets.HasFlag(SilkLlamaLoRATarget.FFN))
        {
            layer.GateLora = CreateLora(options.HiddenDim, options.IntermediateDim);
            layer.UpLora = CreateLora(options.HiddenDim, options.IntermediateDim);
            layer.DownLora = CreateLora(options.IntermediateDim, options.HiddenDim);
        }
    }

    LoraPair CreateLora(int inFeatures, int outFeatures)
    {
        int aLen = inFeatures * options.Rank;
        int bLen = options.Rank * outFeatures;
        var a = Alloc(aLen);
        var b = Alloc(bLen);
        var gradA = Alloc(aLen);
        var gradB = Alloc(bLen);
        var mA = Alloc(aLen);
        var vA = Alloc(aLen);
        var mB = Alloc(bLen);
        var vB = Alloc(bLen);

        var rng = new Random(42);
        var aHost = new float[aLen];
        float bound = MathF.Sqrt(6f / inFeatures);
        for (int i = 0; i < aHost.Length; i++)
            aHost[i] = (float)(rng.NextDouble() * 2.0 * bound - bound);
        runtime.Upload(a, aHost);
        runtime.Upload(b, new float[bLen]);
        runtime.Upload(gradA, new float[aLen]);
        runtime.Upload(gradB, new float[bLen]);
        runtime.Upload(mA, new float[aLen]);
        runtime.Upload(vA, new float[aLen]);
        runtime.Upload(mB, new float[bLen]);
        runtime.Upload(vB, new float[bLen]);

        return new LoraPair
        {
            A = a,
            B = b,
            GradA = gradA,
            GradB = gradB,
            MA = mA,
            VA = vA,
            MB = mB,
            VB = vB,
            InFeatures = inFeatures,
            OutFeatures = outFeatures
        };
    }

    void EnsureRopeTables(int seqLen)
    {
        if (ropeTableRows >= seqLen) return;
        int half = headDim / 2;
        var cos = new float[seqLen * half];
        var sin = new float[seqLen * half];
        rotary.GetPositionTables(0, seqLen, out var cosMem, out var sinMem);
        cosMem.CopyTo(cos);
        sinMem.CopyTo(sin);
        runtime.Upload(cosBuf, cos.AsSpan(0, seqLen * half));
        runtime.Upload(sinBuf, sin.AsSpan(0, seqLen * half));
        ropeTableRows = seqLen;
    }

    void EnsurePosIds(int seqLen)
    {
        if (posIdHost is not null && posIdHost.Length >= seqLen) return;
        posIdHost = new int[seqLen];
        for (int i = 0; i < seqLen; i++) posIdHost[i] = i;
    }

    nint Alloc(int elements)
    {
        var h = runtime.Allocate(elements);
        ownedBuffers.Add(h);
        return h;
    }

    nint Upload(Dictionary<string, (float[] Data, int[] Shape)> tensors, string name)
    {
        if (!tensors.TryGetValue(name, out var t))
            throw new KeyNotFoundException($"Missing tensor '{name}'.");
        return UploadRaw(t.Data);
    }

    nint UploadRaw(float[] data)
    {
        var h = Alloc(data.Length);
        runtime.Upload(h, data);
        return h;
    }

    nint UploadTransposed(Dictionary<string, (float[] Data, int[] Shape)> tensors, string name)
    {
        if (!tensors.TryGetValue(name, out var t))
            throw new KeyNotFoundException($"Missing tensor '{name}'.");
        if (t.Shape.Length != 2) throw new InvalidOperationException($"Tensor '{name}' must be 2D.");
        int rows = t.Shape[0];
        int cols = t.Shape[1];
        var transposed = new float[rows * cols];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                transposed[c * rows + r] = t.Data[r * cols + c];
        var h = Alloc(transposed.Length);
        runtime.Upload(h, transposed);
        return h;
    }

    QuantizedMatrix UploadQuantizedTransposed(Dictionary<string, (float[] Data, int[] Shape)> tensors, string name, int inDim, int outDim)
    {
        if (!tensors.TryGetValue(name, out var t))
            throw new KeyNotFoundException($"Missing tensor '{name}'.");
        if (t.Shape.Length != 2) throw new InvalidOperationException($"Tensor '{name}' must be 2D.");
        int rows = t.Shape[0];
        int cols = t.Shape[1];
        if (cols != inDim || rows != outDim)
            throw new InvalidOperationException($"Tensor '{name}' shape [{rows},{cols}] does not match expected out/in [{outDim},{inDim}].");

        var transposed = new float[rows * cols];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                transposed[c * rows + r] = t.Data[r * cols + c];

        var (q, scales) = SilkInt8Quantizer.Quantize(transposed, inDim, outDim);
        int numBlocks = (inDim + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;

        var qHandle = Alloc(q.Length);
        runtime.Upload(qHandle, q.AsSpan());
        var sHandle = Alloc(scales.Length);
        runtime.Upload(sHandle, scales.AsSpan());
        return new QuantizedMatrix { Int8 = qHandle, Scale = sHandle, NumBlocks = numBlocks };
    }

    void ThrowIfDisposed()
    {
        if (disposed) throw new ObjectDisposedException(nameof(SilkLlamaLoRATrainer));
    }
}
