using Nivara.AutoDiff.Operations;
using Nivara.AutoDiff.Utilities;
using System.Buffers;
using System.Numerics;
using System.Runtime.InteropServices;

namespace Nivara.AutoDiff.Nn;

/// <summary>
/// Llama-family causal language model: token embedding, <c>numHiddenLayers</c> decoder
/// blocks, a final RMS norm, and a tied-embedding LM head producing logits over the
/// vocabulary. Inference-by-default: running outside a <c>GradientUtils.Grad()</c> scope
/// builds no graph nodes. Matches the <c>LlamaForCausalLM</c> structure used by SmolLM.
/// </summary>
/// <typeparam name="TModel">The compute (activation) floating-point type.</typeparam>
/// <typeparam name="TWeight">The storage (weight) floating-point type; the checkpoint dtype.</typeparam>
public class LlamaForCausalLM<TModel, TWeight> : Module<TModel>
    where TModel : struct, IFloatingPointIeee754<TModel>
    where TWeight : struct, IFloatingPointIeee754<TWeight>
{
    /// <summary>Gets the configured maximum number of positions for this model.</summary>
    public int MaxPositionEmbeddings => maxPositionEmbeddings;

    /// <summary>Gets the token embedding table (reused as the tied LM head).</summary>
    public Embedding<TModel, TWeight> Embed { get; }

    /// <summary>Optional INT8 block-32 quantized embedding/LM-head weights (decode path).</summary>
    public Int8Block32Weight? EmbedInt8 { get; set; }
    internal readonly LlamaDecoderBlock<TModel, TWeight>[] layers;
    internal readonly RMSNorm<TModel> finalNorm;
    internal readonly int vocabSize;
    internal readonly int maxPositionEmbeddings;
    internal readonly bool tieWordEmbeddings;
    internal readonly bool qkvBias;

    // Fused decode ping-pong scratch (inference-only; not registered with the module system).
    TModel[]? fusedH0;
    TModel[]? fusedH1;

    /// <summary>Gets the model's vocabulary size.</summary>
    public int VocabSize => vocabSize;

    /// <summary>Gets whether the LM head reuses the input embedding weights.</summary>
    public bool TieWordEmbeddings => tieWordEmbeddings;

    /// <summary>Gets whether the self-attention query/key/value projections carry a bias
    /// (Qwen2-style models; canonical Llama/SmolLM do not).</summary>
    public bool QkvBias => qkvBias;

    /// <summary>
    /// Initializes a Llama-family causal language model.
    /// </summary>
    /// <param name="vocabSize">Vocabulary size.</param>
    /// <param name="hiddenSize">Hidden dimension.</param>
    /// <param name="numHiddenLayers">Number of decoder blocks.</param>
    /// <param name="numHeads">Number of attention heads.</param>
    /// <param name="numKeyValueHeads">Number of key/value heads (GQA).</param>
    /// <param name="intermediateSize">MLP intermediate dimension.</param>
    /// <param name="rmsNormEps">RMSNorm epsilon.</param>
    /// <param name="maxPositionEmbeddings">Maximum sequence positions.</param>
    /// <param name="ropeTheta">RoPE theta.</param>
    /// <param name="tieWordEmbeddings">Whether the LM head reuses embedding weights.</param>
    /// <param name="qkvBias">Whether Q/K/V projections include bias.</param>
    public LlamaForCausalLM(
        int vocabSize,
        int hiddenSize,
        int numHiddenLayers,
        int numHeads,
        int numKeyValueHeads,
        int intermediateSize,
        float rmsNormEps = 1e-5f,
        int maxPositionEmbeddings = 2048,
        float ropeTheta = 10000f,
        bool tieWordEmbeddings = true,
        bool qkvBias = false)
        : this(vocabSize, hiddenSize, numHiddenLayers, numHeads, numKeyValueHeads, intermediateSize,
              rmsNormEps, maxPositionEmbeddings, ropeTheta, tieWordEmbeddings, qkvBias, false)
    {
    }

    internal LlamaForCausalLM(
        int vocabSize,
        int hiddenSize,
        int numHiddenLayers,
        int numHeads,
        int numKeyValueHeads,
        int intermediateSize,
        float rmsNormEps,
        int maxPositionEmbeddings,
        float ropeTheta,
        bool tieWordEmbeddings,
        bool qkvBias,
        bool skipWeightInitialization)
    {
        this.vocabSize = vocabSize;
        this.maxPositionEmbeddings = maxPositionEmbeddings;
        this.tieWordEmbeddings = tieWordEmbeddings;
        this.qkvBias = qkvBias;

        Embed = skipWeightInitialization
            ? Embedding<TModel, TWeight>.Uninitialized(vocabSize, hiddenSize)
            : new Embedding<TModel, TWeight>(vocabSize, hiddenSize);
        layers = new LlamaDecoderBlock<TModel, TWeight>[numHiddenLayers];
        for (int i = 0; i < numHiddenLayers; i++)
            layers[i] = new LlamaDecoderBlock<TModel, TWeight>(
                hiddenSize, numHeads, numKeyValueHeads, intermediateSize,
                rmsNormEps, maxPositionEmbeddings, ropeTheta, qkvBias, skipWeightInitialization);
        finalNorm = new RMSNorm<TModel>(hiddenSize, rmsNormEps);

        var modules = new Module<TModel>[layers.Length + 2];
        modules[0] = Embed;
        modules[^1] = finalNorm;
        for (int i = 0; i < layers.Length; i++)
            modules[i + 1] = layers[i];
        RegisterModules(modules);
    }

    /// <summary>
    /// Runs the full causal-LM stack over token IDs, returning logits <c>[L, vocabSize]</c>.
    /// Token IDs are passed as exact integers so they survive narrow compute dtypes.
    /// </summary>
    /// <param name="inputIds">Token IDs (length L)</param>
    /// <returns>Logits with shape <c>[L, vocabSize]</c></returns>
    public ReverseGradTensor<TModel> Forward(int[] inputIds)
    {
        if (inputIds == null) throw new ArgumentNullException(nameof(inputIds));
        ThrowIfMixedDtypeTraining();

        var h = Embed.Forward(inputIds); // [L, hidden]

        foreach (var layer in layers)
            h = layer.Forward(h);

        h = finalNorm.Forward(h); // [L, hidden]

        // Tied LM head: logits = h @ embedWeight^T, producing [L, vocab].
        var logits = TiedHead(h);
        logits.Reshape(h.Shape[0], vocabSize);
        return logits;
    }

    /// <inheritdoc />
    /// <remarks>Not supported; use <see cref="Forward(int[])"/> with token IDs.</remarks>
    public override ReverseGradTensor<TModel> Forward(ReverseGradTensor<TModel> input)
        => throw new NotImplementedException("Use Forward(int[] inputIds) for LlamaForCausalLM.");

    /// <summary>
    /// Attaches low-rank adapters to the selected causal-LM projections. The default target set is
    /// query and value; <see cref="LlamaLoRATarget.K"/>, <see cref="LlamaLoRATarget.O"/>, and
    /// <see cref="LlamaLoRATarget.FFN"/> widen the adapter surface.
    /// </summary>
    /// <param name="targets">Projections that should receive adapters.</param>
    /// <param name="rank">Adapter rank.</param>
    /// <param name="alpha">Adapter scaling factor.</param>
    /// <returns>The created adapters, one per selected projection per layer.</returns>
    public IReadOnlyList<LoRALinear<TModel, TWeight>> AttachLora(
        LlamaLoRATarget targets = LlamaLoRATarget.Q | LlamaLoRATarget.V,
        int rank = 8,
        TModel? alpha = null)
    {
        var adapters = new List<LoRALinear<TModel, TWeight>>();
        if (targets == LlamaLoRATarget.None) return adapters;

        foreach (var layer in layers)
        {
            if (targets.HasFlag(LlamaLoRATarget.Q))
            {
                var adapter = new LoRALinear<TModel, TWeight>(layer.Attention.QProj, rank, alpha);
                layer.Attention.QAdapter = adapter;
                adapters.Add(adapter);
            }

            if (targets.HasFlag(LlamaLoRATarget.K))
            {
                var adapter = new LoRALinear<TModel, TWeight>(layer.Attention.KProj, rank, alpha);
                layer.Attention.KAdapter = adapter;
                adapters.Add(adapter);
            }

            if (targets.HasFlag(LlamaLoRATarget.V))
            {
                var adapter = new LoRALinear<TModel, TWeight>(layer.Attention.VProj, rank, alpha);
                layer.Attention.VAdapter = adapter;
                adapters.Add(adapter);
            }

            if (targets.HasFlag(LlamaLoRATarget.O))
            {
                var adapter = new LoRALinear<TModel, TWeight>(layer.Attention.OProj, rank, alpha);
                layer.Attention.OAdapter = adapter;
                adapters.Add(adapter);
            }

            if (targets.HasFlag(LlamaLoRATarget.FFN))
            {
                var gate = new LoRALinear<TModel, TWeight>(layer.GateProj, rank, alpha);
                layer.GateAdapter = gate;
                var up = new LoRALinear<TModel, TWeight>(layer.UpProj, rank, alpha);
                layer.UpAdapter = up;
                var down = new LoRALinear<TModel, TWeight>(layer.DownProj, rank, alpha);
                layer.DownAdapter = down;
                adapters.AddRange(new[] { gate, up, down });
            }
        }

        return adapters;
    }

    /// <summary>
    /// Merges every attached LoRA adapter into its frozen base projection.
    /// </summary>
    public void MergeAllAdapters()
    {
        foreach (var layer in layers)
        {
            if (layer.Attention.QAdapter is LoRALinear<TModel, TWeight> qLora) qLora.Merge();
            if (layer.Attention.KAdapter is LoRALinear<TModel, TWeight> kLora) kLora.Merge();
            if (layer.Attention.VAdapter is LoRALinear<TModel, TWeight> vLora) vLora.Merge();
            if (layer.Attention.OAdapter is LoRALinear<TModel, TWeight> oLora) oLora.Merge();
            if (layer.GateAdapter is LoRALinear<TModel, TWeight> gateLora) gateLora.Merge();
            if (layer.UpAdapter is LoRALinear<TModel, TWeight> upLora) upLora.Merge();
            if (layer.DownAdapter is LoRALinear<TModel, TWeight> downLora) downLora.Merge();
        }
    }

    /// <summary>
    /// Gets the number of trainable adapter parameters implied by the selected target set.
    /// </summary>
    /// <param name="rank">Adapter rank.</param>
    /// <param name="targets">Projections that should receive adapters.</param>
    /// <returns>The adapter parameter count.</returns>
    public int AdapterParameterCount(int rank = 8, LlamaLoRATarget targets = LlamaLoRATarget.Q | LlamaLoRATarget.V)
    {
        int total = 0;
        foreach (var layer in layers)
        {
            if (targets.HasFlag(LlamaLoRATarget.Q)) total += rank * (layer.Attention.QProj.InFeatures + layer.Attention.QProj.OutFeatures);
            if (targets.HasFlag(LlamaLoRATarget.K)) total += rank * (layer.Attention.KProj.InFeatures + layer.Attention.KProj.OutFeatures);
            if (targets.HasFlag(LlamaLoRATarget.V)) total += rank * (layer.Attention.VProj.InFeatures + layer.Attention.VProj.OutFeatures);
            if (targets.HasFlag(LlamaLoRATarget.O)) total += rank * (layer.Attention.OProj.InFeatures + layer.Attention.OProj.OutFeatures);
            if (targets.HasFlag(LlamaLoRATarget.FFN))
            {
                total += rank * (layer.GateProj.InFeatures + layer.GateProj.OutFeatures);
                total += rank * (layer.UpProj.InFeatures + layer.UpProj.OutFeatures);
                total += rank * (layer.DownProj.InFeatures + layer.DownProj.OutFeatures);
            }
        }
        return total;
    }

    /// <summary>
    /// Runs the causal-LM stack for a <em>single</em> token during cached inference, returning
    /// logits <c>[1, vocabSize]</c>. The token's hidden state is embedded and passed through every
    /// layer's <see cref="LlamaDecoderBlock{TModel, TWeight}.ForwardCached"/>, which appends the new
    /// key/value to the supplied <see cref="LlamaKVCache{TModel}"/> and attends against the cached
    /// prefix. Numerically identical to processing the token as the final position of a full
    /// <see cref="Forward(int[])"/> call.
    /// </summary>
    /// <param name="tokenId">The new token id</param>
    /// <param name="positionOffset">Absolute position of this token</param>
    /// <param name="cache">The shared KV cache (positions 0..<paramref name="positionOffset"/>-1)</param>
    /// <returns>Logits with shape <c>[1, vocabSize]</c></returns>
    public ReverseGradTensor<TModel> ForwardCached(int tokenId, int positionOffset, LlamaKVCache<TModel> cache)
    {
        if (tokenId < 0 || tokenId >= vocabSize) throw new ArgumentOutOfRangeException(nameof(tokenId));
        if (positionOffset < 0) throw new ArgumentOutOfRangeException(nameof(positionOffset));
        ArgumentNullException.ThrowIfNull(cache);
        ThrowIfMixedDtypeTraining();

        cache.Ensure(positionOffset + 1);

        // Inference-default: outside a Grad scope the fused single-token kernel runs each block
        // with zero steady-state allocations (reuses the per-layer scratch + the ping-pong).
        if (!GradientUtils.IsGradEnabled && LlamaFusedKernels.DecoderBlockFused && !HasAnyAdapter())
            return ForwardCachedFusedCore(tokenId, positionOffset, cache);

        var h = Embed.Forward(tokenId); // [1, hidden]

        for (int i = 0; i < layers.Length; i++)
        {
            var layer = layers[i];
            h = layer.ForwardCached(h, positionOffset, cache.keys[i], cache.values[i], positionOffset);
        }

        h = finalNorm.Forward(h); // [1, hidden]

        var logits = TiedHead(h);
        logits.Reshape(1, vocabSize);
        return logits;
    }

    /// <summary>
    /// Runs the causal-LM stack over an entire prompt <em>at once</em> during cached-inference
    /// prefill, capturing every layer's key/value rows into <paramref name="cache"/> and returning
    /// the <c>[1, vocabSize]</c> logits for the <em>last</em> prompt position (mirroring
    /// <see cref="ForwardCached"/>'s return shape so <c>Generate</c>/<c>Select</c> call sites are
    /// unchanged). One batched pass reads the weights once instead of one full-model walk per
    /// token; the captured cache layout is exactly what the fused decode path consumes, so decode
    /// after prefill is unchanged. The last hidden row is fed to the tied LM head as a single-row
    /// matmul — bit-identical to row <c>L-1</c> of the full-sequence head
    /// (<see cref="Forward(int[])"/>) without allocating the <c>L × vocab</c> logits block.
    /// </summary>
    /// <param name="inputIds">Prompt token IDs (length L ≥ 1)</param>
    /// <param name="cache">The shared KV cache to seed (positions <c>[0, L)</c>)</param>
    /// <returns>Logits with shape <c>[1, vocabSize]</c> for the last prompt position</returns>
    public ReverseGradTensor<TModel> ForwardPrefill(int[] inputIds, LlamaKVCache<TModel> cache)
    {
        if (inputIds == null) throw new ArgumentNullException(nameof(inputIds));
        if (inputIds.Length == 0) throw new ArgumentException("Prefill requires at least one token.", nameof(inputIds));
        ArgumentNullException.ThrowIfNull(cache);
        ThrowIfMixedDtypeTraining();
        for (int i = 0; i < inputIds.Length; i++)
            if (inputIds[i] < 0 || inputIds[i] >= vocabSize)
                throw new ArgumentOutOfRangeException(nameof(inputIds), inputIds[i], $"Token id {inputIds[i]} out of range 0..{vocabSize - 1}.");

        cache.Ensure(inputIds.Length);

        if (!GradientUtils.IsGradEnabled && LlamaFusedKernels.DecoderBlockFused && !HasAnyAdapter())
            return ForwardPrefillFusedCore(inputIds, cache);

        var h = Embed.Forward(inputIds); // [L, hidden]

        for (int i = 0; i < layers.Length; i++)
        {
            var layer = layers[i];
            h = layer.ForwardPrefill(h, 0, cache.keys[i], cache.values[i]);
        }

        h = finalNorm.Forward(h); // [L, hidden]

        // Tied LM head on the last hidden row only: [1, hidden] @ [vocab, hidden]^T -> [1, vocab].
        int hidden = h.Shape[1];
        int rows = h.Shape[0];
        var lastRow = new TModel[hidden];
        if (h.Data.TryGetSpan(out var hSpan))
            hSpan.Slice((rows - 1) * hidden, hidden).CopyTo(lastRow);
        else
            for (int i = 0; i < hidden; i++) lastRow[i] = h[(rows - 1) * hidden + i];
        var last = ReverseGradTensor<TModel>.FromMatrix(lastRow, 1, hidden, requiresGrad: false);

        var logits = TiedHead(last);
        logits.Reshape(1, vocabSize);
        return logits;
    }

    /// <summary>
    /// Grows <paramref name="cache"/> to at least <see cref="MaxPositionEmbeddings"/> when it is
    /// using dynamic growth, so later decode steps do not reallocate. Caches constructed with an
    /// explicit maximum capacity are left unchanged.
    /// </summary>
    public void PrepareCache(LlamaKVCache<TModel> cache)
    {
        ArgumentNullException.ThrowIfNull(cache);
        if (cache.MaxCapacity == 0)
            cache.Ensure(MaxPositionEmbeddings);
    }

    /// <summary>
    /// Tied LM head. Matching dtypes keep the autograd matmul (identical arithmetic to before the
    /// storage/compute split); mixed dtypes run the span kernel and return a plain tensor when the
    /// input does not require gradients (frozen narrow base, inference-only), or build the standard
    /// tracked matmul node over the F32 compute input when it does (for example frozen narrow base
    /// plus F32 adapters such as <see cref="LoRALinear{TModel, TWeight}"/>).
    /// </summary>
    ReverseGradTensor<TModel> TiedHead(ReverseGradTensor<TModel> h)
    {
        if (typeof(TModel) == typeof(TWeight))
            return ReverseGradOperations.MatMulTransposedB(h, (ReverseGradTensor<TModel>)(object)Embed.Weight!.Tensor);

        if (!h.Data.TryGetSpan(out var hSpan))
            throw new InvalidOperationException("Tied-head input must be null-free.");

        // Mixed storage + tracked input: the frozen narrow weight cannot take part in a same-type
        // backward node, so run the head matmul through the standard tracked graph node over the
        // F32 compute input; the narrow weight is the constant.
        if (!h.RequiresGrad)
            return TiedHead(hSpan, h.Shape[0]);

        Embed.Weight!.Tensor.Data.TryGetSpan(out var weightSpan);
        var weightData = new TModel[vocabSize * Embed.EmbeddingDim];
        for (int i = 0; i < weightData.Length; i++)
            weightData[i] = TModel.CreateChecked(weightSpan[i]);
        var weightTensor = ReverseGradTensor<TModel>.FromMatrix(weightData, vocabSize, Embed.EmbeddingDim, requiresGrad: false);
        return ReverseGradOperations.MatMulTransposedB(h, weightTensor);
    }

    ReverseGradTensor<TModel> TiedHead(ReadOnlySpan<TModel> rows, int rowCount)
    {
        if (!Embed.Weight!.Tensor.Data.TryGetSpan(out var weightSpan))
            throw new InvalidOperationException("Embedding weight must be null-free.");

        int hidden = Embed.EmbeddingDim;
        var logits = new TModel[rowCount * vocabSize];
        LlamaFusedKernels.MixedMatMulTransposedB(rows, weightSpan, logits, rowCount, hidden, vocabSize);
        return ReverseGradTensor<TModel>.FromMatrix(logits, rowCount, vocabSize, requiresGrad: false);
    }

    /// <summary>
    /// Quantizes all decode projections (and the tied embedding/LM head) to INT8 block-32 and
    /// attaches them for the fused decode path. Dense weights are retained for fallback/Grad.
    /// Supports F32 and BF16 storage weights. No-op-friendly: call only when INT8 is desired.
    /// </summary>
    public void QuantizeWeightsToInt8()
    {
        for (int i = 0; i < layers.Length; i++)
        {
            var layer = layers[i];
            layer.Attention.QProjInt8 = QuantizeLinear(layer.Attention.QProj);
            layer.Attention.KProjInt8 = QuantizeLinear(layer.Attention.KProj);
            layer.Attention.VProjInt8 = QuantizeLinear(layer.Attention.VProj);
            layer.Attention.OProjInt8 = QuantizeLinear(layer.Attention.OProj);
            layer.GateProjInt8 = QuantizeLinear(layer.GateProj);
            layer.UpProjInt8 = QuantizeLinear(layer.UpProj);
            layer.DownProjInt8 = QuantizeLinear(layer.DownProj);
        }
        EmbedInt8 = QuantizeEmbedding();
    }

    /// <summary>
    /// Exports current (possibly merged) weights into a tensor dictionary matching the provided template's keys and shapes.
    /// </summary>
    public Dictionary<string, (TWeight[] Data, int[] Shape)> ExportToTensorDict(Dictionary<string, (TWeight[] Data, int[] Shape)> template)
    {
        ArgumentNullException.ThrowIfNull(template);
        var dst = new Dictionary<string, (TWeight[] Data, int[] Shape)>(template.Count, StringComparer.Ordinal);

        if (template.TryGetValue("model.embed_tokens.weight", out var embT) && Embed.Weight is not null && Embed.Weight.Tensor.Data.TryGetSpan(out var embSpan))
        {
            var arr = new TWeight[embSpan.Length];
            embSpan.CopyTo(arr);
            dst["model.embed_tokens.weight"] = (arr, (int[])embT.Shape.Clone());
        }

        if (template.TryGetValue("model.norm.weight", out var fnT) && finalNorm.Weight is not null && finalNorm.Weight.Tensor.Data.TryGetSpan(out var fnSpan))
        {
            var arr = new TWeight[fnSpan.Length];
            if (typeof(TWeight) == typeof(TModel))
            {
                fnSpan.CopyTo(MemoryMarshal.Cast<TWeight, TModel>(arr.AsSpan()));
            }
            else
            {
                for (int i = 0; i < fnSpan.Length; i++)
                    arr[i] = TWeight.CreateChecked(fnSpan[i]);
            }
            dst["model.norm.weight"] = (arr, (int[])fnT.Shape.Clone());
        }

        for (int i = 0; i < layers.Length; i++)
        {
            var layer = layers[i];
            string pfx = $"model.layers.{i}";

            ExportLinearWeight(dst, template, $"{pfx}.self_attn.q_proj.weight", layer.Attention.QProj);
            ExportLinearWeight(dst, template, $"{pfx}.self_attn.k_proj.weight", layer.Attention.KProj);
            ExportLinearWeight(dst, template, $"{pfx}.self_attn.v_proj.weight", layer.Attention.VProj);
            ExportLinearWeight(dst, template, $"{pfx}.self_attn.o_proj.weight", layer.Attention.OProj);
            ExportLinearWeight(dst, template, $"{pfx}.mlp.gate_proj.weight", layer.GateProj);
            ExportLinearWeight(dst, template, $"{pfx}.mlp.up_proj.weight", layer.UpProj);
            ExportLinearWeight(dst, template, $"{pfx}.mlp.down_proj.weight", layer.DownProj);

            ExportLinearBias(dst, template, $"{pfx}.self_attn.q_proj.bias", layer.Attention.QProj);
            ExportLinearBias(dst, template, $"{pfx}.self_attn.k_proj.bias", layer.Attention.KProj);
            ExportLinearBias(dst, template, $"{pfx}.self_attn.v_proj.bias", layer.Attention.VProj);
            ExportLinearBias(dst, template, $"{pfx}.self_attn.o_proj.bias", layer.Attention.OProj);

            ExportRmsNormWeight(dst, template, $"{pfx}.input_layernorm.weight", layer.InputNorm);
            ExportRmsNormWeight(dst, template, $"{pfx}.post_attention_layernorm.weight", layer.PostNorm);
        }

        foreach (var (key, value) in template)
        {
            if (!dst.ContainsKey(key))
                dst[key] = ((TWeight[])value.Data.Clone(), (int[])value.Shape.Clone());
        }

        return dst;
    }

    void ExportLinearWeight(
        Dictionary<string, (TWeight[] Data, int[] Shape)> dst,
        Dictionary<string, (TWeight[] Data, int[] Shape)> template,
        string key,
        Nivara.AutoDiff.Nn.Linear<TModel, TWeight> linear)
    {
        if (!template.TryGetValue(key, out var t)) return;
        if (linear.Weight is null || !linear.Weight.Tensor.Data.TryGetSpan(out var span)) return;
        var arr = new TWeight[span.Length];
        span.CopyTo(arr);
        dst[key] = (arr, (int[])t.Shape.Clone());
    }

    void ExportLinearBias(
        Dictionary<string, (TWeight[] Data, int[] Shape)> dst,
        Dictionary<string, (TWeight[] Data, int[] Shape)> template,
        string key,
        Nivara.AutoDiff.Nn.Linear<TModel, TWeight> linear)
    {
        if (!template.TryGetValue(key, out var t)) return;
        if (linear.Bias is null || !linear.Bias.Tensor.Data.TryGetSpan(out var span)) return;
        var arr = new TWeight[span.Length];
        if (typeof(TWeight) == typeof(TModel))
        {
            span.CopyTo(MemoryMarshal.Cast<TWeight, TModel>(arr.AsSpan()));
        }
        else
        {
            for (int i = 0; i < span.Length; i++)
                arr[i] = TWeight.CreateChecked(span[i]);
        }
        dst[key] = (arr, (int[])t.Shape.Clone());
    }

    void ExportRmsNormWeight(
        Dictionary<string, (TWeight[] Data, int[] Shape)> dst,
        Dictionary<string, (TWeight[] Data, int[] Shape)> template,
        string key,
        Nivara.AutoDiff.Nn.RMSNorm<TModel> norm)
    {
        if (!template.TryGetValue(key, out var t)) return;
        if (norm.Weight is null || !norm.Weight.Tensor.Data.TryGetSpan(out var span)) return;
        var arr = new TWeight[span.Length];
        if (typeof(TWeight) == typeof(TModel))
        {
            span.CopyTo(MemoryMarshal.Cast<TWeight, TModel>(arr.AsSpan()));
        }
        else
        {
            for (int i = 0; i < span.Length; i++)
                arr[i] = TWeight.CreateChecked(span[i]);
        }
        dst[key] = (arr, (int[])t.Shape.Clone());
    }

    Int8Block32Weight? QuantizeLinear(Linear<TModel, TWeight> linear)
    {
        if (linear.Weight is null) return null;
        if (!linear.Weight.Tensor.Data.TryGetSpan(out var span)) return null;
        int outF = linear.OutFeatures;
        int inF = linear.InFeatures;
        // weights stored [outF, inF] (checkpoint layout); quantizer transposes to [inF, outF].
        if (typeof(TWeight) == typeof(float))
        {
            var fspan = MemoryMarshal.Cast<TWeight, float>(span);
            var (w, s) = Int8Block32Quantizer.QuantizeFromCheckpoint(fspan, outF, inF);
            return Int8Block32Quantizer.ToWeight(w, s, inF, outF);
        }
        if (typeof(TWeight) == typeof(BFloat16))
        {
            var bspan = MemoryMarshal.Cast<TWeight, BFloat16>(span);
            var bits = MemoryMarshal.Cast<BFloat16, ushort>(bspan);
            var (w, s) = Int8Block32Quantizer.QuantizeFromBf16(bits, outF, inF);
            return Int8Block32Quantizer.ToWeight(w, s, inF, outF);
        }
        return null;
    }

    Int8Block32Weight? QuantizeEmbedding()
    {
        if (Embed.Weight is null) return null;
        if (!Embed.Weight.Tensor.Data.TryGetSpan(out var span)) return null;
        int vocab = vocabSize;
        int hidden = Embed.EmbeddingDim;
        if (typeof(TWeight) == typeof(float))
        {
            var fspan = MemoryMarshal.Cast<TWeight, float>(span);
            var (w, s) = Int8Block32Quantizer.QuantizeFromCheckpoint(fspan, vocab, hidden);
            return Int8Block32Quantizer.ToWeight(w, s, hidden, vocab);
        }
        if (typeof(TWeight) == typeof(BFloat16))
        {
            var bspan = MemoryMarshal.Cast<TWeight, BFloat16>(span);
            var bits = MemoryMarshal.Cast<BFloat16, ushort>(bspan);
            var (w, s) = Int8Block32Quantizer.QuantizeFromBf16(bits, vocab, hidden);
            return Int8Block32Quantizer.ToWeight(w, s, hidden, vocab);
        }
        return null;
    }

    void ThrowIfMixedDtypeTraining()
    {
        if (GradientUtils.IsGradEnabled && typeof(TModel) != typeof(TWeight) && !IsFrozen)
            throw new InvalidOperationException(
                $"LlamaForCausalLM<{typeof(TModel).Name}, {typeof(TWeight).Name}> is inference-only when the " +
                "compute and weight dtypes differ and the base is not frozen: the narrow weights have no " +
                "same-type backward node. Freeze the base for adapter (for example LoRA) training with " +
                "compute-type adapter gradients.");
    }

    bool HasAnyAdapter()
    {
        foreach (var layer in layers)
            if (layer.HasAdapter) return true;
        return false;
    }

    static void CopyEmbeddingRow(ReadOnlySpan<TWeight> weights, int tokenId, int hidden, Span<TModel> destination)
    {
        var row = weights.Slice(tokenId * hidden, hidden);
        if (typeof(TWeight) == typeof(TModel))
        {
            MemoryMarshal.Cast<TWeight, TModel>(row).CopyTo(destination);
            return;
        }
        for (int j = 0; j < hidden; j++)
            destination[j] = TModel.CreateChecked(row[j]);
    }

    ReverseGradTensor<TModel> ForwardCachedFusedCore(int tokenId, int positionOffset, LlamaKVCache<TModel> cache)
    {
        int hidden = Embed.EmbeddingDim;
        if (fusedH0 is null || fusedH0.Length != hidden)
        {
            fusedH0 = new TModel[hidden];
            fusedH1 = new TModel[hidden];
        }

        Embed.Weight!.Tensor.Data.TryGetSpan(out var embedSpan);
        CopyEmbeddingRow(embedSpan, tokenId, hidden, fusedH0);

        var cur = fusedH0!;
        var alt = fusedH1!;
        for (int i = 0; i < layers.Length; i++)
        {
            layers[i].ForwardCachedFused(cur, alt, positionOffset, cache.keys[i], cache.values[i], positionOffset);
            (cur, alt) = (alt, cur);
        }

        // Final norm in place (plus gamma multiply), then the tied LM head GEMV into a fresh
        // [1, vocab] logits buffer — the required return value (allocated per decode step).
        finalNorm.Weight!.Tensor.Data.TryGetSpan(out var finalGamma);
        LlamaFusedKernels.RMSNormForwardInPlace(cur, finalGamma, 1, hidden, double.CreateChecked(finalNorm.Eps));
        var logits = new TModel[vocabSize];
        if (typeof(TModel) == typeof(float) && EmbedInt8 is { } embW && !GradientUtils.IsGradEnabled)
            Int8Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(cur.AsSpan()), embW, MemoryMarshal.Cast<TModel, float>(logits.AsSpan()), 1, hidden, vocabSize);
        else
            LlamaFusedKernels.MixedMatMulTransposedB(cur, embedSpan, logits, 1, hidden, vocabSize);
        return ReverseGradTensor<TModel>.FromMatrix(logits, 1, vocabSize, requiresGrad: false);
    }

    ReverseGradTensor<TModel> ForwardPrefillFusedCore(int[] inputIds, LlamaKVCache<TModel> cache)
    {
        int L = inputIds.Length;
        int hidden = Embed.EmbeddingDim;
        int chunk = L * hidden;

        var h0 = ArrayPool<TModel>.Shared.Rent(Math.Max(chunk, 1));
        var h1 = ArrayPool<TModel>.Shared.Rent(Math.Max(chunk, 1));
        try
        {
            Embed.Weight!.Tensor.Data.TryGetSpan(out var embedSpan);
            for (int t = 0; t < L; t++)
                CopyEmbeddingRow(embedSpan, inputIds[t], hidden, h0.AsSpan(t * hidden, hidden));

            var cur = h0;
            var alt = h1;
            for (int i = 0; i < layers.Length; i++)
            {
                layers[i].ForwardPrefillFused(cur.AsSpan(0, chunk), alt.AsSpan(0, chunk), 0, cache.keys[i], cache.values[i]);
                (cur, alt) = (alt, cur);
            }

            // Final norm over the whole chunk in place (plus gamma multiply), then the tied LM head GEMV on
            // the last hidden row only, into a fresh [1, vocab] logits buffer (the required return value).
            finalNorm.Weight!.Tensor.Data.TryGetSpan(out var finalGamma);
            LlamaFusedKernels.RMSNormForwardInPlace(cur, finalGamma, L, hidden, double.CreateChecked(finalNorm.Eps));
            var logits = new TModel[vocabSize];
            if (typeof(TModel) == typeof(float) && EmbedInt8 is { } embW && !GradientUtils.IsGradEnabled)
                Int8Block32Kernels.MatMulTransposedB(MemoryMarshal.Cast<TModel, float>(cur.AsSpan((L - 1) * hidden, hidden)), embW, MemoryMarshal.Cast<TModel, float>(logits.AsSpan()), 1, hidden, vocabSize);
            else
                LlamaFusedKernels.MixedMatMulTransposedB(cur.AsSpan((L - 1) * hidden, hidden), embedSpan, logits, 1, hidden, vocabSize);
            return ReverseGradTensor<TModel>.FromMatrix(logits, 1, vocabSize, requiresGrad: false);
        }
        finally
        {
            ArrayPool<TModel>.Shared.Return(h0);
            ArrayPool<TModel>.Shared.Return(h1);
        }
    }
}

/// <summary>
/// Same-dtype convenience alias: <c>LlamaForCausalLM&lt;T&gt;</c> is
/// <see cref="LlamaForCausalLM{TModel, TWeight}"/> with one dtype for both storage and compute.
/// </summary>
public sealed class LlamaForCausalLM<T> : LlamaForCausalLM<T, T>
    where T : struct, IFloatingPointIeee754<T>
{
    /// <summary>
    /// Initializes a Llama-family causal language model with the same storage and compute type.
    /// </summary>
    /// <param name="vocabSize">Vocabulary size.</param>
    /// <param name="hiddenSize">Hidden dimension.</param>
    /// <param name="numHiddenLayers">Number of decoder blocks.</param>
    /// <param name="numHeads">Number of attention heads.</param>
    /// <param name="numKeyValueHeads">Number of key/value heads (GQA).</param>
    /// <param name="intermediateSize">MLP intermediate dimension.</param>
    /// <param name="rmsNormEps">RMSNorm epsilon.</param>
    /// <param name="maxPositionEmbeddings">Maximum sequence positions.</param>
    /// <param name="ropeTheta">RoPE theta.</param>
    /// <param name="tieWordEmbeddings">Whether the LM head reuses embedding weights.</param>
    /// <param name="qkvBias">Whether Q/K/V projections include bias.</param>
    public LlamaForCausalLM(
        int vocabSize,
        int hiddenSize,
        int numHiddenLayers,
        int numHeads,
        int numKeyValueHeads,
        int intermediateSize,
        float rmsNormEps = 1e-5f,
        int maxPositionEmbeddings = 2048,
        float ropeTheta = 10000f,
        bool tieWordEmbeddings = true,
        bool qkvBias = false)
        : base(vocabSize, hiddenSize, numHiddenLayers, numHeads, numKeyValueHeads, intermediateSize,
            rmsNormEps, maxPositionEmbeddings, ropeTheta, tieWordEmbeddings, qkvBias)
    {
    }
}
