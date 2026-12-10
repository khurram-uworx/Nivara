using Nivara.AI;
using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Operations;
using Nivara.AutoDiff.Utilities;
using System.Buffers;
using System.Numerics;
using System.Runtime.InteropServices;
namespace Nivara.Samples;

/// <summary>
/// Selects which causal-LM projections receive a <see cref="LoRALinear{TModel, TWeight}"/> adapter.
/// </summary>
[Flags]
public enum LlamaLoRATarget
{
    None = 0,
    Q = 1,
    K = 2,
    V = 4,
    O = 8,
    FFN = 16,
}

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
    /// Attaches low-rank adapters to the projections named by canonical LoRA target names.
    /// This overload accepts the same target vocabulary used by <see cref="LoraAdapterArtifact"/>
    /// (<c>q</c>, <c>k</c>, <c>v</c>, <c>o</c>, <c>gate</c>, <c>up</c>, <c>down</c>, <c>ffn</c>),
    /// so callers can pass <c>artifact.Manifest.Targets</c> without mapping to <see cref="LlamaLoRATarget"/>.
    /// </summary>
    /// <param name="targets">Canonical target names (e.g. from a loaded adapter manifest).</param>
    /// <param name="rank">Adapter rank.</param>
    /// <param name="alpha">Adapter scaling factor.</param>
    /// <returns>The created adapters, one per selected projection per layer.</returns>
    /// <remarks>
    /// Attachment only: this creates adapter modules on the reference model. Load weights with
    /// <see cref="LoraCpuApplier.Apply{TModel, TWeight}(IReadOnlyList{LoRALinear{TModel, TWeight}}, LoraAdapterArtifact, string?, IReadOnlyList{string}?)"/>.
    /// The reference model represents FFN adapters as a unit (<see cref="LlamaLoRATarget.FFN"/> = gate+up+down);
    /// requesting only part of the FFN trio is rejected.
    /// </remarks>
    public IReadOnlyList<LoRALinear<TModel, TWeight>> AttachLora(IReadOnlyList<string> targets, int rank, float alpha)
    {
        ArgumentNullException.ThrowIfNull(targets);
        var parsed = ParseLoraTargets(targets);
        return AttachLora(parsed, rank, TModel.CreateChecked(alpha));
    }

    /// <summary>
    /// Attaches low-rank adapters described by a canonical LoRA adapter artifact.
    /// Reads targets, rank, and alpha from the artifact manifest; does not load adapter weights.
    /// </summary>
    /// <param name="artifact">Loaded adapter artifact.</param>
    /// <returns>The created adapters, one per selected projection per layer.</returns>
    /// <remarks>
    /// Typical consumption: <c>var artifact = LoraAdapterIO.LoadAuto(path);</c>
    /// <c>var adapters = model.AttachLora(artifact);</c>
    /// <c>LoraCpuApplier.Apply(adapters, artifact);</c>
    /// </remarks>
    public IReadOnlyList<LoRALinear<TModel, TWeight>> AttachLora(LoraAdapterArtifact artifact)
    {
        ArgumentNullException.ThrowIfNull(artifact);
        var targets = artifact.Manifest.Targets ?? throw new ArgumentException("Adapter manifest targets are missing.", nameof(artifact));
        return AttachLora(targets, artifact.Manifest.Rank, artifact.Manifest.Alpha);
    }

    static LlamaLoRATarget ParseLoraTargets(IReadOnlyList<string> targets)
    {
        var normalized = LoraAdapterIO.NormalizeTargets(targets);
        var result = LlamaLoRATarget.None;
        bool hasGate = false;
        bool hasUp = false;
        bool hasDown = false;
        bool hasFfn = false;

        foreach (var name in normalized)
        {
            switch (name)
            {
                case "q":
                    result |= LlamaLoRATarget.Q;
                    break;
                case "k":
                    result |= LlamaLoRATarget.K;
                    break;
                case "v":
                    result |= LlamaLoRATarget.V;
                    break;
                case "o":
                    result |= LlamaLoRATarget.O;
                    break;
                case "gate":
                    hasGate = true;
                    result |= LlamaLoRATarget.FFN;
                    break;
                case "up":
                    hasUp = true;
                    result |= LlamaLoRATarget.FFN;
                    break;
                case "down":
                    hasDown = true;
                    result |= LlamaLoRATarget.FFN;
                    break;
                case "ffn":
                    hasFfn = true;
                    result |= LlamaLoRATarget.FFN;
                    break;
                default:
                    throw new ArgumentException($"Unknown LoRA target '{name}'.", nameof(targets));
            }
        }

        if (!hasFfn && (hasGate || hasUp || hasDown) && !(hasGate && hasUp && hasDown))
            throw new ArgumentException("Partial FFN target selection is not supported by the reference model: specify gate,up,down together (or ffn).", nameof(targets));

        if (result == LlamaLoRATarget.None)
            throw new ArgumentException("At least one LoRA target must be specified.", nameof(targets));

        return result;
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
    /// <param name="alpha">Adapter scaling factor (retained for API symmetry; not part of the count).</param>
    /// <param name="targets">Projections that should receive adapters.</param>
    /// <returns>The adapter parameter count.</returns>
    public int AdapterParameterCount(int rank = 8, TModel? alpha = null, LlamaLoRATarget targets = LlamaLoRATarget.Q | LlamaLoRATarget.V)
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

/// <summary>
/// Holds the per-layer key/value caches for cached inference on
/// <see cref="LlamaForCausalLM{T}"/>. Each layer stores the RoPE'd keys and values (per-KV-head,
/// row-major) of every generated position. Buffers grow on demand and are reused across steps.
/// Call <see cref="Reset"/> before starting a new generation sequence.
/// </summary>
public sealed class LlamaKVCache<T> : IDisposable where T : struct, IFloatingPointIeee754<T>
{
    internal readonly T[][] keys;
    internal readonly T[][] values;
    readonly int maxCapacity;
    int capacity;
    bool disposed;

    /// <summary>Creates a fresh cache sized for <paramref name="numLayers"/> layers.</summary>
    public LlamaKVCache(int numLayers, int kvWidth, int initialCapacity = 16, int maxCapacity = 0)
    {
        if (numLayers <= 0) throw new ArgumentOutOfRangeException(nameof(numLayers));
        if (kvWidth <= 0) throw new ArgumentOutOfRangeException(nameof(kvWidth));
        if (initialCapacity < 1) throw new ArgumentOutOfRangeException(nameof(initialCapacity));
        if (maxCapacity < 0) throw new ArgumentOutOfRangeException(nameof(maxCapacity));
        if (maxCapacity > 0 && maxCapacity < initialCapacity)
            throw new ArgumentOutOfRangeException(nameof(maxCapacity), "Maximum capacity must be at least the initial capacity.");

        keys = new T[numLayers][];
        values = new T[numLayers][];

        if (maxCapacity > 0)
        {
            this.maxCapacity = maxCapacity;
            capacity = maxCapacity;
            initialCapacity = maxCapacity;
        }
        else
        {
            this.maxCapacity = 0;
            capacity = initialCapacity;
        }

        for (int i = 0; i < numLayers; i++)
        {
            keys[i] = new T[capacity * kvWidth];
            values[i] = new T[capacity * kvWidth];
        }
        KvWidth = kvWidth;
    }

    /// <summary>Gets the per-KV-head width of each cached row.</summary>
    public int KvWidth { get; }

    /// <summary>Gets the current capacity in cached positions.</summary>
    public int Capacity => capacity;

    /// <summary>Gets the configured maximum capacity, or 0 when growth is dynamic.</summary>
    public int MaxCapacity => maxCapacity;

    /// <summary>Returns the buffers to their initial size and clears the position counter.</summary>
    public void Reset()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        capacity = keys[0].Length / KvWidth;
        for (int i = 0; i < keys.Length; i++)
        {
            Array.Clear(keys[i]);
            Array.Clear(values[i]);
        }
    }

    internal void Ensure(int neededLength)
    {
        if (neededLength <= capacity) return;
        if (maxCapacity > 0)
            throw new ArgumentOutOfRangeException(nameof(neededLength),
                $"Requested length {neededLength} exceeds the cache maximum capacity of {maxCapacity}.");

        int newCap = Math.Max(capacity * 2, neededLength);
        for (int i = 0; i < keys.Length; i++)
        {
            var newK = new T[newCap * KvWidth];
            var newV = new T[newCap * KvWidth];
            Array.Copy(keys[i], newK, capacity * KvWidth);
            Array.Copy(values[i], newV, capacity * KvWidth);
            keys[i] = newK;
            values[i] = newV;
        }
        capacity = newCap;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (disposed) return;
        Array.Clear(keys);   // drop references so the pooled buffers can be collected
        Array.Clear(values);
        disposed = true;
    }
}

/// <summary>Configuration for a SmolLM / Llama-family causal LM.</summary>
public sealed record LlamaConfig : LLamaConfigLike
{
    public int HiddenSize { get; init; } = 576;
    public int NumHiddenLayers { get; init; } = 30;
    public int NumAttentionHeads { get; init; } = 9;
    public int NumKeyValueHeads { get; init; } = 3;
    public int IntermediateSize { get; init; } = 1536;
    public int VocabSize { get; init; } = 49152;
    public int MaxPositionEmbeddings { get; init; } = 2048;
    public float RmsNormEps { get; init; } = 1e-5f;
    public float RopeTheta { get; init; } = 10000f;
    public bool TieWordEmbeddings { get; init; } = true;
    public bool AttentionBias { get; init; } = true;
    public int BosTokenId { get; init; } = 1;
    public int EosTokenId { get; init; } = 2;
    public int PadTokenId { get; init; } = 2;
    public string HiddenAct { get; init; } = "silu";
    public static LlamaConfig FromJson(string json)
    {
        var config = new LlamaConfig();
        var props = typeof(LlamaConfig).GetProperties();
        foreach (var prop in props)
        {
            var key = SnakeKey(prop.Name);
            var idx = json.IndexOf($"\"{key}\"", StringComparison.OrdinalIgnoreCase);
            if (idx < 0) continue;
            var colonIdx = json.IndexOf(':', idx);
            var endIdx = json.IndexOfAny([',', '}', ']'], colonIdx);
            var valStr = json.Substring(colonIdx + 1, endIdx - colonIdx - 1).Trim();
            if (prop.PropertyType == typeof(int) && int.TryParse(valStr, out int intVal))
                prop.SetValue(config, intVal);
            else if (prop.PropertyType == typeof(float) && float.TryParse(valStr, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float floatVal))
                prop.SetValue(config, floatVal);
            else if (prop.PropertyType == typeof(bool) && bool.TryParse(valStr, out bool boolVal))
                prop.SetValue(config, boolVal);
            else if (prop.PropertyType == typeof(string))
                prop.SetValue(config, valStr.Trim('"'));
        }
        return config;
    }

    static string SnakeKey(string pascal)
    {
        if (pascal == "NumHiddenLayers") return "num_hidden_layers";
        if (pascal == "NumAttentionHeads") return "num_attention_heads";
        if (pascal == "NumKeyValueHeads") return "num_key_value_heads";
        if (pascal == "HiddenSize") return "hidden_size";
        if (pascal == "IntermediateSize") return "intermediate_size";
        if (pascal == "VocabSize") return "vocab_size";
        if (pascal == "MaxPositionEmbeddings") return "max_position_embeddings";
        if (pascal == "RmsNormEps") return "rms_norm_eps";
        if (pascal == "RopeTheta") return "rope_theta";
        if (pascal == "TieWordEmbeddings") return "tie_word_embeddings";
        if (pascal == "BosTokenId") return "bos_token_id";
        if (pascal == "EosTokenId") return "eos_token_id";
        if (pascal == "PadTokenId") return "pad_token_id";
        if (pascal == "HiddenAct") return "hidden_act";
        if (pascal == "AttentionBias") return "attention_bias";
        return pascal.ToLowerInvariant();
    }
}

/// <summary>/// Loads Llama/SmolLM safetensors (or a pre-read tensor dictionary) into a
/// <see cref="LlamaForCausalLM{TModel, TWeight}"/>. Key layout follows the HF Llama convention
/// (<c>model.embed_tokens.weight</c>, <c>model.layers.{i}.self_attn.{q,k,v,o}_proj.weight</c>,
/// <c>model.layers.{i}.mlp.{gate,up,down}_proj.weight</c>, <c>model.norm.weight</c>), and the
/// embedding weight is reused for the tied LM head.
/// </summary>
public static class LlamaLoader
{
    public static LlamaForCausalLM<TModel, TWeight> Load<TModel, TWeight>(
        LLamaConfigLike config,
        Dictionary<string, (TWeight[] Data, int[] Shape)> tensors,
        bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        // Qwen2-style checkpoints carry bias on the query/key/value projections; canonical
        // Llama/SmolLM do not. Honor an explicit config flag in addition to tensor presence so a
        // config that declares bias but ships tensors under alternate naming still loads, while
        // configs that declare no bias remain unaffected. Tensor presence keeps real checkpoints
        // authoritative.
        bool qkvBias = config.AttentionBias || tensors.ContainsKey("model.layers.0.self_attn.q_proj.bias");

        var model = new LlamaForCausalLM<TModel, TWeight>(
            config.VocabSize,
            config.HiddenSize,
            config.NumHiddenLayers,
            config.NumAttentionHeads,
            config.NumKeyValueHeads,
            config.IntermediateSize,
            config.RmsNormEps,
            config.MaxPositionEmbeddings,
            config.RopeTheta,
            config.TieWordEmbeddings,
            qkvBias,
            true);

        StateDictLoader.LoadEmbed(model.Embed, tensors, "model.embed_tokens.weight");
        StateDictLoader.LoadRMSNorm(model.finalNorm, tensors, "model.norm");

        for (int i = 0; i < model.layers.Length; i++)
        {
            var layer = model.layers[i];
            var p = $"model.layers.{i}";
            StateDictLoader.LoadRMSNorm(layer.InputNorm, tensors, $"{p}.input_layernorm");
            StateDictLoader.LoadRMSNorm(layer.PostNorm, tensors, $"{p}.post_attention_layernorm");
            StateDictLoader.LoadLinear(layer.Attention.QProj, tensors, $"{p}.self_attn.q_proj");
            StateDictLoader.LoadLinear(layer.Attention.KProj, tensors, $"{p}.self_attn.k_proj");
            StateDictLoader.LoadLinear(layer.Attention.VProj, tensors, $"{p}.self_attn.v_proj");
            StateDictLoader.LoadLinear(layer.Attention.OProj, tensors, $"{p}.self_attn.o_proj");
            StateDictLoader.LoadLinear(layer.GateProj, tensors, $"{p}.mlp.gate_proj");
            StateDictLoader.LoadLinear(layer.UpProj, tensors, $"{p}.mlp.up_proj");
            StateDictLoader.LoadLinear(layer.DownProj, tensors, $"{p}.mlp.down_proj");
        }

        if (!requiresGrad) model.Freeze();
        model.Eval();
        return model;
    }

    // -----------------------------------------------------------------------
    // Config + tokenizer loading helpers (shared by SmolLM and Qwen)
    // -----------------------------------------------------------------------

    /// <summary>
    /// Reads <c>config.json</c> from <paramref name="modelDir"/> and builds the matching
    /// <see cref="Gpt2BpeTokenizer"/>. Qwen checkpoints need their added tokens merged from
    /// <c>tokenizer.json</c>; SmolLM does not. When <paramref name="qwen"/> is null the
    /// choice is inferred from the directory name / config (rope theta, vocab size).
    /// </summary>
    public static (LlamaConfig Config, Gpt2BpeTokenizer Tokenizer) LoadConfigAndTokenizer(
        string modelDir, bool? qwen = null)
    {
        var config = LlamaConfig.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));
        bool isQwen = qwen ?? IsQwenModel(modelDir, config);

        string vocabPath = Path.Combine(modelDir, "vocab.json");
        string mergesPath = Path.Combine(modelDir, "merges.txt");
        if (isQwen)
        {
            var tokenizer = new Gpt2BpeTokenizer(
                vocabPath,
                mergesPath,
                tokenizerJsonPath: Path.Combine(modelDir, "tokenizer.json"));
            return (config, tokenizer);
        }
        var smolTokenizer = new Gpt2BpeTokenizer(vocabPath, mergesPath);
        return (config, smolTokenizer);
    }

    /// <summary>SmolLM-specific config + tokenizer loading (no added-token merge).</summary>
    public static (LlamaConfig Config, Gpt2BpeTokenizer Tokenizer) LoadSmolLMConfigAndTokenizer(string modelDir)
        => LoadConfigAndTokenizer(modelDir, false);

    /// <summary>Qwen-specific config + tokenizer loading (merges added tokens from tokenizer.json).</summary>
    public static (LlamaConfig Config, Gpt2BpeTokenizer Tokenizer) LoadQwenConfigAndTokenizer(string modelDir)
        => LoadConfigAndTokenizer(modelDir, true);

    /// <summary>
    /// Loads a model directory into a <see cref="LlamaForCausalLM{TModel,TWeight}"/> together
    /// with its <see cref="LlamaConfig"/> and <see cref="Gpt2BpeTokenizer"/>. Reads
    /// <c>model.safetensors</c> from <paramref name="modelDir"/> as <typeparamref name="TWeight"/>.
    /// </summary>
    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        LoadModel<TModel, TWeight>(string modelDir, bool? qwen = null, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var (config, tokenizer) = LoadConfigAndTokenizer(modelDir, qwen);
        var tensors = SafeTensorsLoader.Read<TWeight>(Path.Combine(modelDir, "model.safetensors"));
        var model = Load<TModel, TWeight>(config, tensors, requiresGrad);
        return (model, config, tokenizer);
    }

    /// <summary>Compat overload accepting pre-read tensors (avoids a second safetensors parse).</summary>
    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        LoadModel<TModel, TWeight>(
            Dictionary<string, (TWeight[] Data, int[] Shape)> tensors,
            string modelDir,
            bool? qwen = null,
            bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var (config, tokenizer) = LoadConfigAndTokenizer(modelDir, qwen);
        var model = Load<TModel, TWeight>(config, tensors, requiresGrad);
        return (model, config, tokenizer);
    }

    /// <summary>SmolLM-specific model-directory loader.</summary>
    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        LoadSmolLM<TModel, TWeight>(string modelDir, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LoadModel<TModel, TWeight>(modelDir, false, requiresGrad);

    /// <summary>Qwen-specific model-directory loader.</summary>
    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        LoadQwen<TModel, TWeight>(string modelDir, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LoadModel<TModel, TWeight>(modelDir, true, requiresGrad);

    /// <summary>
    /// Convenience overload: <c>Load(modelDir)</c> returns the model/config/tokenizer tuple.
    /// </summary>
    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        Load<TModel, TWeight>(string modelDir, bool? qwen = null, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LoadModel<TModel, TWeight>(modelDir, qwen, requiresGrad);

    static bool IsQwenModel(string modelDir, LlamaConfig config)
    {
        var name = Path.GetFileName(modelDir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar))
            .ToLowerInvariant();
        if (name.Contains("qwen")) return true;
        if (config.RopeTheta >= 100000f) return true;
        if (config.VocabSize >= 100000) return true;
        return false;
    }
}

/// <summary>
/// Minimal structural view of <see cref="LlamaConfig"/> consumed by
/// <c>LlamaLoader.Load&lt;TModel, TWeight&gt;</c> to avoid a hard dependency between the
/// loader and the record.
/// </summary>
public interface LLamaConfigLike
{
    int VocabSize { get; }
    int HiddenSize { get; }
    int NumHiddenLayers { get; }
    int NumAttentionHeads { get; }
    int NumKeyValueHeads { get; }
    int IntermediateSize { get; }
    float RmsNormEps { get; }
    int MaxPositionEmbeddings { get; }
    float RopeTheta { get; }
    bool TieWordEmbeddings { get; }
    bool AttentionBias { get; }
}

/// <summary>
/// Alias for <see cref="LlamaLoader"/> for callers that expect a dedicated model-loader type.
/// </summary>
public static class LlamaModelLoader
{
    public static (LlamaConfig Config, Gpt2BpeTokenizer Tokenizer) LoadConfigAndTokenizer(string modelDir, bool? qwen = null)
        => LlamaLoader.LoadConfigAndTokenizer(modelDir, qwen);

    public static (LlamaConfig Config, Gpt2BpeTokenizer Tokenizer) LoadSmolLMConfigAndTokenizer(string modelDir)
        => LlamaLoader.LoadSmolLMConfigAndTokenizer(modelDir);

    public static (LlamaConfig Config, Gpt2BpeTokenizer Tokenizer) LoadQwenConfigAndTokenizer(string modelDir)
        => LlamaLoader.LoadQwenConfigAndTokenizer(modelDir);

    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        LoadModel<TModel, TWeight>(string modelDir, bool? qwen = null, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LlamaLoader.LoadModel<TModel, TWeight>(modelDir, qwen, requiresGrad);

    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        LoadModel<TModel, TWeight>(Dictionary<string, (TWeight[] Data, int[] Shape)> tensors, string modelDir, bool? qwen = null, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LlamaLoader.LoadModel<TModel, TWeight>(tensors, modelDir, qwen, requiresGrad);

    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        LoadSmolLM<TModel, TWeight>(string modelDir, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LlamaLoader.LoadSmolLM<TModel, TWeight>(modelDir, requiresGrad);

    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        LoadQwen<TModel, TWeight>(string modelDir, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LlamaLoader.LoadQwen<TModel, TWeight>(modelDir, requiresGrad);

    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        Load<TModel, TWeight>(string modelDir, bool? qwen = null, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LlamaLoader.Load<TModel, TWeight>(modelDir, qwen, requiresGrad);
}

public static class CausalLmLoader
{
    public static (LlamaConfig Config, Gpt2BpeTokenizer Tokenizer) LoadConfigAndTokenizer(string modelDir, bool? qwen = null)
        => LlamaLoader.LoadConfigAndTokenizer(modelDir, qwen);

    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        LoadModel<TModel, TWeight>(string modelDir, bool? qwen = null, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LlamaLoader.LoadModel<TModel, TWeight>(modelDir, qwen, requiresGrad);

    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        Load<TModel, TWeight>(string modelDir, bool? qwen = null, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LlamaLoader.Load<TModel, TWeight>(modelDir, qwen, requiresGrad);
}

