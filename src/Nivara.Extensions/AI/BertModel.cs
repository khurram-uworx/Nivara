using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Operations;
using System.Numerics;

namespace Nivara.AI;

/// <summary>
/// Represents bert config.
/// </summary>
public sealed record BertConfig
{
    /// <summary>Gets or sets hidden size.</summary>
    public int HiddenSize { get; init; } = 384;
    /// <summary>Gets or sets num attention heads.</summary>
    public int NumAttentionHeads { get; init; } = 12;
    /// <summary>Gets or sets num hidden layers.</summary>
    public int NumHiddenLayers { get; init; } = 6;
    /// <summary>Gets or sets intermediate size.</summary>
    public int IntermediateSize { get; init; } = 1536;
    /// <summary>Gets or sets max position embeddings.</summary>
    public int MaxPositionEmbeddings { get; init; } = 512;
    /// <summary>Gets or sets vocab size.</summary>
    public int VocabSize { get; init; } = 30522;
    /// <summary>Gets or sets layer norm eps.</summary>
    public float LayerNormEps { get; init; } = 1e-12f;

    /// <summary>
    /// Executes from json.
    /// </summary>
    /// <param name="json">The json.</param>
    /// <returns>The result.</returns>
    public static BertConfig FromJson(string json)
    {
        var config = new BertConfig();
        var props = typeof(BertConfig).GetProperties();
        foreach (var prop in props)
        {
            var key = $"\"{JsonSnakeCase(prop.Name)}\"";
            var idx = json.IndexOf(key, StringComparison.OrdinalIgnoreCase);
            if (idx < 0) continue;
            var colonIdx = json.IndexOf(':', idx);
            var endIdx = json.IndexOfAny([',', '}'], colonIdx);
            var valStr = json.Substring(colonIdx + 1, endIdx - colonIdx - 1).Trim();
            if (prop.PropertyType == typeof(int) && int.TryParse(valStr, out int intVal))
                prop.SetValue(config, intVal);
            else if (prop.PropertyType == typeof(float) && float.TryParse(valStr, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float floatVal))
                prop.SetValue(config, floatVal);
        }
        return config;
    }

    static string JsonSnakeCase(string pascalCase)
    {
        return string.Concat(pascalCase.Select((c, i) =>
            i > 0 && char.IsUpper(c) ? "_" + char.ToLower(c) : char.ToLower(c).ToString()));
    }
}

/// <summary>
/// Represents bert self attention.
/// </summary>
public class BertSelfAttention<TModel, TWeight> : Module<TModel> where TModel : struct, IFloatingPointIeee754<TModel> where TWeight : struct, IFloatingPointIeee754<TWeight>
{
    /// <summary>
    /// Executes q proj.
    /// </summary>
    /// <returns>The result.</returns>
    public readonly Linear<TModel, TWeight> qProj;
    /// <summary>
    /// Executes k proj.
    /// </summary>
    /// <returns>The result.</returns>
    public readonly Linear<TModel, TWeight> kProj;
    /// <summary>
    /// Executes v proj.
    /// </summary>
    /// <returns>The result.</returns>
    public readonly Linear<TModel, TWeight> vProj;
    /// <summary>
    /// Executes o proj.
    /// </summary>
    /// <returns>The result.</returns>
    public readonly Linear<TModel, TWeight> oProj;
    readonly int embedDim;
    readonly int _numHeads;
    readonly TModel _scale;

    /// <summary>
    /// Initializes a new instance of the <see cref="BertSelfAttention{TModel, TWeight}"/> class.
    /// </summary>
    /// <param name="embedDim">The embed dim.</param>
    /// <param name="numHeads">The num heads.</param>
    public BertSelfAttention(int embedDim, int numHeads)
        : this(embedDim, numHeads, false)
    {
    }

    internal BertSelfAttention(int embedDim, int numHeads, bool skipWeightInitialization)
    {
        if (skipWeightInitialization)
        {
            qProj = Linear<TModel, TWeight>.Uninitialized(embedDim, embedDim);
            kProj = Linear<TModel, TWeight>.Uninitialized(embedDim, embedDim);
            vProj = Linear<TModel, TWeight>.Uninitialized(embedDim, embedDim);
            oProj = Linear<TModel, TWeight>.Uninitialized(embedDim, embedDim);
        }
        else
        {
            qProj = new Linear<TModel, TWeight>(embedDim, embedDim);
            kProj = new Linear<TModel, TWeight>(embedDim, embedDim);
            vProj = new Linear<TModel, TWeight>(embedDim, embedDim);
            oProj = new Linear<TModel, TWeight>(embedDim, embedDim);
        }
        this.embedDim = embedDim;
        _numHeads = numHeads;
        _scale = TModel.CreateChecked(1.0 / Math.Sqrt(embedDim / numHeads));
        RegisterModules(qProj, kProj, vProj, oProj);
    }

    /// <inheritdoc />
    public override ReverseGradTensor<TModel> Forward(ReverseGradTensor<TModel> input)
    {
        var Q = qProj.Forward(input);
        var K = kProj.Forward(input);
        var V = vProj.Forward(input);
        return oProj.Forward(MultiHeadAttention(Q, K, V, null));
    }

    /// <summary>
    /// Executes forward with valid length.
    /// </summary>
    /// <param name="input">The input.</param>
    /// <param name="validLength">The valid length.</param>
    /// <returns>The result.</returns>
    public ReverseGradTensor<TModel> ForwardWithValidLength(ReverseGradTensor<TModel> input, int validLength)
    {
        var Q = qProj.Forward(input);
        var K = kProj.Forward(input);
        var V = vProj.Forward(input);

        return oProj.Forward(ReverseGradOperations.MultiHeadAttention(Q, K, V, _numHeads, _scale, null, -1, validLength));
    }

    /// <summary>
    /// Executes forward with mask.
    /// </summary>
    /// <param name="input">The input.</param>
    /// <param name="paddingMask">The padding mask.</param>
    /// <returns>The result.</returns>
    public ReverseGradTensor<TModel> ForwardWithMask(ReverseGradTensor<TModel> input, ReverseGradTensor<TModel>? paddingMask)
    {
        var Q = qProj.Forward(input);
        var K = kProj.Forward(input);
        var V = vProj.Forward(input);

        ReverseGradTensor<TModel>? mask = null;
        if (paddingMask != null)
        {
            int L = Q.Shape[0];
            var maskData = new TModel[L * L];
            for (int j = 0; j < paddingMask.Length && j < L; j++)
                if (paddingMask.Data[j] is TModel pv && float.CreateChecked(pv) < 0.5f)
                    for (int i = 0; i < L; i++)
                        maskData[i * L + j] = TModel.CreateChecked(float.NegativeInfinity);
            mask = ReverseGradTensor<TModel>.FromMatrix(maskData, L, L, requiresGrad: false);
        }

        return oProj.Forward(MultiHeadAttention(Q, K, V, mask));
    }

    /// <summary>
    /// Executes forward batched.
    /// </summary>
    /// <returns>The result.</returns>
    public ReverseGradTensor<TModel> ForwardBatched(
        ReverseGradTensor<TModel> input, ReverseGradTensor<TModel> attentionMask, int batchSize, int seqLen)
    {
        var Q = qProj.Forward(input);
        var K = kProj.Forward(input);
        var V = vProj.Forward(input);

        Q.Reshape(batchSize, seqLen, embedDim);
        K.Reshape(batchSize, seqLen, embedDim);
        V.Reshape(batchSize, seqLen, embedDim);

        var mask = BuildBatchedPaddingMask(attentionMask, batchSize, seqLen);
        var attn = ReverseGradOperations.BatchedMultiHeadAttention(Q, K, V, _numHeads, _scale, mask);
        attn.Reshape(batchSize * seqLen, embedDim);

        return oProj.Forward(attn);
    }

    static ReverseGradTensor<TModel> BuildBatchedPaddingMask(
        ReverseGradTensor<TModel> attentionMask, int batchSize, int seqLen)
    {
        var maskData = new TModel[batchSize * seqLen * seqLen];
        var negInf = TModel.CreateChecked(double.NegativeInfinity);

        for (int b = 0; b < batchSize; b++)
        {
            int rowBase = b * seqLen * seqLen;
            int maskBase = b * seqLen;
            for (int j = 0; j < seqLen; j++)
            {
                if (attentionMask.Data[maskBase + j] == TModel.Zero)
                {
                    for (int i = 0; i < seqLen; i++)
                        maskData[rowBase + i * seqLen + j] = negInf;
                }
            }
        }

        var tensor = ReverseGradTensor<TModel>.FromArray(maskData, requiresGrad: false);
        tensor.Reshape(batchSize, seqLen, seqLen);
        return tensor;
    }

    ReverseGradTensor<TModel> MultiHeadAttention(
        ReverseGradTensor<TModel> Q, ReverseGradTensor<TModel> K, ReverseGradTensor<TModel> V,
        ReverseGradTensor<TModel>? mask)
    {
        return ReverseGradOperations.MultiHeadAttention(Q, K, V, _numHeads, _scale, mask);
    }
}

/// <summary>
/// Represents bert layer.
/// </summary>
public class BertLayer<TModel, TWeight> : Module<TModel> where TModel : struct, IFloatingPointIeee754<TModel> where TWeight : struct, IFloatingPointIeee754<TWeight>
{
    /// <summary>The ln1.</summary>
    public readonly LayerNorm<TModel> ln1;
    /// <summary>
    /// Executes attn.
    /// </summary>
    /// <returns>The result.</returns>
    public readonly BertSelfAttention<TModel, TWeight> attn;
    /// <summary>The ln2.</summary>
    public readonly LayerNorm<TModel> ln2;
    /// <summary>
    /// Executes fc1.
    /// </summary>
    /// <returns>The result.</returns>
    public readonly Linear<TModel, TWeight> fc1;
    /// <summary>
    /// Executes fc2.
    /// </summary>
    /// <returns>The result.</returns>
    public readonly Linear<TModel, TWeight> fc2;

    /// <summary>
    /// Initializes a new instance of the <see cref="BertLayer{TModel, TWeight}"/> class.
    /// </summary>
    /// <param name="hiddenSize">The hidden size.</param>
    /// <param name="intermediateSize">The intermediate size.</param>
    /// <param name="numHeads">The num heads.</param>
    /// <param name="eps">The eps.</param>
    public BertLayer(int hiddenSize, int intermediateSize, int numHeads, float eps)
        : this(hiddenSize, intermediateSize, numHeads, eps, false)
    {
    }

    internal BertLayer(int hiddenSize, int intermediateSize, int numHeads, float eps, bool skipWeightInitialization)
    {
        ln1 = new LayerNorm<TModel>(hiddenSize, eps);
        attn = new BertSelfAttention<TModel, TWeight>(hiddenSize, numHeads, skipWeightInitialization);
        ln2 = new LayerNorm<TModel>(hiddenSize, eps);
        if (skipWeightInitialization)
        {
            fc1 = Linear<TModel, TWeight>.Uninitialized(hiddenSize, intermediateSize, true);
            fc2 = Linear<TModel, TWeight>.Uninitialized(intermediateSize, hiddenSize, true);
        }
        else
        {
            fc1 = new Linear<TModel, TWeight>(hiddenSize, intermediateSize, bias: true);
            fc2 = new Linear<TModel, TWeight>(intermediateSize, hiddenSize, bias: true);
        }
        RegisterModules(ln1, attn, ln2, fc1, fc2);
    }

    /// <inheritdoc />
    public override ReverseGradTensor<TModel> Forward(ReverseGradTensor<TModel> input)
    {
        var h = attn.Forward(input);
        h = ReverseGradOperations.Add(h, input);
        h = ln1.Forward(h);

        var h2 = fc1.Forward(h);
        h2 = ReverseGradOperations.GeluExact(h2);
        h2 = fc2.Forward(h2);
        h2 = ReverseGradOperations.Add(h2, h);
        h2 = ln2.Forward(h2);
        return h2;
    }

    /// <summary>
    /// Executes forward with mask.
    /// </summary>
    /// <param name="input">The input.</param>
    /// <param name="paddingMask">The padding mask.</param>
    /// <returns>The result.</returns>
    public ReverseGradTensor<TModel> ForwardWithMask(ReverseGradTensor<TModel> input, ReverseGradTensor<TModel>? paddingMask)
    {
        var h = attn.ForwardWithMask(input, paddingMask);
        h = ReverseGradOperations.Add(h, input);
        h = ln1.Forward(h);

        var h2 = fc1.Forward(h);
        h2 = ReverseGradOperations.GeluExact(h2);
        h2 = fc2.Forward(h2);
        h2 = ReverseGradOperations.Add(h2, h);
        h2 = ln2.Forward(h2);
        return h2;
    }

    /// <summary>
    /// Executes forward batched.
    /// </summary>
    /// <returns>The result.</returns>
    public ReverseGradTensor<TModel> ForwardBatched(
        ReverseGradTensor<TModel> input, ReverseGradTensor<TModel> attentionMask, int batchSize, int seqLen)
    {
        var h = attn.ForwardBatched(input, attentionMask, batchSize, seqLen);
        h = ReverseGradOperations.Add(h, input);
        h = ln1.Forward(h);

        var h2 = fc1.Forward(h);
        h2 = ReverseGradOperations.GeluExact(h2);
        h2 = fc2.Forward(h2);
        h2 = ReverseGradOperations.Add(h2, h);
        h2 = ln2.Forward(h2);
        return h2;
    }
}

/// <summary>
/// Represents bert encoder.
/// </summary>
public class BertEncoder<TModel, TWeight> : Module<TModel> where TModel : struct, IFloatingPointIeee754<TModel> where TWeight : struct, IFloatingPointIeee754<TWeight>
{
    /// <summary>
    /// Executes word embed.
    /// </summary>
    /// <returns>The result.</returns>
    public readonly Embedding<TModel, TWeight> wordEmbed;
    /// <summary>
    /// Executes pos embed.
    /// </summary>
    /// <returns>The result.</returns>
    public readonly Embedding<TModel, TWeight> posEmbed;
    /// <summary>
    /// Executes token type embed.
    /// </summary>
    /// <returns>The result.</returns>
    public readonly Embedding<TModel, TWeight>? tokenTypeEmbed;
    /// <summary>The embed ln.</summary>
    public readonly LayerNorm<TModel> embedLn;
    /// <summary>
    /// Executes layers.
    /// </summary>
    /// <returns>The result.</returns>
    public readonly BertLayer<TModel, TWeight>[] layers;
    readonly bool _includeTokenTypeEmbedding;

    /// <summary>
    /// Initializes a new instance of the <see cref="BertEncoder{TModel, TWeight}"/> class.
    /// </summary>
    /// <param name="config">The config.</param>
    /// <param name="includeTokenTypeEmbedding">The include token type embedding.</param>
    public BertEncoder(BertConfig config, bool includeTokenTypeEmbedding = true)
        : this(config, includeTokenTypeEmbedding, false)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="BertEncoder{TModel, TWeight}"/> class.
    /// </summary>
    /// <param name="config">The config.</param>
    /// <param name="includeTokenTypeEmbedding">The include token type embedding.</param>
    /// <param name="skipWeightInitialization">The skip weight initialization.</param>
    public BertEncoder(BertConfig config, bool includeTokenTypeEmbedding, bool skipWeightInitialization)
    {
        _includeTokenTypeEmbedding = includeTokenTypeEmbedding;
        wordEmbed = skipWeightInitialization
            ? Embedding<TModel, TWeight>.Uninitialized(config.VocabSize, config.HiddenSize)
            : new Embedding<TModel, TWeight>(config.VocabSize, config.HiddenSize);
        posEmbed = skipWeightInitialization
            ? Embedding<TModel, TWeight>.Uninitialized(config.MaxPositionEmbeddings, config.HiddenSize)
            : new Embedding<TModel, TWeight>(config.MaxPositionEmbeddings, config.HiddenSize);
        if (includeTokenTypeEmbedding)
            tokenTypeEmbed = skipWeightInitialization
                ? Embedding<TModel, TWeight>.Uninitialized(2, config.HiddenSize)
                : new Embedding<TModel, TWeight>(2, config.HiddenSize);
        embedLn = new LayerNorm<TModel>(config.HiddenSize, config.LayerNormEps);
        layers = new BertLayer<TModel, TWeight>[config.NumHiddenLayers];
        for (int i = 0; i < config.NumHiddenLayers; i++)
            layers[i] = new BertLayer<TModel, TWeight>(config.HiddenSize, config.IntermediateSize, config.NumAttentionHeads, config.LayerNormEps, skipWeightInitialization);

        RegisterModules(wordEmbed, posEmbed, embedLn);
        if (includeTokenTypeEmbedding)
            RegisterModules(tokenTypeEmbed!);
        foreach (var layer in layers)
            RegisterModules(layer);
    }

    ReverseGradTensor<TModel> TokenTypeEmb(int len)
    {
        var ttIds = new TModel[len];
        Array.Fill(ttIds, TModel.Zero);
        var ttInput = ReverseGradTensor<TModel>.FromArray(ttIds, requiresGrad: false);
        ttInput.Reshape(len);
        return tokenTypeEmbed!.Forward(ttInput);
    }

    /// <inheritdoc />
    public override ReverseGradTensor<TModel> Forward(ReverseGradTensor<TModel> input)
    {
        int seqLen = input.Shape[0];

        var posIds = new TModel[seqLen];
        for (int i = 0; i < seqLen; i++) posIds[i] = TModel.CreateChecked(i);
        var posEmbInput = ReverseGradTensor<TModel>.FromArray(posIds, requiresGrad: false);
        posEmbInput.Reshape(seqLen);

        var wordEmb = wordEmbed.Forward(input);
        var posEmb = posEmbed.Forward(posEmbInput);
        var hidden = _includeTokenTypeEmbedding
            ? ReverseGradOperations.Add(wordEmb, ReverseGradOperations.Add(posEmb, TokenTypeEmb(seqLen)))
            : ReverseGradOperations.Add(wordEmb, posEmb);
        hidden = embedLn.Forward(hidden);

        for (int i = 0; i < layers.Length; i++)
            hidden = layers[i].Forward(hidden);

        return hidden;
    }

    /// <summary>
    /// Executes forward with mask.
    /// </summary>
    /// <param name="input">The input.</param>
    /// <param name="paddingMask">The padding mask.</param>
    /// <returns>The result.</returns>
    public ReverseGradTensor<TModel> ForwardWithMask(ReverseGradTensor<TModel> input, ReverseGradTensor<TModel>? paddingMask)
    {
        int seqLen = input.Shape[0];

        var posIds = new TModel[seqLen];
        for (int i = 0; i < seqLen; i++) posIds[i] = TModel.CreateChecked(i);
        var posEmbInput = ReverseGradTensor<TModel>.FromArray(posIds, requiresGrad: false);
        posEmbInput.Reshape(seqLen);

        var wordEmb = wordEmbed.Forward(input);
        var posEmb = posEmbed.Forward(posEmbInput);
        var hidden = _includeTokenTypeEmbedding
            ? ReverseGradOperations.Add(wordEmb, ReverseGradOperations.Add(posEmb, TokenTypeEmb(seqLen)))
            : ReverseGradOperations.Add(wordEmb, posEmb);
        hidden = embedLn.Forward(hidden);

        foreach (var layer in layers)
            hidden = layer.ForwardWithMask(hidden, paddingMask);

        return hidden;
    }

    /// <summary>
    /// Executes forward batched.
    /// </summary>
    /// <returns>The result.</returns>
    public ReverseGradTensor<TModel> ForwardBatched(
        ReverseGradTensor<TModel> input, ReverseGradTensor<TModel> attentionMask, int batchSize, int seqLen)
    {
        var posIds = new TModel[batchSize * seqLen];
        for (int b = 0; b < batchSize; b++)
            for (int i = 0; i < seqLen; i++)
                posIds[b * seqLen + i] = TModel.CreateChecked(i);
        var posEmbInput = ReverseGradTensor<TModel>.FromArray(posIds, requiresGrad: false);
        posEmbInput.Reshape(batchSize * seqLen);

        var wordEmb = wordEmbed.Forward(input);
        var posEmb = posEmbed.Forward(posEmbInput);
        var hidden = _includeTokenTypeEmbedding
            ? ReverseGradOperations.Add(wordEmb, ReverseGradOperations.Add(posEmb, TokenTypeEmb(batchSize * seqLen)))
            : ReverseGradOperations.Add(wordEmb, posEmb);
        hidden = embedLn.Forward(hidden);

        foreach (var layer in layers)
            hidden = layer.ForwardBatched(hidden, attentionMask, batchSize, seqLen);

        return hidden;
    }

    /// <summary>
    /// Exact-integer-index variant of <see cref="Forward(ReverseGradTensor{TModel})"/>. Token IDs
    /// are supplied as <see cref="int"/> and never round-tripped through the compute dtype
    /// <typeparamref name="TModel"/>, so this is the correct overload for narrow-precision dtypes
    /// (BFloat16 / Half) whose integer range cannot represent typical vocabularies.
    /// </summary>
    public ReverseGradTensor<TModel> Forward(int[] inputIds)
    {
        int seqLen = inputIds.Length;

        var posIds = new TModel[seqLen];
        for (int i = 0; i < seqLen; i++) posIds[i] = TModel.CreateChecked(i);
        var posEmbInput = ReverseGradTensor<TModel>.FromArray(posIds, requiresGrad: false);
        posEmbInput.Reshape(seqLen);

        var wordEmb = wordEmbed.Forward(inputIds);
        var posEmb = posEmbed.Forward(posEmbInput);
        var hidden = _includeTokenTypeEmbedding
            ? ReverseGradOperations.Add(wordEmb, ReverseGradOperations.Add(posEmb, TokenTypeEmb(seqLen)))
            : ReverseGradOperations.Add(wordEmb, posEmb);
        hidden = embedLn.Forward(hidden);

        for (int i = 0; i < layers.Length; i++)
            hidden = layers[i].Forward(hidden);

        return hidden;
    }

    /// <summary>
    /// Exact-integer-index variant of <see cref="ForwardWithMask(ReverseGradTensor{TModel}, ReverseGradTensor{TModel}?)"/>.
    /// See <see cref="Forward(int[])"/> for why token IDs are passed as <see cref="int"/>.
    /// </summary>
    public ReverseGradTensor<TModel> ForwardWithMask(int[] inputIds, ReverseGradTensor<TModel>? paddingMask)
    {
        int seqLen = inputIds.Length;

        var posIds = new TModel[seqLen];
        for (int i = 0; i < seqLen; i++) posIds[i] = TModel.CreateChecked(i);
        var posEmbInput = ReverseGradTensor<TModel>.FromArray(posIds, requiresGrad: false);
        posEmbInput.Reshape(seqLen);

        var wordEmb = wordEmbed.Forward(inputIds);
        var posEmb = posEmbed.Forward(posEmbInput);
        var hidden = _includeTokenTypeEmbedding
            ? ReverseGradOperations.Add(wordEmb, ReverseGradOperations.Add(posEmb, TokenTypeEmb(seqLen)))
            : ReverseGradOperations.Add(wordEmb, posEmb);
        hidden = embedLn.Forward(hidden);

        foreach (var layer in layers)
            hidden = layer.ForwardWithMask(hidden, paddingMask);

        return hidden;
    }

    /// <summary>
    /// Exact-integer-index variant of
    /// <see cref="ForwardBatched(ReverseGradTensor{TModel}, ReverseGradTensor{TModel}, int, int)"/>.
    /// See <see cref="Forward(int[])"/> for why token IDs are passed as <see cref="int"/>.
    /// </summary>
    public ReverseGradTensor<TModel> ForwardBatched(int[] inputIds, ReverseGradTensor<TModel> attentionMask, int batchSize, int seqLen)
    {
        var posIds = new TModel[batchSize * seqLen];
        for (int b = 0; b < batchSize; b++)
            for (int i = 0; i < seqLen; i++)
                posIds[b * seqLen + i] = TModel.CreateChecked(i);
        var posEmbInput = ReverseGradTensor<TModel>.FromArray(posIds, requiresGrad: false);
        posEmbInput.Reshape(batchSize * seqLen);

        var wordEmb = wordEmbed.Forward(inputIds);
        var posEmb = posEmbed.Forward(posEmbInput);
        var hidden = _includeTokenTypeEmbedding
            ? ReverseGradOperations.Add(wordEmb, ReverseGradOperations.Add(posEmb, TokenTypeEmb(batchSize * seqLen)))
            : ReverseGradOperations.Add(wordEmb, posEmb);
        hidden = embedLn.Forward(hidden);

        foreach (var layer in layers)
            hidden = layer.ForwardBatched(hidden, attentionMask, batchSize, seqLen);

        return hidden;
    }
}

/// <summary>
/// Represents mini lm distilled.
/// </summary>
public class MiniLMDistilled<TModel, TWeight> : Module<TModel> where TModel : struct, IFloatingPointIeee754<TModel> where TWeight : struct, IFloatingPointIeee754<TWeight>
{
    /// <summary>
    /// Executes encoder.
    /// </summary>
    /// <returns>The result.</returns>
    public readonly BertEncoder<TModel, TWeight> encoder;
    /// <summary>The config.</summary>
    public readonly BertConfig config;

    /// <summary>
    /// Initializes a new instance of the <see cref="MiniLMDistilled{TModel, TWeight}"/> class.
    /// </summary>
    /// <param name="config">The config.</param>
    public MiniLMDistilled(BertConfig config)
        : this(config, false)
    {
    }

    internal MiniLMDistilled(BertConfig config, bool skipWeightInitialization)
    {
        this.config = config;
        encoder = new BertEncoder<TModel, TWeight>(config, true, skipWeightInitialization);
        RegisterModules(encoder);
    }

    /// <inheritdoc />
    public override ReverseGradTensor<TModel> Forward(ReverseGradTensor<TModel> input)
    {
        var hidden = encoder.Forward(input);
        var clsToken = ExtractRow(hidden, 0, config.HiddenSize);
        return L2Normalize(clsToken, config.HiddenSize);
    }

    /// <summary>
    /// Executes forward with mask.
    /// </summary>
    /// <param name="input">The input.</param>
    /// <param name="paddingMask">The padding mask.</param>
    /// <returns>The result.</returns>
    public ReverseGradTensor<TModel> ForwardWithMask(ReverseGradTensor<TModel> input, ReverseGradTensor<TModel>? paddingMask)
    {
        var hidden = encoder.ForwardWithMask(input, paddingMask);
        var clsToken = ExtractRow(hidden, 0, config.HiddenSize);
        return L2Normalize(clsToken, config.HiddenSize);
    }

    /// <summary>
    /// Executes forward batched.
    /// </summary>
    /// <returns>The result.</returns>
    public ReverseGradTensor<TModel> ForwardBatched(
        ReverseGradTensor<TModel> input, ReverseGradTensor<TModel> attentionMask, int batchSize, int seqLen)
    {
        return encoder.ForwardBatched(input, attentionMask, batchSize, seqLen);
    }

    /// <summary>
    /// Exact-integer-index variant of <see cref="Forward(ReverseGradTensor{TModel})"/>. Token IDs
    /// are passed as <see cref="int"/> (see <see cref="BertEncoder{TModel, TWeight}.Forward(int[])"/>).
    /// </summary>
    public ReverseGradTensor<TModel> Forward(int[] inputIds)
    {
        var hidden = encoder.Forward(inputIds);
        var clsToken = ExtractRow(hidden, 0, config.HiddenSize);
        return L2Normalize(clsToken, config.HiddenSize);
    }

    /// <summary>
    /// Exact-integer-index variant of <see cref="ForwardWithMask(ReverseGradTensor{TModel}, ReverseGradTensor{TModel}?)"/>.
    /// </summary>
    public ReverseGradTensor<TModel> ForwardWithMask(int[] inputIds, ReverseGradTensor<TModel>? paddingMask)
    {
        var hidden = encoder.ForwardWithMask(inputIds, paddingMask);
        var clsToken = ExtractRow(hidden, 0, config.HiddenSize);
        return L2Normalize(clsToken, config.HiddenSize);
    }

    /// <summary>
    /// Exact-integer-index variant of
    /// <see cref="ForwardBatched(ReverseGradTensor{TModel}, ReverseGradTensor{TModel}, int, int)"/>.
    /// </summary>
    public ReverseGradTensor<TModel> ForwardBatched(int[] inputIds, ReverseGradTensor<TModel> attentionMask, int batchSize, int seqLen)
    {
        return encoder.ForwardBatched(inputIds, attentionMask, batchSize, seqLen);
    }

    static ReverseGradTensor<TModel> ExtractRow(ReverseGradTensor<TModel> matrix, int row, int cols)
    {
        int offset = row * cols;
        var data = new TModel[cols];
        matrix.Data.TryGetSpan(out var span);
        if (!span.IsEmpty)
            span.Slice(offset, cols).CopyTo(data);
        else
        {
            var full = new TModel[matrix.Length];
            matrix.Data.CopyTo(full, default(TModel)!);
            Array.Copy(full, offset, data, 0, cols);
        }
        var result = ReverseGradTensor<TModel>.FromArray(data, requiresGrad: false);
        result.Reshape(cols);
        return result;
    }

    static ReverseGradTensor<TModel> L2Normalize(ReverseGradTensor<TModel> vec, int hiddenSize)
    {
        int n = vec.Length;
        var data = new TModel[n];
        vec.Data.CopyTo(data.AsSpan(), default(TModel)!);
        float norm = 0f;
        for (int i = 0; i < n; i++)
        {
            float val = float.CreateChecked(data[i]);
            norm += val * val;
        }
        norm = MathF.Sqrt(norm);
        if (norm > 1e-12f)
        {
            float invNorm = 1f / norm;
            for (int i = 0; i < n; i++)
                data[i] = TModel.CreateChecked(float.CreateChecked(data[i]) * invNorm);
        }
        var result = ReverseGradTensor<TModel>.FromArray(data, requiresGrad: false);
        result.Reshape(hiddenSize);
        return result;
    }

    /// <summary>
    /// Loads weights.
    /// </summary>
    /// <returns>The result.</returns>
    public static MiniLMDistilled<TModel, TWeight> LoadWeights(
        Dictionary<string, (TWeight[] Data, int[] Shape)> tensors,
        BertConfig config,
        bool strict = false)
    {
        var model = new MiniLMDistilled<TModel, TWeight>(config, true);
        var enc = model.encoder;

        StateDictLoader.LoadEmbed(enc.wordEmbed, tensors, "embeddings.word_embeddings.weight");
        StateDictLoader.LoadEmbed(enc.posEmbed, tensors, "embeddings.position_embeddings.weight");
        if (enc.tokenTypeEmbed != null)
            StateDictLoader.LoadEmbed(enc.tokenTypeEmbed, tensors, "embeddings.token_type_embeddings.weight");
        StateDictLoader.LoadLayerNorm(enc.embedLn, tensors, "embeddings.LayerNorm", strict);

        for (int i = 0; i < config.NumHiddenLayers; i++)
        {
            var layer = enc.layers[i];
            StateDictLoader.LoadLayerNorm(layer.ln1, tensors, $"encoder.layer.{i}.attention.output.LayerNorm", strict);
            StateDictLoader.LoadLinear(layer.attn.qProj, tensors, $"encoder.layer.{i}.attention.self.query", strict);
            StateDictLoader.LoadLinear(layer.attn.kProj, tensors, $"encoder.layer.{i}.attention.self.key", strict);
            StateDictLoader.LoadLinear(layer.attn.vProj, tensors, $"encoder.layer.{i}.attention.self.value", strict);
            StateDictLoader.LoadLinear(layer.attn.oProj, tensors, $"encoder.layer.{i}.attention.output.dense", strict);
            StateDictLoader.LoadLayerNorm(layer.ln2, tensors, $"encoder.layer.{i}.output.LayerNorm", strict);
            StateDictLoader.LoadLinear(layer.fc1, tensors, $"encoder.layer.{i}.intermediate.dense", strict);
            StateDictLoader.LoadLinear(layer.fc2, tensors, $"encoder.layer.{i}.output.dense", strict);
        }

        model.Eval();
        return model;
    }

}

/// <summary>
/// Represents mini lm tokenizer.
/// </summary>
public static class MiniLMTokenizer
{
    /// <summary>
    /// Loads the data.
    /// </summary>
    /// <param name="vocabPath">The vocab path.</param>
    /// <returns>The result.</returns>
    public static Microsoft.ML.Tokenizers.BertTokenizer Load(string vocabPath)
    {
        return Microsoft.ML.Tokenizers.BertTokenizer.Create(vocabPath);
    }

    /// <summary>
    /// Encodes text into token IDs, attention mask, and sequence length.
    /// </summary>
    /// <param name="tokenizer">The tokenizer to use.</param>
    /// <param name="text">The input text.</param>
    /// <param name="maxLen">Maximum sequence length.</param>
    /// <returns>The encoded token IDs, attention mask, and sequence length.</returns>
    public static (float[] TokenIds, float[] AttentionMask, int SeqLen) Encode(
        Microsoft.ML.Tokenizers.BertTokenizer tokenizer,
        string text,
        int maxLen = 128)
    {
        var ids = tokenizer.EncodeToIds(text, addSpecialTokens: true);
        int seqLen = Math.Min(ids.Count, maxLen);
        var tokenIds = new float[maxLen];
        var attentionMask = new float[maxLen];

        for (int i = 0; i < seqLen; i++)
        {
            tokenIds[i] = ids[i];
            attentionMask[i] = 1f;
        }
        for (int i = seqLen; i < maxLen; i++)
            tokenIds[i] = tokenizer.PaddingTokenId;

        return (tokenIds, attentionMask, seqLen);
    }

    /// <summary>
    /// Executes tokenize.
    /// </summary>
    /// <returns>The result.</returns>
    public static ReverseGradTensor<float> Tokenize(
        Microsoft.ML.Tokenizers.BertTokenizer tokenizer,
        string text,
        int maxLen = 128)
    {
        var (tokenIds, _, _) = Encode(tokenizer, text, maxLen);
        var input = ReverseGradTensor<float>.FromArray(tokenIds, requiresGrad: false);
        input.Reshape(tokenIds.Length);
        return input;
    }

    /// <summary>
    /// Tokenizes text and returns the input tensor and optional attention mask tensor.
    /// </summary>
    /// <param name="tokenizer">The tokenizer to use.</param>
    /// <param name="text">The input text.</param>
    /// <param name="maxLen">Maximum sequence length.</param>
    /// <returns>The input tensor and optional attention mask tensor.</returns>
    public static (ReverseGradTensor<float> Input, ReverseGradTensor<float>? Mask) TokenizeWithMask(
        Microsoft.ML.Tokenizers.BertTokenizer tokenizer,
        string text,
        int maxLen = 128)
    {
        var (tokenIds, attnMask, _) = Encode(tokenizer, text, maxLen);
        var input = ReverseGradTensor<float>.FromArray(tokenIds, requiresGrad: false);
        input.Reshape(tokenIds.Length);
        ReverseGradTensor<float>? mask = null;
        if (attnMask.Any(m => m < 0.5f))
        {
            mask = ReverseGradTensor<float>.FromArray(attnMask, requiresGrad: false);
            mask.Reshape(attnMask.Length);
        }
        return (input, mask);
    }
}

/// <summary>
/// Represents mini lm embedding generator.
/// </summary>
public static class MiniLMEmbeddingGenerator
{
    /// <summary>
    /// Creates an instance.
    /// </summary>
    /// <returns>The result.</returns>
    public static NivaraEmbeddingGenerator<string> Create(
        string modelDir,
        int maxLen = 128,
        string providerName = "Nivara-MiniLM")
    {
        var tensors = SafeTensorsLoader.Read(Path.Combine(modelDir, "model.safetensors"));
        var config = BertConfig.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));
        var model = MiniLMDistilled<float>.LoadWeights(tensors, config);
        var tokenizer = MiniLMTokenizer.Load(Path.Combine(modelDir, "vocab.txt"));

        Func<string, float[]> embeddingFactory = text =>
        {
            var (input, mask) = MiniLMTokenizer.TokenizeWithMask(tokenizer, text, maxLen);
            var output = mask != null
                ? model.ForwardWithMask(input, mask)
                : model.Forward(input);

            var result = new float[output.Length];
            output.Data.TryGetSpan(out var span);
            if (!span.IsEmpty)
                span.Slice(0, output.Length).CopyTo(result);
            else
                output.Data.CopyTo(result, 0f);
            return result;
        };

        Func<IEnumerable<string>, IEnumerable<float[]>> batchEmbeddingFactory = texts =>
        {
            var input = texts.ToList();
            if (input.Count == 0)
                return [];

            var flatIds = new int[input.Count * maxLen];
            var flatMask = new float[input.Count * maxLen];
            for (int b = 0; b < input.Count; b++)
            {
                var (ids, mask, _) = MiniLMTokenizer.Encode(tokenizer, input[b], maxLen);
                for (int s = 0; s < maxLen; s++)
                {
                    flatIds[b * maxLen + s] = (int)ids[s];
                    flatMask[b * maxLen + s] = mask[s];
                }
            }

            var maskTensor = ReverseGradTensor<float>.FromArray(flatMask, requiresGrad: false);
            maskTensor.Reshape(flatMask.Length);
            var hidden = model.ForwardBatched(flatIds, maskTensor, input.Count, maxLen);

            var data = new float[hidden.Length];
            hidden.Data.CopyTo(data, 0f);

            var result = new float[input.Count][];
            for (int b = 0; b < input.Count; b++)
            {
                var cls = new float[config.HiddenSize];
                Array.Copy(data, b * maxLen * config.HiddenSize, cls, 0, config.HiddenSize);
                L2Normalize(cls);
                result[b] = cls;
            }
            return result;
        };

        return new NivaraEmbeddingGenerator<string>(
            embeddingFactory,
            batchEmbeddingFactory,
            config.HiddenSize,
            providerName,
            defaultModelId: "all-minilm-l6-v2");
    }

    static void L2Normalize(float[] v)
    {
        float norm = 0f;
        foreach (var x in v) norm += x * x;
        norm = MathF.Sqrt(norm);
        if (norm > 1e-12f)
        {
            float inv = 1f / norm;
            for (int i = 0; i < v.Length; i++) v[i] *= inv;
        }
    }
}

/// <summary>
/// Represents bert self attention.
/// </summary>
public sealed class BertSelfAttention<T> : BertSelfAttention<T, T> where T : struct, IFloatingPointIeee754<T>
{
    /// <summary>
    /// Initializes a new instance of the <see cref="BertSelfAttention{TModel, TWeight}"/> class.
    /// </summary>
    /// <param name="embedDim">The embed dim.</param>
    /// <param name="numHeads">The num heads.</param>
    public BertSelfAttention(int embedDim, int numHeads) : base(embedDim, numHeads) { }
    internal BertSelfAttention(int embedDim, int numHeads, bool skipWeightInitialization) : base(embedDim, numHeads, skipWeightInitialization) { }
}

/// <summary>
/// Represents bert layer.
/// </summary>
public sealed class BertLayer<T> : BertLayer<T, T> where T : struct, IFloatingPointIeee754<T>
{
    /// <summary>
    /// Initializes a new instance of the <see cref="BertLayer{TModel, TWeight}"/> class.
    /// </summary>
    /// <param name="hiddenSize">The hidden size.</param>
    /// <param name="intermediateSize">The intermediate size.</param>
    /// <param name="numHeads">The num heads.</param>
    /// <param name="eps">The eps.</param>
    public BertLayer(int hiddenSize, int intermediateSize, int numHeads, float eps) : base(hiddenSize, intermediateSize, numHeads, eps) { }
    internal BertLayer(int hiddenSize, int intermediateSize, int numHeads, float eps, bool skipWeightInitialization) : base(hiddenSize, intermediateSize, numHeads, eps, skipWeightInitialization) { }
}

/// <summary>
/// Represents bert encoder.
/// </summary>
public sealed class BertEncoder<T> : BertEncoder<T, T> where T : struct, IFloatingPointIeee754<T>
{
    /// <summary>
    /// Initializes a new instance of the <see cref="BertEncoder{TModel, TWeight}"/> class.
    /// </summary>
    /// <param name="config">The config.</param>
    /// <param name="includeTokenTypeEmbedding">The include token type embedding.</param>
    public BertEncoder(BertConfig config, bool includeTokenTypeEmbedding = true) : base(config, includeTokenTypeEmbedding) { }
    /// <summary>
    /// Initializes a new instance of the <see cref="BertEncoder{TModel, TWeight}"/> class.
    /// </summary>
    /// <param name="config">The config.</param>
    /// <param name="includeTokenTypeEmbedding">The include token type embedding.</param>
    /// <param name="skipWeightInitialization">The skip weight initialization.</param>
    public BertEncoder(BertConfig config, bool includeTokenTypeEmbedding, bool skipWeightInitialization) : base(config, includeTokenTypeEmbedding, skipWeightInitialization) { }
}

/// <summary>
/// Represents mini lm distilled.
/// </summary>
public sealed class MiniLMDistilled<T> : MiniLMDistilled<T, T> where T : struct, IFloatingPointIeee754<T>
{
    /// <summary>
    /// Initializes a new instance of the <see cref="MiniLMDistilled{TModel, TWeight}"/> class.
    /// </summary>
    /// <param name="config">The config.</param>
    public MiniLMDistilled(BertConfig config) : base(config) { }
    internal MiniLMDistilled(BertConfig config, bool skipWeightInitialization) : base(config, skipWeightInitialization) { }
}
