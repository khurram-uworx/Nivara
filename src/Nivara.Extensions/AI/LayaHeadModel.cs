using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Operations;
using Nivara.AutoDiff.Utilities;
using System.Numerics;

namespace Nivara.AI;

/// <summary>
/// One pre-norm transformer encoder layer: <c>LayerNorm → attention → residual → LayerNorm →
/// ReLU FFN → residual</c>, with the key-padding mask supplied per call.
/// </summary>
/// <remarks>
/// <para>
/// This is <c>nn.TransformerEncoderLayer(d, nhead, 4 * d, dropout, batch_first=True,
/// norm_first=True)</c> with its default <c>activation=ReLU</c>, at inference. Three consequences
/// of being the default that are worth stating, because each is a way to get this subtly wrong:
/// </para>
/// <list type="bullet">
/// <item><description>
/// The activation is <b>ReLU</b>, not GELU. <c>nn.TransformerEncoderLayer</c> defaults to ReLU
/// while every other block in the stack uses GELU, so reading the checkpoint's
/// <c>linear1</c>/<c>linear2</c> shapes does not disambiguate and the default is easy to carry over
/// from a neighbouring model.
/// </description></item>
/// <item><description>
/// The FFN is plain, not gated. There is no gate projection to split, which is why the checkpoint
/// has exactly two FFN matrices per layer where ModernBERT has a fused gate/up pair.
/// </description></item>
/// <item><description>
/// Dropout is 0.1 and is not emulated. It is identity at inference, exactly as leaving ModernBERT's
/// optional parameter initializations alone is exact for inference.
/// </description></item>
/// </list>
/// <para>
/// Attention is the reused <see cref="BertSelfAttention{TModel}"/> rather than a second implementation.
/// It already has biased q/k/v, a biased output projection, the dense <c>[L, L]</c> additive
/// key-padding mask, and the <c>1 / sqrt(embedDim / numHeads)</c> scale that PyTorch's
/// <c>nn.MultiheadAttention</c> applies. The checkpoint's fused <c>in_proj_weight</c> /
/// <c>in_proj_bias</c> are a load-time concern only: <see cref="StateDictLoader"/> slices the fused
/// rows into the three projections.
/// </para>
/// <para>
/// <b>No final norm on the stack.</b> <c>nn.TransformerEncoder</c> applies none, and the checkpoint
/// has no <c>head.norm</c> — the last thing to touch the hidden state is the second layer's FFN
/// residual.
/// </para>
/// </remarks>
public class LayaHeadLayer<TModel, TWeight> : Module<TModel> where TModel : struct, IFloatingPointIeee754<TModel> where TWeight : struct, IFloatingPointIeee754<TWeight>
{
    /// <summary>The norm1.</summary>
    public readonly LayerNorm<TModel> norm1;
    /// <summary>
    /// Executes attn.
    /// </summary>
    /// <returns>The result.</returns>
    public readonly BertSelfAttention<TModel, TWeight> attn;
    /// <summary>The norm2.</summary>
    public readonly LayerNorm<TModel> norm2;
    /// <summary>
    /// Executes linear1.
    /// </summary>
    /// <returns>The result.</returns>
    public readonly Linear<TModel, TWeight> linear1;
    /// <summary>
    /// Executes linear2.
    /// </summary>
    /// <returns>The result.</returns>
    public readonly Linear<TModel, TWeight> linear2;

    /// <summary>
    /// Initializes a new instance of the <see cref="LayaHeadLayer{TModel, TWeight}"/> class.
    /// </summary>
    /// <param name="hiddenSize">The hidden size.</param>
    /// <param name="intermediateSize">The intermediate size.</param>
    /// <param name="numHeads">The num heads.</param>
    /// <param name="eps">The eps.</param>
    public LayaHeadLayer(int hiddenSize, int intermediateSize, int numHeads, float eps)
        : this(hiddenSize, intermediateSize, numHeads, eps, false)
    {
    }

    internal LayaHeadLayer(int hiddenSize, int intermediateSize, int numHeads, float eps, bool skipWeightInitialization)
    {
        if (hiddenSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(hiddenSize), hiddenSize, "hiddenSize must be positive");
        if (intermediateSize <= 0)
            throw new ArgumentOutOfRangeException(
                nameof(intermediateSize), intermediateSize, "intermediateSize must be positive");
        if (numHeads <= 0)
            throw new ArgumentOutOfRangeException(nameof(numHeads), numHeads, "numHeads must be positive");
        if (hiddenSize % numHeads != 0)
            throw new ArgumentException(
                $"hiddenSize {hiddenSize} does not divide into {numHeads} heads");

        norm1 = new LayerNorm<TModel>(hiddenSize, eps);
        attn = new BertSelfAttention<TModel, TWeight>(hiddenSize, numHeads, skipWeightInitialization);
        norm2 = new LayerNorm<TModel>(hiddenSize, eps);
        if (skipWeightInitialization)
        {
            linear1 = Linear<TModel, TWeight>.Uninitialized(hiddenSize, intermediateSize, true);
            linear2 = Linear<TModel, TWeight>.Uninitialized(intermediateSize, hiddenSize, true);
        }
        else
        {
            linear1 = new Linear<TModel, TWeight>(hiddenSize, intermediateSize, bias: true);
            linear2 = new Linear<TModel, TWeight>(intermediateSize, hiddenSize, bias: true);
        }
        RegisterModules(norm1, attn, norm2, linear1, linear2);
    }

    /// <inheritdoc />
    public override ReverseGradTensor<TModel> Forward(ReverseGradTensor<TModel> input) => Forward(input, null);

    /// <param name="input">Hidden state of shape <c>[seqLen, hiddenSize]</c>.</param>
    /// <param name="paddingMask">
    /// One value per position, where a value below 0.5 marks a padded key to suppress. This is the
    /// reference's <c>src_key_padding_mask</c> (True = ignore) expressed in the additive form:
    /// <c>~attention_mask</c> suppressed is the same predicate as a 0 in <c>attention_mask</c>
    /// suppressed, so no inversion is needed at the call site.
    /// </param>
    public ReverseGradTensor<TModel> Forward(ReverseGradTensor<TModel> input, ReverseGradTensor<TModel>? paddingMask)
    {
        ArgumentNullException.ThrowIfNull(input);

        var attended = attn.ForwardWithMask(norm1.Forward(input), paddingMask);
        var hidden = ReverseGradOperations.Add(input, attended);
        var ffn = linear2.Forward(ReverseGradOperations.Relu(linear1.Forward(norm2.Forward(hidden))));
        return ReverseGradOperations.Add(hidden, ffn);
    }

    /// <summary>
    /// Runs the forward pass.
    /// </summary>
    /// <param name="input">The input.</param>
    /// <param name="validLength">The valid length.</param>
    /// <returns>The result.</returns>
    public ReverseGradTensor<TModel> Forward(ReverseGradTensor<TModel> input, int validLength)
    {
        ArgumentNullException.ThrowIfNull(input);

        var attended = attn.ForwardWithValidLength(norm1.Forward(input), validLength);
        var hidden = ReverseGradOperations.Add(input, attended);
        var ffn = linear2.Forward(ReverseGradOperations.Relu(linear1.Forward(norm2.Forward(hidden))));
        return ReverseGradOperations.Add(hidden, ffn);
    }
}

/// <summary>What the decision head produced for one question.</summary>
public readonly record struct LayaHeadOutput
{
    /// <summary>Index into <see cref="Features"/> holding the top marker probability.</summary>
    public const int FeatureTop1 = 0;

    /// <summary>Index into <see cref="Features"/> holding top-1 minus top-2.</summary>
    public const int FeatureGap = 1;

    /// <summary>Index into <see cref="Features"/> holding the normalized entropy.</summary>
    public const int FeatureEntropy = 2;

    /// <summary>Index into <see cref="Features"/> holding the option count over 255.</summary>
    public const int FeatureOptionCount = 3;

    /// <summary>Number of features the act head consumes, and its input width above the pooled row.</summary>
    public const int FeatureCount = 4;

    /// <summary>Marker-scorer logits, one per surviving marker, in marker order.</summary>
    public required float[] Logits { get; init; }

    /// <summary>
    /// Softmax of <see cref="Logits"/> at temperature 1. This is the reference's <c>p</c>, which
    /// feeds the act head's features. It is deliberately <b>not</b> the temperature-softened
    /// distribution the answer is decoded from: the reference divides by the temperature only in the
    /// decode step, after the head has already consumed the untempered features.
    /// </summary>
    public required double[] MarkerProbabilities { get; init; }

    /// <summary>
    /// The four values concatenated onto the pooled row: top-1 probability, top-1 minus top-2,
    /// entropy normalized by <c>log(max(2, k))</c>, and <c>max(2, k) / 255</c>. Reported because the
    /// option-count feature is the least obvious of the four and the gap is what the act head reads
    /// for decisiveness.
    /// </summary>
    public required double[] Features { get; init; }

    /// <summary>
    /// Softmax of the act head's logits, class 0. Reproduced faithfully; see
    /// <see cref="LayaCalibration.Decode"/> for why it must not be gated on.
    /// </summary>
    public required double ActionProbability { get; init; }

    /// <summary>Width of the act head's output, 2 on the shipped checkpoint.</summary>
    public required int ActionClassCount { get; init; }
}

/// <summary>
/// Laya's typed decision head, ported from <c>laya.common.DecisionModel</c> (PyPI <c>laya</c>
/// 0.3.20). Consumes the encoder's last hidden state and produces one score per option marker,
/// plus the act head's action reading.
/// </summary>
/// <remarks>
/// <para>The composition, in the reference's order:</para>
/// <code>
/// h = encoder(...)                                    # supplied by the caller
/// h = h + type_emb[qtype]                            # broadcast over positions
/// h = head.layers[i](h, src_key_padding_mask)        # 0, 1 or 2 layers, no final norm
/// logits = scorer(h[marker_pos]).squeeze(-1)         # [k]
/// p = softmax(logits)                                # untempered; feeds the features
/// feats = [top1, top1 - top2, ent, max(2, k) / 255]
/// act  = act_head(cat([h[0], feats]))                # [n_act]
/// </code>
/// <para>
/// <b>Temperature is not applied here.</b> The checkpoint carries a <c>temperature [3]</c> buffer,
/// and the reference registers it, but <c>DecisionModel.forward</c> never reads it — the caller
/// divides the logits after <c>masked_fill</c>. The buffer duplicates the agent config's
/// <c>temperature</c> array and would be a second, silently divergent source of the same numbers if
/// it were read, so it is loaded and exposed (see <see cref="CheckpointTemperature"/>) and not
/// applied. Calibration lives in <see cref="LayaCalibration"/>.
/// </para>
/// <para>
/// <b>Marker masking is a no-op here.</b> The reference's <c>logits.masked_fill(~marker_mask, -1e4)</c>
/// exists because a batch pads every row to the batch-wide maximum option count. This head runs one
/// question at a time, so <c>k == markerPositions.Length</c> and there is no padding slot to mask.
/// The fill is therefore not reimplemented; the option-count feature still applies the same
/// <c>clamp(min=2)</c>, which is load-bearing for the one-option question.
/// </para>
/// </remarks>
public class LayaDecisionHead<TModel, TWeight> : Module<TModel> where TModel : struct, IFloatingPointIeee754<TModel> where TWeight : struct, IFloatingPointIeee754<TWeight>
{
    /// <summary>Question types the type embedding has rows for; matches <see cref="LayaQuestionType"/>.</summary>
    public const int QuestionTypeCount = 3;

    /// <summary>Hidden width of the act head's first projection, from the checkpoint's <c>act_head.0</c>.</summary>
    public const int ActHeadHidden = 256;

    /// <summary>The reference's head width per type: <c>nhead = max(1, d // 64)</c>.</summary>
    public const int HeadDimTarget = 64;

    readonly LayaHeadLayer<TModel, TWeight>[] headLayers;

    /// <summary>
    /// The pre-norm head stack, empty when <c>head_layers</c> is 0. Exposed so a backend that runs
    /// the head itself — the GPU path — can drive the same layers rather than reimplementing them.
    /// </summary>
    public IReadOnlyList<LayaHeadLayer<TModel, TWeight>> HeadLayers => headLayers;

    /// <summary>The question-type embedding, added to the hidden state before the head stack.</summary>
    public readonly Embedding<TModel, TWeight> typeEmb;

    // The two <c>nn.Sequential</c> blocks, held as parts so the load sites name the checkpoint keys
    // directly. Both default activations are nn.GELU (exact), unlike the head layers' ReLU.
    /// <summary>The scorer norm.</summary>
    public readonly LayerNorm<TModel> scorerNorm;
    /// <summary>
    /// Executes scorer hidden.
    /// </summary>
    /// <returns>The result.</returns>
    public readonly Linear<TModel, TWeight> scorerHidden;
    /// <summary>
    /// Executes scorer out.
    /// </summary>
    /// <returns>The result.</returns>
    public readonly Linear<TModel, TWeight> scorerOut;
    /// <summary>
    /// Executes act input.
    /// </summary>
    /// <returns>The result.</returns>
    public readonly Linear<TModel, TWeight> actInput;
    /// <summary>
    /// Executes act out.
    /// </summary>
    /// <returns>The result.</returns>
    public readonly Linear<TModel, TWeight> actOut;

    readonly TModel[] checkpointTemperature;

    /// <summary>Gets hidden size.</summary>
    public int HiddenSize => typeEmb.EmbeddingDim;
    /// <summary>Gets head layer count.</summary>
    public int HeadLayerCount => headLayers.Length;
    /// <summary>Gets num heads.</summary>
    public int NumHeads { get; }

    /// <summary>
    /// The per-type temperatures the checkpoint stores in its <c>temperature</c> buffer. Loaded for
    /// completeness and cross-checking against the agent config; never applied.
    /// </summary>
    public IReadOnlyList<TModel> CheckpointTemperature => checkpointTemperature;

    /// <summary>
    /// Initializes a new instance of the <see cref="LayaDecisionHead{TModel, TWeight}"/> class.
    /// </summary>
    /// <param name="hiddenSize">The hidden size.</param>
    /// <param name="headLayerCount">The head layer count.</param>
    /// <param name="actClassCount">The act class count.</param>
    /// <param name="eps">The eps.</param>
    public LayaDecisionHead(int hiddenSize, int headLayerCount = 2, int actClassCount = 2, float eps = 1e-5f)
        : this(hiddenSize, headLayerCount, actClassCount, eps, false)
    {
    }

    internal LayaDecisionHead(int hiddenSize, int headLayerCount, int actClassCount, float eps, bool skipWeightInitialization)
    {
        if (hiddenSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(hiddenSize), hiddenSize, "hiddenSize must be positive");
        if (headLayerCount < 0)
            throw new ArgumentOutOfRangeException(
                nameof(headLayerCount), headLayerCount, "headLayerCount cannot be negative");
        if (actClassCount <= 0)
            throw new ArgumentOutOfRangeException(
                nameof(actClassCount), actClassCount, "actClassCount must be positive");

        // max(1, d // 64), the reference's own expression. Integer division is the point: a
        // headDim chosen as a divisor of d is what keeps the attention reshape exact.
        NumHeads = Math.Max(1, hiddenSize / HeadDimTarget);
        if (hiddenSize % NumHeads != 0)
            throw new ArgumentException(
                $"hiddenSize {hiddenSize} does not divide into {NumHeads} heads at {HeadDimTarget} wide");

        typeEmb = skipWeightInitialization
            ? Embedding<TModel, TWeight>.Uninitialized(QuestionTypeCount, hiddenSize)
            : new Embedding<TModel, TWeight>(QuestionTypeCount, hiddenSize);
        scorerNorm = new LayerNorm<TModel>(hiddenSize, eps);
        if (skipWeightInitialization)
        {
            scorerHidden = Linear<TModel, TWeight>.Uninitialized(hiddenSize, hiddenSize, true);
            scorerOut = Linear<TModel, TWeight>.Uninitialized(hiddenSize, 1, true);
            actInput = Linear<TModel, TWeight>.Uninitialized(hiddenSize + LayaHeadOutput.FeatureCount, ActHeadHidden, true);
            actOut = Linear<TModel, TWeight>.Uninitialized(ActHeadHidden, actClassCount, true);
        }
        else
        {
            scorerHidden = new Linear<TModel, TWeight>(hiddenSize, hiddenSize, bias: true);
            scorerOut = new Linear<TModel, TWeight>(hiddenSize, 1, bias: true);
            actInput = new Linear<TModel, TWeight>(hiddenSize + LayaHeadOutput.FeatureCount, ActHeadHidden, bias: true);
            actOut = new Linear<TModel, TWeight>(ActHeadHidden, actClassCount, bias: true);
        }

        headLayers = new LayaHeadLayer<TModel, TWeight>[headLayerCount];
        for (int i = 0; i < headLayerCount; i++)
            headLayers[i] = new LayaHeadLayer<TModel, TWeight>(hiddenSize, 4 * hiddenSize, NumHeads, eps, skipWeightInitialization);

        // The reference registers torch.ones(3); a checkpoint overrides it. The value is kept
        // unloaded-as-one rather than left at a silent identity.
        checkpointTemperature = new TModel[QuestionTypeCount];
        for (int i = 0; i < QuestionTypeCount; i++)
            checkpointTemperature[i] = TModel.One;

        RegisterModules(typeEmb, scorerNorm, scorerHidden, scorerOut, actInput, actOut);
        foreach (var layer in headLayers)
            RegisterModules(layer);
    }

    /// <inheritdoc />
    public override ReverseGradTensor<TModel> Forward(ReverseGradTensor<TModel> input)
        => throw new NotSupportedException(
            "The decision head needs the question type, the marker positions and the valid length. " +
            "Use Forward(hidden, type, markerPositions, validLength).");

    /// <summary>
    /// Runs the choice path and returns its differentiable logits as a row tensor of shape
    /// <c>[1, optionCount]</c>. Enter <see cref="GradientUtils.Grad"/> when training; inference
    /// remains the default.
    /// </summary>
    /// <param name="hidden">
    /// The encoder's last hidden state, shape <c>[seqLen, hiddenSize]</c>, as produced by
    /// <c>ModernBertEncoder&lt;TModel, TWeight&gt;.Forward</c>.
    /// </param>
    /// <param name="type">The question type, selecting the type-embedding row.</param>
    /// <param name="markerPositions">
    /// Indices of the <c>[MASK]</c> tokens, one per option, as returned by
    /// <see cref="LayaPromptBuilder.BuildSequence"/>. Fewer than the question's option count is
    /// reachable: the builder drops markers the length budget pushed out.
    /// </param>
    /// <param name="validLength">
    /// The number of leading positions that are real tokens. The reference's collate step makes the
    /// real tokens a prefix of the row, so the padding mask is this and not an arbitrary vector.
    /// </param>
    public ReverseGradTensor<TModel> ForwardChoiceLogits(
        ReverseGradTensor<TModel> hidden,
        LayaQuestionType type,
        IReadOnlyList<int> markerPositions,
        int validLength)
    {
        var (scored, _) = ScoreChoices(hidden, type, markerPositions, validLength);
        scored.Reshape(1, markerPositions.Count);
        return scored;
    }

    /// <summary>
    /// Runs the action path and returns its differentiable logits as a row tensor of shape
    /// <c>[1, ActionClassCount]</c>. Enter <see cref="GradientUtils.Grad"/> when training; inference
    /// remains the default. The pooled row and the four act-head features are detached, so gradients
    /// reach only <c>actInput</c> and <c>actOut</c>.
    /// </summary>
    public ReverseGradTensor<TModel> ForwardActLogits(
        ReverseGradTensor<TModel> hidden,
        LayaQuestionType type,
        IReadOnlyList<int> markerPositions,
        int validLength)
        => ForwardActLogits(hidden, type, markerPositions, validLength, true);

    /// <summary>
    /// Runs the action path and returns its differentiable logits as a row tensor of shape
    /// <c>[1, ActionClassCount]</c>. Enter <see cref="GradientUtils.Grad"/> when training; inference
    /// remains the default.
    /// </summary>
    /// <param name="hidden">Encoder hidden states.</param>
    /// <param name="type">Question type.</param>
    /// <param name="markerPositions">Marker token positions.</param>
    /// <param name="validLength">Number of valid tokens.</param>
    /// <param name="detachSharedRepresentation">
    /// When <see langword="true"/>, the pooled row and four act-head features are detached, so
    /// gradients reach only <c>actInput</c> and <c>actOut</c>. When <see langword="false"/>, the
    /// pooled row remains attached so action gradients also flow into <c>typeEmb</c> and the head
    /// layers through the shared representation; features remain host-computed/detached and the
    /// scorer is not reached through the act path.
    /// </param>
    public ReverseGradTensor<TModel> ForwardActLogits(
        ReverseGradTensor<TModel> hidden,
        LayaQuestionType type,
        IReadOnlyList<int> markerPositions,
        int validLength,
        bool detachSharedRepresentation)
    {
        var (scored, withType) = ScoreChoices(hidden, type, markerPositions, validLength);

        int k = markerPositions.Count;
        var logits = new float[k];
        int idx = 0;
        if (scored.Data.TryGetSpan(out var scoredSpan))
            for (; idx < k && idx < scoredSpan.Length; idx++)
                logits[idx] = float.CreateChecked(scoredSpan[idx]);
        for (; idx < k; idx++)
            logits[idx] = 0.0f;

        var probabilities = LayaHeadScoring.Softmax(logits);
        var features = LayaHeadScoring.BuildFeatures(probabilities);

        // The pooled row comes from the shared head stack. By default it is detached so action
        // gradients touch only the act head. In joint mode it remains attached so action gradients
        // also flow into typeEmb/head layers through the shared representation. The four features are
        // always detached (host-computed from marker logits), and featureRow is created without
        // gradient tracking, so the scorer is not reached through the act path.
        var pooledRow = ReverseGradOperations.Gather(withType, [0]);
        var pooled = detachSharedRepresentation ? pooledRow.Detach() : pooledRow;
        var featureRow = ReverseGradTensor<TModel>.FromMatrix(ToTensor(features), 1, LayaHeadOutput.FeatureCount);
        var actInputTensor = ReverseGradOperations.Concat([pooled, featureRow], axis: 1);

        var actLogits = actOut.Forward(ReverseGradOperations.GeluExact(actInput.Forward(actInputTensor)));
        return actLogits;
    }

    /// <summary>Alias for <see cref="ForwardActLogits(ReverseGradTensor{TModel}, LayaQuestionType, System.Collections.Generic.IReadOnlyList{int}, int, bool)"/> matching the action-head naming.</summary>
    public ReverseGradTensor<TModel> ForwardActionLogits(
        ReverseGradTensor<TModel> hidden,
        LayaQuestionType type,
        IReadOnlyList<int> markerPositions,
        int validLength)
        => ForwardActLogits(hidden, type, markerPositions, validLength, true);

    /// <summary>Alias for <see cref="ForwardActLogits(ReverseGradTensor{TModel}, LayaQuestionType, System.Collections.Generic.IReadOnlyList{int}, int, bool)"/> matching the action-head naming.</summary>
    public ReverseGradTensor<TModel> ForwardActionLogits(
        ReverseGradTensor<TModel> hidden,
        LayaQuestionType type,
        IReadOnlyList<int> markerPositions,
        int validLength,
        bool detachSharedRepresentation)
        => ForwardActLogits(hidden, type, markerPositions, validLength, detachSharedRepresentation);

    /// <summary>Runs the head over one question's encoder output.</summary>
    /// <param name="hidden">
    /// The encoder's last hidden state, shape <c>[seqLen, hiddenSize]</c>, as produced by
    /// <c>ModernBertEncoder&lt;TModel, TWeight&gt;.Forward</c>.
    /// </param>
    /// <param name="type">The question type, selecting the type-embedding row.</param>
    /// <param name="markerPositions">
    /// Indices of the <c>[MASK]</c> tokens, one per option, as returned by
    /// <see cref="LayaPromptBuilder.BuildSequence"/>. Fewer than the question's option count is
    /// reachable: the builder drops markers the length budget pushed out.
    /// </param>
    /// <param name="validLength">
    /// The number of leading positions that are real tokens. The reference's collate step makes the
    /// real tokens a prefix of the row, so the padding mask is this and not an arbitrary vector.
    /// </param>
    public LayaHeadOutput Forward(
        ReverseGradTensor<TModel> hidden,
        LayaQuestionType type,
        IReadOnlyList<int> markerPositions,
        int validLength)
    {
        var (scored, withType) = ScoreChoices(hidden, type, markerPositions, validLength);

        int k = markerPositions.Count;
        var logits = new float[k];
        int idx = 0;
        if (scored.Data.TryGetSpan(out var scoredSpan))
            for (; idx < k && idx < scoredSpan.Length; idx++)
                logits[idx] = float.CreateChecked(scoredSpan[idx]);
        for (; idx < k; idx++)
            logits[idx] = 0.0f;

        var probabilities = LayaHeadScoring.Softmax(logits);
        var features = LayaHeadScoring.BuildFeatures(probabilities);

        // pooled = h[:, 0] — the post-head-row 0, i.e. the [CLS] position after the head stack.
        var pooled = ReverseGradOperations.Gather(withType, [0]);
        var featureRow = ReverseGradTensor<TModel>.FromMatrix(ToTensor(features), 1, LayaHeadOutput.FeatureCount);
        var actInputTensor = ReverseGradOperations.Concat([pooled, featureRow], axis: 1);

        // act_head: Sequential(Linear, GELU, Linear)
        var actLogits = actOut.Forward(ReverseGradOperations.GeluExact(actInput.Forward(actInputTensor)));
        var actionProbabilities = LayaHeadScoring.Softmax(ToFloats(actLogits));

        return new LayaHeadOutput
        {
            Logits = logits,
            MarkerProbabilities = probabilities,
            Features = features,
            ActionProbability = actionProbabilities[0],
            ActionClassCount = actionProbabilities.Length
        };
    }

    (ReverseGradTensor<TModel> Scored, ReverseGradTensor<TModel> Hidden) ScoreChoices(
        ReverseGradTensor<TModel> hidden,
        LayaQuestionType type,
        IReadOnlyList<int> markerPositions,
        int validLength)
    {
        ArgumentNullException.ThrowIfNull(hidden);
        ArgumentNullException.ThrowIfNull(markerPositions);

        int seqLen = hidden.Shape[0];
        int hiddenSize = hidden.Shape[1];
        if (hiddenSize != HiddenSize)
            throw new ArgumentException(
                $"The encoder returned {hiddenSize} features but the head expects {HiddenSize}.",
                nameof(hidden));
        if (validLength <= 0 || validLength > seqLen)
            throw new ArgumentOutOfRangeException(
                nameof(validLength), validLength, $"validLength must be within [1, {seqLen}].");
        if (markerPositions.Count == 0)
            throw new ArgumentException(
                "No marker positions survived. Every option's [MASK] was pushed out by the length " +
                "budget, so the question does not fit head_max_len.", nameof(markerPositions));
        // No [L, L] mask is built: padding is carried as validLength metadata (#476).

        // h = h + type_emb[qtype][:, None, :] — the type embedding is one row, broadcast over every
        // position. BroadcastAdd is the op for that (Add requires equal lengths), and it keeps the
        // gradient edge back to type_emb rather than materialising a detached copy of the row.
        var typeRow = typeEmb.Forward((int)type);
        typeRow.Reshape(typeRow.Data.Length);
        var withType = ReverseGradOperations.BroadcastAdd(hidden, typeRow);

        if (headLayers.Length > 0)
        {
            for (int i = 0; i < headLayers.Length; i++)
                withType = headLayers[i].Forward(withType, validLength);
        }

        // torch.gather(h, 1, marker_pos[:, :, None].expand(-1, -1, d)) — a row gather, because the
        // batch dimension is 1. Gather validates each index against the row count.
        var markerHidden = ReverseGradOperations.Gather(withType, [.. markerPositions]);

        // scorer: Sequential(LayerNorm, Linear, GELU, Linear) → [k, 1]
        var scored = scorerOut.Forward(ReverseGradOperations.GeluExact(
            scorerHidden.Forward(scorerNorm.Forward(markerHidden))));
        return (scored, withType);
    }

    /// <summary>
    /// Loads head weights from a safetensors dictionary. The encoder is not touched: pass the same
    /// dictionary to <see cref="ModernBertEncoder{TModel, TWeight}.LoadWeights"/> with
    /// prefix <c>"encoder"</c>.
    /// </summary>
    public static LayaDecisionHead<TModel, TWeight> LoadWeights(
        Dictionary<string, (TWeight[] Data, int[] Shape)> tensors,
        int headLayerCount = 2,
        int actClassCount = 2,
        bool strict = false)
    {
        ArgumentNullException.ThrowIfNull(tensors);

        if (!tensors.TryGetValue("type_emb.weight", out var typeWeight))
            throw new KeyNotFoundException(
                "Missing tensor: type_emb.weight. A stock encoder checkpoint is not a Laya decision " +
                "model; the head is what makes it one.");

        var head = new LayaDecisionHead<TModel, TWeight>(typeWeight.Shape[1], headLayerCount, actClassCount, 1e-5f, true);
        int hidden = head.HiddenSize;

        StateDictLoader.LoadEmbed(head.typeEmb, tensors, "type_emb.weight");

        for (int i = 0; i < head.headLayers.Length; i++)
        {
            var layer = head.headLayers[i];
            string prefix = $"head.layers.{i}";

            StateDictLoader.LoadLayerNorm(layer.norm1, tensors, $"{prefix}.norm1", strict);
            StateDictLoader.LoadLayerNorm(layer.norm2, tensors, $"{prefix}.norm2", strict);

            // nn.MultiheadAttention fuses q, k and v into one [3 * d, d] weight and one [3 * d] bias,
            // named in_proj_weight / in_proj_bias. The blocks are contiguous and in q, k, v order.
            string attnPrefix = $"{prefix}.self_attn";
            StateDictLoader.LoadFusedLinearSlice(layer.attn.qProj, tensors,
                $"{attnPrefix}.in_proj_weight", $"{attnPrefix}.in_proj_bias", 0, hidden);
            StateDictLoader.LoadFusedLinearSlice(layer.attn.kProj, tensors,
                $"{attnPrefix}.in_proj_weight", $"{attnPrefix}.in_proj_bias", hidden, hidden);
            StateDictLoader.LoadFusedLinearSlice(layer.attn.vProj, tensors,
                $"{attnPrefix}.in_proj_weight", $"{attnPrefix}.in_proj_bias", 2 * hidden, hidden);
            StateDictLoader.LoadLinear(layer.attn.oProj, tensors, $"{attnPrefix}.out_proj", strict);

            StateDictLoader.LoadLinear(layer.linear1, tensors, $"{prefix}.linear1", strict);
            StateDictLoader.LoadLinear(layer.linear2, tensors, $"{prefix}.linear2", strict);
        }

        // nn.Sequential indices: scorer = [LayerNorm, Linear, GELU, Linear], so the two Linear layers
        // are at 1 and 3 and the GELU occupies the gap at 2.
        StateDictLoader.LoadLayerNorm(head.scorerNorm, tensors, "scorer.0", strict);
        StateDictLoader.LoadLinear(head.scorerHidden, tensors, "scorer.1", strict);
        StateDictLoader.LoadLinear(head.scorerOut, tensors, "scorer.3", strict);

        // act_head = [Linear, GELU, Linear] → indices 0 and 2.
        StateDictLoader.LoadLinear(head.actInput, tensors, "act_head.0", strict);
        StateDictLoader.LoadLinear(head.actOut, tensors, "act_head.2", strict);

        if (tensors.TryGetValue("temperature", out var temperature))
        {
            for (int i = 0; i < head.checkpointTemperature.Length && i < temperature.Data.Length; i++)
                head.checkpointTemperature[i] = TModel.CreateChecked(double.CreateChecked(temperature.Data[i]));
        }

        head.Eval();
        return head;
    }

    static TModel[] ToTensor(double[] values)
    {
        var converted = new TModel[values.Length];
        for (int i = 0; i < values.Length; i++)
            converted[i] = TModel.CreateChecked(values[i]);
        return converted;
    }

    static float[] ToFloats(ReverseGradTensor<TModel> tensor)
    {
        var values = new float[tensor.Data.Length];
        if (tensor.Data.TryGetSpan(out var span))
            for (int i = 0; i < values.Length && i < span.Length; i++)
                values[i] = float.CreateChecked(span[i]);
        return values;
    }
}
