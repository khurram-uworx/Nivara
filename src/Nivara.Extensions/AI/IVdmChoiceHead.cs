using Microsoft.Extensions.AI;

namespace Nivara.AI;

/// <summary>
/// A VDM choice head or scorer that can be composed into <see cref="VdmDecisionClient"/>.
/// Implementations return a decision when they handle the supplied context, or <c>null</c>
/// when they are not applicable so the client can fall back to nearest-outcome evidence.
/// <see cref="VdmCompositeChoiceHead"/> can order several heads and fall through on abstention;
/// the client still treats that composite's non-null result as final.
/// </summary>
public interface IVdmChoiceHead
{
    /// <summary>
    /// Scores the supplied decision context.
    /// </summary>
    /// <param name="context">The state, question, and per-call option metadata for the decision.</param>
    /// <param name="cancellationToken">A cancellation token for lazy embedding work.</param>
    /// <returns>
    /// A choice decision when this head handles the context; or <c>null</c> when it is not applicable
    /// and the client should fall back to nearest-outcome evidence. A non-null abstained decision is final
    /// and produces a refusal without falling back.
    /// </returns>
    ValueTask<VdmChoiceDecision?> DecideAsync(VdmChoiceContext context, CancellationToken cancellationToken = default);
}

/// <summary>
/// An <see cref="IVdmChoiceHead"/> that will use a non-text <see cref="AIContent"/> item instead of ignoring it.
/// The decision client throws when a question carries such an item and the configured head does not implement this.
/// </summary>
public interface IVdmContentAwareChoiceHead : IVdmChoiceHead
{
    /// <summary>
    /// Returns <c>true</c> when this head will embed or otherwise use <paramref name="content"/> rather than ignore it.
    /// </summary>
    /// <param name="content">A non-text content item from the question or an option.</param>
    /// <returns><c>true</c> when the head represents the item.</returns>
    bool CanRepresent(AIContent content);
}

/// <summary>
/// An <see cref="IVdmChoiceHead"/> that publishes a stable id for decision metadata.
/// Implementing this interface is optional. The decision client does not require it.
/// </summary>
public interface IVdmIdentifiedChoiceHead : IVdmChoiceHead
{
    /// <summary>Gets the stable head id copied onto <see cref="VdmDecisionMetadata.HeadId"/>.</summary>
    string HeadId { get; }
}

/// <summary>A per-call option supplied to a VDM choice head.</summary>
/// <param name="Id">The option identifier.</param>
/// <param name="Description">
/// Concatenated <see cref="TextContent"/> description, or <c>null</c> when the option has no text.
/// A non-text criterion leaves this <c>null</c> and is carried on <see cref="Contents"/>.
/// </param>
/// <remarks>
/// Text-only options keep <see cref="Description"/> as the newline-joined text. A single non-text item is not flattened.
/// <see cref="VdmDecisionClient.Services"/> or <see cref="VdmDecisionClient.EmbeddingOverrides"/> embeds that item through <see cref="VdmChoiceContext.EmbedContentAsync"/>.
/// </remarks>
public sealed record VdmChoiceOption(string Id, string? Description)
{
    static readonly AIContent[] NoContents = [];

    /// <summary>
    /// Gets the original criteria items. Empty when the option was created with text only and no content list.
    /// The list shares the MEAI content instances. It does not copy bytes.
    /// </summary>
    public IReadOnlyList<AIContent> Contents { get; init; } = NoContents;
}

/// <summary>
/// The per-question context passed to an <see cref="IVdmChoiceHead"/>.
/// </summary>
public sealed class VdmChoiceContext
{
    readonly Func<string, CancellationToken, ValueTask<ReadOnlyMemory<float>>> embedAsync;
    readonly Func<IReadOnlyList<string>, CancellationToken, ValueTask<IReadOnlyList<ReadOnlyMemory<float>>>>? embedManyAsync;
    readonly VdmContentEmbedder? contentEmbedder;
    readonly List<string> notApplicableReasons = [];
    string? notApplicableReason;
    bool reportedThisObservation;

    internal VdmChoiceContext(
        ReadOnlyMemory<float> stateEmbedding,
        string stateText,
        DecisionQuestion question,
        IReadOnlyList<VdmChoiceOption> options,
        Func<string, CancellationToken, ValueTask<ReadOnlyMemory<float>>> embedAsync,
        int nearestK,
        int minSupport,
        string goal,
        Func<IReadOnlyList<string>, CancellationToken, ValueTask<IReadOnlyList<ReadOnlyMemory<float>>>>? embedManyAsync = null,
        NearestOutcomeDecisionOptions? nearestDecisionOptions = null,
        VdmContentEmbedder? contentEmbedder = null)
    {
        ArgumentNullException.ThrowIfNull(goal);
        StateEmbedding = stateEmbedding;
        StateText = stateText;
        Question = question;
        Options = options;
        this.embedAsync = embedAsync;
        this.embedManyAsync = embedManyAsync;
        this.contentEmbedder = contentEmbedder;
        NearestK = nearestK;
        MinSupport = minSupport;
        Goal = goal;
        NearestDecisionOptions = nearestDecisionOptions;
    }

    /// <summary>Gets the embedding of the request state.</summary>
    public ReadOnlyMemory<float> StateEmbedding { get; }

    /// <summary>Gets the text representation of the request state.</summary>
    public string StateText { get; }

    /// <summary>Gets the MEAI decision question being evaluated.</summary>
    public DecisionQuestion Question { get; }

    /// <summary>Gets the options requested for this specific question or level set.</summary>
    public IReadOnlyList<VdmChoiceOption> Options { get; }

    /// <summary>Gets the resolved nearest-neighbor count for this decision.</summary>
    public int NearestK { get; }

    /// <summary>Gets the resolved minimum evidence count for a nearest-outcome option to be supported.</summary>
    public int MinSupport { get; }

    /// <summary>Gets the resolved nearest-outcome goal (<c>maximize</c> or <c>minimize</c>).</summary>
    public string Goal { get; }

    /// <summary>
    /// Gets the resolved nearest-outcome policy for this call, or <c>null</c> when the caller did not opt in.
    /// Semantic heads ignore it. A nearest-outcome head passes it to <see cref="OutcomeStore"/>.
    /// </summary>
    public NearestOutcomeDecisionOptions? NearestDecisionOptions { get; }

    /// <summary>
    /// A nearest-outcome refusal already computed for this question.
    /// The decision client reuses it instead of searching again when no later head answers.
    /// </summary>
    internal NearestOutcomeDecision? ReusableNearestRefusal { get; set; }

    /// <summary>The nearest-outcome decision produced for this question, including a successful one.</summary>
    internal NearestOutcomeDecision? ProducedNearestDecision { get; set; }

    /// <summary>Whether a nearest-outcome head already searched for this question.</summary>
    internal bool ProducedNearestSearch { get; set; }

    /// <summary>The policy instance used by that search. Reuse requires the same instance.</summary>
    internal NearestOutcomeDecisionOptions? ProducedWithOptions { get; set; }

    /// <summary>
    /// Head id of the step that produced the decision inside a composite.
    /// A direct identified head does not need to set this. The client reads the configured head instead.
    /// </summary>
    internal string? ProducingHeadId { get; set; }

    /// <summary>The last not-applicable reason reported for this question, or <c>null</c> when none was reported.</summary>
    internal string? NotApplicableReason => notApplicableReason;

    /// <summary>Copies every reported not-applicable reason, in report order.</summary>
    internal string[] CopyNotApplicableReasons() => notApplicableReasons.ToArray();

    /// <summary>
    /// Starts a new observation so the next head's first report can be recorded after an earlier step.
    /// Earlier reports stay in the list. A composite calls this before each step.
    /// </summary>
    internal void BeginApplicabilityObservation() => reportedThisObservation = false;

    /// <summary>
    /// Records why this head is about to return <c>null</c>.
    /// The first report in one observation wins. A later observation appends its own first report.
    /// </summary>
    /// <param name="reason">A non-empty reason. Built-in heads use the <c>FallbackReason*</c> constants.</param>
    public void ReportNotApplicable(string reason)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(reason);
        if (reportedThisObservation)
            return;

        notApplicableReason = reason;
        notApplicableReasons.Add(reason);
        reportedThisObservation = true;
    }

    /// <summary>
    /// Embeds text using the decision client's configured embedding generator/store profile.
    /// Heads should call this lazily only when they need question or option embeddings.
    /// </summary>
    /// <param name="text">The text to embed.</param>
    /// <param name="cancellationToken">A cancellation token.</param>
    /// <returns>The embedding vector for <paramref name="text"/>.</returns>
    public ValueTask<ReadOnlyMemory<float>> EmbedTextAsync(string text, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(text);
        return embedAsync(text, cancellationToken);
    }

    /// <summary>
    /// Embeds several texts with one generator call for the misses.
    /// Duplicate text returns the same vector. Null text throws.
    /// </summary>
    /// <param name="texts">Texts to embed, in result order.</param>
    /// <param name="cancellationToken">A cancellation token for the misses.</param>
    /// <returns>One vector per input text.</returns>
    public ValueTask<IReadOnlyList<ReadOnlyMemory<float>>> EmbedTextsAsync(
        IReadOnlyList<string> texts,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(texts);
        if (embedManyAsync is not null)
            return embedManyAsync(texts, cancellationToken);

        return EmbedOneByOneAsync(texts, cancellationToken);
    }

    /// <summary>
    /// Embeds one content item. <see cref="TextContent"/> uses the text embedder.
    /// Any other <see cref="AIContent"/> uses the MEAI generator from <see cref="VdmDecisionClient.Services"/>,
    /// unless <see cref="VdmDecisionClient.EmbeddingOverrides"/> registered a generator for that type.
    /// </summary>
    /// <param name="content">The content to embed. Text is not passed to a non-text generator.</param>
    /// <param name="cancellationToken">A cancellation token.</param>
    /// <returns>A finite vector with the same length as <see cref="StateEmbedding"/>.</returns>
    /// <exception cref="NotSupportedException">The content is not text and no generator is registered for it.</exception>
    /// <exception cref="InvalidOperationException">The returned vector length does not match <see cref="StateEmbedding"/>.</exception>
    public async ValueTask<ReadOnlyMemory<float>> EmbedContentAsync(AIContent content, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(content);
        cancellationToken.ThrowIfCancellationRequested();
        if (content is TextContent text)
            return await EmbedTextAsync(text.Text ?? string.Empty, cancellationToken).ConfigureAwait(false);

        if (contentEmbedder is null || !contentEmbedder.CanEmbed(content))
            throw VdmDecisionMapping.UnsupportedContent(content, "VdmChoiceContext.EmbedContentAsync", Question.Id, itemKind: null, itemId: null);

        var vector = await contentEmbedder.EmbedAsync(content, cancellationToken).ConfigureAwait(false);
        if (vector.Length != StateEmbedding.Length)
            throw new InvalidOperationException(
                $"Content embedding length {vector.Length} does not match the text profile length {StateEmbedding.Length}.");

        VdmChoicePolicy.ValidateFinite(vector.Span, nameof(content));
        return vector;
    }

    async ValueTask<IReadOnlyList<ReadOnlyMemory<float>>> EmbedOneByOneAsync(
        IReadOnlyList<string> texts,
        CancellationToken cancellationToken)
    {
        var results = new ReadOnlyMemory<float>[texts.Count];
        for (int i = 0; i < texts.Count; i++)
        {
            string text = texts[i] ?? throw new ArgumentNullException(nameof(texts));
            results[i] = await embedAsync(text, cancellationToken).ConfigureAwait(false);
        }

        return results;
    }
}
