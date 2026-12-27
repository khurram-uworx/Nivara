using Microsoft.Extensions.AI;
using System.Text;
using System.Text.Json;

namespace Nivara.AI;

/// <summary>
/// In-process MEAI <see cref="IDecisionClient"/> backed by a Venn-style Vector Decision Model (VDM).
/// Decisions are produced from MEVD nearest-outcome evidence and/or a configured <see cref="IVdmChoiceHead"/>
/// (such as a trained <see cref="VdmLinearChoiceHead"/> or a question-aware cosine head) over frozen embeddings.
/// A head takes precedence when it returns a decision; a non-null abstention is final and produces a refusal
/// without falling back to nearest-outcome evidence. A head returning <c>null</c> (not applicable), or no head,
/// falls back to nearest-outcome evidence. <see cref="VdmCompositeChoiceHead"/> can order several heads before
/// that result is returned. <see cref="VdmNearestOutcomeChoiceHead"/> can place outcome evidence in that order;
/// a successful evidence step reports <c>nearest_outcome</c>. The client reports probabilities as observed by the
/// engine and returns <see cref="UnansweredDecisionAnswer"/> (Reason=Refusal) when the engine cannot decide a question.
/// Text is embedded by the outcome store. Any other <see cref="AIContent"/> uses an
/// <see cref="IEmbeddingGenerator{TInput, TEmbedding}"/> from <see cref="Services"/>, unless
/// <see cref="EmbeddingOverrides"/> registered one. Without a generator the client throws
/// <see cref="NotSupportedException"/> and does not drop the item.
/// </summary>
public sealed class VdmDecisionClient : IDecisionClient
{
    static readonly DecisionClientMetadata Metadata = new(
        providerName: "nivara-vdm",
        defaultModelId: "nivara-vdm",
        supportedKinds: [DecisionKind.Binary, DecisionKind.Choice, DecisionKind.Score]);

    readonly OutcomeStore store;
    readonly IVdmChoiceHead? head;
    readonly string defaultModelId;

    /// <summary>
    /// How many times this client ran the terminal nearest-outcome search. A reused refusal does not increment it.
    /// A batch adds one per item after validation and before the store call, because every batch item searches.
    /// An empty list and a validation failure add nothing.
    /// </summary>
    internal int TerminalNearestSearchCount { get; private set; }

    /// <summary>
    /// Initializes a new VDM decision client.
    /// </summary>
    /// <param name="store">The outcome store used for embedding and nearest-outcome decisions.</param>
    /// <param name="head">Optional trained linear choice head. When present and its options cover the question candidates, it is used for the decision.</param>
    /// <param name="defaultModelId">Optional model id reported in responses.</param>
    public VdmDecisionClient(OutcomeStore store, VdmLinearChoiceHead? head = null, string? defaultModelId = null)
    {
        this.store = store ?? throw new ArgumentNullException(nameof(store));
        this.head = head;
        this.defaultModelId = string.IsNullOrWhiteSpace(defaultModelId) ? "nivara-vdm" : defaultModelId;
    }

    /// <summary>
    /// Initializes a new VDM decision client with a shared choice head seam.
    /// </summary>
    /// <param name="store">The outcome store used for embedding and nearest-outcome decisions.</param>
    /// <param name="head">
    /// Choice head or scorer, including a <see cref="VdmCompositeChoiceHead"/>. When it returns a decision it is used
    /// (including abstention, which is final); when it returns <c>null</c>, the client falls back to nearest-outcome evidence.
    /// </param>
    /// <param name="defaultModelId">Optional model id reported in responses.</param>
    public VdmDecisionClient(OutcomeStore store, IVdmChoiceHead head, string? defaultModelId = null)
    {
        this.store = store ?? throw new ArgumentNullException(nameof(store));
        this.head = head ?? throw new ArgumentNullException(nameof(head));
        this.defaultModelId = string.IsNullOrWhiteSpace(defaultModelId) ? "nivara-vdm" : defaultModelId;
    }

    /// <summary>Gets or sets the number of nearest neighbors requested per option for nearest-outcome fallback.</summary>
    public int NearestK { get; init; } = 5;

    /// <summary>Gets or sets the minimum evidence count required for a nearest-outcome option to be supported.</summary>
    public int MinSupport { get; init; } = 1;

    /// <summary>Gets or sets the nearest-outcome optimization goal (<c>maximize</c> or <c>minimize</c>).</summary>
    public string Goal { get; init; } = "maximize";

    /// <summary>
    /// Gets or sets the MEAI service provider used to resolve
    /// <see cref="IEmbeddingGenerator{TInput, TEmbedding}"/> for non-text content.
    /// Text stays on the outcome-store embedder. An image embedder is
    /// <c>IEmbeddingGenerator&lt;DataContent, Embedding&lt;float&gt;&gt;</c>, keyed by <c>image</c> or registered unkeyed.
    /// A missing generator throws <see cref="NotSupportedException"/>. One slot is either text or exactly one non-text item.
    /// Mixed content throws. The caller owns joint-space alignment.
    /// </summary>
    public IServiceProvider? Services { get; init; }

    /// <summary>
    /// Gets or sets Nivara registrations that override <see cref="Services"/> for a content type or media type.
    /// Use this for special behavior. A normal embedder belongs in <see cref="Services"/>.
    /// </summary>
    public VdmEmbeddingOverrides? EmbeddingOverrides { get; init; }

    /// <summary>
    /// Gets or sets a caller-provided head id. When set to a non-whitespace value, it overrides the
    /// configured head's <see cref="IVdmIdentifiedChoiceHead.HeadId"/> and any id a composite stamped
    /// for the winning step. Whitespace is treated as unset.
    /// </summary>
    public string? HeadId { get; init; }

    /// <inheritdoc />
    public async Task<DecisionResponse> GetDecisionAsync(
        DecisionRequest request,
        DecisionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        cancellationToken.ThrowIfCancellationRequested();

        if (request.State is null && request.Contents.Count == 0)
            throw new ArgumentException("The decision request must provide state, contents, or both.", nameof(request));

        var (nearestK, minSupport, goal) = ResolveNearestOutcomeOptions(options);
        var policy = ResolveNearestPolicy(options);
        var contentEmbedder = new VdmContentEmbedder(Services, EmbeddingOverrides);
        var stateInput = VdmDecisionMapping.ClassifyState(request);
        if (stateInput.Other is not null && !contentEmbedder.CanEmbed(stateInput.Other))
            throw VdmDecisionMapping.UnsupportedContent(stateInput.Other, "DecisionRequest.Contents", questionId: null, itemKind: null, itemId: null);

        foreach (var question in request.Questions)
        {
            VdmDecisionMapping.EnsureQuestionSupported(question, contentEmbedder);
            if (VdmDecisionMapping.TryGetUnrepresented(question, [], head, out var blocked, out var blockedSite, out var blockedKind, out var blockedId))
                throw VdmDecisionMapping.UnrepresentedContent(blocked, blockedSite, question.Id, blockedKind, blockedId, head);
        }

        string stateText;
        ReadOnlyMemory<float> embedding;
        if (stateInput.Other is not null)
        {
            stateText = string.Empty;
            embedding = RequireProfileVector(await contentEmbedder.EmbedAsync(stateInput.Other, cancellationToken).ConfigureAwait(false));
        }
        else
        {
            stateText = stateInput.Text ?? string.Empty;
            embedding = await store.EmbedAsync(stateText, cancellationToken).ConfigureAwait(false);
        }

        // One cache for this call when a head can embed. A later call constructs another.
        // A nearest-outcome call has no head and does not allocate a cache.
        // A non-text state vector is not seeded under an empty text key.
        using RequestEmbeddingCache? cache = head is null ? null : new RequestEmbeddingCache(store.Profile);
        if (stateInput.Other is null)
            cache?.Set(stateText, embedding);

        var answers = new List<DecisionAnswer>(request.Questions.Count);
        foreach (var question in request.Questions)
        {
            cancellationToken.ThrowIfCancellationRequested();
            answers.Add(await AnswerAsync(question, stateText, embedding, cache, nearestK, minSupport, goal, policy, cancellationToken).ConfigureAwait(false));
        }

        return new DecisionResponse(answers)
        {
            ModelId = options?.ModelId ?? defaultModelId,
        };
    }

    ReadOnlyMemory<float> RequireProfileVector(ReadOnlyMemory<float> vector)
    {
        if (vector.Length != store.Profile.Dimensions)
            throw new InvalidOperationException(
                $"Content embedding length {vector.Length} does not match the text profile length {store.Profile.Dimensions}.");

        VdmChoicePolicy.ValidateFinite(vector.Span, nameof(VdmDecisionClient.EmbeddingOverrides));
        return vector;
    }

    (int NearestK, int MinSupport, string Goal) ResolveNearestOutcomeOptions(DecisionOptions? options)
    {
        int nearestK = NearestK;
        int minSupport = MinSupport;
        string goal = Goal;

        // AdditionalProperties (plain DecisionOptions path) — lowest per-call precedence.
        if (options?.AdditionalProperties is { } props)
        {
            if (props.TryGetValue<int>(VdmDecisionOptions.NearestKKey, out var k)) nearestK = k;
            if (props.TryGetValue<int>(VdmDecisionOptions.MinSupportKey, out var ms)) minSupport = ms;
            if (props.TryGetValue<string>(VdmDecisionOptions.GoalKey, out var g) && g is not null) goal = g;
        }

        // Typed VdmDecisionOptions properties win over AdditionalProperties when explicitly set.
        if (options is VdmDecisionOptions vdm)
        {
            if (vdm.NearestK.HasValue) nearestK = vdm.NearestK.Value;
            if (vdm.MinSupport.HasValue) minSupport = vdm.MinSupport.Value;
            if (vdm.Goal is not null) goal = vdm.Goal;
        }

        return (nearestK, minSupport, goal);
    }

    static ResolvedNearestPolicy ResolveNearestPolicy(DecisionOptions? options)
    {
        double? epsilon = null;
        double? unsupportedValue = null;
        int? randomSeed = null;
        Random? random = null;
        IReadOnlyDictionary<string, object?>? filters = null;
        bool? exactMatch = null;
        bool includeTrace = false;
        bool typedSeed = false;

        if (options?.AdditionalProperties is { } props)
        {
            if (props.TryGetValue<double>(VdmDecisionOptions.EpsilonKey, out var eps)) epsilon = eps;
            if (props.TryGetValue<double>(VdmDecisionOptions.UnsupportedValueKey, out var unsupported)) unsupportedValue = unsupported;
            if (props.TryGetValue<int>(VdmDecisionOptions.RandomSeedKey, out var seed)) randomSeed = seed;
        }

        if (options is VdmDecisionOptions vdm)
        {
            if (vdm.Epsilon.HasValue) epsilon = vdm.Epsilon;
            if (vdm.UnsupportedValue.HasValue) unsupportedValue = vdm.UnsupportedValue;
            if (vdm.Random is not null) random = vdm.Random;
            if (vdm.RandomSeed.HasValue)
            {
                randomSeed = vdm.RandomSeed;
                typedSeed = true;
            }

            if (vdm.Filters is { Count: > 0 }) filters = vdm.Filters;
            if (vdm.ExactMatch.HasValue) exactMatch = vdm.ExactMatch;
            includeTrace = vdm.IncludeDecisionTrace;
        }

        if (epsilon is { } epsilonValue && (!double.IsFinite(epsilonValue) || epsilonValue < 0d || epsilonValue > 1d))
            throw new ArgumentOutOfRangeException(nameof(options), epsilonValue, "Epsilon must be finite and within [0, 1].");
        if (unsupportedValue is { } prior && !double.IsFinite(prior))
            throw new ArgumentOutOfRangeException(nameof(options), prior, "UnsupportedValue must be finite.");
        ValidateFilters(filters, nameof(options));

        bool randomRequested = random is not null || randomSeed.HasValue;
        if (random is not null && typedSeed)
            throw new ArgumentException("Do not set both Random and RandomSeed.", nameof(options));
        if (epsilon.HasValue && !randomRequested)
            throw new ArgumentException("Epsilon requires Random or RandomSeed.", nameof(options));
        if (randomRequested && !epsilon.HasValue)
            throw new ArgumentException("Random or RandomSeed requires Epsilon.", nameof(options));

        Random? resolvedRandom = random;
        if (resolvedRandom is null && randomSeed.HasValue)
            resolvedRandom = new Random(randomSeed.Value);

        bool hasPolicy = epsilon.HasValue || unsupportedValue.HasValue || filters is not null || exactMatch.HasValue;
        NearestOutcomeDecisionOptions? decisionOptions = hasPolicy
            ? new NearestOutcomeDecisionOptions
            {
                Epsilon = epsilon,
                UnsupportedValue = unsupportedValue,
                Random = resolvedRandom,
                Filters = filters,
                ExactMatch = exactMatch ?? false,
            }
            : null;
        return new ResolvedNearestPolicy(decisionOptions, includeTrace || decisionOptions is not null);
    }

    static void ValidateFilters(IReadOnlyDictionary<string, object?>? filters, string paramName)
    {
        if (filters is null)
            return;
        if (filters.Count > 32)
            throw new ArgumentException("At most 32 metadata filters are supported.", paramName);
        foreach (var (key, value) in filters)
        {
            if (string.IsNullOrWhiteSpace(key))
                throw new ArgumentException("Metadata filter keys must not be empty.", paramName);
            if (value is double number && !double.IsFinite(number))
                throw new ArgumentException($"Metadata filter '{key}' must be finite.", paramName);
            if (value is float single && !float.IsFinite(single))
                throw new ArgumentException($"Metadata filter '{key}' must be finite.", paramName);
        }
    }

    async Task<DecisionAnswer> AnswerAsync(DecisionQuestion question, string stateText, ReadOnlyMemory<float> embedding, RequestEmbeddingCache? cache, int nearestK, int minSupport, string goal, ResolvedNearestPolicy policy, CancellationToken cancellationToken)
    {
        switch (question)
        {
            case BinaryDecisionQuestion binary:
                return await AnswerBinaryAsync(binary, stateText, embedding, cache, nearestK, minSupport, goal, policy, cancellationToken).ConfigureAwait(false);
            case ChoiceDecisionQuestion choice:
                return await AnswerChoiceAsync(choice, stateText, embedding, cache, nearestK, minSupport, goal, policy, cancellationToken).ConfigureAwait(false);
            case ScoreDecisionQuestion score:
                return await AnswerScoreAsync(score, stateText, embedding, cache, nearestK, minSupport, goal, policy, cancellationToken).ConfigureAwait(false);
            default:
                throw new NotSupportedException($"Decision question type '{question.GetType().Name}' is not supported by the Nivara VDM decision client.");
        }
    }

    async Task<DecisionAnswer> AnswerBinaryAsync(BinaryDecisionQuestion question, string stateText, ReadOnlyMemory<float> embedding, RequestEmbeddingCache? cache, int nearestK, int minSupport, string goal, ResolvedNearestPolicy policy, CancellationToken cancellationToken)
    {
        var optionIds = new[] { "true", "false" };
        var options = new[]
        {
            VdmDecisionMapping.ToOption("true", question.TrueDescription, "BinaryDecisionQuestion.TrueDescription", question.Id),
            VdmDecisionMapping.ToOption("false", question.FalseDescription, "BinaryDecisionQuestion.FalseDescription", question.Id),
        };
        var decision = await DecideDistributionAsync(question, stateText, optionIds, options, embedding, cache, nearestK, minSupport, goal, policy, cancellationToken).ConfigureAwait(false);
        return Materialize(question, decision);
    }

    async Task<DecisionAnswer> AnswerChoiceAsync(ChoiceDecisionQuestion question, string stateText, ReadOnlyMemory<float> embedding, RequestEmbeddingCache? cache, int nearestK, int minSupport, string goal, ResolvedNearestPolicy policy, CancellationToken cancellationToken)
    {
        var optionIds = question.Candidates.Select(c => c.Id).ToArray();
        var options = question.Candidates.Select(c => VdmDecisionMapping.ToOption(c.Id, c.Description, "DecisionCandidate.Description", question.Id, "candidate", c.Id)).ToArray();
        var decision = await DecideDistributionAsync(question, stateText, optionIds, options, embedding, cache, nearestK, minSupport, goal, policy, cancellationToken).ConfigureAwait(false);
        return Materialize(question, decision);
    }

    async Task<DecisionAnswer> AnswerScoreAsync(ScoreDecisionQuestion question, string stateText, ReadOnlyMemory<float> embedding, RequestEmbeddingCache? cache, int nearestK, int minSupport, string goal, ResolvedNearestPolicy policy, CancellationToken cancellationToken)
    {
        var levelIds = question.Levels.Select(l => l.Id).ToArray();
        var options = question.Levels.Select(l => VdmDecisionMapping.ToOption(l.Id, l.Description, "DecisionScoreLevel.Description", question.Id, "level", l.Id)).ToArray();
        var decision = await DecideDistributionAsync(question, stateText, levelIds, options, embedding, cache, nearestK, minSupport, goal, policy, cancellationToken).ConfigureAwait(false);
        return Materialize(question, decision);
    }

    async Task<DistributionResult> DecideDistributionAsync(
        DecisionQuestion question,
        string stateText,
        IReadOnlyList<string> optionIds,
        IReadOnlyList<VdmChoiceOption> options,
        ReadOnlyMemory<float> embedding,
        RequestEmbeddingCache? cache,
        int nearestK,
        int minSupport,
        string goal,
        ResolvedNearestPolicy policy,
        CancellationToken cancellationToken)
    {
        // Unreachable from GetDecisionAsync: MEAI rejects empty choice candidates and short score level lists.
        if (optionIds.Count == 0)
            return DistributionResult.Refused(
                "nearest_outcome",
                VdmDecisionMetadata.AbstentionReasonMissingEvidence,
                headId: ResolveHeadId(context: null));

        if (VdmDecisionMapping.TryGetUnrepresented(question, options, head, out var unrepresented, out var site, out var itemKind, out var itemId))
            throw VdmDecisionMapping.UnrepresentedContent(unrepresented, site, question.Id, itemKind, itemId, head);

        VdmChoiceContext? context = null;
        if (head is not null)
        {
            var requestCache = cache ?? throw new InvalidOperationException("A choice head requires the request embedding cache.");
            context = new VdmChoiceContext(
                embedding,
                stateText,
                question,
                options,
                (text, ct) => requestCache.GetOrEmbedAsync(
                    text,
                    (t, token) => new ValueTask<ReadOnlyMemory<float>>(store.EmbedAsync(t, token)),
                    ct),
                nearestK,
                minSupport,
                goal,
                (texts, ct) => requestCache.GetOrEmbedManyAsync(
                    texts,
                    (missing, token) => new ValueTask<IReadOnlyList<ReadOnlyMemory<float>>>(store.EmbedManyAsync(missing, token)),
                    ct),
                policy.Options,
                new VdmContentEmbedder(Services, EmbeddingOverrides));
            var headDecision = await head.DecideAsync(context, cancellationToken).ConfigureAwait(false);
            if (headDecision is not null)
            {
                if (headDecision.Abstained || VdmDecisionMapping.IsNone(headDecision.Choice))
                {
                    return DistributionResult.Refused(
                        HeadSource(headDecision),
                        VdmDecisionMapping.ClassifyHeadAbstention(headDecision),
                        calibrated: headDecision.Calibrated,
                        noneProbability: headDecision.NoneProbability,
                        confidence: headDecision.Confidence,
                        abstentionThreshold: headDecision.AbstentionThreshold,
                        headId: ResolveHeadId(context));
                }

                // Report head probabilities for the requested candidate ids as observed (not renormalized).
                var result = new Dictionary<string, double>(StringComparer.Ordinal);
                double max = double.NegativeInfinity;
                foreach (var id in optionIds)
                {
                    double value = headDecision.Probabilities.TryGetValue(id, out var p) ? p : 0d;
                    result[id] = value;
                    if (value > max) max = value;
                }

                return DistributionResult.Success(result, new VdmDecisionMetadata(
                    Calibrated: headDecision.Calibrated,
                    NoneProbability: headDecision.NoneProbability,
                    Abstained: false,
                    Confidence: max < 0 ? 0d : max,
                    Source: HeadSource(headDecision),
                    AbstentionReason: null,
                    AbstentionThreshold: null,
                    HeadId: ResolveHeadId(context),
                    FallbackReason: null,
                    FallbackReasons: null),
                    ActionMetadata(policy, context.ProducedNearestDecision));
            }
        }

        if (VdmDecisionMapping.TryGetUnrepresented(question, options, head: null, out var dropped, out var droppedSite, out var droppedKind, out var droppedId))
            throw VdmDecisionMapping.UnrepresentedContent(dropped, droppedSite, question.Id, droppedKind, droppedId, head: null);

        if (head is not null && ContainsReservedNone(optionIds))
        {
            return DistributionResult.Refused(
                "nearest_outcome",
                abstentionReason: null,
                headId: ResolveHeadId(context),
                fallbackReason: ResolveFallbackReason(context),
                fallbackReasons: CopyFallbackReasons(context));
        }

        NearestOutcomeDecision nearest;
        if (head is not null && TryReuseNearestRefusal(context, optionIds, nearestK, minSupport, goal, policy.Options, out var reused))
        {
            nearest = reused;
        }
        else
        {
            TerminalNearestSearchCount++;
            nearest = policy.Options is null
                ? await store.DecideNearestOutcomeAsync(embedding, optionIds, k: nearestK, minSupport: minSupport, goal: goal, ct: cancellationToken).ConfigureAwait(false)
                : await store.DecideNearestOutcomeAsync(embedding, optionIds, nearestK, minSupport, goal, policy.Options, cancellationToken).ConfigureAwait(false);
        }
        return MapNearestResult(
            nearest,
            optionIds,
            goal,
            policy,
            head is null ? null : ResolveHeadId(context),
            head is null ? null : ResolveFallbackReason(context),
            head is null ? null : CopyFallbackReasons(context));
    }

    /// <summary>
    /// Decides one nearest-outcome question for each state text, in input order.
    /// This is not an <see cref="IDecisionClient"/> method: it does not run a configured head, and it does not
    /// accept a heterogeneous <see cref="DecisionRequest"/>. <paramref name="question"/> is applied to every state.
    /// <paramref name="options"/> supplies the same knobs and epsilon-greedy policy as <see cref="GetDecisionAsync"/>,
    /// including one shared <see cref="System.Random"/> advanced in input order. An empty list returns an empty
    /// result after question and policy validation. It does not embed and does not observe cancellation. There is
    /// no item cap.
    /// Log with <see cref="OutcomeDecisionLog.FromDecision(string, NearestOutcomeDecision)"/>. Action metadata is
    /// attached only when the caller opted in, and it is not the MEAI selected value.
    /// </summary>
    public async Task<IReadOnlyList<VdmBatchedNearestOutcome>> DecideNearestOutcomeBatchAsync(
        IReadOnlyList<string> stateTexts,
        DecisionQuestion question,
        VdmDecisionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(stateTexts);
        ArgumentNullException.ThrowIfNull(question);
        var optionIds = OptionIds(question);
        var (nearestK, minSupport, goal) = ResolveNearestOutcomeOptions(options);
        var policy = ResolveNearestPolicy(options);
        TerminalNearestSearchCount += stateTexts.Count;
        var decisions = await store.DecideNearestOutcomeBatchAsync(
            stateTexts,
            optionIds,
            nearestK,
            minSupport,
            goal,
            policy.Options,
            cancellationToken).ConfigureAwait(false);

        var results = new VdmBatchedNearestOutcome[decisions.Count];
        for (int i = 0; i < decisions.Count; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var distribution = MapNearestResult(decisions[i], optionIds, goal, policy, headId: null, fallbackReason: null, fallbackReasons: null);
            results[i] = new VdmBatchedNearestOutcome(Materialize(question, distribution), decisions[i]);
        }

        return results;
    }

    /// <summary>
    /// Decides each named question in input order.
    /// This is not an <see cref="IDecisionClient"/> method. It does not run a configured head and does not accept a
    /// <see cref="DecisionRequest"/>. An empty list returns an empty result after no work and does not observe
    /// cancellation. A null list, a null item, or an invalid item throws before any embedding. There is no item cap
    /// and no 32-question cap. Identical ordinal state texts share one embedding and still get their own decision.
    /// Duplicate question ids are allowed; correlate results by input order and
    /// <see cref="DecisionAnswer.QuestionId"/>.
    /// A shared <see cref="VdmDecisionOptions.Random"/> advances in input order, and only on items whose epsilon
    /// reaches action selection. The same <see cref="VdmDecisionOptions.RandomSeed"/> on two items builds two
    /// generators and does not continue one sequence. The client never uses <see cref="Random.Shared"/>.
    /// </summary>
    public async Task<IReadOnlyList<VdmBatchedNearestOutcome>> DecideNearestOutcomeBatchAsync(
        IReadOnlyList<VdmNearestOutcomeBatchItem> items,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(items);
        var prepared = new NearestOutcomeTextBatchItem[items.Count];
        var questions = new DecisionQuestion[items.Count];
        var policies = new ResolvedNearestPolicy[items.Count];
        var goals = new string[items.Count];
        for (int i = 0; i < items.Count; i++)
        {
            var item = items[i] ?? throw new ArgumentNullException(nameof(items));
            ArgumentException.ThrowIfNullOrWhiteSpace(item.StateText);
            ArgumentNullException.ThrowIfNull(item.Question);
            var optionIds = OptionIds(item.Question);
            var (nearestK, minSupport, goal) = ResolveNearestOutcomeOptions(item.Options);
            var policy = ResolveNearestPolicy(item.Options);
            questions[i] = item.Question;
            policies[i] = policy;
            goals[i] = goal;
            prepared[i] = new NearestOutcomeTextBatchItem(item.StateText, optionIds, nearestK, minSupport, goal, policy.Options);
        }

        TerminalNearestSearchCount += items.Count;
        var decisions = await store.DecideNearestOutcomeBatchAsync(prepared, cancellationToken).ConfigureAwait(false);
        var results = new VdmBatchedNearestOutcome[decisions.Count];
        for (int i = 0; i < decisions.Count; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var optionIds = prepared[i].Options;
            var distribution = MapNearestResult(decisions[i], optionIds, goals[i], policies[i], headId: null, fallbackReason: null, fallbackReasons: null);
            results[i] = new VdmBatchedNearestOutcome(Materialize(questions[i], distribution), decisions[i]);
        }

        return results;
    }

    /// <summary>
    /// Decides each named question from a precomputed query vector, in input order.
    /// This is not an <see cref="IDecisionClient"/> method. It does not run a configured head, does not embed, and
    /// does not accept a <see cref="DecisionRequest"/>. An empty list returns an empty result and does not observe
    /// cancellation. A null list, a null item, or an invalid item throws before any search. There is no item cap
    /// and no 32-question cap. Duplicate question ids are allowed; correlate results by input order and
    /// <see cref="DecisionAnswer.QuestionId"/>.
    /// A shared <see cref="VdmDecisionOptions.Random"/> advances in input order, and only on items whose epsilon
    /// reaches action selection. The same <see cref="VdmDecisionOptions.RandomSeed"/> on two items builds two
    /// generators. The client never uses <see cref="Random.Shared"/>.
    /// </summary>
    public async Task<IReadOnlyList<VdmBatchedNearestOutcome>> DecideNearestOutcomeBatchAsync(
        IReadOnlyList<VdmNearestOutcomeVectorBatchItem> items,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(items);
        var prepared = new NearestOutcomeVectorBatchItem[items.Count];
        var questions = new DecisionQuestion[items.Count];
        var policies = new ResolvedNearestPolicy[items.Count];
        var goals = new string[items.Count];
        for (int i = 0; i < items.Count; i++)
        {
            var item = items[i] ?? throw new ArgumentNullException(nameof(items));
            ArgumentNullException.ThrowIfNull(item.Question);
            var optionIds = OptionIds(item.Question);
            var (nearestK, minSupport, goal) = ResolveNearestOutcomeOptions(item.Options);
            var policy = ResolveNearestPolicy(item.Options);
            questions[i] = item.Question;
            policies[i] = policy;
            goals[i] = goal;
            prepared[i] = new NearestOutcomeVectorBatchItem(item.QueryVector, optionIds, nearestK, minSupport, goal, policy.Options);
        }

        TerminalNearestSearchCount += items.Count;
        var decisions = await store.DecideNearestOutcomeBatchAsync(prepared, cancellationToken).ConfigureAwait(false);
        var results = new VdmBatchedNearestOutcome[decisions.Count];
        for (int i = 0; i < decisions.Count; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var distribution = MapNearestResult(decisions[i], prepared[i].Options, goals[i], policies[i], headId: null, fallbackReason: null, fallbackReasons: null);
            results[i] = new VdmBatchedNearestOutcome(Materialize(questions[i], distribution), decisions[i]);
        }

        return results;
    }

    static IReadOnlyList<string> OptionIds(DecisionQuestion question)
        => question switch
        {
            BinaryDecisionQuestion => ["true", "false"],
            ChoiceDecisionQuestion choice => choice.Candidates.Select(c => c.Id).ToArray(),
            ScoreDecisionQuestion score => score.Levels.Select(l => l.Id).ToArray(),
            _ => throw new NotSupportedException($"Decision question type '{question.GetType().Name}' is not supported by the Nivara VDM decision client."),
        };

    static DistributionResult MapNearestResult(
        NearestOutcomeDecision nearest,
        IReadOnlyList<string> optionIds,
        string goal,
        ResolvedNearestPolicy policy,
        string? headId,
        string? fallbackReason,
        IReadOnlyList<string>? fallbackReasons)
    {
        var action = ActionMetadata(policy, nearest);
        var mapped = VdmDecisionMapping.MapNearestDistribution(nearest, optionIds, goal);
        if (mapped.Refused)
            return DistributionResult.Refused("nearest_outcome", mapped.AbstentionReason, headId: headId, fallbackReason: fallbackReason, fallbackReasons: fallbackReasons, action: action);

        return DistributionResult.Success(mapped.Probabilities, new VdmDecisionMetadata(
            Calibrated: false,
            NoneProbability: 0d,
            Abstained: false,
            Confidence: mapped.Confidence,
            Source: "nearest_outcome",
            AbstentionReason: null,
            AbstentionThreshold: null,
            HeadId: headId,
            FallbackReason: fallbackReason,
            FallbackReasons: fallbackReasons),
            action);
    }

    static DecisionAnswer Materialize(DecisionQuestion question, DistributionResult decision)
    {
        if (decision.Probabilities is null)
            return Refused(question, decision.Metadata, decision.Action);

        switch (question)
        {
            case BinaryDecisionQuestion:
                {
                    double trueProbability = decision.Probabilities.TryGetValue("true", out var p) ? p : 0d;
                    var answer = new BinaryDecisionAnswer(question.Id, trueProbability);
                    Attach(answer, decision.Metadata, decision.Action);
                    return answer;
                }
            case ChoiceDecisionQuestion choice:
                {
                    var optionIds = choice.Candidates.Select(c => c.Id).ToArray();
                    var probabilities = new List<DecisionProbability>(optionIds.Length);
                    string selected = optionIds[0];
                    double best = double.NegativeInfinity;
                    for (int i = 0; i < optionIds.Length; i++)
                    {
                        string id = optionIds[i];
                        double value = decision.Probabilities.TryGetValue(id, out var probability) ? probability : 0d;
                        probabilities.Add(new DecisionProbability(id, value));
                        if (value > best)
                        {
                            best = value;
                            selected = id;
                        }
                    }

                    var answer = new ChoiceDecisionAnswer(question.Id, selected, probabilities);
                    Attach(answer, decision.Metadata with { Confidence = best }, decision.Action);
                    return answer;
                }
            case ScoreDecisionQuestion score:
                {
                    var levelIds = score.Levels.Select(l => l.Id).ToArray();
                    var probabilities = new List<DecisionProbability>(levelIds.Length);
                    double best = double.NegativeInfinity;
                    for (int i = 0; i < levelIds.Length; i++)
                    {
                        string id = levelIds[i];
                        double value = decision.Probabilities.TryGetValue(id, out var probability) ? probability : 0d;
                        probabilities.Add(new DecisionProbability(id, value));
                        if (value > best)
                            best = value;
                    }

                    var provisional = new ScoreDecisionAnswer(question.Id, score: null, probabilities);
                    double? expected = provisional.GetExpectedScore(score);
                    var answer = new ScoreDecisionAnswer(question.Id, expected, probabilities);
                    Attach(answer, decision.Metadata with { Confidence = best < 0 ? 0d : best }, decision.Action);
                    return answer;
                }
            default:
                throw new NotSupportedException($"Decision question type '{question.GetType().Name}' is not supported by the Nivara VDM decision client.");
        }
    }

    static bool ContainsReservedNone(IReadOnlyList<string> optionIds)
    {
        for (int i = 0; i < optionIds.Count; i++)
        {
            if (string.Equals(optionIds[i], "none", StringComparison.Ordinal))
                return true;
        }

        return false;
    }

    static IReadOnlyList<string> CopyFallbackReasons(VdmChoiceContext? context)
        => context?.CopyNotApplicableReasons() ?? [];

    string? ResolveHeadId(VdmChoiceContext? context)
    {
        if (!string.IsNullOrWhiteSpace(HeadId))
            return HeadId;
        if (!string.IsNullOrWhiteSpace(context?.ProducingHeadId))
            return context.ProducingHeadId;
        if (head is IVdmIdentifiedChoiceHead identified && !string.IsNullOrWhiteSpace(identified.HeadId))
            return identified.HeadId;
        return null;
    }

    static string ResolveFallbackReason(VdmChoiceContext? context)
        => string.IsNullOrWhiteSpace(context?.NotApplicableReason)
            ? VdmDecisionMetadata.FallbackReasonNotApplicable
            : context.NotApplicableReason;

    static string HeadSource(VdmChoiceDecision decision)
        => string.Equals(decision.ReportedSource, "nearest_outcome", StringComparison.Ordinal)
            ? "nearest_outcome"
            : "head";

    static bool TryReuseNearestRefusal(
        VdmChoiceContext? context,
        IReadOnlyList<string> optionIds,
        int nearestK,
        int minSupport,
        string goal,
        NearestOutcomeDecisionOptions? policy,
        out NearestOutcomeDecision reused)
    {
        reused = null!;
        if (context is null || !context.ProducedNearestSearch || !ReferenceEquals(context.ProducedWithOptions, policy))
            return false;
        var cached = context.ReusableNearestRefusal;
        if (cached is null)
            return false;
        if (cached.K != nearestK || cached.MinSupport != minSupport)
            return false;
        if (!string.Equals(cached.Goal, goal, StringComparison.OrdinalIgnoreCase))
            return false;
        if (cached.Options.Count != optionIds.Count)
            return false;
        foreach (var id in optionIds)
        {
            if (!cached.Options.ContainsKey(id))
                return false;
        }

        reused = cached;
        return true;
    }

    static VdmActionMetadata? ActionMetadata(ResolvedNearestPolicy policy, NearestOutcomeDecision? decision)
        => policy.AttachActionMetadata && decision is not null
            ? VdmActionMetadata.FromDecision(decision)
            : null;

    static void Attach(DecisionAnswer answer, VdmDecisionMetadata metadata, VdmActionMetadata? action)
    {
        metadata.AttachTo(answer);
        action?.AttachTo(answer);
    }

    static DecisionAnswer Refused(DecisionQuestion question, VdmDecisionMetadata metadata, VdmActionMetadata? action = null)
    {
        var answer = new UnansweredDecisionAnswer(question.Id, question.Kind)
        {
            Reason = DecisionUnansweredReason.Refusal,
        };
        Attach(answer, metadata, action);
        return answer;
    }

    sealed record DistributionResult(IReadOnlyDictionary<string, double>? Probabilities, VdmDecisionMetadata Metadata, VdmActionMetadata? Action = null)
    {
        public static DistributionResult Success(IReadOnlyDictionary<string, double> probabilities, VdmDecisionMetadata metadata, VdmActionMetadata? action = null)
            => new(probabilities, metadata, action);

        public static DistributionResult Refused(
            string source,
            string? abstentionReason,
            bool calibrated = false,
            double noneProbability = 0d,
            double confidence = 0d,
            double? abstentionThreshold = null,
            string? headId = null,
            string? fallbackReason = null,
            IReadOnlyList<string>? fallbackReasons = null,
            VdmActionMetadata? action = null)
            => new(null, new VdmDecisionMetadata(
                calibrated,
                noneProbability,
                Abstained: true,
                confidence,
                source,
                abstentionReason,
                abstentionThreshold,
                headId,
                fallbackReason,
                fallbackReasons), action);
    }

    readonly record struct ResolvedNearestPolicy(NearestOutcomeDecisionOptions? Options, bool AttachActionMetadata);

    /// <inheritdoc />
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);

        return
            serviceKey is not null ? null :
            serviceType == typeof(DecisionClientMetadata) ? Metadata :
            serviceType == typeof(VdmDecisionClient) ? this :
            serviceType.IsInstanceOfType(this) ? this :
            null;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        // Store/head are owned by the caller.
    }
}

static class VdmDecisionMapping
{
    internal readonly record struct NearestDistribution(
        bool Refused,
        string AbstentionReason,
        IReadOnlyDictionary<string, double> Probabilities,
        double Confidence,
        string Choice);

    internal static string StateToText(DecisionRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);

        var sb = new StringBuilder();
        if (request.State is JsonElement state)
            AppendState(sb, state);

        foreach (AIContent content in request.Contents)
        {
            if (sb.Length > 0)
                sb.Append('\n');
            sb.Append(ContentToText(content));
        }

        return sb.ToString();
    }

    static void AppendState(StringBuilder sb, JsonElement state)
    {
        switch (state.ValueKind)
        {
            case JsonValueKind.String:
                sb.Append(state.GetString());
                return;
            case JsonValueKind.Null:
            case JsonValueKind.Undefined:
                return;
            default:
                sb.Append(state.GetRawText());
                return;
        }
    }

    internal readonly record struct VdmStateInput(string? Text, AIContent? Other);

    internal readonly record struct VdmContentSlot(string? Text, AIContent? Other);

    internal static VdmStateInput ClassifyState(DecisionRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        bool hasTextState = HasTextState(request.State);
        bool hasTextContent = false;
        AIContent? other = null;
        int nonText = 0;
        foreach (var content in request.Contents)
        {
            if (content is null)
                throw new ArgumentException("DecisionRequest.Contents contains a null item.");
            if (content is TextContent)
            {
                hasTextContent = true;
                continue;
            }

            nonText++;
            other = content;
        }

        if (nonText == 0)
            return new VdmStateInput(StateToText(request), null);

        if (nonText == 1 && !hasTextState && !hasTextContent)
            return new VdmStateInput(null, other);

        throw UnsupportedCombination(other!, "DecisionRequest.Contents", questionId: null, itemKind: null, itemId: null, multiple: nonText > 1);
    }

    internal static void EnsureQuestionSupported(DecisionQuestion question, VdmContentEmbedder embedder)
    {
        ArgumentNullException.ThrowIfNull(question);
        ArgumentNullException.ThrowIfNull(embedder);
        EnsureSlotSupported(question.Instructions, embedder, "DecisionQuestion.Instructions", question.Id, itemKind: null, itemId: null);
        switch (question)
        {
            case BinaryDecisionQuestion binary:
                EnsureSlotSupported(binary.TrueDescription, embedder, "BinaryDecisionQuestion.TrueDescription", question.Id, itemKind: null, itemId: null);
                EnsureSlotSupported(binary.FalseDescription, embedder, "BinaryDecisionQuestion.FalseDescription", question.Id, itemKind: null, itemId: null);
                return;
            case ChoiceDecisionQuestion choice:
                foreach (var candidate in choice.Candidates)
                    EnsureSlotSupported(candidate.Description, embedder, "DecisionCandidate.Description", question.Id, "candidate", candidate.Id);
                return;
            case ScoreDecisionQuestion score:
                foreach (var level in score.Levels)
                    EnsureSlotSupported(level.Description, embedder, "DecisionScoreLevel.Description", question.Id, "level", level.Id);
                return;
        }
    }

    internal static bool HasNonText(DecisionQuestion question, IReadOnlyList<VdmChoiceOption> options)
    {
        foreach (var _ in EnumerateNonText(question, options))
            return true;
        return false;
    }

    internal static bool Represents(IVdmChoiceHead head, DecisionQuestion question, IReadOnlyList<VdmChoiceOption> options)
    {
        foreach (var item in EnumerateNonText(question, options))
        {
            if (head is not IVdmContentAwareChoiceHead aware || !aware.CanRepresent(item.Content))
                return false;
        }

        return true;
    }

    internal static bool TryGetUnrepresented(
        DecisionQuestion question,
        IReadOnlyList<VdmChoiceOption> options,
        IVdmChoiceHead? head,
        out AIContent content,
        out string site,
        out string? itemKind,
        out string? itemId)
    {
        foreach (var item in EnumerateNonText(question, options))
        {
            if (head is not IVdmContentAwareChoiceHead aware || !aware.CanRepresent(item.Content))
            {
                content = item.Content;
                site = item.Site;
                itemKind = item.ItemKind;
                itemId = item.ItemId;
                return true;
            }
        }

        content = null!;
        site = string.Empty;
        itemKind = null;
        itemId = null;
        return false;
    }

    internal static NotSupportedException UnrepresentedContent(
        AIContent content,
        string site,
        string questionId,
        string? itemKind,
        string? itemId,
        IVdmChoiceHead? head,
        string? headName = null)
    {
        string name = headName ?? head?.GetType().Name ?? "nearest-outcome";
        string where = Locate(site, questionId, itemKind, itemId);
        return new NotSupportedException(
            $"Content of type '{content.GetType().Name}' in {where} is not represented by '{name}' and is not supported by the Nivara VDM decision client.");
    }

    static IEnumerable<NonTextItem> EnumerateNonText(DecisionQuestion question, IReadOnlyList<VdmChoiceOption> options)
    {
        if (FirstNonText(question.Instructions) is AIContent instruction)
            yield return new NonTextItem(instruction, "DecisionQuestion.Instructions", null, null);

        switch (question)
        {
            case BinaryDecisionQuestion binary:
                if (FirstNonText(binary.TrueDescription) is AIContent trueItem)
                    yield return new NonTextItem(trueItem, "BinaryDecisionQuestion.TrueDescription", null, null);
                if (FirstNonText(binary.FalseDescription) is AIContent falseItem)
                    yield return new NonTextItem(falseItem, "BinaryDecisionQuestion.FalseDescription", null, null);
                yield break;
            case ChoiceDecisionQuestion choice:
                foreach (var candidate in choice.Candidates)
                {
                    if (FirstNonText(candidate.Description) is AIContent item)
                        yield return new NonTextItem(item, "DecisionCandidate.Description", "candidate", candidate.Id);
                }
                yield break;
            case ScoreDecisionQuestion score:
                foreach (var level in score.Levels)
                {
                    if (FirstNonText(level.Description) is AIContent item)
                        yield return new NonTextItem(item, "DecisionScoreLevel.Description", "level", level.Id);
                }
                yield break;
        }

        foreach (var option in options)
        {
            if (option.Contents.Count == 1 && option.Contents[0] is AIContent item && item is not TextContent)
                yield return new NonTextItem(item, "VdmChoiceOption.Contents", "option", option.Id);
        }
    }

    static AIContent? FirstNonText(IList<AIContent>? contents)
    {
        if (contents is null)
            return null;

        foreach (var content in contents)
        {
            if (content is not TextContent)
                return content;
        }

        return null;
    }

    readonly record struct NonTextItem(AIContent Content, string Site, string? ItemKind, string? ItemId);

    internal static VdmContentSlot ClassifyInstructions(DecisionQuestion question)
    {
        ArgumentNullException.ThrowIfNull(question);
        return Classify(question.Instructions, "DecisionQuestion.Instructions", question.Id, itemKind: null, itemId: null);
    }

    internal static VdmChoiceOption ToOption(
        string id,
        IList<AIContent>? contents,
        string site,
        string questionId,
        string? itemKind = null,
        string? itemId = null)
    {
        var slot = Classify(contents, site, questionId, itemKind, itemId);
        if (slot.Other is null)
            return new VdmChoiceOption(id, slot.Text);

        return new VdmChoiceOption(id, null) { Contents = new[] { slot.Other } };
    }

    internal static NotSupportedException UnsupportedContent(
        AIContent content,
        string site,
        string? questionId,
        string? itemKind,
        string? itemId)
        => new(UnsupportedMessage(content.GetType().Name, site, questionId, itemKind, itemId));

    static void EnsureSlotSupported(
        IList<AIContent>? contents,
        VdmContentEmbedder embedder,
        string site,
        string questionId,
        string? itemKind,
        string? itemId)
    {
        var slot = Classify(contents, site, questionId, itemKind, itemId);
        if (slot.Other is not null && !embedder.CanEmbed(slot.Other))
            throw UnsupportedContent(slot.Other, site, questionId, itemKind, itemId);
    }

    static VdmContentSlot Classify(
        IList<AIContent>? contents,
        string site,
        string? questionId,
        string? itemKind,
        string? itemId)
    {
        if (contents is null || contents.Count == 0)
            return new VdmContentSlot(null, null);

        AIContent? other = null;
        int nonText = 0;
        bool hasText = false;
        foreach (var content in contents)
        {
            if (content is null)
                throw new ArgumentException($"{Locate(site, questionId, itemKind, itemId)} contains a null item.");
            if (content is TextContent)
            {
                hasText = true;
                continue;
            }

            nonText++;
            other = content;
        }

        if (nonText == 0)
            return new VdmContentSlot(ContentsToText(contents), null);

        if (nonText == 1 && !hasText)
            return new VdmContentSlot(null, other);

        throw UnsupportedCombination(other!, site, questionId, itemKind, itemId, nonText > 1);
    }

    static bool HasTextState(JsonElement? state)
    {
        if (state is not JsonElement element)
            return false;

        return element.ValueKind is not JsonValueKind.Null and not JsonValueKind.Undefined;
    }

    static NotSupportedException UnsupportedCombination(
        AIContent sample,
        string site,
        string? questionId,
        string? itemKind,
        string? itemId,
        bool multiple)
    {
        string where = Locate(site, questionId, itemKind, itemId);
        string detail = multiple
            ? $"Multiple non-text content items in {where} are not supported by the Nivara VDM decision client."
            : $"Content of type '{sample.GetType().Name}' in {where} cannot be combined with text and is not supported by the Nivara VDM decision client.";
        return new NotSupportedException(detail);
    }

    static string UnsupportedMessage(string typeName, string site, string? questionId, string? itemKind, string? itemId)
        => $"Content of type '{typeName}' in {Locate(site, questionId, itemKind, itemId)} is not supported by the Nivara VDM decision client.";

    static string Locate(string site, string? questionId, string? itemKind, string? itemId)
    {
        var where = site;
        if (questionId is not null)
            where += $" for question '{questionId}'";
        if (itemId is not null)
            where += $" {itemKind} '{itemId}'";
        return where;
    }

    static string ContentToText(AIContent content) => content switch
    {
        TextContent text => text.Text ?? string.Empty,
        _ => throw new NotSupportedException(
            $"Content of type '{content.GetType().Name}' is not supported by the Nivara VDM decision client."),
    };

    internal static string? ContentsToText(IList<AIContent>? contents)
    {
        if (contents is null || contents.Count == 0)
            return null;

        if (contents.Count == 1)
            return ContentToText(contents[0]);

        var sb = new StringBuilder();
        foreach (var content in contents)
        {
            if (sb.Length > 0)
                sb.Append('\n');
            sb.Append(ContentToText(content));
        }

        return sb.ToString();
    }

    internal static bool IsNone(string option)
        => string.Equals(option, "none", StringComparison.OrdinalIgnoreCase)
        || string.Equals(option, "no_match", StringComparison.OrdinalIgnoreCase);

    internal static string ClassifyHeadAbstention(VdmChoiceDecision decision)
    {
        // None was the winning mass. A configured threshold is not required to explain the refusal.
        if (IsNone(decision.Choice) && decision.Confidence <= decision.NoneProbability)
            return VdmDecisionMetadata.AbstentionReasonNaturalNone;

        return VdmDecisionMetadata.AbstentionReasonThreshold;
    }

    internal static NearestDistribution MapNearestDistribution(
        NearestOutcomeDecision nearest,
        IReadOnlyList<string> optionIds,
        string goal)
    {
        ArgumentNullException.ThrowIfNull(nearest);
        ArgumentNullException.ThrowIfNull(optionIds);
        ArgumentNullException.ThrowIfNull(goal);

        if (optionIds.Count == 0)
            return RefusedNearest(VdmDecisionMetadata.AbstentionReasonMissingEvidence);

        if (string.Equals(nearest.Answer, "none", StringComparison.OrdinalIgnoreCase))
            return RefusedNearest(ClassifyNearestRefusal(nearest));

        // Evidence-derived distribution (same formula as VDM nearest-outcome sample): score = max(0, meanOutcome) * max(1, count).
        // For minimize, invert so lower mean outcome yields higher preference.
        bool maximize = !string.Equals(goal, "minimize", StringComparison.OrdinalIgnoreCase);
        var scores = new Dictionary<string, double>(StringComparer.Ordinal);
        double total = 0d;
        bool anySupported = false;
        foreach (var optionId in optionIds)
        {
            if (nearest.Options.TryGetValue(optionId, out var summary) && summary.Supported)
            {
                anySupported = true;
                double raw = Math.Max(0d, summary.MeanOutcome ?? 0d) * Math.Max(1, summary.Count);
                double value = maximize ? raw : 1.0 / (1.0 + raw);
                scores[optionId] = value;
                total += value;
            }
            else
            {
                scores[optionId] = 0d;
            }
        }

        if (!anySupported)
            return RefusedNearest(ClassifyNearestRefusal(nearest));

        var distribution = new Dictionary<string, double>(StringComparer.Ordinal);
        string choice = optionIds[0];
        if (total <= 0d)
        {
            double uniform = 1d / optionIds.Count;
            foreach (var optionId in optionIds)
                distribution[optionId] = uniform;
        }
        else
        {
            double best = double.NegativeInfinity;
            foreach (var optionId in optionIds)
            {
                double value = scores[optionId] / total;
                distribution[optionId] = value;
                if (value > best)
                {
                    best = value;
                    choice = optionId;
                }
            }
        }

        double confidence = distribution.Count == 0 ? 0d : distribution.Values.Max();
        return new NearestDistribution(false, string.Empty, distribution, confidence, choice);
    }

    static NearestDistribution RefusedNearest(string reason)
        => new(true, reason, new Dictionary<string, double>(StringComparer.Ordinal), 0d, string.Empty);

    static string ClassifyNearestRefusal(NearestOutcomeDecision nearest)
    {
        foreach (var summary in nearest.Options.Values)
        {
            if (summary.Count > 0)
                return VdmDecisionMetadata.AbstentionReasonInsufficientEvidence;
        }

        return VdmDecisionMetadata.AbstentionReasonMissingEvidence;
    }
}
