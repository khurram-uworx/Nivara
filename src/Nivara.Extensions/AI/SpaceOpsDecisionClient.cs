using Microsoft.Extensions.AI;
using System.Numerics.Tensors;

namespace Nivara.AI;

/// <summary>
/// In-process MEAI <see cref="IDecisionClient"/> backed by SpaceOps geometric nearest-reference scoring.
/// Decisions are produced from labeled reference embeddings supplied by the caller (no <see cref="OutcomeStore"/>,
/// no MEVD, and no trained head). Per-candidate probabilities are geometric normalizations of best-per-label
/// reference scores; they are not posteriors and are not calibrated.
/// </summary>
public sealed class SpaceOpsDecisionClient : IDecisionClient
{
    static readonly DecisionClientMetadata Metadata = new(
        providerName: "nivara-spaceops",
        defaultModelId: "nivara-spaceops",
        supportedKinds: [DecisionKind.Binary, DecisionKind.Choice, DecisionKind.Score]);

    const string DefaultModelId = "nivara-spaceops";
    const string Source = "spaceops";
    const string Semantics = "Geometric nearest-reference score normalization; not a posterior.";

    readonly IEmbeddingGenerator<string, Embedding<float>> embedder;
    readonly IReadOnlyList<SpaceOpsLabeledReference> references;
    readonly string defaultModelId;

    /// <summary>
    /// Initializes a new SpaceOps decision client.
    /// </summary>
    /// <param name="embedder">Embedding generator used to embed request state text.</param>
    /// <param name="references">Labeled reference embeddings keyed by candidate/label id.</param>
    /// <param name="defaultModelId">Optional model id reported in responses.</param>
    public SpaceOpsDecisionClient(
        IEmbeddingGenerator<string, Embedding<float>> embedder,
        IReadOnlyList<SpaceOpsLabeledReference> references,
        string? defaultModelId = null)
    {
        this.embedder = embedder ?? throw new ArgumentNullException(nameof(embedder));
        ArgumentNullException.ThrowIfNull(references);

        var copy = new List<SpaceOpsLabeledReference>(references.Count);
        for (int i = 0; i < references.Count; i++)
        {
            var reference = references[i] ?? throw new ArgumentException("References must not contain null entries.", nameof(references));
            if (reference.Label is null)
                throw new ArgumentException("Reference labels must not be null.", nameof(references));
            if (reference.Embedding.IsEmpty)
                throw new ArgumentException("Reference embeddings must be non-empty.", nameof(references));
            copy.Add(reference);
        }

        this.references = copy;
        this.defaultModelId = string.IsNullOrWhiteSpace(defaultModelId) ? DefaultModelId : defaultModelId;
    }

    /// <summary>Gets or sets the geometric score/distance used for reference scoring.</summary>
    public VectorDistance Distance { get; init; } = VectorDistance.Cosine;

    /// <summary>
    /// Gets or sets the minimum best-minus-second-best score margin required to select an option.
    /// When set and the observed margin is below this value, the client returns a refusal.
    /// </summary>
    public double? MinMargin { get; init; }

    /// <summary>
    /// Gets or sets the k value for the optional cosine membership gate.
    /// When set together with <see cref="MembershipQuantile"/>, the client refuses when the query is outside
    /// the reference-population membership cutoff. Only valid for <see cref="VectorDistance.Cosine"/>.
    /// </summary>
    public int? MembershipGateK { get; init; }

    /// <summary>
    /// Gets or sets the quantile for the optional cosine membership gate.
    /// When set together with <see cref="MembershipGateK"/>, the client refuses when the query is outside
    /// the reference-population membership cutoff. Only valid for <see cref="VectorDistance.Cosine"/>.
    /// </summary>
    public double? MembershipQuantile { get; init; }

    /// <summary>
    /// Gets or sets the MEAI service provider used to resolve an embedder for one non-text request content item.
    /// Text stays on the constructor embedder. Question and option non-text is not scored; it throws.
    /// </summary>
    public IServiceProvider? Services { get; init; }

    /// <summary>
    /// Gets or sets Nivara registrations that override <see cref="Services"/> for a content type or media type.
    /// </summary>
    public VdmEmbeddingOverrides? EmbeddingOverrides { get; init; }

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

        var (distance, minMargin, membershipGateK, membershipQuantile) = ResolveOptions(options);
        ValidateDistance(distance);
        if (minMargin.HasValue && (!double.IsFinite(minMargin.Value) || minMargin.Value < 0d))
            throw new ArgumentOutOfRangeException(nameof(options), minMargin.Value, "MinMargin must be finite and non-negative.");
        ValidateMembershipGate(distance, membershipGateK, membershipQuantile);

        var contentEmbedder = new VdmContentEmbedder(Services, EmbeddingOverrides);
        var stateInput = VdmDecisionMapping.ClassifyState(request);
        if (stateInput.Other is not null && !contentEmbedder.CanEmbed(stateInput.Other))
            throw VdmDecisionMapping.UnsupportedContent(stateInput.Other, "DecisionRequest.Contents", questionId: null, itemKind: null, itemId: null);

        foreach (var question in request.Questions)
        {
            if (VdmDecisionMapping.TryGetUnrepresented(question, [], head: null, out var item, out var site, out var kind, out var id))
                throw VdmDecisionMapping.UnrepresentedContent(item, site, question.Id, kind, id, head: null, headName: nameof(SpaceOpsDecisionClient));
        }

        ReadOnlyMemory<float> embedding = stateInput.Other is null
            ? await EmbedAsync(stateInput.Text ?? string.Empty, cancellationToken).ConfigureAwait(false)
            : RequireReferenceVector(await contentEmbedder.EmbedAsync(stateInput.Other, cancellationToken).ConfigureAwait(false));

        bool membershipRefusal = false;
        if (membershipGateK.HasValue && membershipQuantile.HasValue)
            membershipRefusal = !IsWithinMembershipGate(embedding, membershipGateK.Value, membershipQuantile.Value, cancellationToken);

        var answers = new List<DecisionAnswer>(request.Questions.Count);
        foreach (var question in request.Questions)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (membershipRefusal)
            {
                answers.Add(Refused(question, distance, 0d, 0d, candidateScores: null));
                continue;
            }

            answers.Add(Answer(question, embedding, distance, minMargin));
        }

        return new DecisionResponse(answers)
        {
            ModelId = options?.ModelId ?? defaultModelId,
        };
    }

    (VectorDistance Distance, double? MinMargin, int? MembershipGateK, double? MembershipQuantile) ResolveOptions(DecisionOptions? options)
    {
        var distance = Distance;
        double? minMargin = MinMargin;
        int? membershipGateK = MembershipGateK;
        double? membershipQuantile = MembershipQuantile;

        if (options?.AdditionalProperties is { } props)
        {
            if (TryGetDistance(props, SpaceOpsDecisionOptions.DistanceKey, out var d))
                distance = d;
            if (props.TryGetValue<double>(SpaceOpsDecisionOptions.MinMarginKey, out var mm))
                minMargin = mm;
            if (props.TryGetValue<int>(SpaceOpsDecisionOptions.MembershipGateKKey, out var k))
                membershipGateK = k;
            if (props.TryGetValue<double>(SpaceOpsDecisionOptions.MembershipQuantileKey, out var q))
                membershipQuantile = q;
        }

        if (options is SpaceOpsDecisionOptions spaceOps)
        {
            if (spaceOps.Distance.HasValue)
                distance = spaceOps.Distance.Value;
            if (spaceOps.MinMargin.HasValue)
                minMargin = spaceOps.MinMargin.Value;
            if (spaceOps.MembershipGateK.HasValue)
                membershipGateK = spaceOps.MembershipGateK.Value;
            if (spaceOps.MembershipQuantile.HasValue)
                membershipQuantile = spaceOps.MembershipQuantile.Value;
        }

        return (distance, minMargin, membershipGateK, membershipQuantile);
    }

    static bool TryGetDistance(AdditionalPropertiesDictionary props, string key, out VectorDistance distance)
    {
        if (props.TryGetValue<VectorDistance>(key, out distance))
            return true;

        if (props.TryGetValue<string>(key, out var text) && text is not null
            && Enum.TryParse<VectorDistance>(text, ignoreCase: true, out distance))
        {
            return true;
        }

        distance = default;
        return false;
    }

    static void ValidateMembershipGate(VectorDistance distance, int? membershipGateK, double? membershipQuantile)
    {
        if (membershipGateK.HasValue != membershipQuantile.HasValue)
            throw new ArgumentException("Membership gate requires both MembershipGateK and MembershipQuantile.", nameof(DecisionOptions));

        if (!membershipGateK.HasValue)
            return;

        if (distance != VectorDistance.Cosine)
            throw new ArgumentException("Membership gate is only supported for Cosine distance.", nameof(DecisionOptions));

        if (membershipGateK.Value < 0)
            throw new ArgumentOutOfRangeException(nameof(DecisionOptions), membershipGateK.Value, "MembershipGateK must be non-negative (0 uses the SpaceOps default).");
        if (!double.IsFinite(membershipQuantile!.Value) || membershipQuantile.Value < 0d || membershipQuantile.Value > 1d)
            throw new ArgumentOutOfRangeException(nameof(DecisionOptions), membershipQuantile.Value, "MembershipQuantile must be finite and in [0, 1].");
    }

    bool IsWithinMembershipGate(ReadOnlyMemory<float> query, int k, double quantile, CancellationToken cancellationToken)
    {
        if (references.Count < 2)
            return false;

        var members = new List<ReadOnlyMemory<float>>(references.Count);
        for (int i = 0; i < references.Count; i++)
            members.Add(references[i].Embedding);

        var result = SpaceOps.MembershipByKnnDistance(query.Span, members, k: k, quantile: quantile, cancellationToken: cancellationToken);
        return result.IsMember;
    }

    ReadOnlyMemory<float> RequireReferenceVector(ReadOnlyMemory<float> vector)
    {
        VdmChoicePolicy.ValidateFinite(vector.Span, nameof(vector));
        if (references.Count > 0 && vector.Length != references[0].Embedding.Length)
            throw new InvalidOperationException(
                $"Content embedding length {vector.Length} does not match the reference length {references[0].Embedding.Length}.");

        return vector;
    }

    async Task<ReadOnlyMemory<float>> EmbedAsync(string text, CancellationToken cancellationToken)
    {
        var generated = await embedder.GenerateAsync([text], cancellationToken: cancellationToken).ConfigureAwait(false);
        var embedding = generated.FirstOrDefault();
        if (embedding is null)
            throw new InvalidOperationException("Embedding generator returned no embedding.");

        return embedding.Vector;
    }

    DecisionAnswer Answer(DecisionQuestion question, ReadOnlyMemory<float> query, VectorDistance distance, double? minMargin)
    {
        return question switch
        {
            BinaryDecisionQuestion binary => AnswerBinary(binary, query, distance, minMargin),
            ChoiceDecisionQuestion choice => AnswerChoice(choice, query, distance, minMargin),
            ScoreDecisionQuestion score => AnswerScore(score, query, distance, minMargin),
            _ => throw new NotSupportedException($"Decision question type '{question.GetType().Name}' is not supported by the Nivara SpaceOps decision client."),
        };
    }

    DecisionAnswer AnswerBinary(BinaryDecisionQuestion question, ReadOnlyMemory<float> query, VectorDistance distance, double? minMargin)
    {
        string[] optionIds = ["true", "false"];
        var distribution = ComputeDistribution(optionIds, query, distance);
        if (distribution is null)
            return Refused(question, distance, 0d, 0d, candidateScores: null);

        if (IsMarginRefusal(distribution.Value.BestScore, distribution.Value.SecondBestScore, minMargin))
            return Refused(question, distance, distribution.Value.BestScore, distribution.Value.BestScore - distribution.Value.SecondBestScore, distribution.Value.CandidateScores);

        double trueProbability = distribution.Value.Probabilities.TryGetValue("true", out var p) ? p : 0d;
        var answer = new BinaryDecisionAnswer(question.Id, trueProbability);
        CreateMetadata(distance, distribution.Value, abstained: false).AttachTo(answer);
        return answer;
    }

    DecisionAnswer AnswerChoice(ChoiceDecisionQuestion question, ReadOnlyMemory<float> query, VectorDistance distance, double? minMargin)
    {
        var optionIds = question.Candidates.Select(c => c.Id).ToArray();
        var distribution = ComputeDistribution(optionIds, query, distance);
        if (distribution is null)
            return Refused(question, distance, 0d, 0d, candidateScores: null);

        if (IsMarginRefusal(distribution.Value.BestScore, distribution.Value.SecondBestScore, minMargin))
            return Refused(question, distance, distribution.Value.BestScore, distribution.Value.BestScore - distribution.Value.SecondBestScore, distribution.Value.CandidateScores);

        var probabilities = new List<DecisionProbability>(optionIds.Length);
        string selected = optionIds[0];
        double best = double.NegativeInfinity;
        for (int i = 0; i < optionIds.Length; i++)
        {
            string id = optionIds[i];
            double value = distribution.Value.Probabilities.TryGetValue(id, out var p) ? p : 0d;
            probabilities.Add(new DecisionProbability(id, value));
            if (value > best)
            {
                best = value;
                selected = id;
            }
        }

        var answer = new ChoiceDecisionAnswer(question.Id, selected, probabilities);
        (CreateMetadata(distance, distribution.Value, abstained: false) with { Confidence = best }).AttachTo(answer);
        return answer;
    }

    DecisionAnswer AnswerScore(ScoreDecisionQuestion question, ReadOnlyMemory<float> query, VectorDistance distance, double? minMargin)
    {
        var levelIds = question.Levels.Select(l => l.Id).ToArray();
        var distribution = ComputeDistribution(levelIds, query, distance);
        if (distribution is null)
            return Refused(question, distance, 0d, 0d, candidateScores: null);

        if (IsMarginRefusal(distribution.Value.BestScore, distribution.Value.SecondBestScore, minMargin))
            return Refused(question, distance, distribution.Value.BestScore, distribution.Value.BestScore - distribution.Value.SecondBestScore, distribution.Value.CandidateScores);

        var probabilities = new List<DecisionProbability>(levelIds.Length);
        double best = double.NegativeInfinity;
        for (int i = 0; i < levelIds.Length; i++)
        {
            string id = levelIds[i];
            double value = distribution.Value.Probabilities.TryGetValue(id, out var p) ? p : 0d;
            probabilities.Add(new DecisionProbability(id, value));
            if (value > best)
                best = value;
        }

        var provisional = new ScoreDecisionAnswer(question.Id, score: null, probabilities);
        double? expected = provisional.GetExpectedScore(question);
        var answer = new ScoreDecisionAnswer(question.Id, expected, probabilities);
        (CreateMetadata(distance, distribution.Value, abstained: false) with { Confidence = best < 0 ? 0d : best }).AttachTo(answer);
        return answer;
    }

    Distribution? ComputeDistribution(string[] optionIds, ReadOnlyMemory<float> query, VectorDistance distance)
    {
        if (references.Count == 0 || optionIds.Length < 2)
            return null;

        if (query.IsEmpty)
            throw new ArgumentException("Query embedding must be non-empty.", nameof(query));

        var querySpan = query.Span;
        if (!IsFinite(querySpan))
            throw new ArgumentException("Query embedding must be finite.", nameof(query));

        var optionIndex = new Dictionary<string, int>(optionIds.Length, StringComparer.Ordinal);
        for (int i = 0; i < optionIds.Length; i++)
        {
            if (optionIds[i] is null)
                throw new ArgumentException("Candidate ids must not be null.", nameof(optionIds));
            optionIndex[optionIds[i]] = i;
        }

        var bestScores = new double[optionIds.Length];
        var seen = new bool[optionIds.Length];
        Array.Fill(bestScores, double.NegativeInfinity);

        var queryDouble = ToDouble(querySpan);
        double queryNormSq = TensorPrimitives.Dot(queryDouble, queryDouble);
        double queryNorm = Math.Sqrt(queryNormSq);

        for (int r = 0; r < references.Count; r++)
        {
            var reference = references[r];
            if (!optionIndex.TryGetValue(reference.Label, out int option))
                continue;

            var referenceSpan = reference.Embedding.Span;
            if (referenceSpan.Length != querySpan.Length)
                throw new ArgumentException($"Reference embedding dimension {referenceSpan.Length} does not match query dimension {querySpan.Length}.", nameof(references));
            if (!IsFinite(referenceSpan))
                throw new ArgumentException("Reference embedding must be finite.", nameof(references));

            var referenceDouble = ToDouble(referenceSpan);
            double score = Score(distance, queryDouble, queryNorm, queryNormSq, referenceDouble);
            if (!double.IsFinite(score))
                throw new ArgumentException("Reference score must be finite.", nameof(references));

            if (!seen[option] || score > bestScores[option])
                bestScores[option] = score;
            seen[option] = true;
        }

        for (int i = 0; i < seen.Length; i++)
        {
            if (!seen[i])
                return null;
        }

        var candidateScores = new Dictionary<string, double>(optionIds.Length, StringComparer.Ordinal);
        for (int i = 0; i < optionIds.Length; i++)
            candidateScores[optionIds[i]] = bestScores[i];

        var probabilities = Softmax(optionIds, bestScores);
        GetTopTwo(bestScores, out double bestScore, out double secondBestScore);
        return new Distribution(probabilities, bestScore, secondBestScore, candidateScores);
    }

    static Dictionary<string, double> Softmax(string[] optionIds, double[] scores)
    {
        double max = double.NegativeInfinity;
        for (int i = 0; i < scores.Length; i++)
        {
            if (scores[i] > max)
                max = scores[i];
        }

        var result = new Dictionary<string, double>(optionIds.Length, StringComparer.Ordinal);
        if (double.IsNegativeInfinity(max))
        {
            double uniform = 1d / optionIds.Length;
            for (int i = 0; i < optionIds.Length; i++)
                result[optionIds[i]] = uniform;
            return result;
        }

        double sum = 0d;
        var exps = new double[scores.Length];
        for (int i = 0; i < scores.Length; i++)
        {
            double exp = Math.Exp(scores[i] - max);
            exps[i] = exp;
            sum += exp;
        }

        if (sum <= 0d || !double.IsFinite(sum))
        {
            double uniform = 1d / optionIds.Length;
            for (int i = 0; i < optionIds.Length; i++)
                result[optionIds[i]] = uniform;
            return result;
        }

        for (int i = 0; i < optionIds.Length; i++)
            result[optionIds[i]] = exps[i] / sum;

        return result;
    }

    static void GetTopTwo(double[] scores, out double best, out double secondBest)
    {
        best = double.NegativeInfinity;
        secondBest = double.NegativeInfinity;
        for (int i = 0; i < scores.Length; i++)
        {
            double score = scores[i];
            if (score > best)
            {
                secondBest = best;
                best = score;
            }
            else if (score > secondBest)
            {
                secondBest = score;
            }
        }
    }

    static bool IsMarginRefusal(double bestScore, double secondBestScore, double? minMargin)
    {
        if (!minMargin.HasValue)
            return false;

        double margin = bestScore - secondBestScore;
        return !double.IsFinite(margin) || margin < minMargin.Value;
    }

    static SpaceOpsDecisionMetadata CreateMetadata(VectorDistance distance, Distribution distribution, bool abstained)
    {
        double confidence = 0d;
        foreach (var value in distribution.Probabilities.Values)
        {
            if (value > confidence)
                confidence = value;
        }

        return new SpaceOpsDecisionMetadata(
            Source: Source,
            Distance: distance,
            BestScore: distribution.BestScore,
            Margin: distribution.BestScore - distribution.SecondBestScore,
            Confidence: confidence,
            Abstained: abstained,
            Calibrated: false,
            Semantics: Semantics,
            CandidateScores: distribution.CandidateScores);
    }

    static DecisionAnswer Refused(DecisionQuestion question, VectorDistance distance, double bestScore, double margin, IReadOnlyDictionary<string, double>? candidateScores)
    {
        var answer = new UnansweredDecisionAnswer(question.Id, question.Kind)
        {
            Reason = DecisionUnansweredReason.Refusal,
        };

        new SpaceOpsDecisionMetadata(
            Source: Source,
            Distance: distance,
            BestScore: bestScore,
            Margin: margin,
            Confidence: 0d,
            Abstained: true,
            Calibrated: false,
            Semantics: Semantics,
            CandidateScores: candidateScores).AttachTo(answer);

        return answer;
    }

    static double Score(
        VectorDistance distance,
        double[] query,
        double queryNorm,
        double queryNormSq,
        double[] reference)
    {
        switch (distance)
        {
            case VectorDistance.Cosine:
                {
                    double referenceNorm = Math.Sqrt(TensorPrimitives.Dot(reference, reference));
                    double normProduct = queryNorm * referenceNorm;
                    return normProduct <= 1e-24
                        ? 0d
                        : TensorPrimitives.Dot(query, reference) / normProduct;
                }
            case VectorDistance.DotProduct:
                return TensorPrimitives.Dot(query, reference);
            case VectorDistance.SquaredEuclidean:
                {
                    double referenceNormSq = TensorPrimitives.Dot(reference, reference);
                    double dot = TensorPrimitives.Dot(query, reference);
                    return -Math.Max(0d, queryNormSq + referenceNormSq - 2d * dot);
                }
            default:
                throw new ArgumentOutOfRangeException(nameof(distance), distance, "Unknown vector distance.");
        }
    }

    static double[] ToDouble(ReadOnlySpan<float> values)
    {
        var result = new double[values.Length];
        for (int i = 0; i < values.Length; i++)
            result[i] = values[i];
        return result;
    }

    static bool IsFinite(ReadOnlySpan<float> values)
    {
        for (int i = 0; i < values.Length; i++)
        {
            if (!float.IsFinite(values[i]))
                return false;
        }

        return true;
    }

    static void ValidateDistance(VectorDistance distance)
    {
        if (!Enum.IsDefined(distance))
            throw new ArgumentOutOfRangeException(nameof(distance), distance, "Unknown vector distance.");
    }

    /// <inheritdoc />
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);

        return
            serviceKey is not null ? null :
            serviceType == typeof(DecisionClientMetadata) ? Metadata :
            serviceType == typeof(SpaceOpsDecisionClient) ? this :
            serviceType.IsInstanceOfType(this) ? this :
            null;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        // Embedder and reference embeddings are owned by the caller.
    }

    /// <summary>
    /// Builds labeled reference embeddings from a NivaraFrame embedding column and label column.
    /// </summary>
    /// <param name="frame">Source frame containing embedding and label columns.</param>
    /// <param name="labelColumnName">Name of the string label column.</param>
    /// <param name="embeddingColumnName">Name of the <c>float[]</c> embedding column.</param>
    /// <param name="nullEmbeddingReplacement">Optional replacement factory for null embedding rows. Receives (rowIndex, dimension).</param>
    /// <returns>A list of labeled references suitable for <see cref="SpaceOpsDecisionClient"/>.</returns>
    public static IReadOnlyList<SpaceOpsLabeledReference> CreateReferences(
        NivaraFrame frame,
        string labelColumnName,
        string embeddingColumnName,
        Func<int, int, float[]>? nullEmbeddingReplacement = null)
    {
        ArgumentNullException.ThrowIfNull(frame);
        if (string.IsNullOrWhiteSpace(labelColumnName))
            throw new ArgumentException("Label column name is required.", nameof(labelColumnName));
        if (string.IsNullOrWhiteSpace(embeddingColumnName))
            throw new ArgumentException("Embedding column name is required.", nameof(embeddingColumnName));

        var labels = frame.GetColumn<string>(labelColumnName);
        var embeddings = frame.GetColumn<float[]>(embeddingColumnName);
        if (labels.Length != embeddings.Length)
            throw new ArgumentException("Label and embedding columns must have the same length.", nameof(frame));

        int dimension = -1;
        for (int i = 0; i < embeddings.Length; i++)
        {
            if (embeddings.IsNull(i))
                continue;
            var value = embeddings[i];
            if (value is null || value.Length == 0)
                throw new ArgumentException($"Embedding at row {i} must be non-empty.", nameof(frame));
            dimension = value.Length;
            break;
        }

        if (dimension < 0)
        {
            if (nullEmbeddingReplacement is null)
                throw new ArgumentException("Embedding column contains only null values; provide nullEmbeddingReplacement to define a dimension.", nameof(frame));
            dimension = 0;
        }

        var result = new List<SpaceOpsLabeledReference>(labels.Length);
        for (int i = 0; i < labels.Length; i++)
        {
            if (labels.IsNull(i))
                throw new ArgumentException($"Label at row {i} must not be null.", nameof(frame));
            string label = labels[i] ?? throw new ArgumentException($"Label at row {i} must not be null.", nameof(frame));

            ReadOnlyMemory<float> embedding;
            if (embeddings.IsNull(i))
            {
                if (nullEmbeddingReplacement is null)
                    throw new ArgumentException($"Embedding at row {i} is null. Provide nullEmbeddingReplacement to handle null embeddings.", nameof(frame));

                var replacement = nullEmbeddingReplacement(i, dimension);
                if (replacement is null)
                    throw new ArgumentException("Null embedding replacement must not return null.", nameof(nullEmbeddingReplacement));
                if (dimension == 0)
                    dimension = replacement.Length;
                embedding = replacement;
            }
            else
            {
                var value = embeddings[i] ?? throw new ArgumentException($"Embedding at row {i} must not be null.", nameof(frame));
                if (dimension == 0)
                    dimension = value.Length;
                if (value.Length != dimension)
                    throw new ArgumentException($"Embedding dimension {value.Length} at row {i} does not match expected dimension {dimension}.", nameof(frame));
                embedding = value;
            }

            if (embedding.Length == 0)
                throw new ArgumentException("Embedding dimension must be positive.", nameof(frame));

            result.Add(new SpaceOpsLabeledReference(label, embedding));
        }

        return result;
    }

    readonly record struct Distribution(
        IReadOnlyDictionary<string, double> Probabilities,
        double BestScore,
        double SecondBestScore,
        IReadOnlyDictionary<string, double> CandidateScores);
}
