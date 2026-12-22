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

        var (distance, minMargin) = ResolveOptions(options);
        ValidateDistance(distance);
        if (minMargin.HasValue && (!double.IsFinite(minMargin.Value) || minMargin.Value < 0d))
            throw new ArgumentOutOfRangeException(nameof(options), minMargin.Value, "MinMargin must be finite and non-negative.");

        string stateText = VdmDecisionMapping.StateToText(request);
        ReadOnlyMemory<float> embedding = await EmbedAsync(stateText, cancellationToken).ConfigureAwait(false);

        var answers = new List<DecisionAnswer>(request.Questions.Count);
        foreach (var question in request.Questions)
        {
            cancellationToken.ThrowIfCancellationRequested();
            answers.Add(Answer(question, embedding, distance, minMargin));
        }

        return new DecisionResponse(answers)
        {
            ModelId = options?.ModelId ?? defaultModelId,
        };
    }

    (VectorDistance Distance, double? MinMargin) ResolveOptions(DecisionOptions? options)
    {
        var distance = Distance;
        double? minMargin = MinMargin;

        if (options is SpaceOpsDecisionOptions spaceOps)
        {
            if (spaceOps.Distance.HasValue)
                distance = spaceOps.Distance.Value;
            if (spaceOps.MinMargin.HasValue)
                minMargin = spaceOps.MinMargin.Value;
        }

        return (distance, minMargin);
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
            return Refused(question, distance, 0d, 0d);

        if (IsMarginRefusal(distribution.Value.BestScore, distribution.Value.SecondBestScore, minMargin))
            return Refused(question, distance, distribution.Value.BestScore, distribution.Value.BestScore - distribution.Value.SecondBestScore);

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
            return Refused(question, distance, 0d, 0d);

        if (IsMarginRefusal(distribution.Value.BestScore, distribution.Value.SecondBestScore, minMargin))
            return Refused(question, distance, distribution.Value.BestScore, distribution.Value.BestScore - distribution.Value.SecondBestScore);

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
            return Refused(question, distance, 0d, 0d);

        if (IsMarginRefusal(distribution.Value.BestScore, distribution.Value.SecondBestScore, minMargin))
            return Refused(question, distance, distribution.Value.BestScore, distribution.Value.BestScore - distribution.Value.SecondBestScore);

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

        var probabilities = Softmax(optionIds, bestScores);
        GetTopTwo(bestScores, out double bestScore, out double secondBestScore);
        return new Distribution(probabilities, bestScore, secondBestScore);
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
            Semantics: Semantics);
    }

    static DecisionAnswer Refused(DecisionQuestion question, VectorDistance distance, double bestScore, double margin)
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
            Semantics: Semantics).AttachTo(answer);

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

    readonly record struct Distribution(IReadOnlyDictionary<string, double> Probabilities, double BestScore, double SecondBestScore);
}
