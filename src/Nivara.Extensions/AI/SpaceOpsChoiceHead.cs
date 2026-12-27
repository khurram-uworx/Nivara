using System.Numerics.Tensors;

namespace Nivara.AI;

/// <summary>
/// A VDM choice head that scores requested options using SpaceOps geometric nearest-reference semantics.
/// It is intended for composition with <see cref="VdmDecisionClient"/> when callers want SpaceOps scoring
/// behind the VDM head seam. Probabilities are geometric normalizations, not posteriors.
/// </summary>
public sealed class SpaceOpsChoiceHead : IVdmIdentifiedChoiceHead
{
    readonly IReadOnlyList<SpaceOpsLabeledReference> references;

    /// <summary>Initializes a new SpaceOps-backed choice head.</summary>
    /// <param name="references">Labeled reference embeddings keyed by candidate/label id.</param>
    public SpaceOpsChoiceHead(IReadOnlyList<SpaceOpsLabeledReference> references)
    {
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
    }

    /// <summary>Gets the stable head id reported on decision metadata.</summary>
    public string HeadId => "spaceops";

    /// <summary>Gets or sets the geometric score/distance used for reference scoring.</summary>
    public VectorDistance Distance { get; init; } = VectorDistance.Cosine;

    /// <summary>
    /// Gets or sets the minimum best-minus-second-best score margin required to select an option.
    /// When set and the observed margin is below this value, the head returns an abstained decision.
    /// </summary>
    public double? MinMargin { get; init; }

    /// <inheritdoc />
    public ValueTask<VdmChoiceDecision?> DecideAsync(VdmChoiceContext context, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        cancellationToken.ThrowIfCancellationRequested();

        var optionIds = context.Options.Select(o => o.Id).ToArray();
        if (optionIds.Length < 2)
        {
            context.ReportNotApplicable(VdmDecisionMetadata.FallbackReasonInsufficientOptions);
            return ValueTask.FromResult<VdmChoiceDecision?>(null);
        }

        if (references.Count == 0)
        {
            context.ReportNotApplicable(VdmDecisionMetadata.FallbackReasonMissingReference);
            return ValueTask.FromResult<VdmChoiceDecision?>(null);
        }

        var query = context.StateEmbedding;
        if (query.IsEmpty)
            throw new ArgumentException("Query embedding must be non-empty.", nameof(context));

        var querySpan = query.Span;
        if (!IsFinite(querySpan))
            throw new ArgumentException("Query embedding must be finite.", nameof(context));

        var optionIndex = new Dictionary<string, int>(optionIds.Length, StringComparer.Ordinal);
        for (int i = 0; i < optionIds.Length; i++)
        {
            if (optionIds[i] is null)
                throw new ArgumentException("Candidate ids must not be null.", nameof(context));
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
                throw new ArgumentException($"Reference embedding dimension {referenceSpan.Length} does not match query dimension {querySpan.Length}.", nameof(context));
            if (!IsFinite(referenceSpan))
                throw new ArgumentException("Reference embedding must be finite.", nameof(context));

            var referenceDouble = ToDouble(referenceSpan);
            double score = Score(Distance, queryDouble, queryNorm, queryNormSq, referenceDouble);
            if (!double.IsFinite(score))
                throw new ArgumentException("Reference score must be finite.", nameof(context));

            if (!seen[option] || score > bestScores[option])
                bestScores[option] = score;
            seen[option] = true;
        }

        for (int i = 0; i < seen.Length; i++)
        {
            if (!seen[i])
            {
                context.ReportNotApplicable(VdmDecisionMetadata.FallbackReasonMissingReference);
                return ValueTask.FromResult<VdmChoiceDecision?>(null);
            }
        }

        var probabilities = Softmax(optionIds, bestScores);
        GetTopTwo(bestScores, out double bestScore, out double secondBestScore);
        double margin = bestScore - secondBestScore;

        string selected = optionIds[0];
        double confidence = double.NegativeInfinity;
        for (int i = 0; i < optionIds.Length; i++)
        {
            double p = probabilities[optionIds[i]];
            if (p > confidence)
            {
                confidence = p;
                selected = optionIds[i];
            }
        }

        bool abstained = MinMargin.HasValue && (!double.IsFinite(margin) || margin < MinMargin.Value);
        return ValueTask.FromResult<VdmChoiceDecision?>(new VdmChoiceDecision(
            Choice: selected,
            Confidence: confidence < 0 ? 0d : confidence,
            Probabilities: probabilities,
            NoneProbability: 0d,
            Abstained: abstained,
            Calibrated: false));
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

    static double Score(VectorDistance distance, double[] query, double queryNorm, double queryNormSq, double[] reference)
    {
        switch (distance)
        {
            case VectorDistance.Cosine:
                {
                    double referenceNorm = Math.Sqrt(TensorPrimitives.Dot(reference, reference));
                    double normProduct = queryNorm * referenceNorm;
                    return normProduct <= 1e-24 ? 0d : TensorPrimitives.Dot(query, reference) / normProduct;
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
}
