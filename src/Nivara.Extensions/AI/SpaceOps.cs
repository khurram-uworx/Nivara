using System.Numerics.Tensors;

namespace Nivara.AI;

/// <summary>
/// Pure vector-space decision operations: no head, no training, and no posterior
/// semantics. These are in-memory, dependency-light primitives over vectors and
/// matrices that higher-level stores or agents can compose. Missing data is
/// represented by absence, not NaN/Infinity; all vector inputs must be finite.
/// </summary>
public static partial class SpaceOps
{
    const int PairwiseMatrixThreshold = 4096;
    const string NoneOption = "none";

    /// <summary>
    /// Scores each reference against <paramref name="query"/>, takes the maximum
    /// score per label, and returns the best label with the margin over the
    /// second-best per-label maximum. Ties are resolved by stable ascending label
    /// order, so the last of tied maxima wins. Geometric score; not a posterior.
    /// </summary>
    /// <param name="query">The query vector.</param>
    /// <param name="referenceLabelIndices">Label index for each reference vector.</param>
    /// <param name="references">Reference vectors; one per label-index entry.</param>
    /// <param name="labels">Distinct label names indexed by <paramref name="referenceLabelIndices"/>.</param>
    /// <param name="distance">Geometric score. Squared Euclidean is negated so larger is closer.</param>
    /// <returns>The winning label, its index, and the best/second-best margin.</returns>
    /// <exception cref="ArgumentException">Vectors are empty, non-finite, or dimension-mismatched.</exception>
    /// <exception cref="InvalidOperationException">Fewer than two labels have a reference score.</exception>
    public static NearestReferenceResult NearestReference(
        ReadOnlySpan<float> query,
        ReadOnlySpan<int> referenceLabelIndices,
        IReadOnlyList<ReadOnlyMemory<float>> references,
        IReadOnlyList<string> labels,
        VectorDistance distance = VectorDistance.Cosine)
    {
        ArgumentNullException.ThrowIfNull(references);
        ArgumentNullException.ThrowIfNull(labels);
        if (labels.Count < 2)
            throw new ArgumentException("At least two labels are required.", nameof(labels));
        if (referenceLabelIndices.Length != references.Count)
            throw new ArgumentException("Reference label indices must have one entry per reference.", nameof(referenceLabelIndices));
        if (query.Length == 0)
            throw new ArgumentException("Query vector must be non-empty.", nameof(query));
        if (!IsFinite(query))
            throw new ArgumentException("Query vector must be finite.", nameof(query));
        if (!Enum.IsDefined(distance))
            throw new ArgumentOutOfRangeException(nameof(distance), distance, "Unknown vector distance.");

        for (int i = 0; i < labels.Count; i++)
        {
            if (labels[i] is null)
                throw new ArgumentException("Labels must not contain null.", nameof(labels));
        }

        var queryDouble = ToDouble(query);
        double queryNormSq = TensorPrimitives.Dot(queryDouble, queryDouble);
        double queryNorm = Math.Sqrt(queryNormSq);

        var labelMax = new double[labels.Count];
        var scored = new bool[labels.Count];
        Array.Fill(labelMax, double.NegativeInfinity);
        int scoredCount = 0;

        for (int r = 0; r < references.Count; r++)
        {
            int labelIndex = referenceLabelIndices[r];
            if (labelIndex < 0 || labelIndex >= labels.Count)
                throw new ArgumentOutOfRangeException(nameof(referenceLabelIndices), labelIndex, "Reference label index is out of range.");

            var reference = references[r].Span;
            if (reference.Length == 0)
                throw new ArgumentException($"Reference vector at index {r} must be non-empty.", nameof(references));
            if (reference.Length != query.Length)
                throw new ArgumentException($"Reference vector dimension {reference.Length} at index {r} does not match query dimension {query.Length}.", nameof(references));
            if (!IsFinite(reference))
                throw new ArgumentException($"Reference vector at index {r} must be finite.", nameof(references));

            var referenceDouble = ToDouble(reference);
            double score = Score(distance, queryDouble, queryNorm, queryNormSq, referenceDouble);
            if (!double.IsFinite(score))
                throw new ArgumentException($"Reference score at index {r} must be finite.", nameof(references));

            if (!scored[labelIndex])
            {
                scored[labelIndex] = true;
                scoredCount++;
            }

            if (score > labelMax[labelIndex])
                labelMax[labelIndex] = score;
        }

        if (scoredCount < 2)
            throw new InvalidOperationException("At least two labels must have a reference score to compute a nearest-reference margin.");

        int bestIndex = -1;
        double bestScore = double.NegativeInfinity;
        double secondBest = double.NegativeInfinity;
        for (int i = 0; i < labels.Count; i++)
        {
            if (!scored[i])
                continue;

            double score = labelMax[i];
            if (bestIndex < 0 || score >= bestScore)
            {
                secondBest = bestScore;
                bestScore = score;
                bestIndex = i;
            }
            else if (score > secondBest)
            {
                secondBest = score;
            }
        }

        return new NearestReferenceResult(
            labels[bestIndex],
            bestIndex,
            bestScore - secondBest,
            bestScore,
            secondBest);
    }

    /// <summary>
    /// Computes each row's squared Euclidean distance to the centroid of the
    /// other rows (leave-one-out). Geometric; not a posterior.
    /// </summary>
    /// <param name="vectors">At least two finite, non-empty vectors of equal dimension.</param>
    /// <returns>One squared distance per input row.</returns>
    public static IReadOnlyList<double> LeaveOneOutCentroidDistances(
        IReadOnlyList<ReadOnlyMemory<float>> vectors)
    {
        ArgumentNullException.ThrowIfNull(vectors);
        if (vectors.Count < 2)
            throw new ArgumentException("Leave-one-out distances need at least two rows.", nameof(vectors));

        int dimensions = vectors[0].Length;
        if (dimensions < 1)
            throw new ArgumentException("Vectors must be non-empty.", nameof(vectors));

        var total = new double[dimensions];
        for (int i = 0; i < vectors.Count; i++)
        {
            var span = vectors[i].Span;
            if (span.Length != dimensions)
                throw new ArgumentException($"Vector dimension {span.Length} at index {i} does not match expected dimension {dimensions}.", nameof(vectors));
            if (!IsFinite(span))
                throw new ArgumentException($"Vector at index {i} must be finite.", nameof(vectors));

            for (int d = 0; d < dimensions; d++)
                total[d] += span[d];
        }

        var result = new double[vectors.Count];
        double denominator = vectors.Count - 1;
        for (int i = 0; i < vectors.Count; i++)
        {
            var span = vectors[i].Span;
            double sum = 0d;
            for (int d = 0; d < dimensions; d++)
            {
                double centroid = (total[d] - span[d]) / denominator;
                double diff = span[d] - centroid;
                sum += diff * diff;
            }

            result[i] = sum;
        }

        return result;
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
                double referenceNorm = Math.Sqrt(TensorPrimitives.Dot(reference, reference));
                double normProduct = queryNorm * referenceNorm;
                return normProduct <= 1e-24
                    ? 0d
                    : TensorPrimitives.Dot(query, reference) / normProduct;
            case VectorDistance.DotProduct:
                return TensorPrimitives.Dot(query, reference);
            case VectorDistance.SquaredEuclidean:
                double referenceNormSq = TensorPrimitives.Dot(reference, reference);
                double dot = TensorPrimitives.Dot(query, reference);
                return -Math.Max(0d, queryNormSq + referenceNormSq - 2d * dot);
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

    static bool IsFinite(ReadOnlySpan<double> values)
    {
        for (int i = 0; i < values.Length; i++)
        {
            if (!double.IsFinite(values[i]))
                return false;
        }

        return true;
    }
}
