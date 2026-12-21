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
        ValidateNearestReferenceInputs(query, referenceLabelIndices, references.Count, labels, distance);

        int dimensions = query.Length;
        var referenceData = CopyRowMajor(references, dimensions, nameof(references), "Reference vector", "query");
        return NearestReferenceCore(query, referenceLabelIndices, referenceData, references.Count, dimensions, labels, distance);
    }

    /// <summary>
    /// Scores each row of a flat row-major reference matrix against <paramref name="query"/>,
    /// takes the maximum score per label, and returns the best label with the margin over the
    /// second-best per-label maximum. Ties are resolved by stable ascending label order.
    /// Geometric score; not a posterior.
    /// </summary>
    /// <param name="query">The query vector.</param>
    /// <param name="referenceLabelIndices">Label index for each reference row.</param>
    /// <param name="rowMajorReferences">Flat row-major reference vectors, <paramref name="referenceCount"/> rows of <paramref name="dimension"/> values.</param>
    /// <param name="referenceCount">Number of reference rows.</param>
    /// <param name="dimension">Vector dimension; must match <paramref name="query"/>.</param>
    /// <param name="labels">Distinct label names indexed by <paramref name="referenceLabelIndices"/>.</param>
    /// <param name="distance">Geometric score. Squared Euclidean is negated so larger is closer.</param>
    /// <returns>The winning label, its index, and the best/second-best margin.</returns>
    /// <exception cref="ArgumentException">Vectors are empty, non-finite, or dimension-mismatched.</exception>
    /// <exception cref="InvalidOperationException">Fewer than two labels have a reference score.</exception>
    public static NearestReferenceResult NearestReference(
        ReadOnlySpan<float> query,
        ReadOnlySpan<int> referenceLabelIndices,
        ReadOnlySpan<float> rowMajorReferences,
        int referenceCount,
        int dimension,
        IReadOnlyList<string> labels,
        VectorDistance distance = VectorDistance.Cosine)
    {
        ArgumentNullException.ThrowIfNull(labels);
        ValidateNearestReferenceInputs(query, referenceLabelIndices, referenceCount, labels, distance);
        ValidateRowMajorShape(rowMajorReferences, referenceCount, dimension, nameof(rowMajorReferences));
        if (query.Length != dimension)
            throw new ArgumentException($"Query dimension {query.Length} does not match reference dimension {dimension}.", nameof(query));

        var referenceData = CopyRowMajor(rowMajorReferences, referenceCount, dimension, nameof(rowMajorReferences));
        return NearestReferenceCore(query, referenceLabelIndices, referenceData, referenceCount, dimension, labels, distance);
    }

    /// <summary>
    /// Computes each row's squared Euclidean distance to the centroid of the
    /// other rows (leave-one-out). Geometric; not a posterior.
    /// </summary>
    /// <param name="vectors">At least two finite, non-empty vectors of equal dimension.</param>
    /// <param name="cancellationToken">Cancels the computation.</param>
    /// <returns>The per-row leave-one-out centroid distances and non-posterior semantics.</returns>
    public static LeaveOneOutCentroidDistancesResult LeaveOneOutCentroidDistances(
        IReadOnlyList<ReadOnlyMemory<float>> vectors,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(vectors);
        if (vectors.Count < 2)
            throw new ArgumentException("Leave-one-out distances need at least two rows.", nameof(vectors));

        int dimensions = vectors[0].Length;
        if (dimensions < 1)
            throw new ArgumentException("Vectors must be non-empty.", nameof(vectors));

        var data = CopyRowMajor(vectors, dimensions, nameof(vectors), "Vector", "expected");
        return LeaveOneOutCentroidDistancesCore(data, vectors.Count, dimensions, cancellationToken);
    }

    /// <summary>
    /// Computes each row's squared Euclidean distance to the centroid of the other rows
    /// (leave-one-out) over a flat row-major matrix. Geometric; not a posterior.
    /// </summary>
    /// <param name="rowMajorVectors">Flat row-major vectors, <paramref name="rowCount"/> rows of <paramref name="dimension"/> values.</param>
    /// <param name="rowCount">Number of rows; must be at least two.</param>
    /// <param name="dimension">Vector dimension; must be positive.</param>
    /// <param name="cancellationToken">Cancels the computation.</param>
    /// <returns>The per-row leave-one-out centroid distances and non-posterior semantics.</returns>
    public static LeaveOneOutCentroidDistancesResult LeaveOneOutCentroidDistances(
        ReadOnlySpan<float> rowMajorVectors,
        int rowCount,
        int dimension,
        CancellationToken cancellationToken = default)
    {
        if (rowCount < 2)
            throw new ArgumentException("Leave-one-out distances need at least two rows.", nameof(rowCount));
        if (dimension < 1)
            throw new ArgumentException("Vectors must be non-empty.", nameof(dimension));

        ValidateRowMajorShape(rowMajorVectors, rowCount, dimension, nameof(rowMajorVectors));
        var data = CopyRowMajor(rowMajorVectors, rowCount, dimension, nameof(rowMajorVectors));
        return LeaveOneOutCentroidDistancesCore(data, rowCount, dimension, cancellationToken);
    }

    static NearestReferenceResult NearestReferenceCore(
        ReadOnlySpan<float> query,
        ReadOnlySpan<int> referenceLabelIndices,
        ReadOnlySpan<double> references,
        int referenceCount,
        int dimension,
        IReadOnlyList<string> labels,
        VectorDistance distance)
    {
        var queryDouble = ToDouble(query);
        double queryNormSq = TensorPrimitives.Dot(queryDouble, queryDouble);
        double queryNorm = Math.Sqrt(queryNormSq);

        var labelMax = new double[labels.Count];
        var scored = new bool[labels.Count];
        Array.Fill(labelMax, double.NegativeInfinity);
        int scoredCount = 0;

        for (int r = 0; r < referenceCount; r++)
        {
            int labelIndex = referenceLabelIndices[r];
            if (labelIndex < 0 || labelIndex >= labels.Count)
                throw new ArgumentOutOfRangeException(nameof(referenceLabelIndices), labelIndex, "Reference label index is out of range.");

            var reference = references.Slice(r * dimension, dimension);
            double score = Score(distance, queryDouble, queryNorm, queryNormSq, reference);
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

    static LeaveOneOutCentroidDistancesResult LeaveOneOutCentroidDistancesCore(
        ReadOnlySpan<double> rowMajor,
        int rowCount,
        int dimension,
        CancellationToken cancellationToken)
    {
        var total = new double[dimension];
        for (int i = 0; i < rowCount; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int offset = i * dimension;
            for (int d = 0; d < dimension; d++)
                total[d] += rowMajor[offset + d];
        }

        var result = new double[rowCount];
        double denominator = rowCount - 1;
        for (int i = 0; i < rowCount; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int offset = i * dimension;
            double sum = 0d;
            for (int d = 0; d < dimension; d++)
            {
                double value = rowMajor[offset + d];
                double centroid = (total[d] - value) / denominator;
                double diff = value - centroid;
                sum += diff * diff;
            }

            result[i] = sum;
        }

        return new LeaveOneOutCentroidDistancesResult(result);
    }

    static void ValidateNearestReferenceInputs(
        ReadOnlySpan<float> query,
        ReadOnlySpan<int> referenceLabelIndices,
        int referenceCount,
        IReadOnlyList<string> labels,
        VectorDistance distance)
    {
        if (labels.Count < 2)
            throw new ArgumentException("At least two labels are required.", nameof(labels));
        if (referenceLabelIndices.Length != referenceCount)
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
    }

    static void ValidateRowMajorShape(ReadOnlySpan<float> values, int rowCount, int dimension, string paramName)
    {
        if (rowCount < 1)
            throw new ArgumentOutOfRangeException(nameof(rowCount), rowCount, "Row count must be positive.");
        if (dimension < 1)
            throw new ArgumentOutOfRangeException(nameof(dimension), dimension, "Dimension must be positive.");

        long expected = (long)rowCount * dimension;
        if (values.Length != expected)
            throw new ArgumentException(
                $"Row-major vector length ({values.Length}) must equal rowCount * dimension ({expected}).",
                paramName);
    }

    static double[] CopyRowMajor(ReadOnlySpan<float> values, int rowCount, int dimension, string paramName)
    {
        var result = new double[values.Length];
        CopyRowMajor(values, rowCount, dimension, result, paramName);
        return result;
    }

    static void CopyRowMajor(
        ReadOnlySpan<float> values,
        int rowCount,
        int dimension,
        Span<double> destination,
        string paramName)
    {
        for (int i = 0; i < rowCount; i++)
        {
            var row = values.Slice(i * dimension, dimension);
            if (!IsFinite(row))
                throw new ArgumentException($"Vector at index {i} must be finite.", paramName);

            int offset = i * dimension;
            for (int d = 0; d < dimension; d++)
                destination[offset + d] = row[d];
        }
    }

    static double[] CopyRowMajor(
        IReadOnlyList<ReadOnlyMemory<float>> vectors,
        int dimension,
        string paramName,
        string kind,
        string target)
    {
        long total = (long)vectors.Count * dimension;
        if (total > Array.MaxLength)
            throw new ArgumentException($"Vector matrix has {total} cells, exceeding the array limit.", paramName);

        var result = new double[(int)total];
        for (int i = 0; i < vectors.Count; i++)
        {
            var span = vectors[i].Span;
            if (span.Length != dimension)
                throw new ArgumentException(
                    $"{kind} dimension {span.Length} at index {i} does not match {target} dimension {dimension}.",
                    paramName);
            if (!IsFinite(span))
                throw new ArgumentException($"{kind} at index {i} must be finite.", paramName);

            int offset = i * dimension;
            for (int d = 0; d < dimension; d++)
                result[offset + d] = span[d];
        }

        return result;
    }

    static void CopyRowMajor(
        IReadOnlyList<ReadOnlyMemory<float>> vectors,
        Span<double> destination,
        int rowOffset,
        int dimension,
        string paramName,
        string kind,
        string target)
    {
        for (int i = 0; i < vectors.Count; i++)
        {
            var span = vectors[i].Span;
            if (span.Length != dimension)
                throw new ArgumentException(
                    $"{kind} dimension {span.Length} at index {i} does not match {target} dimension {dimension}.",
                    paramName);
            if (!IsFinite(span))
                throw new ArgumentException($"{kind} at index {i} must be finite.", paramName);

            int offset = (rowOffset + i) * dimension;
            for (int d = 0; d < dimension; d++)
                destination[offset + d] = span[d];
        }
    }

    static double Score(
        VectorDistance distance,
        double[] query,
        double queryNorm,
        double queryNormSq,
        ReadOnlySpan<double> reference)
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

    static bool TryFillGramMatrix(ReadOnlySpan<double> rows, int n, int dimension, Span<double> gram)
    {
        if (GemmProviders.Current is not { } provider)
            return false;

        provider.MatMul(rows, rows, gram, n, dimension, n, bTransposed: true);
        return true;
    }
}
