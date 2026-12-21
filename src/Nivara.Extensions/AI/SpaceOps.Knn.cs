using System.Buffers;
using System.Numerics.Tensors;

namespace Nivara.AI;

public static partial class SpaceOps
{
    /// <summary>
    /// Computes each row's squared Euclidean distance to its k-th nearest other
    /// row; larger means more isolated. Geometric; not a posterior.
    /// </summary>
    /// <remarks>
    /// This operation is O(n^2) in the row count. A pairwise distance matrix is
    /// used for up to 4096 rows; larger inputs are computed on the fly. Callers
    /// should keep interactive reference sets to a few hundred rows.
    /// </remarks>
    /// <param name="vectors">At least two finite, non-empty vectors of equal dimension.</param>
    /// <param name="k">Neighbour rank; must satisfy 1 &lt;= k &lt; row count.</param>
    /// <param name="cancellationToken">Cancels the quadratic computation.</param>
    /// <returns>The per-row outlier scores and non-posterior semantics.</returns>
    public static KnnOutlierScoresResult KnnOutlierScores(
        IReadOnlyList<ReadOnlyMemory<float>> vectors,
        int k = 5,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(vectors);
        if (vectors.Count < 2)
            throw new ArgumentException("k-NN outlier scores need at least two rows.", nameof(vectors));
        if (k < 1 || k >= vectors.Count)
            throw new ArgumentOutOfRangeException(nameof(k), k, "k must satisfy 1 <= k < row count.");

        int dimensions = vectors[0].Length;
        if (dimensions < 1)
            throw new ArgumentException("Vectors must be non-empty.", nameof(vectors));

        var rows = CopyRowMajor(vectors, dimensions, nameof(vectors), "Vector", "expected");
        return KnnOutlierScoresCore(rows, vectors.Count, dimensions, k, cancellationToken);
    }

    /// <summary>
    /// Computes each row's squared Euclidean distance to its k-th nearest other row over a
    /// flat row-major matrix; larger means more isolated. Geometric; not a posterior.
    /// </summary>
    /// <remarks>
    /// This operation is O(n^2) in the row count. A pairwise distance matrix is
    /// used for up to 4096 rows; larger inputs are computed on the fly. Callers
    /// should keep interactive reference sets to a few hundred rows.
    /// </remarks>
    /// <param name="rowMajorVectors">Flat row-major vectors, <paramref name="rowCount"/> rows of <paramref name="dimension"/> values.</param>
    /// <param name="rowCount">Number of rows; must be at least two.</param>
    /// <param name="dimension">Vector dimension; must be positive.</param>
    /// <param name="k">Neighbour rank; must satisfy 1 &lt;= k &lt; row count.</param>
    /// <param name="cancellationToken">Cancels the quadratic computation.</param>
    /// <returns>The per-row outlier scores and non-posterior semantics.</returns>
    public static KnnOutlierScoresResult KnnOutlierScores(
        ReadOnlySpan<float> rowMajorVectors,
        int rowCount,
        int dimension,
        int k = 5,
        CancellationToken cancellationToken = default)
    {
        if (rowCount < 2)
            throw new ArgumentException("k-NN outlier scores need at least two rows.", nameof(rowCount));
        if (k < 1 || k >= rowCount)
            throw new ArgumentOutOfRangeException(nameof(k), k, "k must satisfy 1 <= k < row count.");

        ValidateRowMajorShape(rowMajorVectors, rowCount, dimension, nameof(rowMajorVectors));
        var rows = CopyRowMajor(rowMajorVectors, rowCount, dimension, nameof(rowMajorVectors));
        return KnnOutlierScoresCore(rows, rowCount, dimension, k, cancellationToken);
    }

    /// <summary>
    /// Candidate-vs-members k-NN density test in cosine space. The candidate is a
    /// member when its k-th cosine distance to the members is at or below the
    /// requested quantile of the members' own k-th distances. Geometric; not a posterior.
    /// </summary>
    /// <remarks>
    /// This operation is O(n^2) in the member count. Vectors are normalized with a
    /// 1e-12 norm floor (so zero vectors are valid and map to zero), matching the
    /// reference VDM normalization semantics.
    /// </remarks>
    /// <param name="candidate">The candidate vector.</param>
    /// <param name="members">At least two finite, non-empty member vectors of equal dimension.</param>
    /// <param name="k">Neighbour rank, or 0 for <c>min(10, members.Count - 1)</c>.</param>
    /// <param name="quantile">Cutoff quantile in [0, 1] over member self-distances.</param>
    /// <param name="cancellationToken">Cancels the quadratic computation.</param>
    /// <returns>The membership decision, candidate distance, and reference cutoff.</returns>
    public static MembershipResult MembershipByKnnDistance(
        ReadOnlySpan<float> candidate,
        IReadOnlyList<ReadOnlyMemory<float>> members,
        int k = 0,
        double quantile = 0.95,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(members);
        if (members.Count < 2)
            throw new ArgumentException("Membership needs at least two members.", nameof(members));
        if (candidate.Length == 0)
            throw new ArgumentException("Candidate vector must be non-empty.", nameof(candidate));
        if (!IsFinite(candidate))
            throw new ArgumentException("Candidate vector must be finite.", nameof(candidate));
        if (!double.IsFinite(quantile) || quantile < 0d || quantile > 1d)
            throw new ArgumentOutOfRangeException(nameof(quantile), quantile, "Quantile must be finite and in [0, 1].");

        int effectiveK = k == 0 ? Math.Min(10, members.Count - 1) : k;
        if (effectiveK < 1 || effectiveK >= members.Count)
            throw new ArgumentOutOfRangeException(nameof(k), k, "k must satisfy 1 <= k < member count (or 0 for the default).");

        int dimensions = candidate.Length;
        var memberData = CopyRowMajor(members, dimensions, nameof(members), "Member vector", "candidate");
        return MembershipByKnnDistanceCore(candidate, memberData, members.Count, dimensions, effectiveK, quantile, cancellationToken);
    }

    /// <summary>
    /// Candidate-vs-members k-NN density test in cosine space over a flat row-major member
    /// matrix. The candidate is a member when its k-th cosine distance to the members is at
    /// or below the requested quantile of the members' own k-th distances. Geometric; not a posterior.
    /// </summary>
    /// <remarks>
    /// This operation is O(n^2) in the member count. Vectors are normalized with a
    /// 1e-12 norm floor (so zero vectors are valid and map to zero), matching the
    /// reference VDM normalization semantics.
    /// </remarks>
    /// <param name="candidate">The candidate vector.</param>
    /// <param name="rowMajorMembers">Flat row-major member vectors, <paramref name="memberCount"/> rows of the candidate dimension.</param>
    /// <param name="memberCount">Number of member rows; must be at least two.</param>
    /// <param name="dimension">Vector dimension; must match <paramref name="candidate"/>.</param>
    /// <param name="k">Neighbour rank, or 0 for <c>min(10, memberCount - 1)</c>.</param>
    /// <param name="quantile">Cutoff quantile in [0, 1] over member self-distances.</param>
    /// <param name="cancellationToken">Cancels the quadratic computation.</param>
    /// <returns>The membership decision, candidate distance, and reference cutoff.</returns>
    public static MembershipResult MembershipByKnnDistance(
        ReadOnlySpan<float> candidate,
        ReadOnlySpan<float> rowMajorMembers,
        int memberCount,
        int dimension,
        int k = 0,
        double quantile = 0.95,
        CancellationToken cancellationToken = default)
    {
        if (memberCount < 2)
            throw new ArgumentException("Membership needs at least two members.", nameof(memberCount));
        if (candidate.Length == 0)
            throw new ArgumentException("Candidate vector must be non-empty.", nameof(candidate));
        if (!IsFinite(candidate))
            throw new ArgumentException("Candidate vector must be finite.", nameof(candidate));
        if (!double.IsFinite(quantile) || quantile < 0d || quantile > 1d)
            throw new ArgumentOutOfRangeException(nameof(quantile), quantile, "Quantile must be finite and in [0, 1].");

        int effectiveK = k == 0 ? Math.Min(10, memberCount - 1) : k;
        if (effectiveK < 1 || effectiveK >= memberCount)
            throw new ArgumentOutOfRangeException(nameof(k), k, "k must satisfy 1 <= k < member count (or 0 for the default).");

        ValidateRowMajorShape(rowMajorMembers, memberCount, dimension, nameof(rowMajorMembers));
        if (candidate.Length != dimension)
            throw new ArgumentException($"Candidate dimension {candidate.Length} does not match member dimension {dimension}.", nameof(candidate));

        var memberData = CopyRowMajor(rowMajorMembers, memberCount, dimension, nameof(rowMajorMembers));
        return MembershipByKnnDistanceCore(candidate, memberData, memberCount, dimension, effectiveK, quantile, cancellationToken);
    }

    static KnnOutlierScoresResult KnnOutlierScoresCore(
        ReadOnlySpan<double> rows,
        int n,
        int dimension,
        int k,
        CancellationToken cancellationToken)
    {
        var result = new double[n];
        double[] heap = ArrayPool<double>.Shared.Rent(k);
        try
        {
            if (n <= PairwiseMatrixThreshold && GemmProviders.Current is not null)
            {
                double[] gram = ArrayPool<double>.Shared.Rent(n * n);
                try
                {
                    var gramSpan = gram.AsSpan(0, n * n);
                    if (TryFillGramMatrix(rows, n, dimension, gramSpan))
                    {
                        for (int i = 0; i < n; i++)
                        {
                            cancellationToken.ThrowIfCancellationRequested();
                            result[i] = KthNearestFromGram(gramSpan, n, i, k, heap);
                        }

                        return new KnnOutlierScoresResult(result);
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(gram);
                }
            }

            // Default path (unchanged): pairwise distances via TensorPrimitives.Dot.
            var norms = new double[n];
            for (int i = 0; i < n; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var row = rows.Slice(i * dimension, dimension);
                norms[i] = TensorPrimitives.Dot(row, row);
            }

            if (n <= PairwiseMatrixThreshold)
            {
                double[] matrix = ArrayPool<double>.Shared.Rent(n * n);
                try
                {
                    for (int i = 0; i < n; i++)
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        int rowI = i * n;
                        var row = rows.Slice(i * dimension, dimension);
                        for (int j = i + 1; j < n; j++)
                        {
                            double distance = Math.Max(
                                0d,
                                norms[i] + norms[j] - 2d * TensorPrimitives.Dot(row, rows.Slice(j * dimension, dimension)));
                            matrix[rowI + j] = distance;
                            matrix[j * n + i] = distance;
                        }
                    }

                    for (int i = 0; i < n; i++)
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        result[i] = KthNearest(matrix.AsSpan(i * n, n), i, k, heap);
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(matrix);
                }
            }
            else
            {
                for (int i = 0; i < n; i++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    result[i] = KthNearestOnTheFly(rows, norms, i, k, dimension, heap);
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(heap);
        }

        return new KnnOutlierScoresResult(result);
    }

    static double KthNearestFromGram(ReadOnlySpan<double> gram, int n, int i, int k, Span<double> heap)
    {
        int count = 0;
        int rowI = i * n;
        double gii = gram[rowI + i];
        for (int j = 0; j < n; j++)
        {
            if (j == i)
                continue;

            double value = Math.Max(0d, gii + gram[j * n + j] - 2d * gram[rowI + j]);
            if (count < k)
            {
                heap[count] = value;
                SiftUpMax(heap, count);
                count++;
            }
            else if (value < heap[0])
            {
                heap[0] = value;
                SiftDownMax(heap, 0, k);
            }
        }

        return heap[0];
    }

    static MembershipResult MembershipByKnnDistanceCore(
        ReadOnlySpan<float> candidate,
        ReadOnlySpan<double> members,
        int n,
        int dimension,
        int effectiveK,
        double quantile,
        CancellationToken cancellationToken)
    {
        var normalized = new double[n * dimension];
        for (int i = 0; i < n; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var row = members.Slice(i * dimension, dimension);
            double normSq = 0d;
            for (int d = 0; d < dimension; d++)
                normSq += row[d] * row[d];

            double norm = Math.Max(Math.Sqrt(normSq), 1e-12);
            int offset = i * dimension;
            for (int d = 0; d < dimension; d++)
                normalized[offset + d] = (float)(row[d] / norm);
        }

        var normalizedCandidate = Normalize(candidate);
        var reference = new double[n];
        double[] heap = ArrayPool<double>.Shared.Rent(effectiveK);
        double[]? gramBuffer = null;
        try
        {
            ReadOnlySpan<double> gram = default;
            if (GemmProviders.Current is not null)
            {
                gramBuffer = ArrayPool<double>.Shared.Rent(n * n);
                var gramSpan = gramBuffer.AsSpan(0, n * n);
                if (TryFillGramMatrix(normalized, n, dimension, gramSpan))
                    gram = gramSpan;
            }

            if (gram.Length == 0)
            {
                for (int i = 0; i < n; i++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    int count = 0;
                    var row = normalized.AsSpan(i * dimension, dimension);
                    for (int j = 0; j < n; j++)
                    {
                        if (i == j)
                            continue;

                        double distance = Math.Max(0d, 1d - TensorPrimitives.Dot(row, normalized.AsSpan(j * dimension, dimension)));
                        if (count < effectiveK)
                        {
                            heap[count] = distance;
                            SiftUpMax(heap, count);
                            count++;
                        }
                        else if (distance < heap[0])
                        {
                            heap[0] = distance;
                            SiftDownMax(heap, 0, effectiveK);
                        }
                    }

                    reference[i] = heap[0];
                }
            }
            else
            {
                for (int i = 0; i < n; i++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    int count = 0;
                    int rowI = i * n;
                    for (int j = 0; j < n; j++)
                    {
                        if (i == j)
                            continue;

                        double distance = Math.Max(0d, 1d - gram[rowI + j]);
                        if (count < effectiveK)
                        {
                            heap[count] = distance;
                            SiftUpMax(heap, count);
                            count++;
                        }
                        else if (distance < heap[0])
                        {
                            heap[0] = distance;
                            SiftDownMax(heap, 0, effectiveK);
                        }
                    }

                    reference[i] = heap[0];
                }
            }

            var sorted = (double[])reference.Clone();
            Array.Sort(sorted);
            double cutoff = QuantileSorted(sorted, quantile);

            int candidateCount = 0;
            for (int j = 0; j < n; j++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                double distance = Math.Max(0d, 1d - TensorPrimitives.Dot(normalizedCandidate, normalized.AsSpan(j * dimension, dimension)));
                if (candidateCount < effectiveK)
                {
                    heap[candidateCount] = distance;
                    SiftUpMax(heap, candidateCount);
                    candidateCount++;
                }
                else if (distance < heap[0])
                {
                    heap[0] = distance;
                    SiftDownMax(heap, 0, effectiveK);
                }
            }

            double candidateDistance = heap[0];
            return new MembershipResult(
                candidateDistance <= cutoff,
                candidateDistance,
                cutoff,
                effectiveK,
                quantile);
        }
        finally
        {
            if (gramBuffer is not null)
                ArrayPool<double>.Shared.Return(gramBuffer);
            ArrayPool<double>.Shared.Return(heap);
        }
    }

    static double[] Normalize(ReadOnlySpan<float> vector)
    {
        double normSq = 0d;
        for (int i = 0; i < vector.Length; i++)
            normSq += (double)vector[i] * vector[i];

        double norm = Math.Max(Math.Sqrt(normSq), 1e-12);
        var result = new double[vector.Length];
        for (int i = 0; i < vector.Length; i++)
            result[i] = (float)(vector[i] / norm);

        return result;
    }

    static double KthNearest(ReadOnlySpan<double> distances, int skip, int k, Span<double> heap)
    {
        int count = 0;
        for (int j = 0; j < distances.Length; j++)
        {
            if (j == skip)
                continue;

            double value = distances[j];
            if (count < k)
            {
                heap[count] = value;
                SiftUpMax(heap, count);
                count++;
            }
            else if (value < heap[0])
            {
                heap[0] = value;
                SiftDownMax(heap, 0, k);
            }
        }

        return heap[0];
    }

    static double KthNearestOnTheFly(
        ReadOnlySpan<double> rows,
        ReadOnlySpan<double> norms,
        int i,
        int k,
        int dimension,
        Span<double> heap)
    {
        int count = 0;
        var row = rows.Slice(i * dimension, dimension);
        for (int j = 0; j < norms.Length; j++)
        {
            if (j == i)
                continue;

            double value = Math.Max(
                0d,
                norms[i] + norms[j] - 2d * TensorPrimitives.Dot(row, rows.Slice(j * dimension, dimension)));
            if (count < k)
            {
                heap[count] = value;
                SiftUpMax(heap, count);
                count++;
            }
            else if (value < heap[0])
            {
                heap[0] = value;
                SiftDownMax(heap, 0, k);
            }
        }

        return heap[0];
    }

    static void SiftUpMax(Span<double> heap, int index)
    {
        while (index > 0)
        {
            int parent = (index - 1) / 2;
            if (heap[parent] >= heap[index])
                break;

            (heap[parent], heap[index]) = (heap[index], heap[parent]);
            index = parent;
        }
    }

    static void SiftDownMax(Span<double> heap, int index, int count)
    {
        while (true)
        {
            int left = 2 * index + 1;
            int right = left + 1;
            int largest = index;
            if (left < count && heap[left] > heap[largest])
                largest = left;
            if (right < count && heap[right] > heap[largest])
                largest = right;
            if (largest == index)
                break;

            (heap[largest], heap[index]) = (heap[index], heap[largest]);
            index = largest;
        }
    }

    static double QuantileSorted(ReadOnlySpan<double> sorted, double q)
    {
        if (sorted.Length == 1)
            return sorted[0];

        double position = q * (sorted.Length - 1);
        int lower = (int)position;
        double fraction = position - lower;
        int upper = fraction == 0d ? lower : lower + 1;
        return sorted[lower] + fraction * (sorted[upper] - sorted[lower]);
    }
}
