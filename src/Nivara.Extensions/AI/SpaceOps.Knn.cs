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
    /// <returns>One squared k-th-nearest-neighbour distance per row.</returns>
    public static IReadOnlyList<double> KnnOutlierScores(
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

        int n = vectors.Count;
        var rows = new double[n][];
        var norms = new double[n];
        for (int i = 0; i < n; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var span = vectors[i].Span;
            if (span.Length != dimensions)
                throw new ArgumentException($"Vector dimension {span.Length} at index {i} does not match expected dimension {dimensions}.", nameof(vectors));
            if (!IsFinite(span))
                throw new ArgumentException($"Vector at index {i} must be finite.", nameof(vectors));

            rows[i] = ToDouble(span);
            norms[i] = TensorPrimitives.Dot(rows[i], rows[i]);
        }

        var result = new double[n];
        double[] heap = ArrayPool<double>.Shared.Rent(k);
        try
        {
            if (n <= PairwiseMatrixThreshold)
            {
                double[] matrix = ArrayPool<double>.Shared.Rent(n * n);
                try
                {
                    for (int i = 0; i < n; i++)
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        int rowI = i * n;
                        for (int j = i + 1; j < n; j++)
                        {
                            double distance = Math.Max(
                                0d,
                                norms[i] + norms[j] - 2d * TensorPrimitives.Dot(rows[i], rows[j]));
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
                    result[i] = KthNearestOnTheFly(rows, norms, i, k, heap);
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(heap);
        }

        return result;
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
        int n = members.Count;
        var normalized = new double[n][];
        for (int i = 0; i < n; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var span = members[i].Span;
            if (span.Length != dimensions)
                throw new ArgumentException($"Member vector dimension {span.Length} at index {i} does not match candidate dimension {dimensions}.", nameof(members));
            if (!IsFinite(span))
                throw new ArgumentException($"Member vector at index {i} must be finite.", nameof(members));

            normalized[i] = Normalize(span);
        }

        var normalizedCandidate = Normalize(candidate);
        var reference = new double[n];
        double[] heap = ArrayPool<double>.Shared.Rent(effectiveK);
        try
        {
            for (int i = 0; i < n; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int count = 0;
                for (int j = 0; j < n; j++)
                {
                    if (i == j)
                        continue;

                    double distance = Math.Max(0d, 1d - TensorPrimitives.Dot(normalized[i], normalized[j]));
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

            var sorted = (double[])reference.Clone();
            Array.Sort(sorted);
            double cutoff = QuantileSorted(sorted, quantile);

            int candidateCount = 0;
            for (int j = 0; j < n; j++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                double distance = Math.Max(0d, 1d - TensorPrimitives.Dot(normalizedCandidate, normalized[j]));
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

    static double KthNearestOnTheFly(double[][] rows, double[] norms, int i, int k, Span<double> heap)
    {
        int count = 0;
        for (int j = 0; j < rows.Length; j++)
        {
            if (j == i)
                continue;

            double value = Math.Max(0d, norms[i] + norms[j] - 2d * TensorPrimitives.Dot(rows[i], rows[j]));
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
