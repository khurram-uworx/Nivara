using System.Buffers;
using System.Numerics.Tensors;

namespace Nivara.Silk;

/// <summary>
/// Opt-in Silk (OpenCL) GPU path for quadratic <see cref="Nivara.AI.SpaceOps"/> operations.
/// GPU is used for the pairwise Gram/distance matrix (float32 GEMM); selection and permutation
/// statistics remain on CPU. CPU <see cref="Nivara.AI.SpaceOps"/> remains the dependency-light
/// default and fallback. Results are geometric; not a posterior.
/// </summary>
/// <remarks>
/// <para>
/// The Gram matrix is computed as <c>X * X^T</c> with <see cref="SilkLauncher.GemmNt"/> (float32).
/// Squared Euclidean and cosine distances are derived from the Gram on CPU. Because the Gram is
/// float32 while <see cref="Nivara.AI.SpaceOps"/> computes in float64, results may differ within a
/// small precision bound (stated in docs/tests). The MMD permutation sequence is identical to the
/// CPU path (same xoshiro256** / SplitMix64 seed).
/// </para>
/// <para>
/// For k-NN/membership, the GPU distance matrix is used when <c>n &lt;= 4096</c> (the same
/// pairwise-matrix threshold as CPU); larger inputs fall back to CPU <see cref="Nivara.AI.SpaceOps"/>
/// to keep memory bounded.
/// </para>
/// </remarks>
public static class SilkSpaceOps
{
    const int PairwiseMatrixThreshold = 4096;

    /// <summary>
    /// Computes each row's squared Euclidean distance to its k-th nearest other row using a
    /// GPU-computed Gram matrix (float32) and CPU k-th selection. Geometric; not a posterior.
    /// </summary>
    public static IReadOnlyList<double> KnnOutlierScores(
        SilkRuntime runtime,
        IReadOnlyList<ReadOnlyMemory<float>> vectors,
        int k = 5,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        ArgumentNullException.ThrowIfNull(vectors);
        if (vectors.Count < 2)
            throw new ArgumentException("k-NN outlier scores need at least two rows.", nameof(vectors));
        if (k < 1 || k >= vectors.Count)
            throw new ArgumentOutOfRangeException(nameof(k), k, "k must satisfy 1 <= k < row count.");

        int dimension = vectors[0].Length;
        if (dimension < 1)
            throw new ArgumentException("Vectors must be non-empty.", nameof(vectors));

        float[] rowMajor = CopyRowMajorFloat(vectors, dimension, nameof(vectors), "Vector", "expected");
        return KnnOutlierScoresCore(runtime, rowMajor, vectors.Count, dimension, k, cancellationToken);
    }

    /// <summary>
    /// Computes each row's squared Euclidean distance to its k-th nearest other row over a flat
    /// row-major matrix using a GPU-computed Gram matrix (float32) and CPU k-th selection.
    /// Geometric; not a posterior.
    /// </summary>
    public static IReadOnlyList<double> KnnOutlierScores(
        SilkRuntime runtime,
        ReadOnlySpan<float> rowMajorVectors,
        int rowCount,
        int dimension,
        int k = 5,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (rowCount < 2)
            throw new ArgumentException("k-NN outlier scores need at least two rows.", nameof(rowCount));
        if (k < 1 || k >= rowCount)
            throw new ArgumentOutOfRangeException(nameof(k), k, "k must satisfy 1 <= k < row count.");

        ValidateRowMajorShape(rowMajorVectors, rowCount, dimension, nameof(rowMajorVectors));
        float[] rowMajor = CopyRowMajorFloat(rowMajorVectors, rowCount, dimension, nameof(rowMajorVectors));
        return KnnOutlierScoresCore(runtime, rowMajor, rowCount, dimension, k, cancellationToken);
    }

    static IReadOnlyList<double> KnnOutlierScoresCore(
        SilkRuntime runtime,
        float[] rowMajor,
        int n,
        int dimension,
        int k,
        CancellationToken cancellationToken)
    {
        if (n > PairwiseMatrixThreshold)
        {
            return Nivara.AI.SpaceOps.KnnOutlierScores(rowMajor, n, dimension, k, cancellationToken);
        }

        float[] gram = ComputeGram(runtime, rowMajor, n, dimension);
        var result = new double[n];
        double[] heap = ArrayPool<double>.Shared.Rent(k);
        try
        {
            for (int i = 0; i < n; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                result[i] = KthNearestSquaredEuclidean(gram, i, n, k, heap);
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(heap);
        }

        return result;
    }

    /// <summary>
    /// Candidate-vs-members k-NN density test in cosine space using a GPU-computed Gram matrix
    /// (float32) and CPU selection. Geometric; not a posterior.
    /// </summary>
    public static Nivara.AI.MembershipResult MembershipByKnnDistance(
        SilkRuntime runtime,
        ReadOnlySpan<float> candidate,
        IReadOnlyList<ReadOnlyMemory<float>> members,
        int k = 0,
        double quantile = 0.95,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(runtime);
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

        int dimension = candidate.Length;
        float[] memberData = CopyRowMajorFloat(members, dimension, nameof(members), "Member vector", "candidate");
        return MembershipByKnnDistanceCore(runtime, candidate, memberData, members.Count, dimension, effectiveK, quantile, cancellationToken);
    }

    /// <summary>
    /// Candidate-vs-members k-NN density test in cosine space over a flat row-major member matrix
    /// using a GPU-computed Gram matrix (float32) and CPU selection. Geometric; not a posterior.
    /// </summary>
    public static Nivara.AI.MembershipResult MembershipByKnnDistance(
        SilkRuntime runtime,
        ReadOnlySpan<float> candidate,
        ReadOnlySpan<float> rowMajorMembers,
        int memberCount,
        int dimension,
        int k = 0,
        double quantile = 0.95,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(runtime);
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

        float[] memberData = CopyRowMajorFloat(rowMajorMembers, memberCount, dimension, nameof(rowMajorMembers));
        return MembershipByKnnDistanceCore(runtime, candidate, memberData, memberCount, dimension, effectiveK, quantile, cancellationToken);
    }

    static Nivara.AI.MembershipResult MembershipByKnnDistanceCore(
        SilkRuntime runtime,
        ReadOnlySpan<float> candidate,
        float[] memberData,
        int n,
        int dimension,
        int effectiveK,
        double quantile,
        CancellationToken cancellationToken)
    {
        if (n > PairwiseMatrixThreshold)
        {
            return Nivara.AI.SpaceOps.MembershipByKnnDistance(candidate, memberData, n, dimension, effectiveK, quantile, cancellationToken);
        }

        float[] gram = ComputeGram(runtime, memberData, n, dimension);
        double[] reference = new double[n];
        double[] heap = ArrayPool<double>.Shared.Rent(effectiveK);
        try
        {
            for (int i = 0; i < n; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                reference[i] = KthNearestCosineDistance(gram, i, n, effectiveK, heap);
            }

            var sorted = (double[])reference.Clone();
            Array.Sort(sorted);
            double cutoff = QuantileSorted(sorted, quantile);

            double candidateDistance = KthNearestCosineDistanceToCandidate(candidate, memberData, gram, n, dimension, effectiveK, heap, cancellationToken);
            return new Nivara.AI.MembershipResult(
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

    /// <summary>
    /// Permutation-calibrated RBF MMD test between two populations using a GPU-computed Gram matrix
    /// and GPU-batched permutation quadratics. The p-value is not <c>P(shifted)</c>. Geometric; not a posterior.
    /// </summary>
    public static Nivara.AI.PopulationShiftResult PopulationShiftRbfMmd(
        SilkRuntime runtime,
        IReadOnlyList<ReadOnlyMemory<float>> a,
        IReadOnlyList<ReadOnlyMemory<float>> b,
        double bandwidth = 1.0,
        int permutations = 199,
        int seed = 42,
        double alpha = 0.05,
        Nivara.AI.PopulationShiftLimits? limits = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        ValidatePopulationShiftInputs(a.Count, b.Count, nameof(a), nameof(b), bandwidth, permutations, alpha, limits);

        int dimension = a[0].Length;
        if (dimension < 1)
            throw new ArgumentException("Population vectors must be non-empty.", nameof(a));

        int n = a.Count + b.Count;
        float[] all = new float[n * dimension];
        CopyRowMajorFloat(a, all, 0, dimension, nameof(a), "Population vector", "expected");
        CopyRowMajorFloat(b, all, a.Count, dimension, nameof(b), "Population vector", "expected");
        return PopulationShiftRbfMmdCore(runtime, all, a.Count, b.Count, dimension, bandwidth, permutations, seed, alpha, cancellationToken);
    }

    /// <summary>
    /// Permutation-calibrated RBF MMD test between two flat row-major populations using a GPU-computed
    /// Gram matrix and GPU-batched permutation quadratics. The p-value is not <c>P(shifted)</c>. Geometric; not a posterior.
    /// </summary>
    public static Nivara.AI.PopulationShiftResult PopulationShiftRbfMmd(
        SilkRuntime runtime,
        ReadOnlySpan<float> rowMajorA,
        int rowCountA,
        ReadOnlySpan<float> rowMajorB,
        int rowCountB,
        int dimension,
        double bandwidth = 1.0,
        int permutations = 199,
        int seed = 42,
        double alpha = 0.05,
        Nivara.AI.PopulationShiftLimits? limits = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        ValidatePopulationShiftInputs(rowCountA, rowCountB, nameof(rowCountA), nameof(rowCountB), bandwidth, permutations, alpha, limits);
        ValidateRowMajorShape(rowMajorA, rowCountA, dimension, nameof(rowMajorA));
        ValidateRowMajorShape(rowMajorB, rowCountB, dimension, nameof(rowMajorB));

        int n = rowCountA + rowCountB;
        float[] all = new float[n * dimension];
        rowMajorA.CopyTo(all.AsSpan(0, rowCountA * dimension));
        rowMajorB.CopyTo(all.AsSpan(rowCountA * dimension));
        ValidateFinite(all, rowCountA + rowCountB, dimension, nameof(rowMajorA));
        return PopulationShiftRbfMmdCore(runtime, all, rowCountA, rowCountB, dimension, bandwidth, permutations, seed, alpha, cancellationToken);
    }
    static Nivara.AI.PopulationShiftResult PopulationShiftRbfMmdCore(
        SilkRuntime runtime,
        float[] all,
        int aCount,
        int bCount,
        int dimension,
        double bandwidth,
        int permutations,
        int seed,
        double alpha,
        CancellationToken cancellationToken)
    {
        int n = aCount + bCount;
        float[] gram = ComputeGram(runtime, all, n, dimension);

        float[] kernel = new float[n * n];
        for (int i = 0; i < n; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            kernel[i * n + i] = 1f;
            double gii = gram[i * n + i];
            for (int j = i + 1; j < n; j++)
            {
                double gjj = gram[j * n + j];
                double gij = gram[i * n + j];
                double distance = Math.Max(0d, gii + gjj - 2d * gij);
                double scaled = Math.Sqrt(distance) / bandwidth;
                float value = (float)Math.Exp(-0.5 * scaled * scaled);
                kernel[i * n + j] = value;
                kernel[j * n + i] = value;
            }
        }

        float[] weights = new float[n];
        for (int i = 0; i < n; i++)
            weights[i] = i < aCount ? (float)(1d / aCount) : (float)(-1d / bCount);

        float[] observedScratch = ArrayPool<float>.Shared.Rent(n);
        float observed;
        try
        {
            observed = QuadraticFloat(kernel, weights, n, observedScratch);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(observedScratch);
        }

        float[] permMatrix = new float[permutations * n];
        var rng = new Xoshiro256StarStar(seed);
        var shuffled = new float[n];
        Array.Copy(weights, shuffled, n);
        for (int p = 0; p < permutations; p++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            rng.Shuffle(shuffled);
            Array.Copy(shuffled, 0, permMatrix, p * n, n);
        }

        float[] stats = BatchedQuadratics(runtime, kernel, permMatrix, permutations, n);
        int exceed = 0;
        for (int p = 0; p < permutations; p++)
        {
            if (stats[p] >= observed)
                exceed++;
        }

        double pValue = (1d + exceed) / (permutations + 1d);
        double effectSize = Math.Sqrt(Math.Max((double)observed, 0d));
        return new Nivara.AI.PopulationShiftResult(
            pValue <= alpha,
            pValue,
            effectSize,
            permutations,
            bandwidth,
            alpha);
    }

    static float[] ComputeGram(SilkRuntime runtime, float[] rowMajor, int rows, int dimension)
    {
        nint xBuf = 0;
        nint gBuf = 0;
        try
        {
            xBuf = runtime.Allocate(rows * dimension);
            gBuf = runtime.Allocate(rows * rows);
            runtime.Upload(xBuf, rowMajor);
            SilkLauncher.GemmNt(runtime, xBuf, xBuf, gBuf, rows, dimension, rows);
            runtime.Finish();
            return runtime.Download(gBuf, rows * rows);
        }
        finally
        {
            if (gBuf != 0) runtime.Release(gBuf);
            if (xBuf != 0) runtime.Release(xBuf);
        }
    }

    static float[] BatchedQuadratics(SilkRuntime runtime, float[] kernel, float[] weightMatrix, int rows, int n)
    {
        nint wBuf = 0;
        nint kBuf = 0;
        nint tBuf = 0;
        nint sBuf = 0;
        try
        {
            wBuf = runtime.Allocate(rows * n);
            kBuf = runtime.Allocate(n * n);
            tBuf = runtime.Allocate(rows * n);
            sBuf = runtime.Allocate(rows * rows);
            runtime.Upload(wBuf, weightMatrix);
            runtime.Upload(kBuf, kernel);

            // T = W * K  (rows x n) * (n x n) => (rows x n)
            SilkLauncher.Gemm(runtime, wBuf, kBuf, tBuf, rows, n, n);
            // S = T * W^T (rows x n) * (n x rows) => (rows x rows), diagonal = quadratic stats
            SilkLauncher.GemmNt(runtime, tBuf, wBuf, sBuf, rows, n, rows);
            runtime.Finish();

            float[] s = runtime.Download(sBuf, rows * rows);
            var stats = new float[rows];
            for (int i = 0; i < rows; i++)
                stats[i] = s[i * rows + i];
            return stats;
        }
        finally
        {
            if (sBuf != 0) runtime.Release(sBuf);
            if (tBuf != 0) runtime.Release(tBuf);
            if (kBuf != 0) runtime.Release(kBuf);
            if (wBuf != 0) runtime.Release(wBuf);
        }
    }

    static float QuadraticFloat(float[] kernel, float[] weights, int n, float[] scratch)
    {
        Span<float> products = scratch.AsSpan(0, n);
        for (int i = 0; i < n; i++)
            products[i] = TensorPrimitives.Dot(kernel.AsSpan(i * n, n), weights.AsSpan(0, n));

        return TensorPrimitives.Dot(weights.AsSpan(0, n), products);
    }

    static double KthNearestSquaredEuclidean(float[] gram, int i, int n, int k, Span<double> heap)
    {
        int count = 0;
        double gii = gram[i * n + i];
        int rowOffset = i * n;
        for (int j = 0; j < n; j++)
        {
            if (j == i)
                continue;

            double gjj = gram[j * n + j];
            double gij = gram[rowOffset + j];
            double value = Math.Max(0d, gii + gjj - 2d * gij);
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

    static double KthNearestCosineDistance(float[] gram, int i, int n, int k, Span<double> heap)
    {
        int count = 0;
        double normI = Math.Sqrt(Math.Max(0d, gram[i * n + i]));
        int rowOffset = i * n;
        for (int j = 0; j < n; j++)
        {
            if (j == i)
                continue;

            double normJ = Math.Sqrt(Math.Max(0d, gram[j * n + j]));
            double denom = normI * normJ;
            double cosine = denom <= 1e-24 ? 0d : gram[rowOffset + j] / denom;
            double value = Math.Max(0d, 1d - cosine);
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

    static double KthNearestCosineDistanceToCandidate(
        ReadOnlySpan<float> candidate,
        float[] memberData,
        float[] memberGram,
        int n,
        int dimension,
        int k,
        Span<double> heap,
        CancellationToken cancellationToken)
    {
        double candidateNormSq = 0d;
        for (int d = 0; d < dimension; d++)
            candidateNormSq += (double)candidate[d] * candidate[d];
        double candidateNorm = Math.Sqrt(Math.Max(0d, candidateNormSq));

        int count = 0;
        for (int j = 0; j < n; j++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            double dot = 0d;
            int offset = j * dimension;
            for (int d = 0; d < dimension; d++)
                dot += (double)candidate[d] * memberData[offset + d];

            double memberNorm = Math.Sqrt(Math.Max(0d, memberGram[j * n + j]));
            double denom = candidateNorm * memberNorm;
            double cosine = denom <= 1e-24 ? 0d : dot / denom;
            double value = Math.Max(0d, 1d - cosine);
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
    static void ValidatePopulationShiftInputs(
        int aCount,
        int bCount,
        string aParamName,
        string bParamName,
        double bandwidth,
        int permutations,
        double alpha,
        Nivara.AI.PopulationShiftLimits? limits)
    {
        if (aCount < 2)
            throw new ArgumentException("Population shift needs at least two rows in population A.", aParamName);
        if (bCount < 2)
            throw new ArgumentException("Population shift needs at least two rows in population B.", bParamName);
        if (permutations < 19)
            throw new ArgumentOutOfRangeException(nameof(permutations), permutations, "At least 19 permutations are required.");
        if (!double.IsFinite(bandwidth) || bandwidth <= 0d)
            throw new ArgumentOutOfRangeException(nameof(bandwidth), bandwidth, "Bandwidth must be finite and positive.");
        if (!double.IsFinite(alpha) || alpha <= 0d || alpha >= 1d)
            throw new ArgumentOutOfRangeException(nameof(alpha), alpha, "Alpha must be finite and in (0, 1).");

        var effectiveLimits = limits ?? new Nivara.AI.PopulationShiftLimits();
        if (effectiveLimits.MaxRowsPerPopulation < 1)
            throw new ArgumentOutOfRangeException(nameof(limits), effectiveLimits.MaxRowsPerPopulation, "MaxRowsPerPopulation must be positive.");
        if (effectiveLimits.MaxCombinedRows < 2)
            throw new ArgumentOutOfRangeException(nameof(limits), effectiveLimits.MaxCombinedRows, "MaxCombinedRows must be at least 2.");

        long total = (long)aCount + bCount;
        if (total > effectiveLimits.MaxCombinedRows)
            throw new ArgumentException($"space_rows: combined population has {total} rows; the limit is {effectiveLimits.MaxCombinedRows}.", bParamName);

        long cells = total * total;
        if (cells > Array.MaxLength)
            throw new ArgumentException("space_rows: population shift kernel exceeds the array limit.", nameof(limits));
        if (aCount > effectiveLimits.MaxRowsPerPopulation)
            throw new ArgumentException($"space_rows: population A has {aCount} rows; the per-population limit is {effectiveLimits.MaxRowsPerPopulation}.", aParamName);
        if (bCount > effectiveLimits.MaxRowsPerPopulation)
            throw new ArgumentException($"space_rows: population B has {bCount} rows; the per-population limit is {effectiveLimits.MaxRowsPerPopulation}.", bParamName);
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

    static float[] CopyRowMajorFloat(
        IReadOnlyList<ReadOnlyMemory<float>> vectors,
        int dimension,
        string paramName,
        string kind,
        string target)
    {
        long total = (long)vectors.Count * dimension;
        if (total > Array.MaxLength)
            throw new ArgumentException($"Vector matrix has {total} cells, exceeding the array limit.", paramName);

        var result = new float[(int)total];
        CopyRowMajorFloat(vectors, result, 0, dimension, paramName, kind, target);
        return result;
    }

    static void CopyRowMajorFloat(
        IReadOnlyList<ReadOnlyMemory<float>> vectors,
        Span<float> destination,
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

            span.CopyTo(destination.Slice((rowOffset + i) * dimension, dimension));
        }
    }

    static float[] CopyRowMajorFloat(ReadOnlySpan<float> values, int rowCount, int dimension, string paramName)
    {
        var result = new float[values.Length];
        for (int i = 0; i < rowCount; i++)
        {
            var row = values.Slice(i * dimension, dimension);
            if (!IsFinite(row))
                throw new ArgumentException($"Vector at index {i} must be finite.", paramName);

            row.CopyTo(result.AsSpan(i * dimension, dimension));
        }

        return result;
    }

    static void ValidateFinite(float[] rowMajor, int rowCount, int dimension, string paramName)
    {
        for (int i = 0; i < rowCount; i++)
        {
            var row = rowMajor.AsSpan(i * dimension, dimension);
            for (int d = 0; d < row.Length; d++)
            {
                if (!float.IsFinite(row[d]))
                    throw new ArgumentException($"Vector at index {i} must be finite.", paramName);
            }
        }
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

    sealed class Xoshiro256StarStar
    {
        ulong s0;
        ulong s1;
        ulong s2;
        ulong s3;

        public Xoshiro256StarStar(long seed)
        {
            ulong x = (ulong)seed;
            s0 = SplitMix64(ref x);
            s1 = SplitMix64(ref x);
            s2 = SplitMix64(ref x);
            s3 = SplitMix64(ref x);
        }

        public int NextInt(int n)
        {
            return (int)(NextUInt64() % (ulong)n);
        }

        public void Shuffle(Span<float> items)
        {
            for (int i = items.Length - 1; i > 0; i--)
            {
                int j = NextInt(i + 1);
                (items[i], items[j]) = (items[j], items[i]);
            }
        }

        ulong NextUInt64()
        {
            ulong result = RotateLeft(s1 * 5, 7) * 9;
            ulong t = s1 << 17;
            s2 ^= s0;
            s3 ^= s1;
            s1 ^= s2;
            s0 ^= s3;
            s2 ^= t;
            s3 = RotateLeft(s3, 45);
            return result;
        }

        static ulong SplitMix64(ref ulong x)
        {
            ulong z = x += 0x9E3779B97F4A7C15UL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            return z ^ (z >> 31);
        }

        static ulong RotateLeft(ulong value, int offset) => (value << offset) | (value >> (64 - offset));
    }
}
