using System.Buffers;
using System.Numerics.Tensors;
using Nivara;

namespace Nivara.Silk;

/// <summary>
/// Opt-in Silk (OpenCL) GPU path for quadratic <see cref="Nivara.AI.SpaceOps"/> operations.
/// GPU is used for the pairwise Gram/distance matrix (float32 GEMM); selection and permutation
/// statistics remain on CPU unless a GPU kernel is used. CPU <see cref="Nivara.AI.SpaceOps"/>
/// remains the dependency-light default. Results are geometric; not a posterior.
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
/// This type offers knobs and does not silently fall back to CPU. For large <c>n</c> the full
/// <c>n*n</c> Gram/kernel materialization is O(n^2) memory; see docs for recommended shapes.
/// </para>
/// </remarks>
public static class SilkSpaceOps
{
    /// <summary>Computes the row-major Gram matrix <c>G = X * X^T</c> (float32) on GPU.</summary>
    /// <param name="runtime">Silk runtime.</param>
    /// <param name="rowMajor">Row-major matrix X with <paramref name="rowCount"/> rows of <paramref name="dimension"/> values.</param>
    /// <param name="rowCount">Number of rows (n).</param>
    /// <param name="dimension">Number of columns (d).</param>
    /// <returns>Row-major Gram matrix of length <c>rowCount * rowCount</c>.</returns>
    public static float[] Gram(SilkRuntime runtime, ReadOnlySpan<float> rowMajor, int rowCount, int dimension)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        ValidateRowMajorShape(rowMajor, rowCount, dimension, nameof(rowMajor));
        float[] data = CopyRowMajorFloat(rowMajor, rowCount, dimension, nameof(rowMajor));
        return ComputeGram(runtime, data, rowCount, dimension);
    }

    /// <summary>Derives pairwise squared Euclidean distances from a row-major Gram matrix.</summary>
    public static double[] PairwiseSquaredEuclideanDistancesFromGram(ReadOnlySpan<float> gram, int rowCount)
    {
        ValidateGram(gram, rowCount, nameof(gram));
        var distances = new double[rowCount * rowCount];
        for (int i = 0; i < rowCount; i++)
        {
            double gii = gram[i * rowCount + i];
            distances[i * rowCount + i] = 0d;
            for (int j = i + 1; j < rowCount; j++)
            {
                double gjj = gram[j * rowCount + j];
                double gij = gram[i * rowCount + j];
                double d = Math.Max(0d, gii + gjj - 2d * gij);
                distances[i * rowCount + j] = d;
                distances[j * rowCount + i] = d;
            }
        }

        return distances;
    }

    /// <summary>Derives pairwise cosine distances from a row-major Gram matrix (1e-12 norm floor).</summary>
    public static double[] PairwiseCosineDistancesFromGram(ReadOnlySpan<float> gram, int rowCount)
    {
        ValidateGram(gram, rowCount, nameof(gram));
        var distances = new double[rowCount * rowCount];
        for (int i = 0; i < rowCount; i++)
        {
            double normI = Math.Sqrt(Math.Max(0d, gram[i * rowCount + i]));
            distances[i * rowCount + i] = 0d;
            for (int j = i + 1; j < rowCount; j++)
            {
                double normJ = Math.Sqrt(Math.Max(0d, gram[j * rowCount + j]));
                double denom = normI * normJ;
                double cosine = denom <= 1e-24 ? 0d : gram[i * rowCount + j] / denom;
                double d = Math.Max(0d, 1d - cosine);
                distances[i * rowCount + j] = d;
                distances[j * rowCount + i] = d;
            }
        }

        return distances;
    }

    /// <summary>Builds an RBF kernel matrix from a row-major Gram matrix.</summary>
    public static float[] RbfKernelFromGram(ReadOnlySpan<float> gram, int rowCount, double bandwidth)
    {
        ValidateGram(gram, rowCount, nameof(gram));
        if (!double.IsFinite(bandwidth) || bandwidth <= 0d)
            throw new ArgumentOutOfRangeException(nameof(bandwidth), bandwidth, "Bandwidth must be finite and positive.");

        var kernel = new float[rowCount * rowCount];
        for (int i = 0; i < rowCount; i++)
        {
            kernel[i * rowCount + i] = 1f;
            double gii = gram[i * rowCount + i];
            for (int j = i + 1; j < rowCount; j++)
            {
                double gjj = gram[j * rowCount + j];
                double gij = gram[i * rowCount + j];
                double distance = Math.Max(0d, gii + gjj - 2d * gij);
                double scaled = Math.Sqrt(distance) / bandwidth;
                float value = (float)Math.Exp(-0.5 * scaled * scaled);
                kernel[i * rowCount + j] = value;
                kernel[j * rowCount + i] = value;
            }
        }

        return kernel;
    }

    /// <summary>
    /// Computes each row's squared Euclidean distance to its k-th nearest other row using a
    /// GPU-computed Gram matrix (float32) and CPU k-th selection. Geometric; not a posterior.
    /// </summary>
    public static Nivara.AI.KnnOutlierScoresResult KnnOutlierScores(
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
    public static Nivara.AI.KnnOutlierScoresResult KnnOutlierScores(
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

    /// <summary>Frame overload: computes k-NN outlier scores from a float[] embedding column on GPU.</summary>
    public static Nivara.AI.KnnOutlierScoresResult KnnOutlierScores(
        SilkRuntime runtime,
        NivaraFrame frame,
        string embeddingColumnName = "Embedding",
        int k = 5,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        float[] rowMajor = ReadRowMajor(frame, embeddingColumnName, out int rowCount, out int dimension);
        if (rowCount < 2)
            throw new ArgumentException("k-NN outlier scores need at least two rows.", nameof(frame));
        if (k < 1 || k >= rowCount)
            throw new ArgumentOutOfRangeException(nameof(k), k, "k must satisfy 1 <= k < row count.");
        return KnnOutlierScoresCore(runtime, rowMajor, rowCount, dimension, k, cancellationToken);
    }

    static Nivara.AI.KnnOutlierScoresResult KnnOutlierScoresCore(
        SilkRuntime runtime,
        float[] rowMajor,
        int n,
        int dimension,
        int k,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        float[] values = KnnKthSquaredEuclideanGpu(runtime, rowMajor, n, dimension, k);
        var result = new double[n];
        for (int i = 0; i < n; i++)
            result[i] = values[i];
        return new Nivara.AI.KnnOutlierScoresResult(result);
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

    /// <summary>Frame overload: candidate-vs-members k-NN density test on GPU.</summary>
    public static Nivara.AI.MembershipResult MembershipByKnnDistance(
        SilkRuntime runtime,
        NivaraFrame frame,
        string embeddingColumnName,
        ReadOnlySpan<float> candidate,
        int k = 0,
        double quantile = 0.95,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        float[] memberData = ReadRowMajor(frame, embeddingColumnName, out int memberCount, out int dimension);
        if (memberCount < 2)
            throw new ArgumentException("Membership needs at least two members.", nameof(frame));
        if (candidate.Length == 0)
            throw new ArgumentException("Candidate vector must be non-empty.", nameof(candidate));
        if (candidate.Length != dimension)
            throw new ArgumentException($"Candidate dimension {candidate.Length} does not match member dimension {dimension}.", nameof(candidate));
        if (!IsFinite(candidate))
            throw new ArgumentException("Candidate vector must be finite.", nameof(candidate));
        if (!double.IsFinite(quantile) || quantile < 0d || quantile > 1d)
            throw new ArgumentOutOfRangeException(nameof(quantile), quantile, "Quantile must be finite and in [0, 1].");

        int effectiveK = k == 0 ? Math.Min(10, memberCount - 1) : k;
        if (effectiveK < 1 || effectiveK >= memberCount)
            throw new ArgumentOutOfRangeException(nameof(k), k, "k must satisfy 1 <= k < member count (or 0 for the default).");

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
        cancellationToken.ThrowIfCancellationRequested();
        var (gram, kth) = ComputeGramAndKthCosineGpu(runtime, memberData, n, dimension, effectiveK);
        double[] reference = new double[n];
        for (int i = 0; i < n; i++)
            reference[i] = kth[i];

        var sorted = (double[])reference.Clone();
        Array.Sort(sorted);
        double cutoff = QuantileSorted(sorted, quantile);

        double[] heap = ArrayPool<double>.Shared.Rent(effectiveK);
        try
        {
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

    /// <summary>Frame overload: permutation-calibrated RBF MMD between two frames on GPU.</summary>
    public static Nivara.AI.PopulationShiftResult PopulationShiftRbfMmd(
        SilkRuntime runtime,
        NivaraFrame frameA,
        NivaraFrame frameB,
        string embeddingColumnName = "Embedding",
        double bandwidth = 1.0,
        int permutations = 199,
        int seed = 42,
        double alpha = 0.05,
        Nivara.AI.PopulationShiftLimits? limits = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        float[] a = ReadRowMajor(frameA, embeddingColumnName, out int rowCountA, out int dimensionA);
        float[] b = ReadRowMajor(frameB, embeddingColumnName, out int rowCountB, out int dimensionB);
        if (dimensionA != dimensionB)
            throw new ArgumentException($"Frame A dimension {dimensionA} does not match frame B dimension {dimensionB}.", nameof(frameB));

        ValidatePopulationShiftInputs(rowCountA, rowCountB, nameof(frameA), nameof(frameB), bandwidth, permutations, alpha, limits);
        int n = rowCountA + rowCountB;
        float[] all = new float[n * dimensionA];
        a.CopyTo(all.AsSpan(0, a.Length));
        b.CopyTo(all.AsSpan(a.Length));
        return PopulationShiftRbfMmdCore(runtime, all, rowCountA, rowCountB, dimensionA, bandwidth, permutations, seed, alpha, cancellationToken);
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

        float[] kernel = RbfKernelFromGram(gram, n, bandwidth);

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
    static float[] KnnKthSquaredEuclideanGpu(SilkRuntime runtime, float[] rowMajor, int n, int dimension, int k)
    {
        nint xBuf = 0; nint gBuf = 0; nint outBuf = 0; nint heapBuf = 0;
        try
        {
            xBuf = runtime.Allocate(n * dimension);
            gBuf = runtime.Allocate(n * n);
            outBuf = runtime.Allocate(n);
            heapBuf = runtime.Allocate(n * k);
            runtime.Upload(xBuf, rowMajor);
            SilkLauncher.GemmNt(runtime, xBuf, xBuf, gBuf, n, dimension, n);
            SilkLauncher.KnnKthSquaredEuclideanFromGram(runtime, gBuf, outBuf, heapBuf, n, k);
            runtime.Finish();
            return runtime.Download(outBuf, n);
        }
        finally
        {
            if (heapBuf != 0) runtime.Release(heapBuf);
            if (outBuf != 0) runtime.Release(outBuf);
            if (gBuf != 0) runtime.Release(gBuf);
            if (xBuf != 0) runtime.Release(xBuf);
        }
    }

    static (float[] Gram, float[] Kth) ComputeGramAndKthCosineGpu(SilkRuntime runtime, float[] rowMajor, int n, int dimension, int k)
    {
        nint xBuf = 0; nint gBuf = 0; nint outBuf = 0; nint heapBuf = 0;
        try
        {
            xBuf = runtime.Allocate(n * dimension);
            gBuf = runtime.Allocate(n * n);
            outBuf = runtime.Allocate(n);
            heapBuf = runtime.Allocate(n * k);
            runtime.Upload(xBuf, rowMajor);
            SilkLauncher.GemmNt(runtime, xBuf, xBuf, gBuf, n, dimension, n);
            SilkLauncher.KnnKthCosineDistanceFromGram(runtime, gBuf, outBuf, heapBuf, n, k);
            runtime.Finish();
            return (runtime.Download(gBuf, n * n), runtime.Download(outBuf, n));
        }
        finally
        {
            if (heapBuf != 0) runtime.Release(heapBuf);
            if (outBuf != 0) runtime.Release(outBuf);
            if (gBuf != 0) runtime.Release(gBuf);
            if (xBuf != 0) runtime.Release(xBuf);
        }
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


    static float[] ReadRowMajor(NivaraFrame frame, string embeddingColumnName, out int rowCount, out int dimension)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentException.ThrowIfNullOrWhiteSpace(embeddingColumnName);
        var column = frame.GetColumn<float[]>(embeddingColumnName);
        rowCount = frame.RowCount;
        dimension = 0;
        for (int i = 0; i < rowCount; i++)
        {
            if (column.IsNull(i))
                throw new InvalidOperationException($"Embedding column '{embeddingColumnName}' contains a null at row {i}.");
            var v = column[i];
            if (v is null || v.Length == 0)
                throw new InvalidOperationException($"Embedding column '{embeddingColumnName}' contains an empty vector at row {i}.");
            if (dimension == 0) dimension = v.Length;
            else if (v.Length != dimension)
                throw new InvalidOperationException($"Embedding dimension mismatch at row {i}: expected {dimension}, got {v.Length}.");
        }

        if (dimension == 0)
            throw new InvalidOperationException("No embedding vectors found.");

        var flat = new float[rowCount * dimension];
        for (int i = 0; i < rowCount; i++)
        {
            var v = column[i];
            if (!IsFinite(v))
                throw new InvalidOperationException($"Embedding at row {i} must be finite.");
            Array.Copy(v, 0, flat, i * dimension, dimension);
        }

        return flat;
    }
    static void ValidateGram(ReadOnlySpan<float> gram, int rowCount, string paramName)
    {
        if (rowCount < 1)
            throw new ArgumentOutOfRangeException(nameof(rowCount), rowCount, "Row count must be positive.");
        long expected = (long)rowCount * rowCount;
        if (gram.Length != expected)
            throw new ArgumentException($"Gram length {gram.Length} must equal rowCount*rowCount ({expected}).", paramName);
    }

    static void ValidatePopulationShiftInputs(
        int aCount,
        int bCount,
        string aName,
        string bName,
        double bandwidth,
        int permutations,
        double alpha,
        Nivara.AI.PopulationShiftLimits? limits)
    {
        if (aCount < 2)
            throw new ArgumentException("Population A needs at least two rows.", aName);
        if (bCount < 2)
            throw new ArgumentException("Population B needs at least two rows.", bName);
        if (!double.IsFinite(bandwidth) || bandwidth <= 0d)
            throw new ArgumentOutOfRangeException(nameof(bandwidth), bandwidth, "Bandwidth must be finite and positive.");
        if (permutations < 19)
            throw new ArgumentOutOfRangeException(nameof(permutations), permutations, "Permutations must be at least 19.");
        if (!double.IsFinite(alpha) || alpha <= 0d || alpha >= 1d)
            throw new ArgumentOutOfRangeException(nameof(alpha), alpha, "Alpha must be finite and in (0, 1).");

        var effective = limits ?? new Nivara.AI.PopulationShiftLimits();
        if (effective.MaxRowsPerPopulation < 1)
            throw new ArgumentOutOfRangeException(nameof(limits), effective.MaxRowsPerPopulation, "MaxRowsPerPopulation must be positive.");
        if (effective.MaxCombinedRows < 2)
            throw new ArgumentOutOfRangeException(nameof(limits), effective.MaxCombinedRows, "MaxCombinedRows must be at least 2.");
        long total = (long)aCount + bCount;
        if (total > effective.MaxCombinedRows)
            throw new ArgumentException($"space_rows: combined population has {total} rows; the limit is {effective.MaxCombinedRows}.", bName);
        long cells = total * total;
        if (cells > Array.MaxLength)
            throw new ArgumentException("space_rows: population shift kernel exceeds the array limit.", nameof(limits));
        if (aCount > effective.MaxRowsPerPopulation)
            throw new ArgumentException($"space_rows: population A has {aCount} rows; the per-population limit is {effective.MaxRowsPerPopulation}.", aName);
        if (bCount > effective.MaxRowsPerPopulation)
            throw new ArgumentException($"space_rows: population B has {bCount} rows; the per-population limit is {effective.MaxRowsPerPopulation}.", bName);
    }

    static void ValidateRowMajorShape(ReadOnlySpan<float> rowMajor, int rowCount, int dimension, string paramName)
    {
        if (rowCount < 1)
            throw new ArgumentOutOfRangeException(nameof(rowCount), rowCount, "Row count must be positive.");
        if (dimension < 1)
            throw new ArgumentOutOfRangeException(nameof(dimension), dimension, "Dimension must be positive.");
        long expected = (long)rowCount * dimension;
        if (rowMajor.Length != expected)
            throw new ArgumentException($"Flat vector length {rowMajor.Length} must equal rowCount*dimension ({expected}).", paramName);
    }

    static float[] CopyRowMajorFloat(ReadOnlySpan<float> rowMajor, int rowCount, int dimension, string paramName)
    {
        var copy = new float[rowCount * dimension];
        rowMajor.CopyTo(copy);
        ValidateFinite(copy, rowCount, dimension, paramName);
        return copy;
    }

    static float[] CopyRowMajorFloat(
        IReadOnlyList<ReadOnlyMemory<float>> vectors,
        int dimension,
        string paramName,
        string rowName,
        string dimensionLabel)
    {
        var flat = new float[vectors.Count * dimension];
        CopyRowMajorFloat(vectors, flat, 0, dimension, paramName, rowName, dimensionLabel);
        return flat;
    }

    static void CopyRowMajorFloat(
        IReadOnlyList<ReadOnlyMemory<float>> vectors,
        float[] destination,
        int rowOffset,
        int dimension,
        string paramName,
        string rowName,
        string dimensionLabel)
    {
        for (int i = 0; i < vectors.Count; i++)
        {
            ReadOnlyMemory<float> vector = vectors[i];
            if (vector.Length != dimension)
                throw new ArgumentException($"{rowName} at index {i} has dimension {vector.Length}; {dimensionLabel} {dimension}.", paramName);

            ReadOnlySpan<float> span = vector.Span;
            if (!IsFinite(span))
                throw new ArgumentException($"{rowName} at index {i} must be finite.", paramName);

            span.CopyTo(destination.AsSpan(((rowOffset + i) * dimension), dimension));
        }
    }

    static void ValidateFinite(float[] rowMajor, int rowCount, int dimension, string paramName)
    {
        for (int i = 0; i < rowCount; i++)
        {
            if (!IsFinite(rowMajor.AsSpan(i * dimension, dimension)))
                throw new ArgumentException($"Row at index {i} must be finite.", paramName);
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

    static double QuantileSorted(double[] sorted, double quantile)
    {
        if (sorted.Length == 1)
            return sorted[0];

        double position = quantile * (sorted.Length - 1);
        int lower = (int)Math.Floor(position);
        int upper = (int)Math.Ceiling(position);
        if (lower == upper)
            return sorted[lower];

        double weight = position - lower;
        return sorted[lower] + (sorted[upper] - sorted[lower]) * weight;
    }

    static void SiftUpMax(Span<double> heap, int index)
    {
        while (index > 0)
        {
            int parent = (index - 1) / 2;
            if (heap[index] <= heap[parent])
                return;

            (heap[index], heap[parent]) = (heap[parent], heap[index]);
            index = parent;
        }
    }

    static void SiftDownMax(Span<double> heap, int index, int count)
    {
        while (true)
        {
            int left = index * 2 + 1;
            if (left >= count)
                return;

            int largest = left;
            int right = left + 1;
            if (right < count && heap[right] > heap[left])
                largest = right;

            if (heap[index] >= heap[largest])
                return;

            (heap[index], heap[largest]) = (heap[largest], heap[index]);
            index = largest;
        }
    }

    sealed class Xoshiro256StarStar
    {
        ulong state0;
        ulong state1;
        ulong state2;
        ulong state3;

        public Xoshiro256StarStar(int seed)
        {
            ulong z = unchecked((ulong)(long)seed) + 0x9E3779B97F4A7C15UL;
            state0 = SplitMix64(ref z);
            state1 = SplitMix64(ref z);
            state2 = SplitMix64(ref z);
            state3 = SplitMix64(ref z);
            if ((state0 | state1 | state2 | state3) == 0UL)
                state0 = 1UL;
        }

        public int NextInt(int maxExclusive)
        {
            if (maxExclusive <= 0)
                throw new ArgumentOutOfRangeException(nameof(maxExclusive), maxExclusive, "Upper bound must be positive.");

            ulong limit = ulong.MaxValue - (ulong.MaxValue % (ulong)maxExclusive);
            ulong value;
            do
            {
                value = NextUInt64();
            }
            while (value >= limit);

            return (int)(value % (ulong)maxExclusive);
        }

        public void Shuffle(float[] values)
        {
            for (int i = values.Length - 1; i > 0; i--)
            {
                int j = NextInt(i + 1);
                (values[i], values[j]) = (values[j], values[i]);
            }
        }

        ulong NextUInt64()
        {
            ulong result = RotateLeft(state1 * 5UL, 7) * 9UL;
            ulong t = state1 << 17;
            state2 ^= state0;
            state3 ^= state1;
            state1 ^= state2;
            state0 ^= state3;
            state2 ^= t;
            state3 = RotateLeft(state3, 45);
            return result;
        }

        static ulong SplitMix64(ref ulong state)
        {
            ulong z = state += 0x9E3779B97F4A7C15UL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            return z ^ (z >> 31);
        }

        static ulong RotateLeft(ulong value, int offset)
            => (value << offset) | (value >> (64 - offset));
    }
}







