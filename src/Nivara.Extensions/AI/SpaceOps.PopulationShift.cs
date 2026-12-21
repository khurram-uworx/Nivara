using System.Buffers;
using System.Numerics.Tensors;

namespace Nivara.AI;

public static partial class SpaceOps
{
    /// <summary>
    /// Permutation-calibrated RBF MMD test between two populations. The p-value is
    /// not <c>P(shifted)</c>. Geometric; not a posterior.
    /// </summary>
    /// <remarks>
    /// The RBF kernel is <c>exp(-0.5 * (distance / bandwidth)^2)</c> over Euclidean
    /// distance. The statistic is the biased quadratic MMD. The permutation
    /// p-value is <c>(1 + exceed) / (permutations + 1)</c>. The seeded generator
    /// matches the reference VDM xoshiro256** stream, so a fixed seed reproduces
    /// the reference permutation sequence. The quadratic reduction uses
    /// <c>TensorPrimitives.Dot</c>; floating-point reductions may differ across
    /// operating systems or architectures per the TensorPrimitives contract, so exact
    /// p-value or effect size can differ at floating-point ties across architectures
    /// while remaining deterministic for a fixed seed on a given runtime.
    /// </remarks>
    /// <param name="a">First population; at least two finite, non-empty vectors.</param>
    /// <param name="b">Second population; at least two finite, non-empty vectors.</param>
    /// <param name="bandwidth">Positive finite RBF bandwidth.</param>
    /// <param name="permutations">Number of permutations; at least 19.</param>
    /// <param name="seed">Seed for the deterministic permutation stream.</param>
    /// <param name="alpha">Significance threshold in (0, 1).</param>
    /// <param name="limits">Optional row limits; defaults to 512 per population / 1024 combined.</param>
    /// <param name="cancellationToken">Cancels kernel construction or permutation evaluation.</param>
    /// <returns>The shift decision, p-value, effect size, and test description.</returns>
    public static PopulationShiftResult PopulationShiftRbfMmd(
        IReadOnlyList<ReadOnlyMemory<float>> a,
        IReadOnlyList<ReadOnlyMemory<float>> b,
        double bandwidth = 1.0,
        int permutations = 199,
        int seed = 42,
        double alpha = 0.05,
        PopulationShiftLimits? limits = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);
        ValidatePopulationShiftInputs(a.Count, b.Count, nameof(a), nameof(b), bandwidth, permutations, alpha, limits);

        int dimensions = a[0].Length;
        if (dimensions < 1)
            throw new ArgumentException("Population vectors must be non-empty.", nameof(a));

        int n = a.Count + b.Count;
        var all = new double[n * dimensions];
        CopyRowMajor(a, all, 0, dimensions, nameof(a), "Population vector", "expected");
        CopyRowMajor(b, all, a.Count, dimensions, nameof(b), "Population vector", "expected");
        return PopulationShiftRbfMmdCore(all, a.Count, b.Count, dimensions, bandwidth, permutations, seed, alpha, cancellationToken);
    }

    /// <summary>
    /// Permutation-calibrated RBF MMD test between two flat row-major populations. The p-value
    /// is not <c>P(shifted)</c>. Geometric; not a posterior.
    /// </summary>
    /// <remarks>
    /// The RBF kernel is <c>exp(-0.5 * (distance / bandwidth)^2)</c> over Euclidean
    /// distance. The statistic is the biased quadratic MMD. The permutation
    /// p-value is <c>(1 + exceed) / (permutations + 1)</c>. The seeded generator
    /// matches the reference VDM xoshiro256** stream, so a fixed seed reproduces
    /// the reference permutation sequence. The quadratic reduction uses
    /// <c>TensorPrimitives.Dot</c>; floating-point reductions may differ across
    /// operating systems or architectures per the TensorPrimitives contract, so exact
    /// p-value or effect size can differ at floating-point ties across architectures
    /// while remaining deterministic for a fixed seed on a given runtime.
    /// </remarks>
    /// <param name="rowMajorA">Flat row-major first population, <paramref name="rowCountA"/> rows of <paramref name="dimension"/> values.</param>
    /// <param name="rowCountA">Number of first-population rows; at least two.</param>
    /// <param name="rowMajorB">Flat row-major second population, <paramref name="rowCountB"/> rows of <paramref name="dimension"/> values.</param>
    /// <param name="rowCountB">Number of second-population rows; at least two.</param>
    /// <param name="dimension">Vector dimension; must be positive.</param>
    /// <param name="bandwidth">Positive finite RBF bandwidth.</param>
    /// <param name="permutations">Number of permutations; at least 19.</param>
    /// <param name="seed">Seed for the deterministic permutation stream.</param>
    /// <param name="alpha">Significance threshold in (0, 1).</param>
    /// <param name="limits">Optional row limits; defaults to 512 per population / 1024 combined.</param>
    /// <param name="cancellationToken">Cancels kernel construction or permutation evaluation.</param>
    /// <returns>The shift decision, p-value, effect size, and test description.</returns>
    public static PopulationShiftResult PopulationShiftRbfMmd(
        ReadOnlySpan<float> rowMajorA,
        int rowCountA,
        ReadOnlySpan<float> rowMajorB,
        int rowCountB,
        int dimension,
        double bandwidth = 1.0,
        int permutations = 199,
        int seed = 42,
        double alpha = 0.05,
        PopulationShiftLimits? limits = null,
        CancellationToken cancellationToken = default)
    {
        ValidatePopulationShiftInputs(rowCountA, rowCountB, nameof(rowCountA), nameof(rowCountB), bandwidth, permutations, alpha, limits);
        ValidateRowMajorShape(rowMajorA, rowCountA, dimension, nameof(rowMajorA));
        ValidateRowMajorShape(rowMajorB, rowCountB, dimension, nameof(rowMajorB));

        int n = rowCountA + rowCountB;
        var all = new double[n * dimension];
        CopyRowMajor(rowMajorA, rowCountA, dimension, all.AsSpan(0, rowCountA * dimension), nameof(rowMajorA));
        CopyRowMajor(rowMajorB, rowCountB, dimension, all.AsSpan(rowCountA * dimension), nameof(rowMajorB));
        return PopulationShiftRbfMmdCore(all, rowCountA, rowCountB, dimension, bandwidth, permutations, seed, alpha, cancellationToken);
    }

    static void ValidatePopulationShiftInputs(
        int aCount,
        int bCount,
        string aParamName,
        string bParamName,
        double bandwidth,
        int permutations,
        double alpha,
        PopulationShiftLimits? limits)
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

        var effectiveLimits = limits ?? new PopulationShiftLimits();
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

    static PopulationShiftResult PopulationShiftRbfMmdCore(
        ReadOnlySpan<double> all,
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
        double[] kernel = ArrayPool<double>.Shared.Rent(n * n);
        double[] scratch = ArrayPool<double>.Shared.Rent(n);
        try
        {
            if (GemmProviders.Current is not null)
            {
                var gramSpan = kernel.AsSpan(0, n * n);
                if (TryFillGramMatrix(all, n, dimension, gramSpan))
                {
                    // Save diagonal before transforming Gram into RBF kernel in place.
                    var diag = scratch.AsSpan(0, n);
                    for (int i = 0; i < n; i++)
                        diag[i] = gramSpan[i * n + i];

                    for (int i = 0; i < n; i++)
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        int rowI = i * n;
                        kernel[rowI + i] = 1d;
                        double gii = diag[i];
                        for (int j = i + 1; j < n; j++)
                        {
                            double distance = Math.Max(0d, gii + diag[j] - 2d * gramSpan[rowI + j]);
                            double scaled = Math.Sqrt(distance) / bandwidth;
                            double value = Math.Exp(-0.5 * scaled * scaled);
                            kernel[rowI + j] = value;
                            kernel[j * n + i] = value;
                        }
                    }
                }
                else
                {
                    FillRbfKernelDefault(all, n, dimension, bandwidth, kernel, cancellationToken);
                }
            }
            else
            {
                FillRbfKernelDefault(all, n, dimension, bandwidth, kernel, cancellationToken);
            }

            var weights = new double[n];
            for (int i = 0; i < n; i++)
                weights[i] = i < aCount ? 1d / aCount : -1d / bCount;

            double observed = Quadratic(kernel, weights, n, scratch);
            var rng = new Xoshiro256StarStar(seed);
            var shuffled = new double[n];
            int exceed = 0;
            for (int permutation = 0; permutation < permutations; permutation++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Array.Copy(weights, shuffled, n);
                rng.Shuffle(shuffled);
                if (Quadratic(kernel, shuffled, n, scratch) >= observed)
                    exceed++;
            }

            double pValue = (1d + exceed) / (permutations + 1d);
            double effectSize = Math.Sqrt(Math.Max(observed, 0d));
            return new PopulationShiftResult(
                pValue <= alpha,
                pValue,
                effectSize,
                permutations,
                bandwidth,
                alpha);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(kernel);
            ArrayPool<double>.Shared.Return(scratch);
        }
    }

    static void FillRbfKernelDefault(
        ReadOnlySpan<double> all,
        int n,
        int dimension,
        double bandwidth,
        double[] kernel,
        CancellationToken cancellationToken)
    {
        var norms = new double[n];
        for (int i = 0; i < n; i++)
            norms[i] = TensorPrimitives.Dot(all.Slice(i * dimension, dimension), all.Slice(i * dimension, dimension));

        for (int i = 0; i < n; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            kernel[i * n + i] = 1d;
            var row = all.Slice(i * dimension, dimension);
            for (int j = i + 1; j < n; j++)
            {
                double distance = Math.Max(
                    0d,
                    norms[i] + norms[j] - 2d * TensorPrimitives.Dot(row, all.Slice(j * dimension, dimension)));
                double scaled = Math.Sqrt(distance) / bandwidth;
                double value = Math.Exp(-0.5 * scaled * scaled);
                kernel[i * n + j] = value;
                kernel[j * n + i] = value;
            }
        }
    }

    internal static double Quadratic(double[] kernel, double[] weights, int n, double[] scratch)
    {
        Span<double> products = scratch.AsSpan(0, n);
        for (int i = 0; i < n; i++)
            products[i] = TensorPrimitives.Dot(kernel.AsSpan(i * n, n), weights);

        return TensorPrimitives.Dot(weights, products);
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

        public void Shuffle(Span<double> items)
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
