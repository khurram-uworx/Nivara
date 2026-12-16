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
    /// the reference permutation sequence.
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
        if (a.Count < 2)
            throw new ArgumentException("Population shift needs at least two rows in population A.", nameof(a));
        if (b.Count < 2)
            throw new ArgumentException("Population shift needs at least two rows in population B.", nameof(b));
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

        long total = (long)a.Count + b.Count;
        if (total > effectiveLimits.MaxCombinedRows)
            throw new ArgumentException($"space_rows: combined population has {total} rows; the limit is {effectiveLimits.MaxCombinedRows}.", nameof(b));

        long cells = total * total;
        if (cells > Array.MaxLength)
            throw new ArgumentException("space_rows: population shift kernel exceeds the array limit.", nameof(limits));
        if (a.Count > effectiveLimits.MaxRowsPerPopulation)
            throw new ArgumentException($"space_rows: population A has {a.Count} rows; the per-population limit is {effectiveLimits.MaxRowsPerPopulation}.", nameof(a));
        if (b.Count > effectiveLimits.MaxRowsPerPopulation)
            throw new ArgumentException($"space_rows: population B has {b.Count} rows; the per-population limit is {effectiveLimits.MaxRowsPerPopulation}.", nameof(b));

        int n = (int)total;
        int dimensions = a[0].Length;
        if (dimensions < 1)
            throw new ArgumentException("Population vectors must be non-empty.", nameof(a));

        var all = new double[n][];
        for (int i = 0; i < n; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            bool fromA = i < a.Count;
            var source = fromA ? a[i] : b[i - a.Count];
            var span = source.Span;
            if (span.Length != dimensions)
                throw new ArgumentException($"Population vector dimension {span.Length} at index {i} does not match expected dimension {dimensions}.", fromA ? nameof(a) : nameof(b));
            if (!IsFinite(span))
                throw new ArgumentException($"Population vector at index {i} must be finite.", fromA ? nameof(a) : nameof(b));

            all[i] = ToDouble(span);
        }

        var norms = new double[n];
        for (int i = 0; i < n; i++)
            norms[i] = TensorPrimitives.Dot(all[i], all[i]);

        double[] kernel = ArrayPool<double>.Shared.Rent(n * n);
        try
        {
            for (int i = 0; i < n; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                kernel[i * n + i] = 1d;
                for (int j = i + 1; j < n; j++)
                {
                    double distance = Math.Max(
                        0d,
                        norms[i] + norms[j] - 2d * TensorPrimitives.Dot(all[i], all[j]));
                    double scaled = Math.Sqrt(distance) / bandwidth;
                    double value = Math.Exp(-0.5 * scaled * scaled);
                    kernel[i * n + j] = value;
                    kernel[j * n + i] = value;
                }
            }

            var weights = new double[n];
            for (int i = 0; i < n; i++)
                weights[i] = i < a.Count ? 1d / a.Count : -1d / b.Count;

            double observed = Quadratic(kernel, weights, n);
            var rng = new Xoshiro256StarStar(seed);
            var shuffled = new double[n];
            int exceed = 0;
            for (int permutation = 0; permutation < permutations; permutation++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Array.Copy(weights, shuffled, n);
                rng.Shuffle(shuffled);
                if (Quadratic(kernel, shuffled, n) >= observed)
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
        }
    }

    static double Quadratic(double[] kernel, double[] weights, int n)
    {
        // Keep the scalar accumulation order: TensorPrimitives.Dot's SIMD reduction changes
        // exact-tie results (e.g. identical 3-row populations) and breaks reference parity (#1904).
        double total = 0d;
        for (int i = 0; i < n; i++)
        {
            double acc = 0d;
            int row = i * n;
            for (int j = 0; j < n; j++)
                acc += kernel[row + j] * weights[j];

            total += weights[i] * acc;
        }

        return total;
    }

    /// <summary>
    /// xoshiro256** with SplitMix64 seeding, matching the reference VDM
    /// <c>Rng</c> so a fixed seed reproduces its permutation stream.
    /// </summary>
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
            if (n <= 0)
                throw new ArgumentOutOfRangeException(nameof(n));

            ulong bound = (ulong)n;
            ulong limit = ulong.MaxValue - ulong.MaxValue % bound;
            while (true)
            {
                ulong value = NextUInt64();
                if (value < limit)
                    return (int)(value % bound);
            }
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
            ulong result = RotateLeft(s1 * 5UL, 7) * 9UL;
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
            x += 0x9E3779B97F4A7C15UL;
            ulong z = x;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            return z ^ (z >> 31);
        }

        static ulong RotateLeft(ulong x, int k) => (x << k) | (x >> (64 - k));
    }
}
