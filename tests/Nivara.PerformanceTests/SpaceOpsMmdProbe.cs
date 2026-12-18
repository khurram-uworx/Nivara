using System.Buffers;
using System.Diagnostics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;

namespace Nivara.PerformanceTests;

/// <summary>
/// <c>--spaceops-mmd</c>: A/B of the scalar vs TensorPrimitives quadratic form used by
/// <c>SpaceOps.PopulationShiftRbfMmd</c> at n = 512/1024 with 199 permutations.
/// Human-run only.
/// </summary>
static class SpaceOpsMmdProbe
{
    const int Permutations = 199;
    const int WarmupRounds = 2;
    const int MeasuredRounds = 7;
    static readonly int[] Sizes = [512, 1024];
    static double s_sink;

    public static int Run()
    {
        Console.WriteLine("=== SpaceOps PopulationShift MMD quadratic A/B (human-run) ===");
        Console.WriteLine($"Runtime: {Environment.Version}  Platform: {RuntimeInformation.OSArchitecture}");
        if (IsDebugBuild())
            Console.WriteLine("WARNING: Debug build - numbers are not representative. Run with -c Release.");
        Console.WriteLine();

        RunExactTieProbe();
        Console.WriteLine();

        foreach (int n in Sizes)
        {
            int aCount = n / 2;
            double[] kernel = BuildKernel(n, dimensions: 8);
            double[] weights = BuildWeights(n, aCount);
            double[][] permutations = BuildWeightPermutations(weights, n, Permutations, seed: 42);
            double[] simdScratch = ArrayPool<double>.Shared.Rent(n);
            try
            {
                PrintParity(n, kernel, weights, permutations, simdScratch);
                PrintTiming(n, kernel, permutations, simdScratch);
            }
            finally
            {
                ArrayPool<double>.Shared.Return(simdScratch);
            }
        }

        return 0;
    }

    static void RunExactTieProbe()
    {
        const int n = 6;
        double[] kernel = new double[n * n];
        Array.Fill(kernel, 1d);
        double[] weights = BuildWeights(n, aCount: 3);
        double scalar = QuadraticScalar(kernel, weights, n);
        double simd = QuadraticTensorPrimitives(kernel, weights, n, new double[n]);
        Console.WriteLine($"Exact-tie probe (identical 3+3 populations): scalar={scalar:R} simd={simd:R}");
    }

    static void PrintParity(
        int n,
        double[] kernel,
        double[] weights,
        double[][] permutations,
        double[] simdScratch)
    {
        double scalarObserved = QuadraticScalar(kernel, weights, n);
        double simdObserved = QuadraticTensorPrimitives(kernel, weights, n, simdScratch);
        int scalarExceed = 0;
        int simdExceed = 0;
        foreach (double[] perm in permutations)
        {
            if (QuadraticScalar(kernel, perm, n) >= scalarObserved)
                scalarExceed++;
            if (QuadraticTensorPrimitives(kernel, perm, n, simdScratch) >= simdObserved)
                simdExceed++;
        }

        double scalarP = (1d + scalarExceed) / (Permutations + 1d);
        double simdP = (1d + simdExceed) / (Permutations + 1d);
        Console.WriteLine(
            $"Parity n={n}: scalar P={scalarP:F4} simd P={simdP:F4} observed delta={simdObserved - scalarObserved:E3}");
    }

    static void PrintTiming(
        int n,
        double[] kernel,
        double[][] permutations,
        double[] simdScratch)
    {
        for (int r = 0; r < WarmupRounds; r++)
        {
            s_sink += RunScalar(kernel, permutations, n);
            s_sink += RunSimd(kernel, permutations, n, simdScratch);
        }

        double[] scalarTimes = new double[MeasuredRounds];
        double[] simdTimes = new double[MeasuredRounds];
        for (int r = 0; r < MeasuredRounds; r++)
        {
            if ((r & 1) == 0)
            {
                scalarTimes[r] = Measure(() => RunScalar(kernel, permutations, n));
                simdTimes[r] = Measure(() => RunSimd(kernel, permutations, n, simdScratch));
            }
            else
            {
                simdTimes[r] = Measure(() => RunSimd(kernel, permutations, n, simdScratch));
                scalarTimes[r] = Measure(() => RunScalar(kernel, permutations, n));
            }
        }

        double scalarMedian = Median(scalarTimes);
        double simdMedian = Median(simdTimes);
        Console.WriteLine(
            $"Timing n={n}: scalar median={scalarMedian:F2} ms simd median={simdMedian:F2} ms speedup={scalarMedian / simdMedian:F2}x");
    }

    static double Measure(Func<double> operation)
    {
        var stopwatch = Stopwatch.StartNew();
        double result = operation();
        stopwatch.Stop();
        s_sink += result;
        return stopwatch.Elapsed.TotalMilliseconds;
    }

    static double RunScalar(double[] kernel, double[][] permutations, int n)
    {
        double total = 0d;
        foreach (double[] weights in permutations)
            total += QuadraticScalar(kernel, weights, n);

        return total;
    }

    static double RunSimd(double[] kernel, double[][] permutations, int n, double[] scratch)
    {
        double total = 0d;
        foreach (double[] weights in permutations)
            total += QuadraticTensorPrimitives(kernel, weights, n, scratch);

        return total;
    }

    static double QuadraticScalar(double[] kernel, double[] weights, int n)
    {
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

    static double QuadraticTensorPrimitives(double[] kernel, double[] weights, int n, double[] scratch)
    {
        Span<double> products = scratch.AsSpan(0, n);
        for (int i = 0; i < n; i++)
            products[i] = TensorPrimitives.Dot(kernel.AsSpan(i * n, n), weights);

        return TensorPrimitives.Dot(weights, products);
    }

    static double[] BuildWeights(int n, int aCount)
    {
        var weights = new double[n];
        for (int i = 0; i < n; i++)
            weights[i] = i < aCount ? 1d / aCount : -1d / (n - aCount);

        return weights;
    }

    static double[] BuildKernel(int n, int dimensions)
    {
        var rows = new double[n][];
        for (int i = 0; i < n; i++)
        {
            var row = new double[dimensions];
            for (int d = 0; d < dimensions; d++)
                row[d] = ((i * 31 + d * 17) % 97) / 97.0;
            rows[i] = row;
        }

        var norms = new double[n];
        for (int i = 0; i < n; i++)
            norms[i] = TensorPrimitives.Dot(rows[i], rows[i]);

        var kernel = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            kernel[i * n + i] = 1d;
            for (int j = i + 1; j < n; j++)
            {
                double distance = Math.Max(
                    0d,
                    norms[i] + norms[j] - 2d * TensorPrimitives.Dot(rows[i], rows[j]));
                double value = Math.Exp(-0.5 * distance);
                kernel[i * n + j] = value;
                kernel[j * n + i] = value;
            }
        }

        return kernel;
    }

    static double[][] BuildWeightPermutations(double[] weights, int n, int permutations, int seed)
    {
        // Match production permutation stream (xoshiro256** + Fisher-Yates) so timing/parity
        // reflects the real SpaceOps.PopulationShiftRbfMmd path.
        var rng = new Xoshiro256StarStar(seed);
        var result = new double[permutations][];
        for (int p = 0; p < permutations; p++)
        {
            var perm = new double[n];
            Array.Copy(weights, perm, n);
            rng.Shuffle(perm);
            result[p] = perm;
        }

        return result;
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

        public void Shuffle(Span<double> items)
        {
            for (int i = items.Length - 1; i > 0; i--)
            {
                int j = NextInt(i + 1);
                (items[i], items[j]) = (items[j], items[i]);
            }
        }

        int NextInt(int n) => (int)(NextUInt64() % (ulong)n);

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

    static double Median(double[] values)
    {
        var sorted = (double[])values.Clone();
        Array.Sort(sorted);
        return sorted[sorted.Length / 2];
    }

    static bool IsDebugBuild()
    {
#if DEBUG
        return true;
#else
        return false;
#endif
    }
}
