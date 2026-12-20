using System.Diagnostics;
using System.Runtime.InteropServices;
using Nivara.AI;
using Nivara.Silk;

namespace Nivara.PerformanceTests;

/// <summary>
/// <c>--spaceops-silk</c>: CPU vs Silk SpaceOps A/B at issue #1903 shapes.
/// Measures GPU Gram+distance/MMD path versus CPU SpaceOps. Human-run only.
/// </summary>
static class SpaceOpsSilkProbe
{
    static readonly int[] Sizes = [512, 1024];
    static readonly int[] Dimensions = [128, 384, 768];
    const int WarmupRounds = 1;
    const int MeasuredRounds = 5;
    const int Permutations = 199;

    public static int Run()
    {
        Console.WriteLine("=== SpaceOps CPU vs Silk (human-run) ===");
        Console.WriteLine($"Runtime: {Environment.Version}  Platform: {RuntimeInformation.OSArchitecture}");
        if (IsDebugBuild())
            Console.WriteLine("WARNING: Debug build - numbers are not representative. Run with -c Release.");
        Console.WriteLine("Shapes: n=512/1024, d=128/384/768 (issue #1903)");
        Console.WriteLine();

        SilkRuntime runtime;
        try
        {
            runtime = new SilkRuntime(enableQueueProfiling: false);
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Silk/OpenCL unavailable: {ex.Message}");
            return 1;
        }

        using (runtime)
        {
            Console.WriteLine($"Device: {runtime.DeviceName}");
            Console.WriteLine();

            foreach (int n in Sizes)
            {
                foreach (int d in Dimensions)
                {
                    RunKnn(runtime, n, d);
                    RunMmd(runtime, n, d);
                    Console.WriteLine();
                }
            }
        }

        return 0;
    }

    static void RunKnn(SilkRuntime runtime, int n, int dimension)
    {
        float[] flat = MakeFlat(n, dimension, seed: 17);
        for (int i = 0; i < WarmupRounds; i++)
        {
            SpaceOps.KnnOutlierScores(flat, n, dimension, k: 5);
            SilkSpaceOps.KnnOutlierScores(runtime, flat, n, dimension, k: 5);
        }

        double cpuMs = MedianMs(MeasuredRounds, () => SpaceOps.KnnOutlierScores(flat, n, dimension, k: 5));
        double gpuMs = MedianMs(MeasuredRounds, () => SilkSpaceOps.KnnOutlierScores(runtime, flat, n, dimension, k: 5));
        Console.WriteLine($"knn    n={n,4} d={dimension,3} cpu={cpuMs,8:F3} ms  silk={gpuMs,8:F3} ms  ratio={cpuMs / Math.Max(gpuMs, 0.001),6:F2}x");
    }

    static void RunMmd(SilkRuntime runtime, int n, int dimension)
    {
        int aCount = n / 2;
        int bCount = n - aCount;
        float[] a = MakeFlat(aCount, dimension, seed: 31);
        float[] b = MakeFlat(bCount, dimension, seed: 37);
        for (int i = 0; i < WarmupRounds; i++)
        {
            SpaceOps.PopulationShiftRbfMmd(a, aCount, b, bCount, dimension, bandwidth: 1.0, permutations: Permutations, seed: 42);
            SilkSpaceOps.PopulationShiftRbfMmd(runtime, a, aCount, b, bCount, dimension, bandwidth: 1.0, permutations: Permutations, seed: 42);
        }

        double cpuMs = MedianMs(MeasuredRounds, () => SpaceOps.PopulationShiftRbfMmd(a, aCount, b, bCount, dimension, bandwidth: 1.0, permutations: Permutations, seed: 42));
        double gpuMs = MedianMs(MeasuredRounds, () => SilkSpaceOps.PopulationShiftRbfMmd(runtime, a, aCount, b, bCount, dimension, bandwidth: 1.0, permutations: Permutations, seed: 42));
        Console.WriteLine($"mmd    n={n,4} d={dimension,3} cpu={cpuMs,8:F3} ms  silk={gpuMs,8:F3} ms  ratio={cpuMs / Math.Max(gpuMs, 0.001),6:F2}x");
    }

    static double MedianMs(int rounds, Action action)
    {
        var samples = new double[rounds];
        for (int i = 0; i < rounds; i++)
        {
            var sw = Stopwatch.StartNew();
            action();
            sw.Stop();
            samples[i] = sw.Elapsed.TotalMilliseconds;
        }

        Array.Sort(samples);
        return samples[samples.Length / 2];
    }

    static float[] MakeFlat(int rows, int dimension, int seed)
    {
        var rng = new Random(seed);
        var result = new float[rows * dimension];
        for (int i = 0; i < result.Length; i++)
            result[i] = (float)((rng.NextDouble() * 2.0) - 1.0);
        return result;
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
