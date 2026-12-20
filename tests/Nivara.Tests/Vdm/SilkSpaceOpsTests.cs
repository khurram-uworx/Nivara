using Nivara.AI;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Vdm;

[TestFixture]
public sealed class SilkSpaceOpsTests
{
    static SilkRuntime CreateRuntimeOrIgnore()
    {
        try
        {
            return new SilkRuntime(enableQueueProfiling: false);
        }
        catch (Exception ex)
        {
            Assert.Ignore($"OpenCL/Silk runtime unavailable: {ex.Message}");
            return null!;
        }
    }

    [Test]
    public void KnnOutlierScores_NullRuntime_ThrowsArgumentNullException()
    {
        var vectors = new ReadOnlyMemory<float>[] { new float[] { 1, 0 }, new float[] { 0, 1 } };
        Assert.Throws<ArgumentNullException>(() => SilkSpaceOps.KnnOutlierScores(null!, vectors));
    }

    [Test]
    public void MembershipByKnnDistance_NullRuntime_ThrowsArgumentNullException()
    {
        var members = new ReadOnlyMemory<float>[] { new float[] { 1, 0 }, new float[] { 0, 1 } };
        Assert.Throws<ArgumentNullException>(() => SilkSpaceOps.MembershipByKnnDistance(null!, new float[] { 1, 0 }, members));
    }

    [Test]
    public void PopulationShiftRbfMmd_NullRuntime_ThrowsArgumentNullException()
    {
        var a = new ReadOnlyMemory<float>[] { new float[] { 0, 0 }, new float[] { 0, 1 } };
        var b = new ReadOnlyMemory<float>[] { new float[] { 1, 0 }, new float[] { 1, 1 } };
        Assert.Throws<ArgumentNullException>(() => SilkSpaceOps.PopulationShiftRbfMmd(null!, a, b));
    }

    [Test]
    [Category("Gpu")]
    public void KnnOutlierScores_ListOverload_MatchesCpuWithinFloat32Bound()
    {
        using var runtime = CreateRuntimeOrIgnore();
        var vectors = MakeVectors(rows: 64, dimension: 16, seed: 7);
        IReadOnlyList<double> cpu = SpaceOps.KnnOutlierScores(vectors, k: 5);
        IReadOnlyList<double> gpu = SilkSpaceOps.KnnOutlierScores(runtime, vectors, k: 5);

        Assert.That(gpu.Count, Is.EqualTo(cpu.Count));
        for (int i = 0; i < cpu.Count; i++)
            AssertClose(gpu[i], cpu[i], 1e-3, 1e-3, $"row {i}");
    }

    [Test]
    [Category("Gpu")]
    public void KnnOutlierScores_FlatOverload_MatchesCpuWithinFloat32Bound()
    {
        using var runtime = CreateRuntimeOrIgnore();
        const int rows = 64;
        const int dimension = 16;
        float[] flat = MakeFlat(rows, dimension, seed: 11);
        IReadOnlyList<double> cpu = SpaceOps.KnnOutlierScores(flat, rows, dimension, k: 3);
        IReadOnlyList<double> gpu = SilkSpaceOps.KnnOutlierScores(runtime, flat, rows, dimension, k: 3);

        Assert.That(gpu.Count, Is.EqualTo(cpu.Count));
        for (int i = 0; i < cpu.Count; i++)
            AssertClose(gpu[i], cpu[i], 1e-3, 1e-3, $"row {i}");
    }

    [Test]
    [Category("Gpu")]
    public void KnnOutlierScores_LargeN_UsesGpu_NoFallback_MatchesCpuWithinFloat32Bound()
    {
        using var runtime = CreateRuntimeOrIgnore();
        const int rows = 4100; // exercises n>4096 path (no CPU fallback)
        const int dimension = 4;
        float[] flat = MakeFlat(rows, dimension, seed: 13);
        IReadOnlyList<double> cpu = SpaceOps.KnnOutlierScores(flat, rows, dimension, k: 5);
        IReadOnlyList<double> gpu = SilkSpaceOps.KnnOutlierScores(runtime, flat, rows, dimension, k: 5);

        Assert.That(gpu.Count, Is.EqualTo(cpu.Count));
        for (int i = 0; i < cpu.Count; i++)
            AssertClose(gpu[i], cpu[i], 1e-3, 1e-3, $"row {i}");
    }

    [Test]
    [Category("Gpu")]
    public void MembershipByKnnDistance_ListOverload_MatchesCpuWithinFloat32Bound()
    {
        using var runtime = CreateRuntimeOrIgnore();
        var members = MakeVectors(rows: 80, dimension: 32, seed: 17);
        float[] candidate = MakeVector(dimension: 32, seed: 99);

        MembershipResult cpu = SpaceOps.MembershipByKnnDistance(candidate, members, k: 5, quantile: 0.95);
        MembershipResult gpu = SilkSpaceOps.MembershipByKnnDistance(runtime, candidate, members, k: 5, quantile: 0.95);

        Assert.That(gpu.K, Is.EqualTo(cpu.K));
        Assert.That(gpu.Quantile, Is.EqualTo(cpu.Quantile));
        AssertClose(gpu.Distance, cpu.Distance, 1e-3, 1e-3, "distance");
        AssertClose(gpu.ReferenceCutoff, cpu.ReferenceCutoff, 1e-3, 1e-3, "cutoff");
        if (Math.Abs(gpu.Distance - gpu.ReferenceCutoff) > 1e-3)
            Assert.That(gpu.IsMember, Is.EqualTo(cpu.IsMember));
    }

    [Test]
    [Category("Gpu")]
    public void MembershipByKnnDistance_FlatOverload_MatchesCpuWithinFloat32Bound()
    {
        using var runtime = CreateRuntimeOrIgnore();
        const int rows = 80;
        const int dimension = 32;
        float[] members = MakeFlat(rows, dimension, seed: 21);
        float[] candidate = MakeVector(dimension, seed: 101);

        MembershipResult cpu = SpaceOps.MembershipByKnnDistance(candidate, members, rows, dimension, k: 5, quantile: 0.90);
        MembershipResult gpu = SilkSpaceOps.MembershipByKnnDistance(runtime, candidate, members, rows, dimension, k: 5, quantile: 0.90);

        AssertClose(gpu.Distance, cpu.Distance, 1e-3, 1e-3, "distance");
        AssertClose(gpu.ReferenceCutoff, cpu.ReferenceCutoff, 1e-3, 1e-3, "cutoff");
        if (Math.Abs(gpu.Distance - gpu.ReferenceCutoff) > 1e-3)
            Assert.That(gpu.IsMember, Is.EqualTo(cpu.IsMember));
    }

    [Test]
    [Category("Gpu")]
    public void PopulationShiftRbfMmd_ListOverload_MatchesCpuWithinFloat32Bound()
    {
        using var runtime = CreateRuntimeOrIgnore();
        var a = MakeVectors(rows: 64, dimension: 16, seed: 31);
        var b = MakeVectors(rows: 64, dimension: 16, seed: 32);

        PopulationShiftResult cpu = SpaceOps.PopulationShiftRbfMmd(a, b, bandwidth: 1.0, permutations: 199, seed: 42, alpha: 0.05);
        PopulationShiftResult gpu = SilkSpaceOps.PopulationShiftRbfMmd(runtime, a, b, bandwidth: 1.0, permutations: 199, seed: 42, alpha: 0.05);

        Assert.That(gpu.Permutations, Is.EqualTo(cpu.Permutations));
        Assert.That(gpu.Bandwidth, Is.EqualTo(cpu.Bandwidth));
        Assert.That(gpu.Alpha, Is.EqualTo(cpu.Alpha));
        AssertClose(gpu.EffectSize, cpu.EffectSize, 1e-3, 1e-3, "effect");
        Assert.That(Math.Abs(gpu.PValue - cpu.PValue), Is.LessThanOrEqualTo(0.10), "p-value (float32 Gram/GEMM vs float64 CPU)");
    }

    [Test]
    [Category("Gpu")]
    public void PopulationShiftRbfMmd_FlatOverload_MatchesCpuWithinFloat32Bound()
    {
        using var runtime = CreateRuntimeOrIgnore();
        const int rowsA = 48;
        const int rowsB = 48;
        const int dimension = 8;
        float[] a = MakeFlat(rowsA, dimension, seed: 41);
        float[] b = MakeFlat(rowsB, dimension, seed: 42);

        PopulationShiftResult cpu = SpaceOps.PopulationShiftRbfMmd(a, rowsA, b, rowsB, dimension, bandwidth: 0.8, permutations: 199, seed: 7, alpha: 0.05);
        PopulationShiftResult gpu = SilkSpaceOps.PopulationShiftRbfMmd(runtime, a, rowsA, b, rowsB, dimension, bandwidth: 0.8, permutations: 199, seed: 7, alpha: 0.05);

        AssertClose(gpu.EffectSize, cpu.EffectSize, 1e-3, 1e-3, "effect");
        Assert.That(Math.Abs(gpu.PValue - cpu.PValue), Is.LessThanOrEqualTo(0.10), "p-value (float32 Gram/GEMM vs float64 CPU)");
    }

    static void AssertClose(double actual, double expected, double relativeTolerance, double absoluteTolerance, string name)
    {
        double delta = Math.Abs(actual - expected);
        double scale = Math.Max(1.0, Math.Abs(expected));
        Assert.That(delta, Is.LessThanOrEqualTo(Math.Max(absoluteTolerance, relativeTolerance * scale)),
            $"{name}: expected {expected} actual {actual} delta {delta}");
    }

    static ReadOnlyMemory<float>[] MakeVectors(int rows, int dimension, int seed)
    {
        var rng = new Random(seed);
        var result = new ReadOnlyMemory<float>[rows];
        for (int i = 0; i < rows; i++)
        {
            var v = new float[dimension];
            for (int d = 0; d < dimension; d++)
                v[d] = (float)((rng.NextDouble() * 2.0) - 1.0);
            result[i] = v;
        }
        return result;
    }

    static float[] MakeFlat(int rows, int dimension, int seed)
    {
        var rng = new Random(seed);
        var result = new float[rows * dimension];
        for (int i = 0; i < result.Length; i++)
            result[i] = (float)((rng.NextDouble() * 2.0) - 1.0);
        return result;
    }

    static float[] MakeVector(int dimension, int seed)
    {
        var rng = new Random(seed);
        var result = new float[dimension];
        for (int i = 0; i < result.Length; i++)
            result[i] = (float)((rng.NextDouble() * 2.0) - 1.0);
        return result;
    }
}

