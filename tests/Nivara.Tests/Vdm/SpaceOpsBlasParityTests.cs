using Nivara.AI;
using Nivara.Extensions.Blas;
using NUnit.Framework;

namespace Nivara.Tests.Vdm;

/// <summary>
/// Parity tests for the opt-in BLAS Gram-matrix path in SpaceOps (#1906).
/// Compares the BLAS-registered path against the default scalar path on the same
/// inputs. Requires libopenblas.dll; skipped when absent. Non-parallelizable because
/// BLAS registration is process-wide.
/// </summary>
[NonParallelizable]
public class SpaceOpsBlasParityTests
{
    static bool DllPresent() =>
        System.IO.File.Exists("../../../../../lib/libopenblas.dll") ||
        System.IO.File.Exists("lib/libopenblas.dll");

    [SetUp]
    public void SetUp() => NivaraBlas.UseManaged();

    [TearDown]
    public void TearDown() => NivaraBlas.UseManaged();

    [Test]
    public void KnnOutlierScores_BlasRegistered_MatchesScalarWithinTolerance()
    {
        if (!DllPresent())
            Assert.Ignore("libopenblas.dll not present; skipping BLAS parity test.");

        var vectors = MakeVectors(rows: 128, dimension: 32, seed: 7);

        NivaraBlas.UseManaged();
        var scalar = SpaceOps.KnnOutlierScores(vectors, k: 5);

        Assert.That(NivaraBlas.UseOpenBlas(), Is.Not.Null, NivaraBlas.LastDiagnostic);
        var blas = SpaceOps.KnnOutlierScores(vectors, k: 5);

        AssertParity(scalar.Scores, blas.Scores, tolerance: 1e-9);
    }

    [Test]
    public void KnnOutlierScores_BlasRegistered_K1AndK2_MatchScalar()
    {
        if (!DllPresent())
            Assert.Ignore("libopenblas.dll not present; skipping BLAS parity test.");

        var vectors = MakeVectors(rows: 64, dimension: 16, seed: 11);

        foreach (int k in new[] { 1, 2, 10 })
        {
            NivaraBlas.UseManaged();
            var scalar = SpaceOps.KnnOutlierScores(vectors, k: k);

            Assert.That(NivaraBlas.UseOpenBlas(), Is.Not.Null, NivaraBlas.LastDiagnostic);
            var blas = SpaceOps.KnnOutlierScores(vectors, k: k);

            AssertParity(scalar.Scores, blas.Scores, tolerance: 1e-9, label: $"k={k}");
        }
    }

    [Test]
    public void KnnOutlierScores_AboveMatrixThreshold_BlasRegistered_MatchesScalarExactly()
    {
        if (!DllPresent())
            Assert.Ignore("libopenblas.dll not present; skipping BLAS parity test.");

        // Above PairwiseMatrixThreshold (4096) the implementation stays on the on-the-fly
        // path even when a BLAS provider is registered, so results must be identical.
        var vectors = new ReadOnlyMemory<float>[4097];
        for (int i = 0; i < vectors.Length; i++)
            vectors[i] = new float[] { 1f + i * 0.001f, 2f - i * 0.001f };

        NivaraBlas.UseManaged();
        var scalar = SpaceOps.KnnOutlierScores(vectors, k: 1);

        Assert.That(NivaraBlas.UseOpenBlas(), Is.Not.Null, NivaraBlas.LastDiagnostic);
        var blas = SpaceOps.KnnOutlierScores(vectors, k: 1);

        Assert.That(blas.Scores.Count, Is.EqualTo(scalar.Scores.Count));
        for (int i = 0; i < scalar.Scores.Count; i++)
            Assert.That(blas.Scores[i], Is.EqualTo(scalar.Scores[i]).Within(0d), $"row {i}");
    }

    [Test]
    public void MembershipByKnnDistance_BlasRegistered_MatchesScalarWithinTolerance()
    {
        if (!DllPresent())
            Assert.Ignore("libopenblas.dll not present; skipping BLAS parity test.");

        var members = MakeVectors(rows: 128, dimension: 32, seed: 13);
        float[] candidate = MakeVector(dimension: 32, seed: 99);

        NivaraBlas.UseManaged();
        var scalar = SpaceOps.MembershipByKnnDistance(candidate, members, k: 5, quantile: 0.95);

        Assert.That(NivaraBlas.UseOpenBlas(), Is.Not.Null, NivaraBlas.LastDiagnostic);
        var blas = SpaceOps.MembershipByKnnDistance(candidate, members, k: 5, quantile: 0.95);

        Assert.That(blas.IsMember, Is.EqualTo(scalar.IsMember));
        Assert.That(blas.Distance, Is.EqualTo(scalar.Distance).Within(1e-9));
        Assert.That(blas.ReferenceCutoff, Is.EqualTo(scalar.ReferenceCutoff).Within(1e-9));
        Assert.That(blas.K, Is.EqualTo(scalar.K));
        Assert.That(blas.Quantile, Is.EqualTo(scalar.Quantile));
    }

    [Test]
    public void MembershipByKnnDistance_DefaultK_BlasRegistered_MatchesScalar()
    {
        if (!DllPresent())
            Assert.Ignore("libopenblas.dll not present; skipping BLAS parity test.");

        var members = MakeVectors(rows: 20, dimension: 8, seed: 21);
        float[] candidate = MakeVector(dimension: 8, seed: 22);

        NivaraBlas.UseManaged();
        var scalar = SpaceOps.MembershipByKnnDistance(candidate, members);

        Assert.That(NivaraBlas.UseOpenBlas(), Is.Not.Null, NivaraBlas.LastDiagnostic);
        var blas = SpaceOps.MembershipByKnnDistance(candidate, members);

        Assert.That(blas.IsMember, Is.EqualTo(scalar.IsMember));
        Assert.That(blas.Distance, Is.EqualTo(scalar.Distance).Within(1e-9));
        Assert.That(blas.ReferenceCutoff, Is.EqualTo(scalar.ReferenceCutoff).Within(1e-9));
        Assert.That(blas.K, Is.EqualTo(scalar.K));
    }

    [Test]
    public void PopulationShiftRbfMmd_BlasRegistered_MatchesScalarWithinTolerance()
    {
        if (!DllPresent())
            Assert.Ignore("libopenblas.dll not present; skipping BLAS parity test.");

        var a = MakeVectors(rows: 64, dimension: 16, seed: 31);
        var b = MakeVectors(rows: 64, dimension: 16, seed: 47);

        NivaraBlas.UseManaged();
        var scalar = SpaceOps.PopulationShiftRbfMmd(a, b, bandwidth: 1.0, permutations: 199, seed: 42, alpha: 0.05);

        Assert.That(NivaraBlas.UseOpenBlas(), Is.Not.Null, NivaraBlas.LastDiagnostic);
        var blas = SpaceOps.PopulationShiftRbfMmd(a, b, bandwidth: 1.0, permutations: 199, seed: 42, alpha: 0.05);

        AssertPopulationShiftParity(scalar, blas);
    }

    [Test]
    public void PopulationShiftRbfMmd_IdenticalPopulations_BlasRegistered_MatchesScalar()
    {
        if (!DllPresent())
            Assert.Ignore("libopenblas.dll not present; skipping BLAS parity test.");

        var a = MakeVectors(rows: 32, dimension: 8, seed: 5);
        var b = MakeVectors(rows: 32, dimension: 8, seed: 5);

        NivaraBlas.UseManaged();
        var scalar = SpaceOps.PopulationShiftRbfMmd(a, b, bandwidth: 1.0, permutations: 99, seed: 42, alpha: 0.05);

        Assert.That(NivaraBlas.UseOpenBlas(), Is.Not.Null, NivaraBlas.LastDiagnostic);
        var blas = SpaceOps.PopulationShiftRbfMmd(a, b, bandwidth: 1.0, permutations: 99, seed: 42, alpha: 0.05);

        AssertPopulationShiftParity(scalar, blas);
    }

    static void AssertParity(IReadOnlyList<double> expected, IReadOnlyList<double> actual, double tolerance, string? label = null)
    {
        Assert.That(actual.Count, Is.EqualTo(expected.Count), label);
        for (int i = 0; i < expected.Count; i++)
            Assert.That(actual[i], Is.EqualTo(expected[i]).Within(tolerance), label is null ? $"row {i}" : $"{label} row {i}");
    }

    static void AssertPopulationShiftParity(PopulationShiftResult expected, PopulationShiftResult actual)
    {
        Assert.That(actual.Permutations, Is.EqualTo(expected.Permutations));
        Assert.That(actual.Bandwidth, Is.EqualTo(expected.Bandwidth));
        Assert.That(actual.Alpha, Is.EqualTo(expected.Alpha));
        Assert.That(actual.EffectSize, Is.EqualTo(expected.EffectSize).Within(1e-9));
        Assert.That(actual.PValue, Is.EqualTo(expected.PValue).Within(1e-9));
        Assert.That(actual.Shifted, Is.EqualTo(expected.Shifted));
    }

    static ReadOnlyMemory<float>[] MakeVectors(int rows, int dimension, int seed)
    {
        var random = new Random(seed);
        var vectors = new ReadOnlyMemory<float>[rows];
        for (int i = 0; i < rows; i++)
        {
            var v = new float[dimension];
            for (int d = 0; d < dimension; d++)
                v[d] = (float)(random.NextDouble() * 2.0 - 1.0);
            vectors[i] = v;
        }

        return vectors;
    }

    static float[] MakeVector(int dimension, int seed)
    {
        var random = new Random(seed);
        var v = new float[dimension];
        for (int d = 0; d < dimension; d++)
            v[d] = (float)(random.NextDouble() * 2.0 - 1.0);
        return v;
    }
}
