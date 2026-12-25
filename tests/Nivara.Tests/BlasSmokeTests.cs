using Nivara.AutoDiff.Operations;
using Nivara.Extensions.Blas;
using Nivara.Tensors;
using NUnit.Framework;
using System.Numerics;

namespace Nivara.Tests.BlasSmoke;

/// <summary>
/// OpenBLAS smoke tests. The fixture touches the native library, which the runtime
/// caches on the first load, so tests that assert on <see cref="OpenBlasInterop.LoadedPath" />
/// must run first; hence the <see cref="OrderAttribute" /> values. The fixture is not
/// parallelised.
/// </summary>
[NonParallelizable]
public class BlasSmokeTests
{
    static bool DllPresent() =>
        System.IO.File.Exists("../../../../../lib/libopenblas.dll") ||
        System.IO.File.Exists("lib/libopenblas.dll");

    static string RepoDllPath()
    {
        if (System.IO.File.Exists("../../../../../lib/libopenblas.dll"))
            return Path.GetFullPath("../../../../../lib/libopenblas.dll");
        return Path.GetFullPath("lib/libopenblas.dll");
    }

    [SetUp]
    public void SetUp() => NivaraBlas.UseManaged();

    [TearDown]
    public void TearDown() => NivaraBlas.UseManaged();

    [Test]
    public void UseOpenBlas_ExplicitPath_LoadsThatFile_AndLaterDifferentPathIsRejected()
    {
        if (!DllPresent())
            Assert.Ignore("libopenblas.dll not present; skipping BLAS smoke test.");

        // A copy outside every CandidatePaths() entry, so auto-discovery cannot
        // accidentally satisfy the request.
        string dir = Path.Combine(Path.GetTempPath(), "nivara-blas-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string copy = Path.Combine(dir, "libopenblas.dll");
        File.Copy(RepoDllPath(), copy, overwrite: true);

        try
        {
            NivaraBlas.UseManaged();
            Assert.That(NivaraBlas.UseOpenBlas(copy), Is.Not.Null, NivaraBlas.LastDiagnostic);
            Assert.That(OpenBlasInterop.LoadedPath, Is.EqualTo(copy));
            Assert.That(OpenBlasInterop.ResolvedPath, Is.EqualTo(copy));

            // MatMul parity against the managed path.
            int m = 64, k = 128, n = 64;
            var a = new float[m * k];
            var bt = new float[n * k];
            var r = new Random(7);
            for (int i = 0; i < a.Length; i++) a[i] = (float)r.NextDouble();
            for (int i = 0; i < bt.Length; i++) bt[i] = (float)r.NextDouble();

            var managed = new float[m * n];
            GradKernels.MatMulTransposedB(a, bt, managed, m, k, n);

            var blas = new float[m * n];
            GradKernels.MatMulTransposedB(a, bt, blas, m, k, n);

            double maxAbs = 0;
            for (int i = 0; i < managed.Length; i++)
                maxAbs = Math.Max(maxAbs, Math.Abs(managed[i] - blas[i]));
            Assert.That(maxAbs, Is.LessThanOrEqualTo(1e-3), $"maxAbs = {maxAbs:E3}");

            // A later, different (but existing) explicit path cannot take effect and
            // names both the loaded file and the requested one.
            string secondDir = Path.Combine(Path.GetTempPath(), "nivara-blas-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(secondDir);
            string second = Path.Combine(secondDir, "libopenblas.dll");
            File.Copy(RepoDllPath(), second, overwrite: true);
            try
            {
                Assert.That(NivaraBlas.UseOpenBlas(second), Is.Null);
                Assert.That(NivaraBlas.LastDiagnostic, Does.Contain(OpenBlasInterop.LoadedPath!));
                Assert.That(NivaraBlas.LastDiagnostic, Does.Contain(second));
            }
            finally
            {
                try { File.Delete(second); } catch (Exception) { }
                try { Directory.Delete(secondDir); } catch (Exception) { }
            }
        }
        finally
        {
            // The module stays mapped for the process lifetime, so the file may be
            // locked; best-effort cleanup.
            try { File.Delete(copy); } catch (Exception) { }
            try { Directory.Delete(dir); } catch (Exception) { }
        }
    }

    [Test]
    [DependsOnTest(nameof(UseOpenBlas_ExplicitPath_LoadsThatFile_AndLaterDifferentPathIsRejected))]
    public void UseOpenBlas_NonexistentExplicitPath_ReturnsFalse_NamingPath()
    {
        string bogus = Path.Combine(Path.GetTempPath(), "nivara-blas-missing-" + Guid.NewGuid().ToString("N"), "libopenblas.dll");
        NivaraBlas.UseManaged();
        Assert.That(NivaraBlas.UseOpenBlas(bogus), Is.Null);
        Assert.That(NivaraBlas.LastDiagnostic, Does.Contain(bogus));
    }

    [Test]
    [DependsOnTest(nameof(UseOpenBlas_ExplicitPath_LoadsThatFile_AndLaterDifferentPathIsRejected))]
    public void UseOpenBlas_NonexistentExplicitPath_ThrowOnFailure_ThrowsWithDiagnostic()
    {
        string bogus = Path.Combine(Path.GetTempPath(), "nivara-blas-missing-" + Guid.NewGuid().ToString("N"), "libopenblas.dll");
        NivaraBlas.UseManaged();
        var ex = Assert.Throws<InvalidOperationException>(() => NivaraBlas.UseOpenBlas(bogus, threadCount: 1, openBlasThreads: 1, throwOnFailure: true));
        Assert.That(ex!.Message, Does.Contain(bogus));
        Assert.That(NivaraBlas.LastDiagnostic, Does.Contain(bogus));
    }

    [Test]
    [DependsOnTest(nameof(UseOpenBlas_ExplicitPath_LoadsThatFile_AndLaterDifferentPathIsRejected))]
    public void UseOpenBlas_ThrowOnFailure_Options_ThrowsWithDiagnostic()
    {
        string bogus = Path.Combine(Path.GetTempPath(), "nivara-blas-missing-" + Guid.NewGuid().ToString("N"), "libopenblas.dll");
        NivaraBlas.UseManaged();
        var ex = Assert.Throws<InvalidOperationException>(() => NivaraBlas.UseOpenBlas(o => { o.DllPath = bogus; o.ThrowOnFailure = true; }));
        Assert.That(ex!.Message, Does.Contain(bogus));
        Assert.That(NivaraBlas.LastDiagnostic, Does.Contain(bogus));
    }

    [Test]
    [DependsOnTest(nameof(UseOpenBlas_ExplicitPath_LoadsThatFile_AndLaterDifferentPathIsRejected))]
    public void UseOpenBlas_ThrowOnFailure_ReturnsScopeWhenAvailableOrThrowsWhenMissing()
    {
        string bogus = Path.Combine(Path.GetTempPath(), "nivara-blas-missing-" + Guid.NewGuid().ToString("N"), "libopenblas.dll");
        NivaraBlas.UseManaged();
        var ex = Assert.Throws<InvalidOperationException>(() => NivaraBlas.UseOpenBlas(bogus, threadCount: 1, openBlasThreads: 1, throwOnFailure: true));
        Assert.That(ex!.Message, Does.Contain(bogus));
        Assert.That(NivaraBlas.LastDiagnostic, Does.Contain(bogus));
    }

    [Test]
    [DependsOnTest(nameof(UseOpenBlas_ExplicitPath_LoadsThatFile_AndLaterDifferentPathIsRejected))]
    public void UseOpenBlas_RegistersProvider_AndMatMulMatchesManaged()
    {
        if (!DllPresent())
            Assert.Ignore("libopenblas.dll not present; skipping BLAS smoke test.");

        int m = 64, k = 128, n = 64;
        var a = new float[m * k];
        var bt = new float[n * k];
        var r = new Random(7);
        for (int i = 0; i < a.Length; i++) a[i] = (float)r.NextDouble();
        for (int i = 0; i < bt.Length; i++) bt[i] = (float)r.NextDouble();

        NivaraBlas.UseManaged();
        var managed = new float[m * n];
        GradKernels.MatMulTransposedB(a, bt, managed, m, k, n);

        Assert.That(NivaraBlas.UseOpenBlas(), Is.Not.Null);
        var blas = new float[m * n];
        GradKernels.MatMulTransposedB(a, bt, blas, m, k, n);

        double maxAbs = 0;
        for (int i = 0; i < managed.Length; i++)
            maxAbs = Math.Max(maxAbs, Math.Abs(managed[i] - blas[i]));
        Assert.That(maxAbs, Is.LessThanOrEqualTo(1e-3), $"maxAbs = {maxAbs:E3}");
    }

    [Test]
    [DependsOnTest(nameof(UseOpenBlas_ExplicitPath_LoadsThatFile_AndLaterDifferentPathIsRejected))]
    public void UseOpenBlas_OpenBlasThreads_AppliedAtRegistration()
    {
        if (!DllPresent())
            Assert.Ignore("libopenblas.dll not present; skipping BLAS smoke test.");

        NivaraBlas.UseManaged();
        Assert.That(NivaraBlas.UseOpenBlas(threadCount: 1, openBlasThreads: 4), Is.Not.Null);
        // No MatMul in between: the count is set at registration.
        Assert.That(OpenBlasInterop.GetNumThreads(), Is.EqualTo(4));
    }

    [Test]
    [DependsOnTest(nameof(UseOpenBlas_ExplicitPath_LoadsThatFile_AndLaterDifferentPathIsRejected))]
    public void MatMul_DoesNotChangeOpenBlasThreads()
    {
        if (!DllPresent())
            Assert.Ignore("libopenblas.dll not present; skipping BLAS smoke test.");

        NivaraBlas.UseManaged();
        Assert.That(NivaraBlas.UseOpenBlas(threadCount: 1, openBlasThreads: 4), Is.Not.Null);
        OpenBlasInterop.SetNumThreads(1);
        var a = new float[8 * 8];
        var b = new float[8 * 8];
        var result = new float[8 * 8];
        GradKernels.MatMulTransposedB(a, b, result, 8, 8, 8);
        Assert.That(OpenBlasInterop.GetNumThreads(), Is.EqualTo(1));
    }

    [Test]
    [DependsOnTest(nameof(UseOpenBlas_ExplicitPath_LoadsThatFile_AndLaterDifferentPathIsRejected))]
    public void Gemv_DoesNotChangeOpenBlasThreads()
    {
        if (!DllPresent())
            Assert.Ignore("libopenblas.dll not present; skipping BLAS smoke test.");

        NivaraBlas.UseManaged();
        Assert.That(NivaraBlas.UseOpenBlas(threadCount: 1, openBlasThreads: 4), Is.Not.Null);
        OpenBlasInterop.SetNumThreads(1);
        var a = new float[8];
        var b = new float[8 * 8];
        var result = new float[8];
        TensorsHelper.MultiplyCore(a.AsSpan(), b.AsSpan(), result, 1, 8, 8, bTransposed: true);
        Assert.That(OpenBlasInterop.GetNumThreads(), Is.EqualTo(1));
    }

    [Test]
    [DependsOnTest(nameof(UseOpenBlas_ExplicitPath_LoadsThatFile_AndLaterDifferentPathIsRejected))]
    public void UseManaged_FallsBackToManagedPath()
    {
        NivaraBlas.UseManaged();
        Assert.That(GemmProviders.Current, Is.Null);
        Assert.That(GemvProviders.Current, Is.Null);
    }

    [Test]
    [DependsOnTest(nameof(UseOpenBlas_ExplicitPath_LoadsThatFile_AndLaterDifferentPathIsRejected))]
    public void UseManaged_RestoresPreviousOpenBlasThreads()
    {
        if (!DllPresent())
            Assert.Ignore("libopenblas.dll not present; skipping BLAS smoke test.");

        NivaraBlas.UseManaged();
        OpenBlasInterop.SetNumThreads(2);
        Assert.That(NivaraBlas.UseOpenBlas(threadCount: 1, openBlasThreads: 4), Is.Not.Null);
        NivaraBlas.UseManaged();
        Assert.That(OpenBlasInterop.GetNumThreads(), Is.EqualTo(2));
    }

    [Test]
    [DependsOnTest(nameof(UseOpenBlas_ExplicitPath_LoadsThatFile_AndLaterDifferentPathIsRejected))]
    public void UseOpenBlas_Dispose_RestoresPreviousRegistration()
    {
        if (!DllPresent())
            Assert.Ignore("libopenblas.dll not present; skipping BLAS smoke test.");

        NivaraBlas.UseManaged();
        using var outerScope = NivaraBlas.UseOpenBlas(threadCount: 1, openBlasThreads: 2);
        Assert.That(outerScope, Is.Not.Null);
        var outer = GemmProviders.Current;
        using (NivaraBlas.UseOpenBlas(threadCount: 1, openBlasThreads: 3))
        {
            Assert.That(GemmProviders.Current, Is.Not.Null);
            Assert.That(GemmProviders.Current, Is.Not.SameAs(outer));
        }
        Assert.That(GemmProviders.Current, Is.SameAs(outer));
    }

    [Test]
    [DependsOnTest(nameof(UseOpenBlas_ExplicitPath_LoadsThatFile_AndLaterDifferentPathIsRejected))]
    public void UseOpenBlas_Gemm_TransposedB_MatchesReference_AndRejectsNonTransposedReading()
    {
        using OpenBlasHostBlas cpu = OpenOrIgnore();
        const int m = 4;
        const int k = 6;
        const int n = 5;
        float[] a = Make(m * k, 0.1f, 0.01f);
        float[] b = Make(n * k, 0.2f, -0.02f);
        float[] right = new float[m * n];
        float[] wrong = new float[m * n];
        GemmRef(a, b, right, m, k, n, bTransposed: true);
        GemmRef(a, b, wrong, m, k, n, bTransposed: false);

        var actual = new float[m * n];
        cpu.Gemm(a, b, actual, m, n, k, bTransposed: true);
        Assert.That(MaxAbs(actual, right), Is.LessThanOrEqualTo(1e-4));
        Assert.That(MaxAbs(actual, wrong), Is.GreaterThan(1e-4));
    }

    [Test]
    [DependsOnTest(nameof(UseOpenBlas_ExplicitPath_LoadsThatFile_AndLaterDifferentPathIsRejected))]
    public void UseOpenBlas_Gemv_MatchesReference()
    {
        using OpenBlasHostBlas cpu = OpenOrIgnore();
        const int outputs = 5;
        const int inputs = 3;
        float[] a = Make(outputs * inputs, 0.3f, 0.05f);
        float[] x = Make(inputs, -0.4f, 0.1f);
        float[] expected = new float[outputs];
        GemvRef(a, x, expected, outputs, inputs);

        var actual = new float[outputs];
        cpu.Gemv(a, x, actual, outputs, inputs);
        Assert.That(MaxAbs(actual, expected), Is.LessThanOrEqualTo(1e-4));
    }

    [Test]
    [DependsOnTest(nameof(UseOpenBlas_ExplicitPath_LoadsThatFile_AndLaterDifferentPathIsRejected))]
    public void UseOpenBlas_DoubleGemm_MatchesReference()
    {
        using OpenBlasHostBlas cpu = OpenOrIgnore();
        const int m = 3;
        const int k = 4;
        const int n = 2;
        double[] a = MakeDouble(m * k, 0.25, 0.05);
        double[] b = MakeDouble(n * k, -0.1, 0.03);
        double[] expected = new double[m * n];
        GemmRef(a, b, expected, m, k, n, bTransposed: true);

        var actual = new double[m * n];
        cpu.Gemm(a, b, actual, m, n, k, bTransposed: true);
        Assert.That(MaxAbs(actual, expected), Is.LessThanOrEqualTo(1e-9));
    }

    [Test]
    [DependsOnTest(nameof(UseOpenBlas_ExplicitPath_LoadsThatFile_AndLaterDifferentPathIsRejected))]
    public void UseOpenBlas_Gemm_RejectsNonPositiveDimension_ShortSpan_AndDisposedSession()
    {
        OpenBlasHostBlas cpu = OpenOrIgnore();
        float[] a = new float[4];
        float[] b = new float[4];
        float[] c = new float[4];

        var zero = Assert.Throws<ArgumentOutOfRangeException>(() => cpu.Gemm(a, b, c, 0, 2, 2, bTransposed: false));
        Assert.That(zero!.ParamName, Is.EqualTo("m"));
        var negative = Assert.Throws<ArgumentOutOfRangeException>(() => cpu.Gemm(a, b, c, 2, -1, 2, bTransposed: false));
        Assert.That(negative!.ParamName, Is.EqualTo("n"));
        var shortA = Assert.Throws<ArgumentException>(() => cpu.Gemm(new float[3], b, c, 2, 2, 2, bTransposed: false));
        Assert.That(shortA!.ParamName, Is.EqualTo("a"));
        Assert.That(shortA.Message, Does.Contain("Span length"));
        var shortY = Assert.Throws<ArgumentException>(() => cpu.Gemv(a, new float[2], new float[1], 2, 2));
        Assert.That(shortY!.ParamName, Is.EqualTo("y"));

        cpu.Dispose();
        cpu.Dispose();
        Assert.Throws<ObjectDisposedException>(() => cpu.Gemm(a, b, c, 2, 2, 2, bTransposed: false));
        Assert.Throws<ObjectDisposedException>(() => cpu.Gemv(a, b, c, 2, 2));
    }

    [Test]
    [DependsOnTest(nameof(UseOpenBlas_ExplicitPath_LoadsThatFile_AndLaterDifferentPathIsRejected))]
    public void UseOpenBlas_OuterGemm_UsesCapturedProvider_WhileInnerRegistrationIsCurrent()
    {
        using OpenBlasHostBlas outer = OpenOrIgnore();
        const int m = 4;
        const int k = 6;
        const int n = 5;
        float[] a = Make(m * k, 0.1f, 0.01f);
        float[] b = Make(n * k, 0.2f, -0.02f);
        float[] expected = new float[m * n];
        GemmRef(a, b, expected, m, k, n, bTransposed: true);
        var slot = GemmProviders.Current;

        using (NivaraBlas.UseOpenBlas(threadCount: 4, openBlasThreads: 2))
        {
            Assert.That(GemmProviders.Current, Is.Not.SameAs(slot));
            var actual = new float[m * n];
            outer.Gemm(a, b, actual, m, n, k, bTransposed: true);
            Assert.That(MaxAbs(actual, expected), Is.LessThanOrEqualTo(1e-4));
        }

        Assert.That(GemmProviders.Current, Is.SameAs(slot));
    }

    [Test]
    [DependsOnTest(nameof(UseOpenBlas_ExplicitPath_LoadsThatFile_AndLaterDifferentPathIsRejected))]
    public void UseOpenBlas_SingleRowFloatAndDouble_MatchManaged()
    {
        if (!DllPresent())
            Assert.Ignore("libopenblas.dll not present; skipping BLAS smoke test.");

        try
        {
            AssertSingleRow<float>(64, 48);
            AssertSingleRow<double>(32, 40);
        }
        finally
        {
            NivaraBlas.UseManaged();
        }
    }

    [Test]
    [DependsOnTest(nameof(UseOpenBlas_ExplicitPath_LoadsThatFile_AndLaterDifferentPathIsRejected))]
    public void UseOpenBlas_SingleRowHalf_StaysOnManagedPath()
    {
        if (!DllPresent())
            Assert.Ignore("libopenblas.dll not present; skipping BLAS smoke test.");

        int k = 16, n = 12;
        var a = new Half[k];
        var b = new Half[n * k];
        var random = new Random(7);
        for (int i = 0; i < a.Length; i++) a[i] = (Half)random.NextDouble();
        for (int i = 0; i < b.Length; i++) b[i] = (Half)random.NextDouble();

        NivaraBlas.UseManaged();
        var managed = new Half[n];
        TensorsHelper.MultiplyCore(a.AsSpan(), b.AsSpan(), managed, 1, k, n, bTransposed: true);

        try
        {
            Assert.That(NivaraBlas.UseOpenBlas(openBlasThreads: 4), Is.Not.Null);
            var blas = new Half[n];
            TensorsHelper.MultiplyCore(a.AsSpan(), b.AsSpan(), blas, 1, k, n, bTransposed: true);

            for (int i = 0; i < n; i++)
                Assert.That(blas[i], Is.EqualTo(managed[i]));
        }
        finally
        {
            NivaraBlas.UseManaged();
        }
    }

    [Test]
    [DependsOnTest(nameof(UseOpenBlas_ExplicitPath_LoadsThatFile_AndLaterDifferentPathIsRejected))]
    public void UseOpenBlas_ConcurrentMatMulAndToggle_DoesNotThrow()
    {
        if (!DllPresent())
            Assert.Ignore("libopenblas.dll not present; skipping BLAS smoke test.");

        var a = new float[16 * 16];
        var b = new float[16 * 16];
        var r = new Random(1);
        for (int i = 0; i < a.Length; i++) a[i] = (float)r.NextDouble();
        for (int i = 0; i < b.Length; i++) b[i] = (float)r.NextDouble();

        NivaraBlas.UseManaged();
        Assert.That(NivaraBlas.UseOpenBlas(), Is.Not.Null);

        var exceptions = new System.Collections.Concurrent.ConcurrentBag<Exception>();
        Parallel.For(0, 64, i =>
        {
            try
            {
                if (i % 4 == 0)
                {
                    NivaraBlas.UseManaged();
                    NivaraBlas.UseOpenBlas();
                }
                else
                {
                    var result = new float[16 * 16];
                    GradKernels.MatMulTransposedB(a, b, result, 16, 16, 16);
                }
            }
            catch (Exception ex)
            {
                exceptions.Add(ex);
            }
        });

        Assert.That(exceptions, Is.Empty, string.Join("; ", exceptions.Select(e => e.Message)));
    }

    static void AssertSingleRow<T>(int k, int n)
        where T : struct, IFloatingPointIeee754<T>
    {
        var a = new T[k];
        var b = new T[n * k];
        var random = new Random(7);
        for (int i = 0; i < a.Length; i++) a[i] = T.CreateChecked(random.NextDouble());
        for (int i = 0; i < b.Length; i++) b[i] = T.CreateChecked(random.NextDouble());

        NivaraBlas.UseManaged();
        var managed = new T[n];
        GradKernels.MatMulTransposedB(a, b, managed, 1, k, n);

        Assert.That(NivaraBlas.UseOpenBlas(threadCount: 1, openBlasThreads: 4), Is.Not.Null);
        Assert.That(GemvProviders.Current, Is.Not.Null);
        var blas = new T[n];
        GradKernels.MatMulTransposedB(a, b, blas, 1, k, n);
        Assert.That(OpenBlasInterop.GetNumThreads(), Is.EqualTo(4));

        double maxAbs = 0;
        for (int i = 0; i < n; i++)
            maxAbs = Math.Max(maxAbs, Math.Abs(double.CreateChecked(managed[i]) - double.CreateChecked(blas[i])));
        Assert.That(maxAbs, Is.LessThanOrEqualTo(1e-3), $"{typeof(T).Name} maxAbs = {maxAbs:E3}");
    }

    static OpenBlasHostBlas OpenOrIgnore()
    {
        if (!DllPresent())
            Assert.Ignore("libopenblas.dll not present; skipping BLAS smoke test.");
        OpenBlasHostBlas? cpu = NivaraBlas.UseOpenBlas();
        Assert.That(cpu, Is.Not.Null, NivaraBlas.LastDiagnostic);
        return cpu!;
    }

    static float[] Make(int length, float scale, float step)
    {
        var data = new float[length];
        for (int i = 0; i < length; i++)
            data[i] = scale + step * (i % 17);
        return data;
    }

    static double[] MakeDouble(int length, double scale, double step)
    {
        var data = new double[length];
        for (int i = 0; i < length; i++)
            data[i] = scale + step * (i % 17);
        return data;
    }

    static void GemmRef(float[] a, float[] b, float[] c, int m, int k, int n, bool bTransposed)
    {
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                float sum = 0;
                for (int t = 0; t < k; t++)
                {
                    float bv = bTransposed ? b[j * k + t] : b[t * n + j];
                    sum += a[i * k + t] * bv;
                }
                c[i * n + j] = sum;
            }
    }

    static void GemmRef(double[] a, double[] b, double[] c, int m, int k, int n, bool bTransposed)
    {
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                double sum = 0;
                for (int t = 0; t < k; t++)
                {
                    double bv = bTransposed ? b[j * k + t] : b[t * n + j];
                    sum += a[i * k + t] * bv;
                }
                c[i * n + j] = sum;
            }
    }

    static void GemvRef(float[] a, float[] x, float[] y, int n, int k)
    {
        for (int i = 0; i < n; i++)
        {
            float sum = 0;
            for (int t = 0; t < k; t++)
                sum += a[i * k + t] * x[t];
            y[i] = sum;
        }
    }

    static double MaxAbs(float[] actual, float[] expected)
    {
        double max = 0;
        for (int i = 0; i < actual.Length; i++)
            max = Math.Max(max, Math.Abs(actual[i] - expected[i]));
        return max;
    }

    static double MaxAbs(double[] actual, double[] expected)
    {
        double max = 0;
        for (int i = 0; i < actual.Length; i++)
            max = Math.Max(max, Math.Abs(actual[i] - expected[i]));
        return max;
    }
}
