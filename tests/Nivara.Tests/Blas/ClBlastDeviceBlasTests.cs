using Nivara;
using Nivara.AutoDiff.Operations;
using Nivara.Extensions.Blas;
using NUnit.Framework;

namespace Nivara.Tests.Blas;

[NonParallelizable]
public class ClBlastDeviceBlasTests
{
    [Test]
    public void UseClBlast_MissingDll_IsUnavailable_AndDoesNotChangeHostSpan()
    {
        var before = GemmProviders.Current;
        string missing = Path.GetFullPath(Path.Combine(Path.GetTempPath(), "nivara-missing-clblast-" + Guid.NewGuid().ToString("N") + ".dll"));

        float[] a = [1f, 2f, 3f, 4f];
        float[] b = [1f, 0f, 0f, 1f];
        var host = new float[4];
        GradKernels.MatMulTransposedB(a, b, host, 2, 2, 2);

        ClBlastDeviceBlas? device = NivaraBlas.UseClBlast(missing);

        Assert.That(device, Is.Null);
        Assert.That(ClBlastDeviceBlas.LastDiagnostic, Does.Contain("UNAVAILABLE"));
        Assert.That(ClBlastDeviceBlas.LastDiagnostic, Does.Contain(missing));
        Assert.That(GemmProviders.Current, Is.SameAs(before));

        var after = new float[4];
        GradKernels.MatMulTransposedB(a, b, after, 2, 2, 2);
        Assert.That(after, Is.EqualTo(host));
    }

    [Test]
    public void UseClBlast_BadImage_IsUnavailable()
    {
        string bad = Path.Combine(Path.GetTempPath(), "nivara-bad-clblast-" + Guid.NewGuid().ToString("N") + ".dll");
        File.WriteAllText(bad, "not a native image");
        try
        {
            ClBlastDeviceBlas? device = NivaraBlas.UseClBlast(bad);
            Assert.That(device, Is.Null);
            Assert.That(ClBlastDeviceBlas.LastDiagnostic, Does.Contain("UNAVAILABLE"));
            string diagnostic = ClBlastDeviceBlas.LastDiagnostic ?? "";
            bool namesImage = diagnostic.Contains("BadImageFormatException", StringComparison.Ordinal)
                || diagnostic.Contains(Path.GetFullPath(bad), StringComparison.OrdinalIgnoreCase);
            Assert.That(namesImage, Is.True, diagnostic);
        }
        finally
        {
            File.Delete(bad);
        }
    }

    [Test]
    public void UseClBlast_ThrowOnFailure_ThrowsUnavailable()
    {
        string missing = Path.GetFullPath(Path.Combine(Path.GetTempPath(), "nivara-missing-clblast-" + Guid.NewGuid().ToString("N") + ".dll"));
        InvalidOperationException? thrown = Assert.Throws<InvalidOperationException>(() =>
            NivaraBlas.UseClBlast(o =>
            {
                o.DllPath = missing;
                o.ThrowOnFailure = true;
            }));
        Assert.That(thrown!.Message, Does.Contain("UNAVAILABLE"));
    }

    [Test]
    public void DeviceContracts_HaveNoVendorTypes()
    {
        string path = FindRepoFile(Path.Combine("src", "Nivara", "Device", "DeviceBlasContracts.cs"));
        string text = File.ReadAllText(path);
        Assert.That(text, Does.Not.Contain("OpenCL"));
        Assert.That(text, Does.Not.Contain("CLBlast"));
        Assert.That(text, Does.Not.Contain("cl_mem"));
        Assert.That(text, Does.Not.Contain("Silk"));
    }

    static string FindRepoFile(string relative)
    {
        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        while (dir is not null)
        {
            string candidate = Path.Combine(dir.FullName, relative);
            if (File.Exists(candidate))
                return candidate;
            dir = dir.Parent;
        }
        Assert.Fail($"could not find {relative}");
        return relative;
    }
}

[TestFixture]
[Category("Gpu")]
[NonParallelizable]
public class ClBlastDeviceBlasGpuTests
{
    const double FloatTol = 1e-3;
    const double DoubleTol = 1e-9;

    [Test]
    public void UseClBlast_TransposedBGemm_RejectsNonTransposedReading()
    {
        using ClBlastDeviceBlas gpu = OpenOrIgnore();
        const int m = 4;
        const int k = 6;
        const int n = 5;
        float[] a = Make(m * k, 0.1f, 0.01f);
        float[] b = Make(n * k, 0.2f, -0.02f);
        float[] right = new float[m * n];
        float[] wrong = new float[m * n];
        GemmRef(a, b, right, m, k, n, bTransposed: true);
        GemmRef(a, b, wrong, m, k, n, bTransposed: false);

        float[] actual = RunGemm(gpu, a, b, m, k, n);
        Assert.That(MaxAbs(actual, right), Is.LessThanOrEqualTo(FloatTol));
        Assert.That(MaxAbs(actual, wrong), Is.GreaterThan(FloatTol));
    }

    [Test]
    public void UseClBlast_ProbeShape_MatchesReference_AndIgnoresHostMutation()
    {
        using ClBlastDeviceBlas gpu = OpenOrIgnore();
        const int m = 64;
        const int k = 128;
        const int n = 96;
        float[] a = Make(m * k, 0.01f, 0.0001f);
        float[] b = Make(n * k, 0.02f, -0.00005f);
        float[] expected = new float[m * n];
        GemmRef(a, b, expected, m, k, n, bTransposed: true);

        IDeviceBuffer aBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, a.Length);
        IDeviceBuffer bBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, b.Length);
        IDeviceBuffer cBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, m * n);
        Assert.That(gpu.CopyToDevice(a, aBuf, 0).IsSuccess, Is.True);
        Assert.That(gpu.CopyToDevice(b, bBuf, 0).IsSuccess, Is.True);
        Array.Fill(a, 0f);
        Array.Fill(b, 0f);

        DeviceBlasStatus submitted = gpu.Gemm(aBuf, bBuf, cBuf, new DeviceGemmRequest(
            m, n, k, DeviceBlasTranspose.None, DeviceBlasTranspose.Transpose, k, k, n, 0, 0, 0));
        Assert.That(submitted.IsSuccess, Is.True, submitted.Detail);
        Assert.That(gpu.Queue.Finish().IsSuccess, Is.True);
        float[] actual = new float[m * n];
        Assert.That(gpu.CopyToHost(cBuf, actual, 0).IsSuccess, Is.True);
        Assert.That(MaxAbs(actual, expected), Is.LessThanOrEqualTo(FloatTol));
    }

    [Test]
    public void UseClBlast_Gemv_UsesOutputsByInputs()
    {
        using ClBlastDeviceBlas gpu = OpenOrIgnore();
        const int n = 768;
        const int k = 768;
        float[] a = Make(n * k, 0.01f, 0.0001f);
        float[] x = Make(k, 0.03f, -0.0002f);
        float[] expected = new float[n];
        GemvRef(a, x, expected, n, k);

        IDeviceBuffer aBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, a.Length);
        IDeviceBuffer xBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, x.Length);
        IDeviceBuffer yBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, n);
        gpu.CopyToDevice(a, aBuf, 0);
        gpu.CopyToDevice(x, xBuf, 0);
        DeviceBlasStatus submitted = gpu.Gemv(aBuf, xBuf, yBuf, new DeviceGemvRequest(
            n, k, DeviceBlasTranspose.None, k, 0, 0, 0, 1, 1));
        Assert.That(submitted.IsSuccess, Is.True, submitted.Detail);
        gpu.Queue.Finish();
        float[] actual = new float[n];
        gpu.CopyToHost(yBuf, actual, 0);
        Assert.That(MaxAbs(actual, expected), Is.LessThanOrEqualTo(FloatTol));
    }

    [Test]
    public void UseClBlast_Double_MatchesOrSkipsCapability()
    {
        using ClBlastDeviceBlas gpu = OpenOrIgnore();
        const int m = 32;
        const int k = 64;
        const int n = 48;
        double[] a = MakeDouble(m * k, 0.01, 0.0001);
        double[] b = MakeDouble(n * k, 0.02, -0.00005);
        IDeviceBuffer aBuf = gpu.CreateBuffer(DeviceBlasPrecision.Double, a.Length);
        IDeviceBuffer bBuf = gpu.CreateBuffer(DeviceBlasPrecision.Double, b.Length);
        IDeviceBuffer cBuf = gpu.CreateBuffer(DeviceBlasPrecision.Double, m * n);
        if (!gpu.SupportsDouble)
        {
            DeviceBlasStatus skipped = gpu.Gemm(aBuf, bBuf, cBuf, new DeviceGemmRequest(
                m, n, k, DeviceBlasTranspose.None, DeviceBlasTranspose.Transpose, k, k, n, 0, 0, 0));
            Assert.That(skipped.Code, Is.EqualTo(DeviceBlasStatusCode.UnsupportedCapability));
            Assert.That(skipped.BackendStatus, Is.EqualTo(-2044));
            return;
        }

        gpu.CopyToDevice(a, aBuf, 0);
        gpu.CopyToDevice(b, bBuf, 0);
        DeviceBlasStatus submitted = gpu.Gemm(aBuf, bBuf, cBuf, new DeviceGemmRequest(
            m, n, k, DeviceBlasTranspose.None, DeviceBlasTranspose.Transpose, k, k, n, 0, 0, 0));
        if (submitted.Code == DeviceBlasStatusCode.UnsupportedCapability)
        {
            Assert.That(submitted.BackendStatus, Is.EqualTo(-2044));
            return;
        }
        Assert.That(submitted.IsSuccess, Is.True, submitted.Detail);
        gpu.Queue.Finish();
        double[] actual = new double[m * n];
        gpu.CopyToHost(cBuf, actual, 0);
        double[] expected = new double[m * n];
        GemmRef(a, b, expected, m, k, n, bTransposed: true);
        Assert.That(MaxAbs(actual, expected), Is.LessThanOrEqualTo(DoubleTol));
    }

    [Test]
    public void UseClBlast_DoesNotChangeHostSpanRegistration()
    {
        var before = GemmProviders.Current;
        using ClBlastDeviceBlas gpu = OpenOrIgnore();
        Assert.That(GemmProviders.Current, Is.SameAs(before));
        float[] a = [1f, 2f, 3f, 4f];
        float[] b = [1f, 0f, 0f, 1f];
        var host = new float[4];
        GradKernels.MatMulTransposedB(a, b, host, 2, 2, 2);
        Assert.That(GemmProviders.Current, Is.SameAs(before));
        Assert.That(host[0], Is.EqualTo(1f).Within(1e-6));
        _ = gpu.DeviceName;
    }

    static ClBlastDeviceBlas OpenOrIgnore()
    {
        ClBlastDeviceBlas? gpu = NivaraBlas.UseClBlast();
        if (gpu is null)
            Assert.Ignore(ClBlastDeviceBlas.LastDiagnostic ?? "CLBlast unavailable");
        return gpu!;
    }

    static float[] RunGemm(ClBlastDeviceBlas gpu, float[] a, float[] b, int m, int k, int n)
    {
        IDeviceBuffer aBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, a.Length);
        IDeviceBuffer bBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, b.Length);
        IDeviceBuffer cBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, m * n);
        gpu.CopyToDevice(a, aBuf, 0);
        gpu.CopyToDevice(b, bBuf, 0);
        DeviceBlasStatus status = gpu.Gemm(aBuf, bBuf, cBuf, new DeviceGemmRequest(
            m, n, k, DeviceBlasTranspose.None, DeviceBlasTranspose.Transpose, k, k, n, 0, 0, 0));
        Assert.That(status.IsSuccess, Is.True, status.Detail);
        gpu.Queue.Finish();
        float[] actual = new float[m * n];
        gpu.CopyToHost(cBuf, actual, 0);
        return actual;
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
