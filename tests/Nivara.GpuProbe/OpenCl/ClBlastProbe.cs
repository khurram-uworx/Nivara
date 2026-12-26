using Nivara;
using Nivara.AutoDiff.Operations;
using Nivara.Extensions.Blas;
using System.Diagnostics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using System.Text;

namespace Nivara.GpuProbe.OpenCl;

/// <summary>
/// Standalone CLBlast probe (no Nivara.Silk, no Silk.NET.OpenCL types): discovers an OpenCL GPU via
/// raw P/Invoke to the OpenCL ICD loader, then drives CLBlast GEMM/GEMV through raw P/Invoke to
/// <c>clblast.dll</c>. Purpose: prove CLBlast can be called from .NET on this box (same operation level
/// as OpenBLAS: S/D GEMM + S/D GEMV) and report correctness + timing.
///
/// CLBlast consumes OpenCL objects (<c>cl_mem</c>, <c>cl_command_queue</c>) — a device-buffer API, not
/// the host-span IGemmProvider/IGemvProvider seam used by OpenBLAS — so this probe is intentionally standalone.
/// </summary>
internal static class ClBlastProbe
{
    const string ClBlastDll = "clblast";
    const string OpenClDll = "OpenCL";

    static string? resolvedClBlastPath;

    // OpenCL constants
    const int CL_SUCCESS = 0;
    const ulong CL_DEVICE_TYPE_GPU = 1 << 2;
    const ulong CL_MEM_READ_WRITE = 1 << 0;
    const ulong CL_MEM_READ_ONLY = 1 << 2;
    const ulong CL_MEM_COPY_HOST_PTR = 1 << 5;
    const uint CL_DEVICE_NAME = 0x102B;
    const uint CL_DEVICE_VENDOR = 0x102C;
    const uint CL_DEVICE_VERSION = 0x102F;
    const uint CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004;
    const uint CL_PLATFORM_NAME = 0x0902;

    // CLBlast constants
    const int CLBlastLayoutRowMajor = 101;
    const int CLBlastTransposeNo = 111;
    const int CLBlastTransposeYes = 112;
    const int CLBlastSuccess = 0;

    static ClBlastProbe()
    {
        NativeLibrary.SetDllImportResolver(typeof(ClBlastProbe).Assembly, (libraryName, _, _) =>
        {
            if (!string.Equals(libraryName, ClBlastDll, StringComparison.OrdinalIgnoreCase))
                return IntPtr.Zero;

            if (resolvedClBlastPath is not null && NativeLibrary.TryLoad(resolvedClBlastPath, out nint handle))
                return handle;

            foreach (string candidate in ClBlastCandidatePaths())
            {
                string full = Path.GetFullPath(candidate);
                if (File.Exists(full) && NativeLibrary.TryLoad(full, out nint h))
                {
                    resolvedClBlastPath ??= full;
                    return h;
                }
            }

            return IntPtr.Zero;
        });
    }

    public static int Run(int rounds = 5)
    {
        Console.WriteLine("=== CLBlast probe (raw OpenCL P/Invoke + raw CLBlast P/Invoke) ===");
        Console.WriteLine("  goal: same operation level as OpenBLAS support (S/D GEMM + S/D GEMV), but device-buffer (cl_mem) API");
        Console.WriteLine("  discovery: lib/clblast.dll relative to the executable, then the working directory, then beside the executable.");
        Console.WriteLine("  contract: missing DLL or no OpenCL GPU exits 2 (UNAVAILABLE), not a numeric FAIL.");
        Console.WriteLine("  fp64: CLBlastNoDoublePrecision (-2044) is SKIP, not FAIL. A pass on this device does not mean every device has fp64.");
        Console.WriteLine();

        if (!TryResolveClBlast(out string clblastPath, out string resolveDetail))
        {
            Console.WriteLine($"  CLBlast: UNAVAILABLE - {resolveDetail}");
            Console.WriteLine("  Expected canonical location: lib/clblast.dll (repo root).");
            Console.WriteLine("  Download: https://github.com/CNugteren/CLBlast/releases/tag/1.7.0 (asset CLBlast-1.7.0-windows-x64.7z)");
            return 2;
        }

        Console.WriteLine($"  clblast: {clblastPath}");
        Console.WriteLine($"  {resolveDetail}");

        nint context = 0;
        nint queue = 0;
        try
        {
            if (!TryCreateGpuContext(out context, out queue, out string deviceName, out string vendor, out string deviceVersion, out string platformName, out string clError))
            {
                Console.WriteLine($"  OpenCL GPU: UNAVAILABLE - {clError}");
                return 2;
            }

            Console.WriteLine($"  platform: {platformName}");
            Console.WriteLine($"  device:   {deviceName} ({vendor}) | {deviceVersion}");
            Console.WriteLine();

            int failures = 0;
            int skipped = 0;
            RunCase("sgemm", () => RunSgemm(context, queue, rounds), ref failures, ref skipped);
            RunCase("dgemm", () => RunDgemm(context, queue, rounds), ref failures, ref skipped);
            RunCase("sgemv", () => RunSgemv(context, queue, rounds), ref failures, ref skipped);
            RunCase("dgemv", () => RunDgemv(context, queue, rounds), ref failures, ref skipped);
            MeasureInProcessCache(context, queue);

            Console.WriteLine();
            Console.WriteLine("  --- Nivara-shaped GEMM/GEMV (OpenBLAS call convention) ---");
            Console.WriteLine("  layout: RowMajor=101, NoTrans=111, Trans=112");
            Console.WriteLine("  GEMM: A NoTrans lda=k; B Trans ldb=k (B stored [n,k]); C ldc=n; alpha=1 beta=0");
            Console.WriteLine("  GEMV: NoTrans, A[n,k] lda=k, incX=incY=1 (MultiplyCore aRows==1; n=out, k=in)");
            Console.WriteLine("  timing: cold = first call; steady = median of --rounds after cold.");
            Console.WriteLine("  CLBlast sample is the call through clFinish (upload excluded). OpenBLAS is one host call, threadCount=1, openBlasThreads=1.");
            RunNivaraShapes(context, queue, rounds, ref failures, ref skipped);
            failures += TimeProductSession(rounds);

            Console.WriteLine();
            if (failures == 0)
            {
                Console.WriteLine(skipped == 0
                    ? "  RESULT: PASS (all CLBlast GEMM/GEMV cases correct)"
                    : $"  RESULT: PASS ({skipped} case(s) skipped as unsupported by device; remaining correct)");
                return 0;
            }

            Console.WriteLine($"  RESULT: FAIL ({failures} case(s) failed, {skipped} skipped)");
            return 1;
        }
        catch (DllNotFoundException ex)
        {
            Console.WriteLine($"  UNAVAILABLE (DLL not found): {ex.Message}");
            return 2;
        }
        catch (EntryPointNotFoundException ex)
        {
            Console.WriteLine($"  UNAVAILABLE (entry point): {ex.Message}");
            return 2;
        }
        catch (BadImageFormatException ex)
        {
            Console.WriteLine($"  UNAVAILABLE (bad image): {ex.Message}");
            return 2;
        }
        finally
        {
            if (queue != 0) clReleaseCommandQueue(queue);
            if (context != 0) clReleaseContext(context);
        }
    }

    public static int RunCold(int rounds)
    {
        Console.WriteLine("=== CLBlast process-first cold ===");
        Console.WriteLine("  first CLBlast and OpenBLAS use in this process. No smoke cases, no raw section, no FillCache.");
        Console.WriteLine("  cold is one sample. resident-gemm is transposed-B GEMM with m=1, the single-row GEMV math. It is not a Gemv replacement.");
        using ClBlastDeviceBlas? gpu = NivaraBlas.UseClBlast();
        if (gpu is null)
        {
            Console.WriteLine($"  UNAVAILABLE - {NivaraBlas.LastDiagnostic}");
            return 2;
        }

        Console.WriteLine($"  {NivaraBlas.LastDiagnostic}");
        int failures = 0;
        ColdGemm(gpu, "64x128x96", 64, 128, 96, ref failures);
        ColdGemm(gpu, "8x768x768", 8, 768, 768, ref failures);
        ColdGemm(gpu, "square-256", 256, 256, 256, ref failures);
        ColdGemm(gpu, "square-512", 512, 512, 512, ref failures);
        ColdGemm(gpu, "tall-1024x64", 1024, 1024, 64, ref failures);
        ColdGemv(gpu, rounds, "hidden-768", 768, 768, ref failures);
        ColdGemv(gpu, rounds, "hidden-4096", 4096, 4096, ref failures);
        ColdGemv(gpu, rounds, "vocab-30522x768", 30522, 768, ref failures);
        Console.WriteLine();
        Console.WriteLine(failures == 0
            ? "  RESULT: PASS (process-first cold)"
            : $"  RESULT: FAIL ({failures} check(s) failed)");
        return failures == 0 ? 0 : 1;
    }

    public static int RunCompare(int rounds)
    {
        rounds = Math.Max(1, rounds);
        Console.WriteLine("=== clblast-compare ===");
        Console.WriteLine("  same-host comparison. Not a column on the SimdProbe hybrid table, and not the historical clblast product lines.");
        Console.WriteLine("  legs: managed, OpenBLAS hybrid (threadCount=ProcessorCount, openBlasThreads=1), OpenBLAS 1t, CLBlast resident, CLBlast round-trip.");
        Console.WriteLine("  usage table omits OpenBLAS 1t. Resident excludes the one-time upload and includes Queue.Finish. Round-trip includes upload, call, Finish, and download.");
        Console.WriteLine("  cold is the first timed call of that leg on that shape. It is excluded from the median. Only the first resident submit pays the CLBlast compile; later colds are not process-first. Steady rounds are interleaved and rotate which leg is first.");
        Console.WriteLine("  FillCache is not called. Double is not in this table.");
        Console.WriteLine($"  stopwatch: highResolution={Stopwatch.IsHighResolution} frequency={Stopwatch.Frequency}");
        Console.WriteLine($"  processorCount={Environment.ProcessorCount}  rounds={rounds}");
        PrintPowerStatus();
        Console.WriteLine();

        using ClBlastDeviceBlas? gpu = NivaraBlas.UseClBlast();
        if (gpu is null)
        {
            Console.WriteLine($"  UNAVAILABLE - {NivaraBlas.LastDiagnostic}");
            return 2;
        }

        Console.WriteLine($"  {NivaraBlas.LastDiagnostic}");
        using var slot = new HostSlot();
        if (!slot.OpenBlas(1, out string openBlasError))
        {
            Console.WriteLine($"  UNAVAILABLE - {openBlasError}");
            return 2;
        }

        Console.WriteLine($"  openblas: {NivaraBlas.LastDiagnostic}");
        slot.Managed();

        var rows = new List<CompareRow>();
        int failures = 0;
        failures += CompareGemm(gpu, slot, rounds, rows, "square-256", 256, 256, 256);
        failures += CompareGemm(gpu, slot, rounds, rows, "square-512", 512, 512, 512);
        failures += CompareGemm(gpu, slot, rounds, rows, "tall-1024x64", 1024, 1024, 64);
        failures += CompareGemm(gpu, slot, rounds, rows, "batched-8x768", 8, 768, 768);
        failures += CompareGemv(gpu, slot, rounds, rows, "hidden-768", 768, 768);
        failures += CompareGemv(gpu, slot, rounds, rows, "hidden-4096", 4096, 4096);
        failures += CompareGemv(gpu, slot, rounds, rows, "vocab-30522x768", 30522, 768);

        Console.WriteLine();
        Console.WriteLine("  usage table (steady median (min, max), microseconds). OpenBLAS is hybrid. 1t is omitted here.");
        Console.WriteLine("  | shape | managed | openblas hybrid | clblast resident | clblast round-trip |");
        Console.WriteLine("  |---|---:|---:|---:|---:|");
        foreach (CompareRow row in rows)
        {
            Console.WriteLine($"  | {row.Name} | {FormatStat(row.Managed)} | {FormatStat(row.Hybrid)} | {FormatStat(row.Resident)} | {FormatStat(row.RoundTrip)} |");
            double residentRatio = row.Hybrid.MedianUs > 0 ? row.Resident.MedianUs / row.Hybrid.MedianUs : double.NaN;
            double roundRatio = row.Hybrid.MedianUs > 0 ? row.RoundTrip.MedianUs / row.Hybrid.MedianUs : double.NaN;
            Console.WriteLine($"    ratios vs hybrid: resident={residentRatio:F2} round-trip={roundRatio:F2} (one observation, not a ranking)");
        }

        Console.WriteLine();
        Console.WriteLine(failures == 0
            ? "  RESULT: PASS (clblast-compare)"
            : $"  RESULT: FAIL ({failures} check(s) failed)");
        return failures == 0 ? 0 : 1;
    }

    static int CompareGemm(ClBlastDeviceBlas gpu, HostSlot slot, int rounds, List<CompareRow> rows, string name, int m, int k, int n)
    {
        Console.WriteLine($"  [sgemm {name}] m={m} k={k} n={n} transposed-B");
        float[] a = MakeFloatData(m * k, 0.01f, 0.0001f);
        float[] b = MakeFloatData(n * k, 0.02f, -0.00005f);
        float[] expected = new float[m * n];
        FillExpectedGemm(a, b, expected, m, k, n);
        float[] managed = new float[m * n];
        float[] hybrid = new float[m * n];
        float[] one = new float[m * n];
        float[] round = new float[m * n];
        float[] residentHost = new float[m * n];

        using IDeviceBuffer aBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, a.Length);
        using IDeviceBuffer bBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, b.Length);
        using IDeviceBuffer cBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, m * n);
        string? upload = Status(gpu.CopyToDevice(a, aBuf, 0)) ?? Status(gpu.CopyToDevice(b, bBuf, 0));
        if (upload is not null)
        {
            Console.WriteLine($"    FAIL upload {upload}");
            return 1;
        }

        return CompareLegs(slot, rounds, rows, name, expected, managed, hybrid, one, round, residentHost,
            () => GradKernels.MatMulTransposedB(a, b, managed, m, k, n),
            () => GradKernels.MatMulTransposedB(a, b, hybrid, m, k, n),
            () => GradKernels.MatMulTransposedB(a, b, one, m, k, n),
            () => Status(gpu.Gemm(aBuf, bBuf, cBuf, m, n, k, bTransposed: true)) ?? Status(gpu.Queue.Finish()),
            () => Status(gpu.CopyToDevice(a, aBuf, 0))
                ?? Status(gpu.CopyToDevice(b, bBuf, 0))
                ?? Status(gpu.Gemm(aBuf, bBuf, cBuf, m, n, k, bTransposed: true))
                ?? Status(gpu.Queue.Finish())
                ?? Status(gpu.CopyToHost(cBuf, round, 0)),
            () => Status(gpu.CopyToHost(cBuf, residentHost, 0)));
    }

    static int CompareGemv(ClBlastDeviceBlas gpu, HostSlot slot, int rounds, List<CompareRow> rows, string name, int n, int k)
    {
        Console.WriteLine($"  [sgemv {name}] n={n} k={k} (A[n,k] * x[k]; SimdProbe vocab-768x30522 is this orientation when n=30522)");
        float[] a = MakeFloatData(n * k, 0.01f, 0.0001f);
        float[] x = MakeFloatData(k, 0.03f, -0.0002f);
        float[] expected = new float[n];
        FillExpectedGemv(a, x, expected, n, k);
        float[] managed = new float[n];
        float[] hybrid = new float[n];
        float[] one = new float[n];
        float[] round = new float[n];
        float[] residentHost = new float[n];

        using IDeviceBuffer aBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, a.Length);
        using IDeviceBuffer xBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, x.Length);
        using IDeviceBuffer yBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, n);
        string? upload = Status(gpu.CopyToDevice(a, aBuf, 0)) ?? Status(gpu.CopyToDevice(x, xBuf, 0));
        if (upload is not null)
        {
            Console.WriteLine($"    FAIL upload {upload}");
            return 1;
        }

        return CompareLegs(slot, rounds, rows, name, expected, managed, hybrid, one, round, residentHost,
            () => GradKernels.MatMulTransposedB(x, a, managed, 1, k, n),
            () => GradKernels.MatMulTransposedB(x, a, hybrid, 1, k, n),
            () => GradKernels.MatMulTransposedB(x, a, one, 1, k, n),
            () => Status(gpu.Gemv(aBuf, xBuf, yBuf, n, k)) ?? Status(gpu.Queue.Finish()),
            () => Status(gpu.CopyToDevice(a, aBuf, 0))
                ?? Status(gpu.CopyToDevice(x, xBuf, 0))
                ?? Status(gpu.Gemv(aBuf, xBuf, yBuf, n, k))
                ?? Status(gpu.Queue.Finish())
                ?? Status(gpu.CopyToHost(yBuf, round, 0)),
            () => Status(gpu.CopyToHost(yBuf, residentHost, 0)));
    }

    static int CompareLegs(
        HostSlot slot,
        int rounds,
        List<CompareRow> rows,
        string name,
        float[] expected,
        float[] managed,
        float[] hybrid,
        float[] one,
        float[] round,
        float[] residentHost,
        Action managedCall,
        Action hybridCall,
        Action oneCall,
        Func<string?> residentCall,
        Func<string?> roundCall,
        Func<string?> readResident)
    {
        const int Legs = 5;
        var cold = new double[Legs];
        var steady = new double[Legs][];
        for (int leg = 0; leg < Legs; leg++)
            steady[leg] = new double[rounds];

        for (int leg = 0; leg < Legs; leg++)
        {
            if (!PrepareLeg(slot, leg, out string prepareError))
            {
                Console.WriteLine($"    FAIL prepare leg={leg} {prepareError}");
                return 1;
            }

            if (!TimeCall(leg, managedCall, hybridCall, oneCall, residentCall, roundCall, out cold[leg], out string error))
            {
                Console.WriteLine($"    FAIL cold leg={LegName(leg)} {error}");
                return 1;
            }

            if (leg == 3)
            {
                string? read = readResident();
                if (read is not null)
                {
                    Console.WriteLine($"    FAIL resident readback {read}");
                    return 1;
                }
            }
        }

        float[][] actual = [managed, hybrid, one, residentHost, round];
        for (int leg = 0; leg < Legs; leg++)
        {
            double maxAbs = MaxAbsDiff(actual[leg], expected);
            bool ok = maxAbs <= FloatTol;
            Console.WriteLine($"    check {LegName(leg)}: maxAbs={maxAbs:G6} {(ok ? "PASS" : "FAIL")} (tol={FloatTol:G1})");
            if (!ok)
                return 1;
        }

        for (int roundIndex = 0; roundIndex < rounds; roundIndex++)
        {
            for (int step = 0; step < Legs; step++)
            {
                int leg = (roundIndex + step) % Legs;
                if (!PrepareLeg(slot, leg, out string prepareError))
                {
                    Console.WriteLine($"    FAIL prepare leg={LegName(leg)} {prepareError}");
                    return 1;
                }

                if (!TimeCall(leg, managedCall, hybridCall, oneCall, residentCall, roundCall, out steady[leg][roundIndex], out string error))
                {
                    Console.WriteLine($"    FAIL steady leg={LegName(leg)} round={roundIndex} {error}");
                    return 1;
                }
            }
        }

        var stats = new SampleStat[Legs];
        var line = new StringBuilder();
        line.Append("    cold");
        for (int leg = 0; leg < Legs; leg++)
            line.Append($" {LegName(leg)}={cold[leg]:F1}");
        Console.WriteLine(line);
        line.Clear();
        line.Append($"    steady n={rounds}");
        for (int leg = 0; leg < Legs; leg++)
        {
            stats[leg] = SampleStat.From(steady[leg]);
            line.Append($" {LegName(leg)}={FormatStat(stats[leg])}");
        }

        Console.WriteLine(line);
        rows.Add(new CompareRow(name, stats[0], stats[1], stats[2], stats[3], stats[4]));
        return 0;
    }

    static string FormatStat(SampleStat stat) => $"{stat.MedianUs:F1} ({stat.Min:F1}, {stat.Max:F1})";

    static bool PrepareLeg(HostSlot slot, int leg, out string error)
    {
        error = "";
        if (leg == 0)
        {
            slot.Managed();
            return true;
        }

        if (leg == 1)
            return slot.OpenBlas(Environment.ProcessorCount, out error);
        if (leg == 2)
            return slot.OpenBlas(1, out error);
        return true;
    }

    static bool TimeCall(
        int leg,
        Action managedCall,
        Action hybridCall,
        Action oneCall,
        Func<string?> residentCall,
        Func<string?> roundCall,
        out double microseconds,
        out string error)
    {
        var sw = Stopwatch.StartNew();
        if (leg == 0)
        {
            managedCall();
            error = "";
        }
        else if (leg == 1)
        {
            hybridCall();
            error = "";
        }
        else if (leg == 2)
        {
            oneCall();
            error = "";
        }
        else if (leg == 3)
            error = residentCall() ?? "";
        else
            error = roundCall() ?? "";

        microseconds = sw.Elapsed.TotalMicroseconds;
        return error.Length == 0;
    }

    static string LegName(int leg) => leg switch
    {
        0 => "managed",
        1 => "openblas-hybrid",
        2 => "openblas-1t",
        3 => "resident",
        _ => "round-trip",
    };

    static void PrintPowerStatus()
    {
        if (!GetSystemPowerStatus(out SystemPowerStatus power))
        {
            Console.WriteLine("  power: UNAVAILABLE");
            return;
        }

        string ac = power.AcLineStatus switch
        {
            0 => "offline",
            1 => "online",
            _ => "unknown",
        };
        Console.WriteLine($"  power: ac={ac} ({power.AcLineStatus}) batteryFlag={power.BatteryFlag} batteryPercent={power.BatteryLifePercent}");
    }

    sealed class HostSlot : IDisposable
    {
        OpenBlasHostBlas? scope;

        public void Managed()
        {
            scope?.Dispose();
            scope = null;
            NivaraBlas.UseManaged();
        }

        public bool OpenBlas(int threadCount, out string error)
        {
            scope?.Dispose();
            scope = NivaraBlas.UseOpenBlas(threadCount: threadCount, openBlasThreads: 1);
            error = scope is null ? NivaraBlas.LastDiagnostic ?? "OpenBLAS unavailable" : "";
            return scope is not null;
        }

        public void Dispose()
        {
            scope?.Dispose();
            scope = null;
        }
    }

    readonly record struct SampleStat(double MedianUs, double Min, double Max)
    {
        public static SampleStat From(double[] samples)
        {
            double median = Median(samples);
            return new SampleStat(median, samples[0], samples[^1]);
        }
    }

    readonly record struct CompareRow(string Name, SampleStat Managed, SampleStat Hybrid, SampleStat OneThread, SampleStat Resident, SampleStat RoundTrip);

    static void ColdGemm(ClBlastDeviceBlas gpu, string name, int m, int k, int n, ref int failures)
    {
        Console.WriteLine($"  [sgemm {name} transposed-B] m={m} k={k} n={n}");
        float[] a = MakeFloatData(m * k, 0.01f, 0.0001f);
        float[] b = MakeFloatData(n * k, 0.02f, -0.00005f);
        float[] managedC = new float[m * n];
        float[] openC = new float[m * n];
        float[] hostC = new float[m * n];
        PrintColdHost("managed", () => GradKernels.MatMulTransposedB(a, b, managedC, m, k, n), ref failures);
        PrintColdOpenBlas(() => GradKernels.MatMulTransposedB(a, b, openC, m, k, n), ref failures);

        using IDeviceBuffer aBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, a.Length);
        using IDeviceBuffer bBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, b.Length);
        using IDeviceBuffer cBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, m * n);
        string? upload = Status(gpu.CopyToDevice(a, aBuf, 0)) ?? Status(gpu.CopyToDevice(b, bBuf, 0));
        if (upload is not null)
        {
            Console.WriteLine($"    resident: FAIL {upload}");
            failures++;
            return;
        }

        if (!TimeOnce(() => Status(gpu.Gemm(aBuf, bBuf, cBuf, m, n, k, bTransposed: true)) ?? Status(gpu.Queue.Finish()), out double coldUs, out string error))
        {
            Console.WriteLine($"    resident: FAIL {error}");
            failures++;
            return;
        }

        Console.WriteLine($"    resident: cold={coldUs:F0} us (process-first, upload excluded, finish included)");
        if ((Status(gpu.CopyToHost(cBuf, hostC, 0)) ?? "") is { Length: > 0 } read)
        {
            Console.WriteLine($"    product check: FAIL {read}");
            failures++;
            return;
        }

        float[] expected = new float[m * n];
        FillExpectedGemm(a, b, expected, m, k, n);
        CheckHost("product", hostC, expected, a, b, m, k, n, transposedLayout: true, ref failures);
    }

    static void ColdGemv(ClBlastDeviceBlas gpu, int rounds, string name, int n, int k, ref int failures)
    {
        Console.WriteLine($"  [sgemv {name}] n={n} k={k} (A[n,k] * x[k])");
        float[] a = MakeFloatData(n * k, 0.01f, 0.0001f);
        float[] x = MakeFloatData(k, 0.03f, -0.0002f);
        float[] managedY = new float[n];
        float[] openY = new float[n];
        float[] hostY = new float[n];
        float[] gemmY = new float[n];
        PrintColdHost("managed", () => GradKernels.MatMulTransposedB(x, a, managedY, 1, k, n), ref failures);
        using (OpenBlasHostBlas? blas = NivaraBlas.UseOpenBlas(threadCount: 1, openBlasThreads: 1))
        {
            if (blas is null)
            {
                Console.WriteLine($"    openblas: UNAVAILABLE - {NivaraBlas.LastDiagnostic}");
            }
            else
            {
                if (!TimeOnce(() =>
                {
                    GradKernels.MatMulTransposedB(x, a, openY, 1, k, n);
                    return null;
                }, out double openColdUs, out string openColdError))
                {
                    Console.WriteLine($"    openblas: FAIL {openColdError}");
                    failures++;
                }
                else
                {
                    Console.WriteLine($"    openblas: cold={openColdUs:F0} us (process-first, threadCount=1, openBlasThreads=1)");
                }

                bool openSteady = TryTime(rounds, () =>
                {
                    GradKernels.MatMulTransposedB(x, a, openY, 1, k, n);
                    return null;
                }, out _, out double openSteadyUs, out string openError);
                if (!openSteady)
                {
                    Console.WriteLine($"    openblas-steady: FAIL {openError}");
                    failures++;
                }
                else
                {
                    Console.WriteLine($"    openblas-steady: steady={openSteadyUs:F1} us (n={Math.Max(1, rounds)}, same scope, threadCount=1, openBlasThreads=1)");
                }
            }
        }

        using IDeviceBuffer aBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, a.Length);
        using IDeviceBuffer xBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, x.Length);
        using IDeviceBuffer yBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, n);
        string? upload = Status(gpu.CopyToDevice(a, aBuf, 0)) ?? Status(gpu.CopyToDevice(x, xBuf, 0));
        if (upload is not null)
        {
            Console.WriteLine($"    resident: FAIL {upload}");
            failures++;
            return;
        }

        if (!TimeOnce(() => Status(gpu.Gemv(aBuf, xBuf, yBuf, n, k)) ?? Status(gpu.Queue.Finish()), out double coldUs, out string error))
        {
            Console.WriteLine($"    resident: FAIL {error}");
            failures++;
            return;
        }

        Console.WriteLine($"    resident: cold={coldUs:F0} us (process-first Gemv, upload excluded, finish included)");
        bool gemmOk = TryTime(rounds, () =>
            Status(gpu.Gemm(xBuf, aBuf, yBuf, 1, n, k, bTransposed: true)) ?? Status(gpu.Queue.Finish()),
            out double gemmCold, out double gemmSteady, out string gemmError);
        PrintColumn("resident-gemm", gemmOk, gemmCold, gemmSteady, rounds, "m=1 transposed-B, upload excluded, finish included; cold is the first GEMM, after Gemv", gemmError);
        if (!gemmOk)
        {
            failures++;
            return;
        }

        if ((Status(gpu.CopyToHost(yBuf, gemmY, 0)) ?? "") is { Length: > 0 } read)
        {
            Console.WriteLine($"    resident-gemm check: FAIL {read}");
            failures++;
            return;
        }

        float[] expected = new float[n];
        FillExpectedGemv(a, x, expected, n, k);
        CheckHost("resident-gemm", gemmY, expected, a, x, n, k, gemmN: 0, transposedLayout: false, ref failures);
        if ((Status(gpu.Gemv(aBuf, xBuf, yBuf, n, k)) ?? Status(gpu.Queue.Finish()) ?? Status(gpu.CopyToHost(yBuf, hostY, 0)) ?? "") is { Length: > 0 } gemvRead)
        {
            Console.WriteLine($"    product check: FAIL {gemvRead}");
            failures++;
            return;
        }

        CheckHost("product", hostY, expected, a, x, n, k, gemmN: 0, transposedLayout: false, ref failures);
    }

    static void PrintColdHost(string name, Action call, ref int failures)
    {
        NivaraBlas.UseManaged();
        if (!TimeOnce(() =>
        {
            call();
            return null;
        }, out double us, out string error))
        {
            Console.WriteLine($"    {name}: FAIL {error}");
            failures++;
            return;
        }

        Console.WriteLine($"    {name}: cold={us:F0} us (process-first, no host provider)");
    }

    static bool PrintColdOpenBlas(Action call, ref int failures)
    {
        using OpenBlasHostBlas? blas = NivaraBlas.UseOpenBlas(threadCount: 1, openBlasThreads: 1);
        if (blas is null)
        {
            Console.WriteLine($"    openblas: UNAVAILABLE - {NivaraBlas.LastDiagnostic}");
            return false;
        }

        if (!TimeOnce(() =>
        {
            call();
            return null;
        }, out double us, out string error))
        {
            Console.WriteLine($"    openblas: FAIL {error}");
            failures++;
            return false;
        }

        Console.WriteLine($"    openblas: cold={us:F0} us (process-first, threadCount=1, openBlasThreads=1)");
        return true;
    }

    static int TimeProductSession(int rounds)
    {
        Console.WriteLine();
        Console.WriteLine("  --- product API vs host-span vs managed ---");
        Console.WriteLine("  four lines per float probe shape. cold is the first sample of that line. steady is the median of --rounds after that cold.");
        Console.WriteLine("  order: managed, openblas, resident, round-trip. Round-trip cold is after resident, so it is not a second kernel compile.");
        Console.WriteLine("  resident: Gemm/Gemv + Queue.Finish. Upload is not inside either sample.");
        Console.WriteLine("  round-trip: CopyToDevice + that call + Queue.Finish + CopyToHost. Each sample includes the copies.");
        Console.WriteLine("  openblas: GradKernels.MatMulTransposedB while UseOpenBlas(threadCount=1, openBlasThreads=1) is held.");
        Console.WriteLine("  managed: the same GradKernels call after UseManaged. No host-span provider.");
        Console.WriteLine("  The raw section above may already have compiled the CLBlast kernel and called OpenBLAS. This is not a speed claim.");
        Console.WriteLine("  Double is not in this table. The raw section remains the -2044 capability skip. FillCache is not called.");

        using ClBlastDeviceBlas? gpu = NivaraBlas.UseClBlast();
        if (gpu is null)
        {
            Console.WriteLine($"  UNAVAILABLE - {NivaraBlas.LastDiagnostic}");
            return 0;
        }

        Console.WriteLine($"  {NivaraBlas.LastDiagnostic}");
        int failures = 0;
        TimeProductGemm(gpu, rounds, "64x128x96", 64, 128, 96, ref failures);
        TimeProductGemm(gpu, rounds, "8x768x768", 8, 768, 768, ref failures);
        TimeProductGemm(gpu, rounds, "square-256", 256, 256, 256, ref failures);
        TimeProductGemm(gpu, rounds, "square-512", 512, 512, 512, ref failures);
        TimeProductGemm(gpu, rounds, "tall-1024x64", 1024, 1024, 64, ref failures);
        TimeProductGemv(gpu, rounds, "hidden-768", 768, 768, ref failures);
        TimeProductGemv(gpu, rounds, "hidden-4096", 4096, 4096, ref failures);
        TimeProductGemv(gpu, rounds, "vocab-30522x768", 30522, 768, ref failures);
        return failures;
    }

    static void TimeProductGemm(ClBlastDeviceBlas gpu, int rounds, string name, int m, int k, int n, ref int failures)
    {
        Console.WriteLine($"  [sgemm {name} transposed-B] m={m} k={k} n={n}");
        float[] a = MakeFloatData(m * k, 0.01f, 0.0001f);
        float[] b = MakeFloatData(n * k, 0.02f, -0.00005f);
        float[] managedC = new float[m * n];
        float[] openC = new float[m * n];
        float[] hostC = new float[m * n];

        NivaraBlas.UseManaged();
        bool managedOk = TryTime(rounds, () =>
        {
            GradKernels.MatMulTransposedB(a, b, managedC, m, k, n);
            return null;
        }, out double managedCold, out double managedSteady, out string managedError);
        PrintColumn("managed", managedOk, managedCold, managedSteady, rounds, "no host provider", managedError);
        if (!managedOk)
            failures++;

        bool openBlas = false;
        using (OpenBlasHostBlas? blas = NivaraBlas.UseOpenBlas(threadCount: 1, openBlasThreads: 1))
        {
            if (blas is null)
            {
                Console.WriteLine($"    openblas: UNAVAILABLE - {NivaraBlas.LastDiagnostic}");
            }
            else
            {
                openBlas = true;
                bool openOk = TryTime(rounds, () =>
                {
                    GradKernels.MatMulTransposedB(a, b, openC, m, k, n);
                    return null;
                }, out double openCold, out double openSteady, out string openError);
                PrintColumn("openblas", openOk, openCold, openSteady, rounds, "threadCount=1, openBlasThreads=1", openError);
                if (!openOk)
                    failures++;
            }
        }

        using IDeviceBuffer aBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, a.Length);
        using IDeviceBuffer bBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, b.Length);
        using IDeviceBuffer cBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, m * n);
        string? upload = Status(gpu.CopyToDevice(a, aBuf, 0)) ?? Status(gpu.CopyToDevice(b, bBuf, 0));
        if (upload is not null)
        {
            Console.WriteLine($"    resident: FAIL {upload}");
            Console.WriteLine($"    round-trip: FAIL {upload}");
            failures++;
            return;
        }

        bool residentOk = TryTime(rounds, () =>
            Status(gpu.Gemm(aBuf, bBuf, cBuf, m, n, k, bTransposed: true)) ?? Status(gpu.Queue.Finish()),
            out double residentCold, out double residentSteady, out string residentError);
        PrintColumn("resident", residentOk, residentCold, residentSteady, rounds, "upload excluded, finish included", residentError);
        if (!residentOk)
            failures++;

        bool roundOk = TryTime(rounds, () =>
            Status(gpu.CopyToDevice(a, aBuf, 0))
            ?? Status(gpu.CopyToDevice(b, bBuf, 0))
            ?? Status(gpu.Gemm(aBuf, bBuf, cBuf, m, n, k, bTransposed: true))
            ?? Status(gpu.Queue.Finish())
            ?? Status(gpu.CopyToHost(cBuf, hostC, 0)),
            out double roundCold, out double roundSteady, out string roundError);
        PrintColumn("round-trip", roundOk, roundCold, roundSteady, rounds, "upload + call + download", roundError);
        if (!roundOk)
        {
            failures++;
            return;
        }

        float[] expected = new float[m * n];
        FillExpectedGemm(a, b, expected, m, k, n);
        CheckHost("product", hostC, expected, a, b, m, k, n, transposedLayout: true, ref failures);
        if (managedOk)
            CheckHost("managed", managedC, expected, a, b, m, k, n, transposedLayout: false, ref failures);
        if (openBlas)
            CheckHost("openblas", openC, expected, a, b, m, k, n, transposedLayout: false, ref failures);
    }

    static void TimeProductGemv(ClBlastDeviceBlas gpu, int rounds, string name, int n, int k, ref int failures)
    {
        Console.WriteLine($"  [sgemv {name}] n={n} k={k} (A[n,k] * x[k])");
        float[] a = MakeFloatData(n * k, 0.01f, 0.0001f);
        float[] x = MakeFloatData(k, 0.03f, -0.0002f);
        float[] managedY = new float[n];
        float[] openY = new float[n];
        float[] hostY = new float[n];

        NivaraBlas.UseManaged();
        bool managedOk = TryTime(rounds, () =>
        {
            GradKernels.MatMulTransposedB(x, a, managedY, 1, k, n);
            return null;
        }, out double managedCold, out double managedSteady, out string managedError);
        PrintColumn("managed", managedOk, managedCold, managedSteady, rounds, "no host provider", managedError);
        if (!managedOk)
            failures++;

        bool openBlas = false;
        using (OpenBlasHostBlas? blas = NivaraBlas.UseOpenBlas(threadCount: 1, openBlasThreads: 1))
        {
            if (blas is null)
            {
                Console.WriteLine($"    openblas: UNAVAILABLE - {NivaraBlas.LastDiagnostic}");
            }
            else
            {
                openBlas = true;
                bool openOk = TryTime(rounds, () =>
                {
                    GradKernels.MatMulTransposedB(x, a, openY, 1, k, n);
                    return null;
                }, out double openCold, out double openSteady, out string openError);
                PrintColumn("openblas", openOk, openCold, openSteady, rounds, "threadCount=1, openBlasThreads=1", openError);
                if (!openOk)
                    failures++;
            }
        }

        using IDeviceBuffer aBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, a.Length);
        using IDeviceBuffer xBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, x.Length);
        using IDeviceBuffer yBuf = gpu.CreateBuffer(DeviceBlasPrecision.Single, n);
        string? upload = Status(gpu.CopyToDevice(a, aBuf, 0)) ?? Status(gpu.CopyToDevice(x, xBuf, 0));
        if (upload is not null)
        {
            Console.WriteLine($"    resident: FAIL {upload}");
            Console.WriteLine($"    round-trip: FAIL {upload}");
            failures++;
            return;
        }

        bool residentOk = TryTime(rounds, () =>
            Status(gpu.Gemv(aBuf, xBuf, yBuf, n, k)) ?? Status(gpu.Queue.Finish()),
            out double residentCold, out double residentSteady, out string residentError);
        PrintColumn("resident", residentOk, residentCold, residentSteady, rounds, "upload excluded, finish included", residentError);
        if (!residentOk)
            failures++;

        bool roundOk = TryTime(rounds, () =>
            Status(gpu.CopyToDevice(a, aBuf, 0))
            ?? Status(gpu.CopyToDevice(x, xBuf, 0))
            ?? Status(gpu.Gemv(aBuf, xBuf, yBuf, n, k))
            ?? Status(gpu.Queue.Finish())
            ?? Status(gpu.CopyToHost(yBuf, hostY, 0)),
            out double roundCold, out double roundSteady, out string roundError);
        PrintColumn("round-trip", roundOk, roundCold, roundSteady, rounds, "upload + call + download", roundError);
        if (!roundOk)
        {
            failures++;
            return;
        }

        float[] expected = new float[n];
        FillExpectedGemv(a, x, expected, n, k);
        CheckHost("product", hostY, expected, a, x, outputs: n, k, gemmN: 0, transposedLayout: false, ref failures);
        if (managedOk)
            CheckHost("managed", managedY, expected, a, x, outputs: n, k, gemmN: 0, transposedLayout: false, ref failures);
        if (openBlas)
            CheckHost("openblas", openY, expected, a, x, outputs: n, k, gemmN: 0, transposedLayout: false, ref failures);
    }

    static void CheckHost(
        string name, float[] actual, float[] expected, float[] a, float[] b,
        int outputs, int k, int gemmN, bool transposedLayout, ref int failures)
    {
        double maxAbs = MaxAbsDiff(actual, expected);
        bool ok = maxAbs <= FloatTol;
        if (ok && transposedLayout && (long)outputs * k * gemmN <= NivaraFullVerifyMacs
            && RejectsWrongGemmLayout(a, b, actual, outputs, k, gemmN, maxAbs))
            ok = false;
        if (!ok)
        {
            Console.WriteLine($"    {name} check: maxAbs={maxAbs:G6} FAIL (tol={FloatTol:G1})");
            failures++;
            return;
        }

        Console.WriteLine($"    {name} check: maxAbs={maxAbs:G6} PASS (tol={FloatTol:G1})");
    }

    static bool TimeOnce(Func<string?> call, out double microseconds, out string error)
    {
        var sw = Stopwatch.StartNew();
        error = call() ?? "";
        microseconds = sw.Elapsed.TotalMicroseconds;
        return error.Length == 0;
    }

    static bool TryTime(int rounds, Func<string?> call, out double coldUs, out double steadyUs, out string error)
    {
        var sw = Stopwatch.StartNew();
        error = call() ?? "";
        coldUs = sw.Elapsed.TotalMicroseconds;
        steadyUs = 0;
        if (error.Length > 0)
            return false;

        double[] samples = new double[Math.Max(1, rounds)];
        for (int i = 0; i < samples.Length; i++)
        {
            sw.Restart();
            error = call() ?? "";
            samples[i] = sw.Elapsed.TotalMicroseconds;
            if (error.Length > 0)
                return false;
        }

        steadyUs = Median(samples);
        return true;
    }

    static void PrintColumn(string name, bool ok, double coldUs, double steadyUs, int rounds, string note, string error)
    {
        if (!ok)
            Console.WriteLine($"    {name}: FAIL {error}");
        else
            Console.WriteLine($"    {name}: cold={coldUs:F0} us steady={steadyUs:F1} us (n={Math.Max(1, rounds)}, {note})");
    }

    static string? Status(DeviceBlasStatus status)
        => status.IsSuccess ? null : status.Detail;

    static double Median(double[] samples)
    {
        Array.Sort(samples);
        return samples.Length % 2 == 1
            ? samples[samples.Length / 2]
            : 0.5 * (samples[samples.Length / 2 - 1] + samples[samples.Length / 2]);
    }

    const long NivaraFullVerifyMacs = 8_000_000;
    const double FloatTol = 1e-3;
    const double DoubleTol = 1e-9;

    readonly record struct CaseResult(bool Ok, double ColdUs, double SteadyUs);

    readonly record struct HostResult(double ColdUs, double SteadyUs, double MaxAbs);

    static void MeasureInProcessCache(nint context, nint queue)
    {
        const int m = 64;
        const int k = 128;
        const int n = 96;
        float[] a = MakeFloatData(m * k, 0.01f, 0.0001f);
        float[] b = MakeFloatData(k * n, 0.02f, -0.00005f);
        double warm = TimeOneSgemm(context, queue, a, b, m, k, n);
        CheckCl(CLBlastClearCache(), "CLBlastClearCache");
        double after = TimeOneSgemm(context, queue, a, b, m, k, n);
        Console.WriteLine($"  cache: CLBlastClearCache is in-process compiled kernels only. warm sgemm {warm:F0} us; next call {after:F0} us.");
        Console.WriteLine("  cache: the OpenCL driver disk cache is not cleared. CLBlastFillCache is not called; the 1.7.0 header says it pre-initializes every kernel.");
        Console.WriteLine("  cache: the 1.7.0 C API has no cache path. CLBlastCache does not exist.");
    }

    static double TimeOneSgemm(nint context, nint queue, float[] a, float[] b, int m, int k, int n)
    {
        nint aBuf = 0, bBuf = 0, cBuf = 0;
        try
        {
            aBuf = CreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, a);
            bBuf = CreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, b);
            cBuf = CreateBuffer(context, CL_MEM_READ_WRITE, (nuint)(m * n * sizeof(float)));
            var sw = Stopwatch.StartNew();
            int status = CLBlastSgemm(CLBlastLayoutRowMajor, CLBlastTransposeNo, CLBlastTransposeNo,
                (nuint)m, (nuint)n, (nuint)k,
                1.0f, aBuf, 0, (nuint)k,
                bBuf, 0, (nuint)n,
                0.0f, cBuf, 0, (nuint)n,
                ref queue, 0);
            CheckCl(status, "CLBlastSgemm (cache)");
            Finish(queue);
            return sw.Elapsed.TotalMicroseconds;
        }
        finally
        {
            ReleaseMem(aBuf);
            ReleaseMem(bBuf);
            ReleaseMem(cBuf);
        }
    }

    static void RunNivaraShapes(nint context, nint queue, int rounds, ref int failures, ref int skipped)
    {
        using IDisposable? scope = NivaraBlas.UseOpenBlas(threadCount: 1, openBlasThreads: 1);
        bool openBlas = scope is not null;
        Console.WriteLine(openBlas
            ? $"  {NivaraBlas.LastDiagnostic}"
            : $"  {NivaraBlas.LastDiagnostic ?? "OpenBLAS: UNAVAILABLE"}");
        if (!LayoutGuardRejectsWrongResult())
            failures++;
        Console.WriteLine();

        RunNivaraGemm(context, queue, rounds, openBlas, "small-t 64x128x96", 64, 128, 96, ref failures, ref skipped);
        RunNivaraGemm(context, queue, rounds, openBlas, "batched-8x768", 8, 768, 768, ref failures, ref skipped);
        RunNivaraGemm(context, queue, rounds, openBlas, "square-256", 256, 256, 256, ref failures, ref skipped);
        RunNivaraGemm(context, queue, rounds, openBlas, "square-512", 512, 512, 512, ref failures, ref skipped);
        RunNivaraGemm(context, queue, rounds, openBlas, "tall-1024x64", 1024, 1024, 64, ref failures, ref skipped);
        RunNivaraGemv(context, queue, rounds, openBlas, "hidden-768", 768, 768, ref failures, ref skipped);
        RunNivaraGemv(context, queue, rounds, openBlas, "hidden-4096", 4096, 4096, ref failures, ref skipped);
        RunNivaraGemv(context, queue, rounds, openBlas, "vocab-30522x768", 30522, 768, ref failures, ref skipped);
        RunNivaraDgemm(context, queue, rounds, openBlas, ref failures, ref skipped);
    }

    static void RunNivaraGemm(nint context, nint queue, int rounds, bool openBlas, string name, int m, int k, int n, ref int failures, ref int skipped)
    {
        Console.WriteLine($"  [sgemm {name} transposed-B] m={m} k={k} n={n}");
        float[] a = MakeFloatData(m * k, 0.01f, 0.0001f);
        float[] b = MakeFloatData(n * k, 0.02f, -0.00005f);
        float[] expected = new float[m * n];
        FillExpectedGemm(a, b, expected, m, k, n);
        bool discriminate = (long)m * k * n <= NivaraFullVerifyMacs;

        HostResult? host = null;
        if (openBlas)
        {
            host = TimeOpenBlasGemm(a, b, expected, m, k, n, rounds);
            bool hostOk = host.Value.MaxAbs <= FloatTol;
            Console.WriteLine($"    openblas: maxAbs={host.Value.MaxAbs:G6} {(hostOk ? "PASS" : "FAIL")} (tol={FloatTol:G1}) | cold={host.Value.ColdUs:F0} us steady={host.Value.SteadyUs:F1} us");
            if (!hostOk)
                failures++;
        }

        try
        {
            CaseResult cl = RunGemmCase(context, queue, rounds, a, b, expected, m, k, n, bTransposed: true, discriminate);
            if (!cl.Ok)
                failures++;
            if (host is { } timed)
                PrintComparison(timed, cl);
        }
        catch (InvalidOperationException ex) when (IsUnsupportedStatus(ex.Message))
        {
            skipped++;
            Console.WriteLine($"    SKIP: unsupported by device/runtime ({ex.Message})");
        }
    }

    static void RunNivaraGemv(nint context, nint queue, int rounds, bool openBlas, string name, int n, int k, ref int failures, ref int skipped)
    {
        Console.WriteLine($"  [sgemv {name}] n={n} k={k} (A[n,k] * x[k])");
        float[] a = MakeFloatData(n * k, 0.01f, 0.0001f);
        float[] x = MakeFloatData(k, 0.03f, -0.0002f);
        float[] expected = new float[n];
        FillExpectedGemv(a, x, expected, n, k);

        HostResult? host = null;
        if (openBlas)
        {
            host = TimeOpenBlasGemv(x, a, expected, n, k, rounds);
            bool hostOk = host.Value.MaxAbs <= FloatTol;
            Console.WriteLine($"    openblas: maxAbs={host.Value.MaxAbs:G6} {(hostOk ? "PASS" : "FAIL")} (tol={FloatTol:G1}) | cold={host.Value.ColdUs:F0} us steady={host.Value.SteadyUs:F1} us");
            if (!hostOk)
                failures++;
        }

        try
        {
            CaseResult cl = RunGemvCase(context, queue, rounds, a, x, expected, n, k);
            if (!cl.Ok)
                failures++;
            if (host is { } timed)
                PrintComparison(timed, cl);
        }
        catch (InvalidOperationException ex) when (IsUnsupportedStatus(ex.Message))
        {
            skipped++;
            Console.WriteLine($"    SKIP: unsupported by device/runtime ({ex.Message})");
        }
    }

    static void RunNivaraDgemm(nint context, nint queue, int rounds, bool openBlas, ref int failures, ref int skipped)
    {
        const int m = 32;
        const int k = 64;
        const int n = 48;
        Console.WriteLine($"  [dgemm small-t transposed-B] m={m} k={k} n={n}");
        double[] a = MakeDoubleData(m * k, 0.01, 0.0001);
        double[] b = MakeDoubleData(n * k, 0.02, -0.00005);
        double[] expected = new double[m * n];
        GemmRef(a, b, expected, m, k, n, bTransposed: true);

        HostResult? host = null;
        if (openBlas)
        {
            host = TimeOpenBlasDgemm(a, b, expected, m, k, n, rounds);
            bool hostOk = host.Value.MaxAbs <= DoubleTol;
            Console.WriteLine($"    openblas: maxAbs={host.Value.MaxAbs:G6} {(hostOk ? "PASS" : "FAIL")} (tol={DoubleTol:G1}) | cold={host.Value.ColdUs:F0} us steady={host.Value.SteadyUs:F1} us");
            if (!hostOk)
                failures++;
        }

        try
        {
            CaseResult cl = RunGemmCase(context, queue, rounds, a, b, expected, m, k, n, bTransposed: true, discriminate: true);
            if (!cl.Ok)
                failures++;
            if (host is { } timed)
                PrintComparison(timed, cl);
        }
        catch (InvalidOperationException ex) when (IsUnsupportedStatus(ex.Message))
        {
            skipped++;
            Console.WriteLine($"    SKIP: unsupported by device/runtime ({ex.Message})");
        }
    }

    static void PrintComparison(HostResult host, CaseResult clblast)
    {
        double ratio = host.SteadyUs > 0 ? clblast.SteadyUs / host.SteadyUs : double.NaN;
        Console.WriteLine($"    compare: steady clblast/openblas={ratio:F2} (CLBlast excludes upload and includes clFinish; OpenBLAS is host-span, 1 thread)");
    }

    static HostResult TimeOpenBlasGemm(float[] a, float[] b, float[] expected, int m, int k, int n, int rounds)
    {
        var c = new float[m * n];
        var sw = Stopwatch.StartNew();
        GradKernels.MatMulTransposedB(a, b, c, m, k, n);
        double cold = sw.Elapsed.TotalMicroseconds;
        double maxAbs = MaxAbsDiff(c, expected);
        double steady = TimeOpenBlasRounds(rounds, () => GradKernels.MatMulTransposedB(a, b, c, m, k, n));
        return new HostResult(cold, steady, maxAbs);
    }

    static HostResult TimeOpenBlasGemv(float[] x, float[] a, float[] expected, int n, int k, int rounds)
    {
        var y = new float[n];
        var sw = Stopwatch.StartNew();
        GradKernels.MatMulTransposedB(x, a, y, 1, k, n);
        double cold = sw.Elapsed.TotalMicroseconds;
        double maxAbs = MaxAbsDiff(y, expected);
        double steady = TimeOpenBlasRounds(rounds, () => GradKernels.MatMulTransposedB(x, a, y, 1, k, n));
        return new HostResult(cold, steady, maxAbs);
    }

    static HostResult TimeOpenBlasDgemm(double[] a, double[] b, double[] expected, int m, int k, int n, int rounds)
    {
        var c = new double[m * n];
        var sw = Stopwatch.StartNew();
        GradKernels.MatMulTransposedB(a, b, c, m, k, n);
        double cold = sw.Elapsed.TotalMicroseconds;
        double maxAbs = MaxAbsDiff(c, expected);
        double steady = TimeOpenBlasRounds(rounds, () => GradKernels.MatMulTransposedB(a, b, c, m, k, n));
        return new HostResult(cold, steady, maxAbs);
    }

    static double TimeOpenBlasRounds(int rounds, Action call)
    {
        var sw = new Stopwatch();
        double[] samples = new double[Math.Max(1, rounds)];
        for (int i = 0; i < samples.Length; i++)
        {
            sw.Restart();
            call();
            samples[i] = sw.Elapsed.TotalMicroseconds;
        }

        Array.Sort(samples);
        return samples.Length % 2 == 1
            ? samples[samples.Length / 2]
            : 0.5 * (samples[samples.Length / 2 - 1] + samples[samples.Length / 2]);
    }

    // --- GEMM/GEMV cases (mirror OpenBLAS probe shapes/conventions) ---

    static bool RunSgemm(nint context, nint queue, int rounds)
    {
        // A[m,k] * B[k,n] = C[m,n], row-major, NoTrans/NoTrans
        const int m = 64;
        const int k = 128;
        const int n = 96;
        Console.WriteLine($"  [sgemm] m={m} k={k} n={n} (RowMajor, A*B)");

        float[] a = MakeFloatData(m * k, 0.01f, 0.0001f);
        float[] b = MakeFloatData(k * n, 0.02f, -0.00005f);
        float[] expected = new float[m * n];
        GemmRef(a, b, expected, m, k, n, bTransposed: false);

        return RunGemmCase(context, queue, rounds, a, b, expected, m, k, n, bTransposed: false).Ok;
    }

    static bool RunDgemm(nint context, nint queue, int rounds)
    {
        const int m = 32;
        const int k = 64;
        const int n = 48;
        Console.WriteLine($"  [dgemm] m={m} k={k} n={n} (RowMajor, A*B)");

        double[] a = MakeDoubleData(m * k, 0.01, 0.0001);
        double[] b = MakeDoubleData(k * n, 0.02, -0.00005);
        double[] expected = new double[m * n];
        GemmRef(a, b, expected, m, k, n, bTransposed: false);

        return RunGemmCase(context, queue, rounds, a, b, expected, m, k, n, bTransposed: false).Ok;
    }

    static bool RunSgemv(nint context, nint queue, int rounds)
    {
        // y = A[n,k] * x[k] (Nivara GEMV convention: n=rows/out, k=cols/in, lda=k)
        const int n = 256;
        const int k = 512;
        Console.WriteLine($"  [sgemv] n={n} k={k} (RowMajor, NoTrans, y=A*x)");

        float[] a = MakeFloatData(n * k, 0.01f, 0.0001f);
        float[] x = MakeFloatData(k, 0.03f, -0.0002f);
        float[] expected = new float[n];
        GemvRef(a, x, expected, n, k);

        return RunGemvCase(context, queue, rounds, a, x, expected, n, k).Ok;
    }

    static bool RunDgemv(nint context, nint queue, int rounds)
    {
        const int n = 128;
        const int k = 256;
        Console.WriteLine($"  [dgemv] n={n} k={k} (RowMajor, NoTrans, y=A*x)");

        double[] a = MakeDoubleData(n * k, 0.01, 0.0001);
        double[] x = MakeDoubleData(k, 0.03, -0.0002);
        double[] expected = new double[n];
        GemvRef(a, x, expected, n, k);

        return RunGemvCase(context, queue, rounds, a, x, expected, n, k).Ok;
    }

    static CaseResult RunGemmCase(nint context, nint queue, int rounds, float[] a, float[] b, float[] expected, int m, int k, int n, bool bTransposed, bool discriminate = false)
    {
        // float-only overload dispatcher
        nint aBuf = 0, bBuf = 0, cBuf = 0;
        try
        {
            aBuf = CreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, a);
            bBuf = CreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, b);
            cBuf = CreateBuffer(context, CL_MEM_READ_WRITE, (nuint)(m * n * sizeof(float)));

            int transB = bTransposed ? CLBlastTransposeYes : CLBlastTransposeNo;
            int ldb = bTransposed ? k : n;

            // cold call (may include CLBlast kernel selection/tuning overhead)
            var sw = Stopwatch.StartNew();
            int status = CLBlastSgemm(CLBlastLayoutRowMajor, CLBlastTransposeNo, transB,
                (nuint)m, (nuint)n, (nuint)k,
                1.0f, aBuf, 0, (nuint)k,
                bBuf, 0, (nuint)ldb,
                0.0f, cBuf, 0, (nuint)n,
                ref queue, 0);
            CheckCl(status, "CLBlastSgemm (cold)");
            Finish(queue);
            double coldUs = sw.Elapsed.TotalMicroseconds;

            float[] actual = ReadBufferFloat(queue, cBuf, m * n);
            double maxAbs = MaxAbsDiff(actual, expected);
            bool ok = maxAbs <= FloatTol;
            if (discriminate && bTransposed && RejectsWrongGemmLayout(a, b, actual, m, k, n, maxAbs))
                ok = false;
            Console.WriteLine($"    clblast: full maxAbs={maxAbs:G6} {(ok ? "PASS" : "FAIL")} (tol={FloatTol:G1}) | cold={coldUs:F0} us");

            double[] samples = new double[Math.Max(1, rounds)];
            for (int i = 0; i < samples.Length; i++)
            {
                sw.Restart();
                status = CLBlastSgemm(CLBlastLayoutRowMajor, CLBlastTransposeNo, transB,
                    (nuint)m, (nuint)n, (nuint)k,
                    1.0f, aBuf, 0, (nuint)k,
                    bBuf, 0, (nuint)ldb,
                    0.0f, cBuf, 0, (nuint)n,
                    ref queue, 0);
                CheckCl(status, "CLBlastSgemm");
                Finish(queue);
                samples[i] = sw.Elapsed.TotalMicroseconds;
            }
            double steady = PrintTiming(samples);
            return new CaseResult(ok, coldUs, steady);
        }
        finally
        {
            ReleaseMem(aBuf);
            ReleaseMem(bBuf);
            ReleaseMem(cBuf);
        }
    }

    static CaseResult RunGemmCase(nint context, nint queue, int rounds, double[] a, double[] b, double[] expected, int m, int k, int n, bool bTransposed, bool discriminate = false)
    {
        nint aBuf = 0, bBuf = 0, cBuf = 0;
        try
        {
            aBuf = CreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, a);
            bBuf = CreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, b);
            cBuf = CreateBuffer(context, CL_MEM_READ_WRITE, (nuint)(m * n * sizeof(double)));

            int transB = bTransposed ? CLBlastTransposeYes : CLBlastTransposeNo;
            int ldb = bTransposed ? k : n;

            var sw = Stopwatch.StartNew();
            int status = CLBlastDgemm(CLBlastLayoutRowMajor, CLBlastTransposeNo, transB,
                (nuint)m, (nuint)n, (nuint)k,
                1.0, aBuf, 0, (nuint)k,
                bBuf, 0, (nuint)ldb,
                0.0, cBuf, 0, (nuint)n,
                ref queue, 0);
            CheckCl(status, "CLBlastDgemm (cold)");
            Finish(queue);
            double coldUs = sw.Elapsed.TotalMicroseconds;

            double[] actual = ReadBufferDouble(queue, cBuf, m * n);
            double maxAbs = MaxAbsDiff(actual, expected);
            bool ok = maxAbs <= DoubleTol;
            if (discriminate && bTransposed && RejectsWrongGemmLayout(a, b, actual, m, k, n, maxAbs))
                ok = false;
            Console.WriteLine($"    clblast: maxAbs={maxAbs:G6} {(ok ? "PASS" : "FAIL")} (tol={DoubleTol:G1}) | cold={coldUs:F0} us");

            double[] samples = new double[Math.Max(1, rounds)];
            for (int i = 0; i < samples.Length; i++)
            {
                sw.Restart();
                status = CLBlastDgemm(CLBlastLayoutRowMajor, CLBlastTransposeNo, transB,
                    (nuint)m, (nuint)n, (nuint)k,
                    1.0, aBuf, 0, (nuint)k,
                    bBuf, 0, (nuint)ldb,
                    0.0, cBuf, 0, (nuint)n,
                    ref queue, 0);
                CheckCl(status, "CLBlastDgemm");
                Finish(queue);
                samples[i] = sw.Elapsed.TotalMicroseconds;
            }
            double steady = PrintTiming(samples);
            return new CaseResult(ok, coldUs, steady);
        }
        finally
        {
            ReleaseMem(aBuf);
            ReleaseMem(bBuf);
            ReleaseMem(cBuf);
        }
    }

    static CaseResult RunGemvCase(nint context, nint queue, int rounds, float[] a, float[] x, float[] expected, int n, int k)
    {
        nint aBuf = 0, xBuf = 0, yBuf = 0;
        try
        {
            aBuf = CreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, a);
            xBuf = CreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, x);
            yBuf = CreateBuffer(context, CL_MEM_READ_WRITE, (nuint)(n * sizeof(float)));

            var sw = Stopwatch.StartNew();
            int status = CLBlastSgemv(CLBlastLayoutRowMajor, CLBlastTransposeNo,
                (nuint)n, (nuint)k,
                1.0f, aBuf, 0, (nuint)k,
                xBuf, 0, 1,
                0.0f, yBuf, 0, 1,
                ref queue, 0);
            CheckCl(status, "CLBlastSgemv (cold)");
            Finish(queue);
            double coldUs = sw.Elapsed.TotalMicroseconds;

            float[] actual = ReadBufferFloat(queue, yBuf, n);
            double maxAbs = MaxAbsDiff(actual, expected);
            bool ok = maxAbs <= FloatTol;
            Console.WriteLine($"    clblast: full maxAbs={maxAbs:G6} {(ok ? "PASS" : "FAIL")} (tol={FloatTol:G1}) | cold={coldUs:F0} us");

            double[] samples = new double[Math.Max(1, rounds)];
            for (int i = 0; i < samples.Length; i++)
            {
                sw.Restart();
                status = CLBlastSgemv(CLBlastLayoutRowMajor, CLBlastTransposeNo,
                    (nuint)n, (nuint)k,
                    1.0f, aBuf, 0, (nuint)k,
                    xBuf, 0, 1,
                    0.0f, yBuf, 0, 1,
                    ref queue, 0);
                CheckCl(status, "CLBlastSgemv");
                Finish(queue);
                samples[i] = sw.Elapsed.TotalMicroseconds;
            }
            double steady = PrintTiming(samples);
            return new CaseResult(ok, coldUs, steady);
        }
        finally
        {
            ReleaseMem(aBuf);
            ReleaseMem(xBuf);
            ReleaseMem(yBuf);
        }
    }

    static CaseResult RunGemvCase(nint context, nint queue, int rounds, double[] a, double[] x, double[] expected, int n, int k)
    {
        nint aBuf = 0, xBuf = 0, yBuf = 0;
        try
        {
            aBuf = CreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, a);
            xBuf = CreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, x);
            yBuf = CreateBuffer(context, CL_MEM_READ_WRITE, (nuint)(n * sizeof(double)));

            var sw = Stopwatch.StartNew();
            int status = CLBlastDgemv(CLBlastLayoutRowMajor, CLBlastTransposeNo,
                (nuint)n, (nuint)k,
                1.0, aBuf, 0, (nuint)k,
                xBuf, 0, 1,
                0.0, yBuf, 0, 1,
                ref queue, 0);
            CheckCl(status, "CLBlastDgemv (cold)");
            Finish(queue);
            double coldUs = sw.Elapsed.TotalMicroseconds;

            double[] actual = ReadBufferDouble(queue, yBuf, n);
            double maxAbs = MaxAbsDiff(actual, expected);
            bool ok = maxAbs <= DoubleTol;
            Console.WriteLine($"    clblast: maxAbs={maxAbs:G6} {(ok ? "PASS" : "FAIL")} (tol={DoubleTol:G1}) | cold={coldUs:F0} us");

            double[] samples = new double[Math.Max(1, rounds)];
            for (int i = 0; i < samples.Length; i++)
            {
                sw.Restart();
                status = CLBlastDgemv(CLBlastLayoutRowMajor, CLBlastTransposeNo,
                    (nuint)n, (nuint)k,
                    1.0, aBuf, 0, (nuint)k,
                    xBuf, 0, 1,
                    0.0, yBuf, 0, 1,
                    ref queue, 0);
                CheckCl(status, "CLBlastDgemv");
                Finish(queue);
                samples[i] = sw.Elapsed.TotalMicroseconds;
            }
            double steady = PrintTiming(samples);
            return new CaseResult(ok, coldUs, steady);
        }
        finally
        {
            ReleaseMem(aBuf);
            ReleaseMem(xBuf);
            ReleaseMem(yBuf);
        }
    }

    static void RunCase(string name, Func<bool> run, ref int failures, ref int skipped)
    {
        try
        {
            if (!run())
                failures++;
        }
        catch (InvalidOperationException ex) when (IsUnsupportedStatus(ex.Message))
        {
            skipped++;
            Console.WriteLine($"    SKIP: unsupported by device/runtime ({ex.Message})");
        }
    }

    static bool IsUnsupportedStatus(string message)
    {
        return message.Contains("CLBlastNoDoublePrecision", StringComparison.Ordinal)
            || message.Contains("CLBlastNoHalfPrecision", StringComparison.Ordinal)
            || message.Contains("status -2044", StringComparison.Ordinal)
            || message.Contains("status -2045", StringComparison.Ordinal);
    }

    static double PrintTiming(double[] samples)
    {
        Array.Sort(samples);
        double median = samples.Length % 2 == 1
            ? samples[samples.Length / 2]
            : 0.5 * (samples[samples.Length / 2 - 1] + samples[samples.Length / 2]);
        Console.WriteLine($"    timing: steady median={median:F1} us min={samples[0]:F1} max={samples[^1]:F1} (n={samples.Length})");
        return median;
    }

    static bool LayoutGuardRejectsWrongResult()
    {
        const int m = 4;
        const int k = 6;
        const int n = 5;
        Console.WriteLine("  layout guard: synthetic wrong buffer must print LAYOUT MISMATCH; the right buffer must not");
        float[] a = MakeFloatData(m * k, 0.1f, 0.01f);
        float[] b = MakeFloatData(n * k, 0.2f, -0.02f);
        var right = new float[m * n];
        var wrong = new float[m * n];
        GemmRef(a, b, right, m, k, n, bTransposed: true);
        GemmRef(a, b, wrong, m, k, n, bTransposed: false);
        double rightAbs = MaxAbsDiff(right, right);
        bool rejectsWrong = RejectsWrongGemmLayout(a, b, wrong, m, k, n, rightAbs);
        bool acceptsRight = !RejectsWrongGemmLayout(a, b, right, m, k, n, rightAbs);
        bool ok = rejectsWrong && acceptsRight;
        Console.WriteLine($"  layout guard: wrong result rejected={rejectsWrong} right result accepted={acceptsRight} {(ok ? "PASS" : "FAIL")}");
        return ok;
    }

    static bool RejectsWrongGemmLayout(float[] a, float[] b, float[] actual, int m, int k, int n, double rightAbs)
    {
        var wrong = new float[m * n];
        GemmRef(a, b, wrong, m, k, n, bTransposed: false);
        double wrongAbs = MaxAbsDiff(actual, wrong);
        if (wrongAbs <= FloatTol || wrongAbs <= rightAbs)
        {
            Console.WriteLine($"    LAYOUT MISMATCH: result matches non-transposed reference (wrongAbs={wrongAbs:G6}, rightAbs={rightAbs:G6})");
            return true;
        }

        return false;
    }

    static bool RejectsWrongGemmLayout(double[] a, double[] b, double[] actual, int m, int k, int n, double rightAbs)
    {
        var wrong = new double[m * n];
        GemmRef(a, b, wrong, m, k, n, bTransposed: false);
        double wrongAbs = MaxAbsDiff(actual, wrong);
        if (wrongAbs <= DoubleTol || wrongAbs <= rightAbs)
        {
            Console.WriteLine($"    LAYOUT MISMATCH: result matches non-transposed reference (wrongAbs={wrongAbs:G6}, rightAbs={rightAbs:G6})");
            return true;
        }

        return false;
    }

    // --- CPU references (simple, explicit) ---

    static void FillExpectedGemm(float[] a, float[] b, float[] expected, int m, int k, int n)
    {
        Parallel.For(0, m, row =>
        {
            ReadOnlySpan<float> aRow = a.AsSpan(row * k, k);
            int cRow = row * n;
            for (int col = 0; col < n; col++)
                expected[cRow + col] = TensorPrimitives.Dot(aRow, b.AsSpan(col * k, k));
        });
    }

    static void FillExpectedGemv(float[] a, float[] x, float[] expected, int n, int k)
    {
        Parallel.For(0, n, row =>
        {
            expected[row] = TensorPrimitives.Dot(a.AsSpan(row * k, k), x.AsSpan(0, k));
        });
    }

    static void GemmRef(float[] a, float[] b, float[] c, int m, int k, int n, bool bTransposed)
    {
        for (int row = 0; row < m; row++)
        {
            int aRow = row * k;
            int cRow = row * n;
            for (int col = 0; col < n; col++)
            {
                float sum = 0f;
                for (int p = 0; p < k; p++)
                {
                    float bv = bTransposed ? b[col * k + p] : b[p * n + col];
                    sum += a[aRow + p] * bv;
                }
                c[cRow + col] = sum;
            }
        }
    }

    static void GemmRef(double[] a, double[] b, double[] c, int m, int k, int n, bool bTransposed)
    {
        for (int row = 0; row < m; row++)
        {
            int aRow = row * k;
            int cRow = row * n;
            for (int col = 0; col < n; col++)
            {
                double sum = 0.0;
                for (int p = 0; p < k; p++)
                {
                    double bv = bTransposed ? b[col * k + p] : b[p * n + col];
                    sum += a[aRow + p] * bv;
                }
                c[cRow + col] = sum;
            }
        }
    }

    static void GemvRef(float[] a, float[] x, float[] y, int n, int k)
    {
        for (int row = 0; row < n; row++)
        {
            float sum = 0f;
            int aRow = row * k;
            for (int p = 0; p < k; p++)
                sum += a[aRow + p] * x[p];
            y[row] = sum;
        }
    }

    static void GemvRef(double[] a, double[] x, double[] y, int n, int k)
    {
        for (int row = 0; row < n; row++)
        {
            double sum = 0.0;
            int aRow = row * k;
            for (int p = 0; p < k; p++)
                sum += a[aRow + p] * x[p];
            y[row] = sum;
        }
    }

    static float[] MakeFloatData(int length, float baseValue, float step)
    {
        var data = new float[length];
        for (int i = 0; i < length; i++)
            data[i] = baseValue + (i % 97) * step;
        return data;
    }

    static double[] MakeDoubleData(int length, double baseValue, double step)
    {
        var data = new double[length];
        for (int i = 0; i < length; i++)
            data[i] = baseValue + (i % 97) * step;
        return data;
    }

    static double MaxAbsDiff(float[] actual, float[] expected)
    {
        double max = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            double d = Math.Abs((double)actual[i] - expected[i]);
            if (d > max) max = d;
        }
        return max;
    }

    static double MaxAbsDiff(double[] actual, double[] expected)
    {
        double max = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            double d = Math.Abs(actual[i] - expected[i]);
            if (d > max) max = d;
        }
        return max;
    }

    // --- CLBlast DLL resolve/load ---

    static bool TryResolveClBlast(out string path, out string detail)
    {
        // Mirror OpenBLAS probe style: prefer repo-root lib/clblast.dll
        foreach (string candidate in ClBlastCandidatePaths())
        {
            string full = Path.GetFullPath(candidate);
            if (!File.Exists(full))
                continue;

            try
            {
                NativeLibrary.Load(full);
                resolvedClBlastPath = full;
                path = full;
                detail = $"loaded {full}";
                return true;
            }
            catch (Exception ex) when (ex is DllNotFoundException or BadImageFormatException or FileNotFoundException)
            {
                detail = $"{ex.GetType().Name}: {ex.Message} (looked at {full})";
                path = full;
                return false;
            }
        }

        string canonical = Path.GetFullPath(Path.Combine(Directory.GetCurrentDirectory(), "lib", "clblast.dll"));
        path = canonical;
        detail = $"clblast.dll not found. Looked at: {string.Join(" | ", ClBlastCandidatePaths().Select(Path.GetFullPath))}";
        return false;
    }

    static IEnumerable<string> ClBlastCandidatePaths()
    {
        yield return Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "lib", "clblast.dll");
        yield return Path.Combine(Directory.GetCurrentDirectory(), "lib", "clblast.dll");
        yield return Path.Combine(AppContext.BaseDirectory, "clblast.dll");
        yield return Path.Combine(AppContext.BaseDirectory, "CLBlast.dll");
    }

    // --- OpenCL discovery / buffers (raw P/Invoke) ---

    static bool TryCreateGpuContext(out nint context, out nint queue, out string deviceName, out string vendor, out string deviceVersion, out string platformName, out string error)
    {
        context = 0;
        queue = 0;
        deviceName = vendor = deviceVersion = platformName = "";

        int err = clGetPlatformIDs(0, null, out uint platformCount);
        if (err != CL_SUCCESS || platformCount == 0)
        {
            error = $"clGetPlatformIDs failed: {err} (count={platformCount}). Is an OpenCL ICD installed?";
            return false;
        }

        var platforms = new nint[platformCount];
        err = clGetPlatformIDs(platformCount, platforms, out _);
        if (err != CL_SUCCESS)
        {
            error = $"clGetPlatformIDs(list) failed: {err}";
            return false;
        }

        for (int p = 0; p < platforms.Length; p++)
        {
            nint platform = platforms[p];
            err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, null, out uint deviceCount);
            if (err != CL_SUCCESS || deviceCount == 0)
                continue;

            var devices = new nint[deviceCount];
            err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, deviceCount, devices, out _);
            if (err != CL_SUCCESS || devices.Length == 0)
                continue;

            nint device = devices[0];
            platformName = GetPlatformInfo(platform, CL_PLATFORM_NAME);
            deviceName = GetDeviceInfo(device, CL_DEVICE_NAME);
            vendor = GetDeviceInfo(device, CL_DEVICE_VENDOR);
            deviceVersion = GetDeviceInfo(device, CL_DEVICE_VERSION);

            var deviceArray = new[] { device };
            context = clCreateContext(IntPtr.Zero, 1, deviceArray, IntPtr.Zero, IntPtr.Zero, out err);
            if (err != CL_SUCCESS || context == 0)
            {
                error = $"clCreateContext failed: {err}";
                context = 0;
                return false;
            }

            queue = clCreateCommandQueue(context, device, 0, out err);
            if (err != CL_SUCCESS || queue == 0)
            {
                clReleaseContext(context);
                context = 0;
                queue = 0;
                error = $"clCreateCommandQueue failed: {err}";
                return false;
            }

            error = "";
            return true;
        }

        error = "No OpenCL GPU device found across platforms.";
        return false;
    }

    static string GetPlatformInfo(nint platform, uint param)
    {
        int err = clGetPlatformInfo(platform, param, 0, IntPtr.Zero, out nuint size);
        if (err != CL_SUCCESS || size == 0) return $"<error {err}>";
        byte[] buf = new byte[(int)size];
        unsafe
        {
            fixed (byte* p = buf)
                err = clGetPlatformInfo(platform, param, size, (IntPtr)p, out _);
        }
        if (err != CL_SUCCESS) return $"<error {err}>";
        return Encoding.UTF8.GetString(buf).TrimEnd('\0', ' ', '\n', '\r');
    }

    static string GetDeviceInfo(nint device, uint param)
    {
        int err = clGetDeviceInfo(device, param, 0, IntPtr.Zero, out nuint size);
        if (err != CL_SUCCESS || size == 0) return $"<error {err}>";
        byte[] buf = new byte[(int)size];
        unsafe
        {
            fixed (byte* p = buf)
                err = clGetDeviceInfo(device, param, size, (IntPtr)p, out _);
        }
        if (err != CL_SUCCESS) return $"<error {err}>";
        // size_t params
        if (param == CL_DEVICE_MAX_WORK_GROUP_SIZE && size == (nuint)UIntPtr.Size)
            return BitConverter.ToUInt64(buf, 0).ToString();
        return Encoding.UTF8.GetString(buf).TrimEnd('\0', ' ', '\n', '\r');
    }

    static nint CreateBuffer(nint context, ulong flags, float[] data)
    {
        unsafe
        {
            fixed (float* p = data)
            {
                nint buf = clCreateBuffer(context, flags, (nuint)(data.Length * sizeof(float)), (IntPtr)p, out int err);
                if (err != CL_SUCCESS || buf == 0)
                    throw new InvalidOperationException($"clCreateBuffer(float,{data.Length}) failed: {err}");
                return buf;
            }
        }
    }

    static nint CreateBuffer(nint context, ulong flags, double[] data)
    {
        unsafe
        {
            fixed (double* p = data)
            {
                nint buf = clCreateBuffer(context, flags, (nuint)(data.Length * sizeof(double)), (IntPtr)p, out int err);
                if (err != CL_SUCCESS || buf == 0)
                    throw new InvalidOperationException($"clCreateBuffer(double,{data.Length}) failed: {err}");
                return buf;
            }
        }
    }

    static nint CreateBuffer(nint context, ulong flags, nuint sizeBytes)
    {
        nint buf = clCreateBuffer(context, flags, sizeBytes, IntPtr.Zero, out int err);
        if (err != CL_SUCCESS || buf == 0)
            throw new InvalidOperationException($"clCreateBuffer(size={sizeBytes}) failed: {err}");
        return buf;
    }

    static float[] ReadBufferFloat(nint queue, nint buffer, int length)
    {
        var data = new float[length];
        unsafe
        {
            fixed (float* p = data)
            {
                int err = clEnqueueReadBuffer(queue, buffer, 1, 0, (nuint)(length * sizeof(float)), (IntPtr)p, 0, IntPtr.Zero, IntPtr.Zero);
                if (err != CL_SUCCESS)
                    throw new InvalidOperationException($"clEnqueueReadBuffer(float,{length}) failed: {err}");
            }
        }
        Finish(queue);
        return data;
    }

    static double[] ReadBufferDouble(nint queue, nint buffer, int length)
    {
        var data = new double[length];
        unsafe
        {
            fixed (double* p = data)
            {
                int err = clEnqueueReadBuffer(queue, buffer, 1, 0, (nuint)(length * sizeof(double)), (IntPtr)p, 0, IntPtr.Zero, IntPtr.Zero);
                if (err != CL_SUCCESS)
                    throw new InvalidOperationException($"clEnqueueReadBuffer(double,{length}) failed: {err}");
            }
        }
        Finish(queue);
        return data;
    }

    static void Finish(nint queue)
    {
        int err = clFinish(queue);
        if (err != CL_SUCCESS)
            throw new InvalidOperationException($"clFinish failed: {err}");
    }

    static void ReleaseMem(nint mem)
    {
        if (mem != 0) clReleaseMemObject(mem);
    }

    static void CheckCl(int status, string op)
    {
        if (status != CLBlastSuccess)
            throw new InvalidOperationException($"{op} failed with CLBlast/OpenCL status {status} ({StatusName(status)})");
    }

    static string StatusName(int status) => status switch
    {
        0 => "CLBlastSuccess/CL_SUCCESS",
        -1024 => "CLBlastNotImplemented",
        -1023 => "CLBlastInvalidMatrixA",
        -1022 => "CLBlastInvalidMatrixB",
        -1021 => "CLBlastInvalidMatrixC",
        -1019 => "CLBlastInvalidVectorX",
        -1018 => "CLBlastInvalidVectorY",
        -1012 => "CLBlastInvalidLeadDimA",
        -1011 => "CLBlastInvalidLeadDimB",
        -1010 => "CLBlastInvalidLeadDimC",
        -1005 => "CLBlastInvalidDimension",
        -2044 => "CLBlastNoDoublePrecision",
        -2045 => "CLBlastNoHalfPrecision",
        -36 => "CL_INVALID_COMMAND_QUEUE",
        -38 => "CL_INVALID_MEM_OBJECT",
        -30 => "CL_INVALID_VALUE",
        -6 => "CL_OUT_OF_HOST_MEMORY",
        -5 => "CL_OUT_OF_RESOURCES",
        _ => $"status_{status}"
    };

    [StructLayout(LayoutKind.Sequential)]
    struct SystemPowerStatus
    {
        public byte AcLineStatus;
        public byte BatteryFlag;
        public byte BatteryLifePercent;
        public byte SystemStatusFlag;
        public int BatteryLifeTime;
        public int BatteryFullLifeTime;
    }

    [DllImport("kernel32.dll")]
    static extern bool GetSystemPowerStatus(out SystemPowerStatus status);

    // --- P/Invoke: OpenCL ICD loader (OpenCL.dll) ---

    [DllImport(OpenClDll)]
    static extern int clGetPlatformIDs(uint numEntries, [Out] nint[]? platforms, out uint numPlatforms);

    [DllImport(OpenClDll)]
    static extern int clGetDeviceIDs(nint platform, ulong deviceType, uint numEntries, [Out] nint[]? devices, out uint numDevices);

    [DllImport(OpenClDll)]
    static extern nint clCreateContext(nint properties, uint numDevices, nint[] devices, nint pfnNotify, nint userData, out int errcodeRet);

    [DllImport(OpenClDll)]
    static extern nint clCreateCommandQueue(nint context, nint device, ulong properties, out int errcodeRet);

    [DllImport(OpenClDll)]
    static extern nint clCreateBuffer(nint context, ulong flags, nuint size, nint hostPtr, out int errcodeRet);

    [DllImport(OpenClDll)]
    static extern int clEnqueueReadBuffer(nint commandQueue, nint buffer, uint blockingRead, nuint offset, nuint size, nint ptr, uint numEventsInWaitList, nint eventWaitList, nint evt);

    [DllImport(OpenClDll)]
    static extern int clFinish(nint commandQueue);

    [DllImport(OpenClDll)]
    static extern int clReleaseMemObject(nint memObj);

    [DllImport(OpenClDll)]
    static extern int clReleaseCommandQueue(nint commandQueue);

    [DllImport(OpenClDll)]
    static extern int clReleaseContext(nint context);

    [DllImport(OpenClDll)]
    static extern int clGetPlatformInfo(nint platform, uint paramName, nuint paramValueSize, IntPtr paramValue, out nuint paramValueSizeRet);

    [DllImport(OpenClDll)]
    static extern int clGetDeviceInfo(nint device, uint paramName, nuint paramValueSize, IntPtr paramValue, out nuint paramValueSizeRet);

    // --- P/Invoke: CLBlast (clblast.dll) ---

    [DllImport(ClBlastDll)]
    static extern int CLBlastClearCache();

    [DllImport(ClBlastDll)]
    static extern int CLBlastSgemm(int layout, int aTranspose, int bTranspose,
        nuint m, nuint n, nuint k,
        float alpha,
        nint aBuffer, nuint aOffset, nuint aLd,
        nint bBuffer, nuint bOffset, nuint bLd,
        float beta,
        nint cBuffer, nuint cOffset, nuint cLd,
        ref nint queue, nint eventPtr);

    [DllImport(ClBlastDll)]
    static extern int CLBlastDgemm(int layout, int aTranspose, int bTranspose,
        nuint m, nuint n, nuint k,
        double alpha,
        nint aBuffer, nuint aOffset, nuint aLd,
        nint bBuffer, nuint bOffset, nuint bLd,
        double beta,
        nint cBuffer, nuint cOffset, nuint cLd,
        ref nint queue, nint eventPtr);

    [DllImport(ClBlastDll)]
    static extern int CLBlastSgemv(int layout, int aTranspose,
        nuint m, nuint n,
        float alpha,
        nint aBuffer, nuint aOffset, nuint aLd,
        nint xBuffer, nuint xOffset, nuint xInc,
        float beta,
        nint yBuffer, nuint yOffset, nuint yInc,
        ref nint queue, nint eventPtr);

    [DllImport(ClBlastDll)]
    static extern int CLBlastDgemv(int layout, int aTranspose,
        nuint m, nuint n,
        double alpha,
        nint aBuffer, nuint aOffset, nuint aLd,
        nint xBuffer, nuint xOffset, nuint xInc,
        double beta,
        nint yBuffer, nuint yOffset, nuint yInc,
        ref nint queue, nint eventPtr);
}
