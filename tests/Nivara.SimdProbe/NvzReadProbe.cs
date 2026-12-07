using Nivara.IO;
using System.Diagnostics;

namespace Nivara.SimdProbe;

/// <summary>
/// On-demand baseline for issue #1725 (Nvz/Npz reader evaluation).
/// Measures file-read and scan/collect paths across Nvz compression modes and compares with Npz full read.
/// Reports per-round ms and managed-heap high-water via a GC.GetTotalMemory background sampler.
///
/// This is an evidence harness, not a gate: it does not implement memory-mapping.
/// Run explicitly: <c>dotnet run -c Release --project tests/Nivara.SimdProbe -- nvz-read [temp-dir]</c>
/// </summary>
static class NvzReadProbe
{
    const int Rounds = 5;
    const int RowGroups = 16;
    const int RowsPerGroup = 50_000;

    public static int Run(string[] args)
    {
        var dir = args.Length > 1 && !args[1].StartsWith('-')
            ? args[1]
            : Path.Combine(Path.GetTempPath(), "nivara-nvz-read-probe");

        Directory.CreateDirectory(dir);

        Console.WriteLine("=== Nvz/Npz read baseline (#1725) ===");
        Console.WriteLine($"Runtime : {Environment.Version}, {Environment.ProcessorCount} logical processors, {(Environment.Is64BitProcess ? "x64" : "x86")}");
        Console.WriteLine($"Dataset : {RowGroups} row groups x {RowsPerGroup:N0} rows = {RowGroups * RowsPerGroup:N0} rows");
        Console.WriteLine($"Nvz     : int + nullable double + string columns");
        Console.WriteLine($"Npz     : int + nullable double + long columns (npz has no string support)");
        Console.WriteLine($"Rounds  : {Rounds} (alternating; JIT-warmed first)");
        Console.WriteLine($"Temp dir: {dir}");
        Console.WriteLine();

        var frame = BuildFrame();
        var npzFrame = BuildNumericFrame();
        var nonePath = Path.Combine(dir, "bench-none.nvz");
        var brotliPath = Path.Combine(dir, "bench-brotli.nvz");
        var npzPath = Path.Combine(dir, "bench.npz");

        frame.SaveNivara(nonePath, new NivaraWriteOptions { Compression = NvzCompression.None, RowGroupRows = RowsPerGroup });
        frame.SaveNivara(brotliPath, new NivaraWriteOptions { Compression = NvzCompression.Brotli, RowGroupRows = RowsPerGroup });
        npzFrame.SaveNpz(npzPath);

        Console.WriteLine($"nvz (none)   : {new FileInfo(nonePath).Length / (1024.0 * 1024.0):F1} MB");
        Console.WriteLine($"nvz (brotli) : {new FileInfo(brotliPath).Length / (1024.0 * 1024.0):F1} MB");
        Console.WriteLine($"npz (deflate): {new FileInfo(npzPath).Length / (1024.0 * 1024.0):F1} MB");
        Console.WriteLine();

        // JIT warm (not counted)
        Consume(NivaraFrameNvzExtensions.LoadNivara(nonePath));
        Consume(NivaraFrameNvzExtensions.LoadNivara(brotliPath));
        Consume(NivaraFrameNvzExtensions.ScanNivaraAsQueryFrame(nonePath).Collect());
        Consume(NivaraFrameNvzExtensions.ScanNivaraAsQueryFrame(brotliPath).Collect());
        Consume(NivaraFrameNpzExtensions.LoadNpz(npzPath));
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();

        var cases = new (string Label, Func<NivaraFrame> Action)[]
        {
            ("nvz load (none)", () => NivaraFrameNvzExtensions.LoadNivara(nonePath)),
            ("nvz load (brotli)", () => NivaraFrameNvzExtensions.LoadNivara(brotliPath)),
            ("nvz scan+collect (none)", () => NivaraFrameNvzExtensions.ScanNivaraAsQueryFrame(nonePath).Collect()),
            ("nvz scan+collect (brotli)", () => NivaraFrameNvzExtensions.ScanNivaraAsQueryFrame(brotliPath).Collect()),
            ("npz load (deflate)", () => NivaraFrameNpzExtensions.LoadNpz(npzPath)),
        };

        var results = new (string Label, long[] Ms, long Peak)[cases.Length];
        for (int i = 0; i < cases.Length; i++)
            results[i] = (cases[i].Label, new long[Rounds], 0);

        for (int round = 0; round < Rounds; round++)
        {
            for (int i = 0; i < cases.Length; i++)
            {
                var (ms, peak) = Measure(cases[i].Action);
                results[i].Ms[round] = ms;
                if (peak > results[i].Peak)
                    results[i].Peak = peak;
            }
        }

        Console.WriteLine("Results (per-round ms; peak = max sampled managed-heap high-water):");
        foreach (var r in results)
            Console.WriteLine($"  {r.Label,-28} [{string.Join(", ", r.Ms)}]  median={Median(r.Ms),4} ms  peak={r.Peak / (1024.0 * 1024.0),6:F1} MB");

        Console.WriteLine();
        Console.WriteLine("Notes:");
        Console.WriteLine("  - 'load' uses NivaraFrame.LoadNivara (file path, seekable stream, per-block stream reads).");
        Console.WriteLine("  - 'scan+collect' uses ScanNivaraAsQueryFrame(...).Collect() (NvzLazySource.Execute path: opens file, re-reads manifest, reads row groups).");
        Console.WriteLine("  - NvzLazySource.ReadChunk also re-opens/re-reads manifest per chunk (code evidence; not public).");
        Console.WriteLine("  - Baseline only for #1725; no memory-mapping is implemented.");

        return 0;
    }

    static NivaraFrame BuildFrame()
    {
        var total = RowGroups * RowsPerGroup;
        var ints = new int[total];
        var doubles = new double?[total];
        var strings = new string[total];

        for (int i = 0; i < total; i++)
        {
            ints[i] = i;
            doubles[i] = i % 10 == 0 ? null : i * 0.25;
            strings[i] = $"value-{i % 1024}";
        }

        return NivaraFrame.Create(
            ("Id", NivaraColumn<int>.Create(ints)),
            ("Score", NivaraColumnFactory.CreateFromNullable(doubles)),
            ("Label", NivaraColumn<string>.Create(strings)));
    }

    static NivaraFrame BuildNumericFrame()
    {
        var total = RowGroups * RowsPerGroup;
        var ints = new int[total];
        var doubles = new double?[total];
        var longs = new long[total];

        for (int i = 0; i < total; i++)
        {
            ints[i] = i;
            doubles[i] = i % 10 == 0 ? null : i * 0.25;
            longs[i] = i * 10L;
        }

        return NivaraFrame.Create(
            ("Id", NivaraColumn<int>.Create(ints)),
            ("Score", NivaraColumnFactory.CreateFromNullable(doubles)),
            ("Big", NivaraColumn<long>.Create(longs)));
    }

    static (long Ms, long PeakManaged) Measure(Func<NivaraFrame> action)
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();

        long localPeak = GC.GetTotalMemory(false);
        bool stop = false;
        var sampler = new Thread(() =>
        {
            while (!Volatile.Read(ref stop))
            {
                long m = GC.GetTotalMemory(false);
                if (m > Volatile.Read(ref localPeak))
                    Volatile.Write(ref localPeak, m);
                Thread.SpinWait(1000);
            }
        });
        sampler.IsBackground = true;
        sampler.Start();

        var sw = Stopwatch.StartNew();
        var frame = action();
        Consume(frame);
        sw.Stop();

        Volatile.Write(ref stop, true);
        sampler.Join();
        return (sw.ElapsedMilliseconds, Volatile.Read(ref localPeak));
    }

    static void Consume(NivaraFrame frame)
    {
        if (frame.RowCount < 0)
            Console.WriteLine(frame.ColumnCount);
    }

    static long Median(long[] values)
    {
        var sorted = values.Order().ToArray();
        int mid = sorted.Length / 2;
        return sorted.Length % 2 == 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
    }
}
